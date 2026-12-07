//! Kernel-side Qwen3 inference coordinator (M3): wires GGUF weights, BPE tokenizer,
//! PMM-allocated arenas, SMP parallel dispatch, and the SIMD engine object.
//! Stays soft-float and SSE-free; crosses into engine.zig only via engine_abi.zig.
const std = @import("std");
const clock = @import("clock.zig");
const cpu = @import("cpu.zig");
const abi = @import("engine_abi.zig");
const gguf = @import("gguf.zig");
const model = @import("model.zig");
const pmm = @import("pmm.zig");
const quant = @import("quant.zig");
const serial = @import("serial.zig");
const smp = @import("smp.zig");
const tokenizer = @import("tokenizer.zig");

extern fn nixless_engine_scratch_bytes(spec: *const abi.Spec) callconv(.c) usize;
extern fn nixless_engine_kv_bytes(spec: *const abi.Spec) callconv(.c) usize;
extern fn nixless_engine_init(state: *anyopaque, spec: *const abi.Spec, scratch: [*]u8, scratch_len: usize, kv: [*]u8, kv_len: usize) callconv(.c) i32;
extern fn nixless_engine_forward(state: *anyopaque, token: u32, pos: u32) callconv(.c) u32;

var engine_state: [abi.STATE_BYTES]u8 align(64) = undefined;
var layer_ptrs: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
var tok: tokenizer.Tokenizer = undefined;
var have_tok = false;
var prompt_ids: [512]u32 = undefined;
var gen_ids: [64]u32 = undefined;

// Golden prompt verified 64/64 identical to default llama.cpp (F16 KV + flash attn) and F32 KV.
const GOLDEN_PROMPT = "<|im_start|>user\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

fn allocArena(bytes: usize, what: []const u8) []u8 {
    const frames = (bytes + pmm.FRAME - 1) / pmm.FRAME;
    const pa = pmm.allocContigAny(frames) orelse {
        serial.write("nixless: FATAL E_OOM: cannot allocate ");
        serial.dec(bytes >> 20);
        serial.write(" MiB for ");
        serial.write(what);
        serial.write(" (have ");
        serial.dec(pmm.freeBytes() >> 20);
        serial.write(" MiB)\n");
        cpu.haltForever();
    };
    return @as([*]u8, @ptrFromInt(pa))[0 .. frames * pmm.FRAME];
}

fn simdName(k: abi.SimdKind) []const u8 {
    return switch (k) {
        .avx512_vnni => "avx512-vnni",
        .avx2 => "avx2",
        .scalar => "scalar",
    };
}

fn pickSimd() abi.SimdKind {
    if (quant.haveAvx512Vnni()) return .avx512_vnni;
    if (quant.haveAvx2()) return .avx2;
    return .scalar;
}

fn pickMaxCtx(spec_template: *const abi.Spec, scratch_reserve: usize) u32 {
    const free = pmm.freeBytes();
    const budget = if (free > scratch_reserve + 64 * 1024 * 1024) free - scratch_reserve - 64 * 1024 * 1024 else 0;
    const candidates = [_]u32{ 4096, 2048, 1024, 512, 256 };
    for (candidates) |c| {
        const ctx = @min(c, spec_template.max_ctx);
        var tmp = spec_template.*;
        tmp.max_ctx = ctx;
        if (nixless_engine_kv_bytes(&tmp) <= budget) return ctx;
    }
    return 0;
}

fn printRateX10(tokens: u64, us: u64) void {
    if (us == 0) {
        serial.write("inf");
        return;
    }
    const x10 = tokens * 10_000_000 / us;
    serial.dec(x10 / 10);
    serial.write(".");
    serial.dec(x10 % 10);
}

/// Initialize the Qwen3 engine (and tokenizer when present) and run the M3 verification pass.
pub fn runIfLoaded(gg: *const gguf.Model) void {
    if (!model.have_qwen) return;
    const w = &model.qwen;
    const c = w.cfg;

    // 1. Optional tokenizer (real models have it; minimal synthetic fixtures may omit it).
    if (gg.find("tokenizer.ggml.tokens") != null) {
        const tok_need = tokenizer.Tokenizer.arenaBytes(gg) catch model.fatal("E_TOKENIZER", "bad tokenizer metadata");
        const tok_arena = allocArena(tok_need, "tokenizer");
        tokenizer.Tokenizer.init(gg, tok_arena, &tok) catch model.fatal("E_TOKENIZER", "failed to build tokenizer tables");
        tok.print();
        have_tok = true;
    }

    // 2. Build engine spec and allocate scratch + KV cache.
    if (c.n_layer > abi.MAX_LAYERS) model.fatal("E_BAD_MODEL", "model layer count exceeds MAX_LAYERS");
    for (0..c.n_layer) |i| {
        const l = w.layers[i];
        layer_ptrs[i] = .{
            .attn_norm = @ptrCast(gg.bytes(l.attn_norm).ptr),
            .wq = gg.bytes(l.wq).ptr,
            .wk = gg.bytes(l.wk).ptr,
            .wv = gg.bytes(l.wv).ptr,
            .q_norm = @ptrCast(gg.bytes(l.q_norm).ptr),
            .k_norm = @ptrCast(gg.bytes(l.k_norm).ptr),
            .wo = gg.bytes(l.wo).ptr,
            .ffn_norm = @ptrCast(gg.bytes(l.ffn_norm).ptr),
            .w_gate = gg.bytes(l.w_gate).ptr,
            .w_up = gg.bytes(l.w_up).ptr,
            .w_down = gg.bytes(l.w_down).ptr,
        };
    }

    const simd = pickSimd();
    var spec: abi.Spec = .{
        .n_layer = c.n_layer,
        .n_embd = c.n_embd,
        .n_ff = c.n_ff,
        .n_head = c.n_head,
        .n_kv = c.n_kv,
        .head_dim = c.head_dim,
        .vocab = c.vocab,
        .max_ctx = c.n_ctx_train,
        .rope_base_bits = @bitCast(c.rope_base),
        .eps_bits = @bitCast(c.eps),
        .simd_kind = @intFromEnum(simd),
        .tok_embd = gg.bytes(w.tok_embd).ptr,
        .out_norm = @ptrCast(gg.bytes(w.out_norm).ptr),
        .out = gg.bytes(w.out).ptr,
        .layers = &layer_ptrs,
        .parallel = smp.runParallel,
    };

    const max_ctx = pickMaxCtx(&spec, 16 * 1024 * 1024);
    if (max_ctx == 0) model.fatal("E_OOM", "not enough RAM for even 256-token KV cache");
    spec.max_ctx = max_ctx;

    const scratch_len = nixless_engine_scratch_bytes(&spec);
    const kv_len = nixless_engine_kv_bytes(&spec);
    const scratch = allocArena(scratch_len, "engine scratch");
    const kv = allocArena(kv_len, "kv cache");

    if (nixless_engine_init(&engine_state, &spec, scratch.ptr, scratch.len, kv.ptr, kv.len) != 0) {
        model.fatal("E_SELFTEST", "engine init failed");
    }

    const ready_ms = clock.uptimeUs() / 1000;
    serial.write("engine: qwen3 ready in ");
    serial.dec(ready_ms);
    serial.write(" ms, simd ");
    serial.write(simdName(simd));
    serial.write(", cores ");
    serial.dec(smp.coreCount());
    serial.write(", ctx ");
    serial.dec(max_ctx);
    serial.write(" (kv ");
    serial.dec(kv_len >> 20);
    serial.write(" MiB)\n");

    if (!have_tok) {
        // Synthetic mini-qwen3 smoke test (no tokenizer in fixture).
        const next_id = nixless_engine_forward(&engine_state, 1, 0);
        serial.write("infer: forward ok (no tokenizer), next token ");
        serial.dec(next_id);
        serial.write("\n");
        return;
    }

    // 3. M3 greedy 64-token generation check on the loaded Qwen3 model.
    const n_prompt = tok.encode(GOLDEN_PROMPT, &prompt_ids, true) catch model.fatal("E_TOKENIZER", "prompt encode failed");
    if (n_prompt == 0 or n_prompt >= max_ctx) model.fatal("E_OOM", "prompt length exceeds max_ctx");
    serial.write("infer: prefill ");
    serial.dec(n_prompt);
    serial.write(" tokens...\n");

    const t_pre0 = clock.uptimeUs();
    var pos: u32 = 0;
    var next_tok: u32 = 0;
    for (prompt_ids[0..n_prompt]) |tid| {
        next_tok = nixless_engine_forward(&engine_state, tid, pos);
        pos += 1;
    }
    const pre_us = clock.uptimeUs() - t_pre0;

    serial.write("infer: prefill ");
    serial.dec(n_prompt);
    serial.write(" tok in ");
    serial.dec(pre_us / 1000);
    serial.write(" ms (");
    printRateX10(n_prompt, pre_us);
    serial.write(" tok/s)\n");

    serial.write("infer: output: ");
    const t_dec0 = clock.uptimeUs();
    var piece_buf: [128]u8 = undefined;
    var generated: usize = 0;
    for (0..gen_ids.len) |step| {
        gen_ids[step] = next_tok;
        generated = step + 1;
        if (tok.decodeToken(next_tok, &piece_buf, true)) |piece| {
            serial.write(piece);
        } else |_| {}
        if (step + 1 < gen_ids.len) {
            if (pos >= max_ctx) break;
            next_tok = nixless_engine_forward(&engine_state, next_tok, pos);
            pos += 1;
        }
    }
    const dec_us = clock.uptimeUs() - t_dec0;

    serial.write("\ninfer: decode ");
    serial.dec(generated);
    serial.write(" tok in ");
    serial.dec(dec_us / 1000);
    serial.write(" ms (");
    printRateX10(generated, dec_us);
    serial.write(" tok/s)\n");

    serial.write("infer: ids:");
    for (gen_ids[0..generated], 0..) |id, i| {
        serial.write(if (i == 0) " " else ",");
        serial.dec(id);
    }
    serial.write("\n");
}
