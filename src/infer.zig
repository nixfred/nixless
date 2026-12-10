//! Kernel-side Qwen3 inference coordinator (M3 + M4): wires GGUF weights, BPE tokenizer,
//! PMM-allocated arenas, SMP parallel dispatch, KV prefix reuse, and the SIMD engine object.
//! Stays soft-float and SSE-free; crosses into engine.zig only via engine_abi.zig.
const std = @import("std");
const clock = @import("clock.zig");
const cpu = @import("cpu.zig");
const abi = @import("engine_abi.zig");
const gguf = @import("gguf.zig");
const http = @import("http.zig");
const model = @import("model.zig");
const panic_mod = @import("panic.zig");
const pmm = @import("pmm.zig");
const quant = @import("quant.zig");
const serial = @import("serial.zig");
const smp = @import("smp.zig");
const tokenizer = @import("tokenizer.zig");

extern fn nixless_engine_scratch_bytes(spec: *const abi.Spec) callconv(.c) usize;
extern fn nixless_engine_kv_bytes(spec: *const abi.Spec) callconv(.c) usize;
extern fn nixless_engine_init(state: *anyopaque, spec: *const abi.Spec, scratch: [*]u8, scratch_len: usize, kv: [*]u8, kv_len: usize) callconv(.c) i32;
extern fn nixless_engine_forward(state: *anyopaque, token: u32, pos: u32) callconv(.c) u32;
extern fn nixless_engine_forward_ex(state: *anyopaque, token: u32, pos: u32, compute_logits: u32) callconv(.c) u32;
extern fn nixless_engine_prefill_batch(state: *anyopaque, tokens: [*]const u32, count: usize, start_pos: u32, compute_logits: u32) callconv(.c) u32;
extern fn nixless_engine_sample_ex(
    state: *const anyopaque,
    temp_x1000: u32,
    top_p_x1000: u32,
    top_k: u32,
    min_p_x1000: u32,
    rep_penalty_x1000: u32,
    recent: ?[*]const u32,
    recent_len: usize,
    rng_state: *u64,
) callconv(.c) u32;
extern fn nixless_engine_top_logprobs(state: *const anyopaque, k: u32, out_ids: [*]u32, out_lp_x10000: [*]i32) callconv(.c) u32;

pub const MAX_KV_CTX: usize = 4096;
pub const MAX_LP_STEPS: usize = 64;

pub const LogprobStep = struct {
    count: u8 = 0,
    ids: [http.MAX_LOGPROBS_TOP]u32 = [_]u32{0} ** http.MAX_LOGPROBS_TOP,
    lp_x10000: [http.MAX_LOGPROBS_TOP]i32 = [_]i32{0} ** http.MAX_LOGPROBS_TOP,
};

var engine_state: [abi.STATE_BYTES]u8 align(64) = undefined;
var layer_ptrs: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
var tok: tokenizer.Tokenizer = undefined;
pub var engine_ready: bool = false;
pub var have_tok: bool = false;
pub var active_ctx: u32 = 0;
pub var active_simd: abi.SimdKind = .scalar;
pub var model_bytes: usize = 0;
pub var ready_ms: u64 = 0;
pub var boot_path: []const u8 = "grub";

var model_name_buf: [64]u8 = undefined;
var model_name_len: usize = 0;

// KV cache prefix reuse tracker (PRD section 10.3)
var kv_tokens: [MAX_KV_CTX]u32 = undefined;
var kv_len: usize = 0;

// Scratch token buffers (zero stack pressure)
var prompt_ids: [MAX_KV_CTX]u32 = undefined;
var gen_ids: [64]u32 = undefined;

// Live Prometheus metrics (PRD section 12)
pub var requests_total: u64 = 0;
pub var prompt_tokens_total: u64 = 0;
pub var generated_tokens_total: u64 = 0;
pub var last_prefill_x10: u64 = 0;
pub var last_decode_x10: u64 = 0;
pub var last_prefill_us: u64 = 0;
pub var last_decode_us: u64 = 0;
pub var kv_cache_bytes: usize = 0;
pub var engine_scratch_bytes: usize = 0;
pub var model_load_ms: u64 = 0;

// Golden prompt verified 64/64 identical to default llama.cpp (F16 KV + flash attn) and F32 KV.
const GOLDEN_PROMPT_QWEN3 = "<|im_start|>user\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const GOLDEN_PROMPT_CHATML = "<|im_start|>user\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|im_end|>\n<|im_start|>assistant\n";
const GOLDEN_PROMPT_LLAMA3 = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";

pub fn modelName() []const u8 {
    return if (model_name_len > 0) model_name_buf[0..model_name_len] else archName();
}

pub fn archName() []const u8 {
    return if (model.have_qwen) model.qwen.cfg.archName() else "unknown";
}

pub fn quantName() []const u8 {
    return if (model.have_qwen) gguf.typeName(model.qwen.cfg.primary_quant) else "unknown";
}

pub fn chatFormat() http.ChatFormat {
    if (!model.have_qwen) return .qwen3;
    if (model.qwen.cfg.arch == .qwen3) return .qwen3;
    if (have_tok and tok.findToken("<|start_header_id|>") != null) return .llama3;
    return .chatml;
}

fn goldenPrompt() []const u8 {
    return switch (chatFormat()) {
        .qwen3 => GOLDEN_PROMPT_QWEN3,
        .chatml => GOLDEN_PROMPT_CHATML,
        .llama3 => GOLDEN_PROMPT_LLAMA3,
    };
}

pub fn kvTokensUsed() usize {
    return kv_len;
}

pub fn simdName(k: abi.SimdKind) []const u8 {
    return switch (k) {
        .avx512_vnni => "avx512-vnni",
        .avx2 => "avx2",
        .scalar => "scalar",
    };
}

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

/// Touch one byte per 4 KiB page on BSP at boot so KVM/EPT demand faults happen once
/// during initialization instead of stalling the first inference request.
fn prefaultArena(buf: []u8) void {
    var off: usize = 0;
    while (off < buf.len) : (off += pmm.FRAME) {
        @as(*volatile u8, @ptrCast(&buf[off])).* = 0;
    }
}

fn pickSimd(cmdline: []const u8) abi.SimdKind {
    var it = std.mem.tokenizeScalar(u8, cmdline, ' ');
    while (it.next()) |t| {
        if (std.mem.eql(u8, t, "simd=scalar")) return .scalar;
        if (std.mem.eql(u8, t, "simd=avx2")) {
            return if (quant.haveAvx2()) .avx2 else .scalar;
        }
    }
    if (quant.haveAvx512Vnni()) return .avx512_vnni;
    if (quant.haveAvx2()) return .avx2;
    return .scalar;
}

fn parseCmdlineUint(cmdline: []const u8, prefix: []const u8) ?u32 {
    var it = std.mem.tokenizeScalar(u8, cmdline, ' ');
    while (it.next()) |t| {
        if (std.mem.startsWith(u8, t, prefix)) {
            return std.fmt.parseInt(u32, t[prefix.len..], 10) catch null;
        }
    }
    return null;
}

fn pickMaxCtx(spec_template: *const abi.Spec) u32 {
    const free = pmm.freeBytes();
    const candidates = [_]u32{ 4096, 2048, 1024, 512, 256 };
    for (candidates) |c| {
        const ctx = @min(c, spec_template.max_ctx);
        var tmp = spec_template.*;
        tmp.max_ctx = ctx;
        const need_scratch = nixless_engine_scratch_bytes(&tmp);
        const need_kv = nixless_engine_kv_bytes(&tmp);
        if (need_scratch == std.math.maxInt(usize) or need_kv == std.math.maxInt(usize)) continue;
        const total = need_scratch +| need_kv +| 64 * 1024 * 1024;
        if (total <= free) return ctx;
    }
    return 0;
}

fn rateX10(tokens: u64, us: u64) u64 {
    if (us == 0) return 0;
    return tokens * 10_000_000 / us;
}

fn printRateX10(tokens: u64, us: u64) void {
    if (us == 0) {
        serial.write("inf");
        return;
    }
    const x10 = rateX10(tokens, us);
    serial.dec(x10 / 10);
    serial.write(".");
    serial.dec(x10 % 10);
}

/// Initialize the Qwen3 engine and tokenizer when a Qwen3 GGUF is loaded.
pub fn initIfLoaded(gg: *const gguf.Model, cmdline: []const u8) void {
    if (std.mem.indexOf(u8, cmdline, "boot=nixless-fw") != null) {
        boot_path = "nixless-fw";
    } else {
        boot_path = "grub";
    }
    if (std.mem.indexOf(u8, cmdline, "panic=reboot") != null) {
        panic_mod.reboot_on_panic = true;
    }
    if (parseCmdlineUint(cmdline, "threads=")) |th| {
        smp.setActiveCores(th);
        serial.write("smp: active threads limited to ");
        serial.dec(smp.activeCores());
        serial.write(" of ");
        serial.dec(smp.coreCount());
        serial.write("\n");
    }
    model_bytes = gg.file.len;
    model_load_ms = model.load_ms;
    if (gg.findString("general.name")) |nm| {
        const n = @min(nm.len, model_name_buf.len);
        @memcpy(model_name_buf[0..n], nm[0..n]);
        model_name_len = n;
    }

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
            .bq = if (l.bq) |t| @ptrCast(gg.bytes(t).ptr) else null,
            .bk = if (l.bk) |t| @ptrCast(gg.bytes(t).ptr) else null,
            .bv = if (l.bv) |t| @ptrCast(gg.bytes(t).ptr) else null,
            .q_norm = if (l.q_norm) |t| @ptrCast(gg.bytes(t).ptr) else null,
            .k_norm = if (l.k_norm) |t| @ptrCast(gg.bytes(t).ptr) else null,
            .wo = gg.bytes(l.wo).ptr,
            .ffn_norm = @ptrCast(gg.bytes(l.ffn_norm).ptr),
            .w_gate = gg.bytes(l.w_gate).ptr,
            .w_up = gg.bytes(l.w_up).ptr,
            .w_down = gg.bytes(l.w_down).ptr,
            .t_wq = @intCast(l.wq.kind),
            .t_wk = @intCast(l.wk.kind),
            .t_wv = @intCast(l.wv.kind),
            .t_wo = @intCast(l.wo.kind),
            .t_gate = @intCast(l.w_gate.kind),
            .t_up = @intCast(l.w_up.kind),
            .t_down = @intCast(l.w_down.kind),
        };
    }

    active_simd = pickSimd(cmdline);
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
        .simd_kind = @intFromEnum(active_simd),
        .arch_kind = @intFromEnum(c.arch),
        .rope_neox = if (c.rope_neox) 1 else 0,
        .t_tok_embd = @intCast(w.tok_embd.kind),
        .t_out = @intCast(w.out.kind),
        .tok_embd = gg.bytes(w.tok_embd).ptr,
        .out_norm = @ptrCast(gg.bytes(w.out_norm).ptr),
        .out = gg.bytes(w.out).ptr,
        .rope_freqs = if (w.rope_freqs) |rf| @ptrCast(gg.bytes(rf).ptr) else null,
        .layers = &layer_ptrs,
        .parallel = smp.runParallel,
    };

    var max_ctx = pickMaxCtx(&spec);
    if (parseCmdlineUint(cmdline, "ctx=")) |req_ctx| {
        const clamped = std.math.clamp(req_ctx, 256, @min(c.n_ctx_train, @as(u32, MAX_KV_CTX)));
        if (clamped < max_ctx) max_ctx = clamped;
    }
    if (max_ctx == 0) model.fatal("E_OOM", "not enough RAM for even 256-token KV cache");
    spec.max_ctx = max_ctx;
    active_ctx = max_ctx;

    const scratch_len = nixless_engine_scratch_bytes(&spec);
    const kv_len_bytes = nixless_engine_kv_bytes(&spec);
    engine_scratch_bytes = scratch_len;
    kv_cache_bytes = kv_len_bytes;
    const scratch = allocArena(scratch_len, "engine scratch");
    const kv = allocArena(kv_len_bytes, "kv cache");
    prefaultArena(scratch);
    prefaultArena(kv);

    if (nixless_engine_init(&engine_state, &spec, scratch.ptr, scratch.len, kv.ptr, kv.len) != 0) {
        model.fatal("E_SELFTEST", "engine init failed");
    }

    engine_ready = true;
    ready_ms = clock.uptimeUs() / 1000;
    serial.write("engine: ");
    serial.write(archName());
    serial.write(" (");
    serial.write(quantName());
    serial.write(", ");
    serial.write(model.source_name);
    serial.write(") ready in ");
    serial.dec(ready_ms);
    serial.write(" ms, simd ");
    serial.write(simdName(active_simd));
    serial.write(", cores ");
    serial.dec(smp.activeCores());
    serial.write(", ctx ");
    serial.dec(max_ctx);
    serial.write(" (kv ");
    serial.dec(kv_len_bytes >> 20);
    serial.write(" MiB)\n");

    if (gg.file.len >= 32 * 1024 * 1024) {
        smp.measureWakeLatency();
        _ = smp.measureMemoryBandwidth(gg.file);
    }

    if (!have_tok) {
        // Synthetic mini-qwen3 smoke test (no tokenizer in fixture).
        const next_id = nixless_engine_forward(&engine_state, 1, 0);
        serial.write("infer: forward ok (no tokenizer), next token ");
        serial.dec(next_id);
        serial.write("\n");
    } else if (std.mem.indexOf(u8, cmdline, "bench=1") != null) {
        runBenchSuite();
    }
}

/// PRD Section 15 benchmark: exact 34 prompt tokens, 64 greedy decode tokens, 3 runs (cold KV each run).
pub fn runBenchSuite() void {
    if (!engine_ready or !have_tok) return;
    const raw_prompt = tok.encode(goldenPrompt(), &prompt_ids, true) catch return;
    if (raw_prompt == 0 or raw_prompt + 64 > active_ctx) return;
    // Pad or trim to exact 34 prompt tokens (matching `llama-bench -p 34 -n 64` in PRD section 15).
    var n_prompt: usize = raw_prompt;
    while (n_prompt < 34) : (n_prompt += 1) {
        prompt_ids[n_prompt] = prompt_ids[n_prompt - raw_prompt];
    }
    if (n_prompt > 34) n_prompt = 34;

    serial.write("bench: start simd=");
    serial.write(simdName(active_simd));
    serial.write(" cores=");
    serial.dec(smp.activeCores());
    serial.write(" boot=");
    serial.write(boot_path);
    serial.write(" prompt=");
    serial.dec(n_prompt);
    serial.write(" gen=64 runs=3\n");

    for (0..3) |run_idx| {
        kv_len = 0; // cold KV every run for honest prefill + decode timing
        const t_pre0 = clock.uptimeUs();
        var next_tok = nixless_engine_prefill_batch(&engine_state, &prompt_ids, n_prompt, 0, 1);
        @memcpy(kv_tokens[0..n_prompt], prompt_ids[0..n_prompt]);
        var pos: u32 = @intCast(n_prompt);
        kv_len = pos;
        const pre_us = clock.uptimeUs() - t_pre0;

        const t_dec0 = clock.uptimeUs();
        for (0..64) |step| {
            gen_ids[step] = next_tok;
            if (step + 1 < 64) {
                next_tok = nixless_engine_forward_ex(&engine_state, next_tok, pos, 1);
                kv_tokens[pos] = gen_ids[step];
                pos += 1;
            }
        }
        kv_len = pos;
        const dec_us = clock.uptimeUs() - t_dec0;

        serial.write("bench: run ");
        serial.dec(run_idx + 1);
        serial.write(" prefill ");
        printRateX10(n_prompt, pre_us);
        serial.write(" tok/s (");
        serial.dec(pre_us);
        serial.write(" us), decode ");
        printRateX10(64, dec_us);
        serial.write(" tok/s (");
        serial.dec(dec_us);
        serial.write(" us)\n");
    }
    serial.write("bench: ids:");
    for (gen_ids[0..64], 0..) |id, i| {
        serial.write(if (i == 0) " " else ",");
        serial.dec(id);
    }
    serial.write("\n");
}

/// Serial M3 golden 64-token self-test (run at boot when no network server is taking over).
pub fn runSerialDemo() void {
    if (!engine_ready or !have_tok) return;
    const n_prompt = tok.encode(goldenPrompt(), &prompt_ids, true) catch model.fatal("E_TOKENIZER", "prompt encode failed");
    if (n_prompt == 0 or n_prompt >= active_ctx) model.fatal("E_OOM", "prompt length exceeds max_ctx");
    serial.write("infer: prefill ");
    serial.dec(n_prompt);
    serial.write(" tokens...\n");

    const t_pre0 = clock.uptimeUs();
    var next_tok = nixless_engine_prefill_batch(&engine_state, &prompt_ids, n_prompt, 0, 1);
    @memcpy(kv_tokens[0..n_prompt], prompt_ids[0..n_prompt]);
    var pos: u32 = @intCast(n_prompt);
    kv_len = pos;
    const pre_us = clock.uptimeUs() - t_pre0;
    last_prefill_x10 = rateX10(n_prompt, pre_us);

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
            if (pos >= active_ctx) break;
            next_tok = nixless_engine_forward(&engine_state, next_tok, pos);
            kv_tokens[pos] = gen_ids[step];
            pos += 1;
        }
    }
    kv_len = pos;
    const dec_us = clock.uptimeUs() - t_dec0;
    last_decode_x10 = rateX10(generated, dec_us);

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

pub const TokenCallback = *const fn (ctx: usize, tok_id: u32, piece: []const u8) bool;
pub const PollCallback = *const fn (ctx: usize) bool;

pub const GenError = error{ NotReady, PromptTooLong, BadPrompt };

pub const GenResult = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    text_len: usize,
    logprobs_steps: usize,
    finish_reason: []const u8,
    aborted: bool,
    prefill_us: u64,
    decode_us: u64,
};

fn isStopToken(id: u32) bool {
    if (id == tok.eos_id) return true;
    const kind = tok.tokenKind(id);
    if (kind == @intFromEnum(tokenizer.TokenKind.control) or kind == @intFromEnum(tokenizer.TokenKind.user_defined)) {
        const s = tok.tokenBytes(id);
        if (std.mem.eql(u8, s, "<|im_end|>") or
            std.mem.eql(u8, s, "<|endoftext|>") or
            std.mem.eql(u8, s, "<|eot_id|>") or
            std.mem.eql(u8, s, "<|end_of_text|>")) return true;
    }
    return false;
}

/// Run one HTTP API inference request (with KV prefix reuse, full sampling, stop strings,
/// optional top-N logprobs, periodic network polling, and mid-stream disconnect abort).
pub fn generate(
    prompt: []const u8,
    params: *const http.ApiParams,
    out_text: []u8,
    out_ids: []u32,
    out_logprobs: ?[]LogprobStep,
    on_tok: ?TokenCallback,
    on_poll: ?PollCallback,
    cb_ctx: usize,
) GenError!GenResult {
    if (!engine_ready or !have_tok) return error.NotReady;

    const max_p = @min(active_ctx, MAX_KV_CTX);
    const n_prompt = tok.encode(prompt, prompt_ids[0..max_p], true) catch |e| switch (e) {
        error.OutputTooSmall => return error.PromptTooLong,
        else => return error.BadPrompt,
    };
    if (n_prompt == 0) return error.BadPrompt;
    if (n_prompt >= active_ctx) return error.PromptTooLong;

    // KV prefix reuse (PRD 10.3): skip already-cached leading prompt tokens (always run final token for fresh logits).
    var common: usize = 0;
    const reuse_cap = @min(kv_len, n_prompt - 1);
    while (common < reuse_cap and kv_tokens[common] == prompt_ids[common]) : (common += 1) {}

    const t_pre0 = clock.uptimeUs();
    var pos: u32 = @intCast(common);
    var aborted = false;
    while (pos < n_prompt) {
        const rem = n_prompt - pos;
        const chunk = @min(rem, 64);
        const need_logits: u32 = if (pos + chunk == n_prompt) 1 else 0;
        _ = nixless_engine_prefill_batch(&engine_state, prompt_ids[pos..].ptr, chunk, pos, need_logits);
        @memcpy(kv_tokens[pos .. pos + chunk], prompt_ids[pos .. pos + chunk]);
        pos += @intCast(chunk);
        kv_len = pos;
        if (on_poll) |poll| {
            if (!poll(cb_ctx)) {
                aborted = true;
                break;
            }
        }
    }
    const pre_us = clock.uptimeUs() - t_pre0;
    if (aborted) {
        return .{
            .prompt_tokens = n_prompt,
            .completion_tokens = 0,
            .text_len = 0,
            .logprobs_steps = 0,
            .finish_reason = "stop",
            .aborted = true,
            .prefill_us = pre_us,
            .decode_us = 0,
        };
    }
    if (n_prompt > common) {
        last_prefill_x10 = rateX10(n_prompt - common, pre_us);
        last_prefill_us = pre_us;
    }

    var rng: u64 = if (params.seed == 0) 1 else params.seed;
    const max_gen: usize = @min(@min(@as(usize, params.max_tokens), out_ids.len), active_ctx - pos);

    const t_dec0 = clock.uptimeUs();
    var text_len: usize = 0;
    var gen_n: usize = 0;
    var lp_steps: usize = 0;
    var finish_reason: []const u8 = "length";
    var piece_buf: [128]u8 = undefined;

    for (0..max_gen) |step| {
        const recent_window: usize = @min(kv_len, 64);
        const recent_ptr: ?[*]const u32 = if (recent_window > 0) kv_tokens[kv_len - recent_window ..].ptr else null;
        const next_id = nixless_engine_sample_ex(
            &engine_state,
            params.temp_x1000,
            params.top_p_x1000,
            params.top_k,
            params.min_p_x1000,
            params.rep_penalty_x1000,
            recent_ptr,
            recent_window,
            &rng,
        );

        if (params.logprobs_top > 0) {
            if (out_logprobs) |lp_buf| {
                if (lp_steps < lp_buf.len) {
                    const cnt = @min(nixless_engine_top_logprobs(
                        &engine_state,
                        params.logprobs_top,
                        &lp_buf[lp_steps].ids,
                        &lp_buf[lp_steps].lp_x10000,
                    ), http.MAX_LOGPROBS_TOP);
                    lp_buf[lp_steps].count = @intCast(cnt);
                    lp_steps += 1;
                }
            }
        }

        if (isStopToken(next_id)) {
            finish_reason = "stop";
            break;
        }

        const piece = tok.decodeToken(next_id, &piece_buf, true) catch "";
        if (text_len + piece.len <= out_text.len) {
            @memcpy(out_text[text_len .. text_len + piece.len], piece);
            text_len += piece.len;
        }
        out_ids[gen_n] = next_id;
        gen_n += 1;

        // Check custom stop strings
        var hit_stop = false;
        for (0..params.stop_count) |si| {
            const stop_s = params.stopSlice(si);
            if (stop_s.len > 0 and text_len >= stop_s.len and std.mem.endsWith(u8, out_text[0..text_len], stop_s)) {
                text_len -= stop_s.len;
                finish_reason = "stop";
                hit_stop = true;
                break;
            }
        }

        if (on_tok) |cb| {
            if (!hit_stop and piece.len > 0) {
                if (!cb(cb_ctx, next_id, piece)) {
                    aborted = true;
                    break;
                }
            }
        }
        if (hit_stop) break;

        if (on_poll) |poll| {
            if (!poll(cb_ctx)) {
                aborted = true;
                break;
            }
        }

        if (step + 1 < max_gen and pos < active_ctx) {
            _ = nixless_engine_forward(&engine_state, next_id, pos);
            kv_tokens[pos] = next_id;
            pos += 1;
            kv_len = pos;
        }
    }
    const dec_us = clock.uptimeUs() - t_dec0;

    requests_total += 1;
    prompt_tokens_total += n_prompt;
    generated_tokens_total += gen_n;
    if (gen_n > 0) {
        last_decode_x10 = rateX10(gen_n, dec_us);
        last_decode_us = dec_us;
    }

    return .{
        .prompt_tokens = n_prompt,
        .completion_tokens = gen_n,
        .text_len = text_len,
        .logprobs_steps = lp_steps,
        .finish_reason = finish_reason,
        .aborted = aborted,
        .prefill_us = pre_us,
        .decode_us = dec_us,
    };
}

