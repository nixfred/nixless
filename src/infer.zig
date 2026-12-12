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
const pmu = @import("pmu.zig");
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
extern fn nixless_engine_prefill_slot(state: *anyopaque, slot: u32, tokens: [*]const u32, count: usize, start_pos: u32, compute_logits: u32) callconv(.c) u32;
extern fn nixless_engine_decode_batch(state: *anyopaque, tokens: [*]const u32, slots: [*]const u32, positions: [*]const u32, out_argmax: [*]u32, count: usize) callconv(.c) void;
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
extern fn nixless_engine_sample_slot_ex(
    state: *const anyopaque,
    slot: u32,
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
extern fn nixless_engine_top_logprobs_slot(state: *const anyopaque, slot: u32, k: u32, out_ids: [*]u32, out_lp_x10000: [*]i32) callconv(.c) u32;

pub const MAX_KV_CTX: usize = 4096;
pub const MAX_LP_STEPS: usize = 64;
pub const MAX_SLOTS: usize = abi.MAX_KV_SLOTS;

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
pub var active_slots: u32 = 1;
pub var active_kv_quant: abi.KvQuant = .f16;
pub var active_simd: abi.SimdKind = .scalar;
pub var model_bytes: usize = 0;
pub var weight_bytes: u64 = 0;
pub var ready_ms: u64 = 0;
pub var boot_path: []const u8 = "grub";

var model_name_buf: [64]u8 = undefined;
var model_name_len: usize = 0;

// Per-slot KV cache prefix reuse trackers (token arrays live in a 64 KiB PMM allocation -> 0 BSS bloat)
var kv_tokens_all: ?*align(64) [MAX_SLOTS][MAX_KV_CTX]u32 = null;
var kv_lens: [MAX_SLOTS]usize = [_]usize{0} ** MAX_SLOTS;

// Scratch token buffers for boot bench/demo
var prompt_ids: [MAX_KV_CTX]u32 = undefined;
var gen_ids: [64]u32 = undefined;

// Live Prometheus metrics (PRD section 12 + v1.2 telemetry)
pub var requests_total: u64 = 0;
pub var prompt_tokens_total: u64 = 0;
pub var generated_tokens_total: u64 = 0;
pub var last_prefill_x10: u64 = 0;
pub var last_decode_x10: u64 = 0;
pub var last_prefill_us: u64 = 0;
pub var last_decode_us: u64 = 0;
pub var last_ttft_us: u64 = 0;
pub var last_decode_bw_mb_s: u64 = 0;
pub var last_decode_bw_pct_x10: u64 = 0;
pub var batch_slots_active: usize = 0;
pub var batch_decode_steps_total: u64 = 0;
pub var batch_decode_tokens_total: u64 = 0;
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
    var total: usize = 0;
    for (0..active_slots) |s| total += kv_lens[s];
    return total;
}

pub fn kvQuantName() []const u8 {
    return switch (active_kv_quant) {
        .f16 => "f16",
        .q8_0 => "q8_0",
    };
}

fn slotKvTokens(slot: usize) *[MAX_KV_CTX]u32 {
    return &kv_tokens_all.?[slot];
}

fn updateDecodeBwMetrics(tokens: u64, us: u64) void {
    if (tokens == 0 or us == 0 or weight_bytes == 0) return;
    // Active weight read per single-sequence token = weight_bytes (MB/s = bytes / us).
    const mb_s: u64 = @intCast(@min((@as(u128, weight_bytes) * tokens) / us, std.math.maxInt(u64)));
    last_decode_bw_mb_s = mb_s;
    if (smp.mem_bw_mb_s > 0) {
        last_decode_bw_pct_x10 = @intCast(@min((@as(u128, mb_s) * 1000) / smp.mem_bw_mb_s, 1000));
    }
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

fn fitsMemory(spec_template: *const abi.Spec, ctx: u32, slots: u32) bool {
    const free = pmm.freeBytes();
    var tmp = spec_template.*;
    tmp.max_ctx = ctx;
    tmp.kv_slots = @intCast(slots);
    const need_scratch = nixless_engine_scratch_bytes(&tmp);
    const need_kv = nixless_engine_kv_bytes(&tmp);
    if (need_scratch == std.math.maxInt(usize) or need_kv == std.math.maxInt(usize)) return false;
    const total = need_scratch +| need_kv +| 64 * 1024 * 1024;
    return total <= free;
}

const CtxPlan = struct { ctx: u32, slots: u32 };

fn pickCtxAndSlots(spec_template: *const abi.Spec, req_ctx: ?u32, req_slots: ?u32) CtxPlan {
    const max_model_ctx = @min(spec_template.max_ctx, @as(u32, MAX_KV_CTX));
    if (req_slots) |rs| {
        const s = std.math.clamp(rs, 1, @as(u32, MAX_SLOTS));
        if (req_ctx) |rc| {
            const c = std.math.clamp(rc, 256, max_model_ctx);
            if (fitsMemory(spec_template, c, s)) return .{ .ctx = c, .slots = s };
        }
        for ([_]u32{ 4096, 2048, 1024, 512, 256 }) |cand| {
            const c = @min(cand, max_model_ctx);
            if (req_ctx) |rc| {
                if (c > rc) continue;
            }
            if (fitsMemory(spec_template, c, s)) return .{ .ctx = c, .slots = s };
        }
    }

    // Default auto-plan: prefer 4 concurrent slots at >= 2048 ctx (or 4096 if kv=q8 / small KV),
    // else 4 slots at >= 1024, else step slots down so small VMs never lose usable context.
    if (req_ctx) |rc| {
        const c = std.math.clamp(rc, 256, max_model_ctx);
        for ([_]u32{ 4, 2, 1 }) |s| {
            if (fitsMemory(spec_template, c, s)) return .{ .ctx = c, .slots = s };
        }
    } else {
        for ([_]u32{ 4096, 2048 }) |cand| {
            const c = @min(cand, max_model_ctx);
            if (fitsMemory(spec_template, c, 4)) return .{ .ctx = c, .slots = 4 };
        }
        for ([_]u32{ 4, 2 }) |s| {
            const c = @min(@as(u32, 1024), max_model_ctx);
            if (fitsMemory(spec_template, c, s)) return .{ .ctx = c, .slots = s };
        }
    }
    for ([_]u32{ 4096, 2048, 1024, 512, 256 }) |cand| {
        const c = @min(cand, max_model_ctx);
        if (fitsMemory(spec_template, c, 1)) return .{ .ctx = c, .slots = 1 };
    }
    return .{ .ctx = 0, .slots = 1 };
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
    active_kv_quant = if (std.mem.indexOf(u8, cmdline, "kv=q8") != null and c.head_dim % 32 == 0) .q8_0 else .f16;
    weight_bytes = w.weight_bytes;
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
        .kv_quant = @intFromEnum(active_kv_quant),
        .kv_slots = 1,
        .tok_embd = gg.bytes(w.tok_embd).ptr,
        .out_norm = @ptrCast(gg.bytes(w.out_norm).ptr),
        .out = gg.bytes(w.out).ptr,
        .rope_freqs = if (w.rope_freqs) |rf| @ptrCast(gg.bytes(rf).ptr) else null,
        .layers = &layer_ptrs,
        .parallel = smp.runParallel,
    };

    const plan = pickCtxAndSlots(&spec, parseCmdlineUint(cmdline, "ctx="), parseCmdlineUint(cmdline, "slots="));
    if (plan.ctx == 0) model.fatal("E_OOM", "not enough RAM for even 256-token KV cache");
    spec.max_ctx = plan.ctx;
    spec.kv_slots = @intCast(plan.slots);
    active_ctx = plan.ctx;
    active_slots = plan.slots;

    const kv_tok_mem = allocArena(@sizeOf([MAX_SLOTS][MAX_KV_CTX]u32), "kv prefix tokens");
    kv_tokens_all = @ptrCast(@alignCast(kv_tok_mem.ptr));
    @memset(&kv_lens, 0);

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
    serial.dec(plan.ctx);
    serial.write(" x ");
    serial.dec(plan.slots);
    serial.write(" slots (kv ");
    serial.write(kvQuantName());
    serial.write(" ");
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
    serial.write(" kv=");
    serial.write(kvQuantName());
    serial.write(" slots=");
    serial.dec(active_slots);
    serial.write(" cores=");
    serial.dec(smp.activeCores());
    serial.write(" boot=");
    serial.write(boot_path);
    serial.write(" prompt=");
    serial.dec(n_prompt);
    serial.write(" gen=64 runs=3\n");

    const kv0 = slotKvTokens(0);
    for (0..3) |run_idx| {
        kv_lens[0] = 0; // cold KV every run for honest prefill + decode timing
        pmu.begin();
        const t_pre0 = clock.uptimeUs();
        var next_tok = nixless_engine_prefill_slot(&engine_state, 0, &prompt_ids, n_prompt, 0, 1);
        @memcpy(kv0[0..n_prompt], prompt_ids[0..n_prompt]);
        var pos: u32 = @intCast(n_prompt);
        kv_lens[0] = pos;
        const pre_us = clock.uptimeUs() - t_pre0;
        pmu.end();

        pmu.begin();
        const t_dec0 = clock.uptimeUs();
        for (0..64) |step| {
            gen_ids[step] = next_tok;
            if (step + 1 < 64) {
                next_tok = nixless_engine_forward_ex(&engine_state, next_tok, pos, 1);
                kv0[pos] = gen_ids[step];
                pos += 1;
            }
        }
        kv_lens[0] = pos;
        const dec_us = clock.uptimeUs() - t_dec0;
        pmu.end();
        updateDecodeBwMetrics(64, dec_us);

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
        serial.write(" us, bw ");
        serial.dec(last_decode_bw_pct_x10 / 10);
        serial.write(".");
        serial.dec(last_decode_bw_pct_x10 % 10);
        serial.write("%");
        if (pmu.enabled) {
            const ipc = pmu.lastIpcX100();
            serial.write(", ipc ");
            serial.dec(ipc / 100);
            serial.write(".");
            const rem = ipc % 100;
            if (rem < 10) serial.write("0");
            serial.dec(rem);
        }
        serial.write(")\n");
    }

    // Measure 4-slot concurrent decodeBatch aggregate throughput when 4 KV slots are active.
    if (active_slots >= 4) {
        var b_tok: [4]u32 = undefined;
        var b_pos: [4]u32 = undefined;
        const b_slots = [4]u32{ 0, 1, 2, 3 };
        for (0..4) |s| {
            kv_lens[s] = 0;
            b_tok[s] = nixless_engine_prefill_slot(&engine_state, @intCast(s), &prompt_ids, n_prompt, 0, 1);
            @memcpy(slotKvTokens(s)[0..n_prompt], prompt_ids[0..n_prompt]);
            b_pos[s] = @intCast(n_prompt);
            kv_lens[s] = n_prompt;
        }
        var b_out: [4]u32 = undefined;
        pmu.begin();
        const t_b0 = clock.uptimeUs();
        for (0..63) |_| {
            nixless_engine_decode_batch(&engine_state, &b_tok, &b_slots, &b_pos, &b_out, 4);
            for (0..4) |s| {
                slotKvTokens(s)[b_pos[s]] = b_tok[s];
                b_pos[s] += 1;
                kv_lens[s] = b_pos[s];
                b_tok[s] = b_out[s];
            }
        }
        const b_us = clock.uptimeUs() - t_b0;
        pmu.end();
        serial.write("bench: batch4 decode ");
        printRateX10(4 * 64, b_us);
        serial.write(" tok/s agg (");
        printRateX10(64, b_us);
        serial.write(" tok/s/seq, ");
        serial.dec(b_us);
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

    const kv0 = slotKvTokens(0);
    const t_pre0 = clock.uptimeUs();
    var next_tok = nixless_engine_prefill_slot(&engine_state, 0, &prompt_ids, n_prompt, 0, 1);
    @memcpy(kv0[0..n_prompt], prompt_ids[0..n_prompt]);
    var pos: u32 = @intCast(n_prompt);
    kv_lens[0] = pos;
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
            kv0[pos] = gen_ids[step];
            pos += 1;
        }
    }
    kv_lens[0] = pos;
    const dec_us = clock.uptimeUs() - t_dec0;
    last_decode_x10 = rateX10(generated, dec_us);
    updateDecodeBwMetrics(generated, dec_us);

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

pub fn isStopToken(id: u32) bool {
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

pub fn decodeTokenPiece(id: u32, buf: []u8) []const u8 {
    return tok.decodeToken(id, buf, true) catch "";
}

/// Per-request continuous-batching state bound to one KV cache slot (`0..active_slots-1`).
pub const SlotWork = struct {
    kv_slot: u32 = 0,
    params: http.ApiParams = .{},
    prompt_ids: []u32 = &.{},
    n_prompt: usize = 0,
    common_prefix: usize = 0,
    pos: u32 = 0,
    prefill_done: bool = false,
    max_gen: usize = 0,
    gen_n: usize = 0,
    text_len: usize = 0,
    lp_steps: usize = 0,
    rng: u64 = 1,
    next_tok: u32 = 0,
    finish_reason: []const u8 = "length",
    t_start_us: u64 = 0,
    t_pre_done_us: u64 = 0,
    out_text: []u8 = &.{},
    out_ids: []u32 = &.{},
    out_logprobs: ?[]LogprobStep = null,
};

/// Encode `prompt` and choose the free KV slot (`busy_mask` bit == 0) with the longest cached prefix.
pub fn encodeAndPickSlot(prompt: []const u8, dst_prompt_ids: []u32, busy_mask: u8) GenError!struct { n_prompt: usize, kv_slot: u32, common: usize } {
    if (!engine_ready or !have_tok) return error.NotReady;
    const max_p = @min(@min(@as(usize, active_ctx), MAX_KV_CTX), dst_prompt_ids.len);
    const n_prompt = tok.encode(prompt, dst_prompt_ids[0..max_p], true) catch |e| switch (e) {
        error.OutputTooSmall => return error.PromptTooLong,
        else => return error.BadPrompt,
    };
    if (n_prompt == 0) return error.BadPrompt;
    if (n_prompt >= active_ctx) return error.PromptTooLong;

    var best_slot: ?u32 = null;
    var best_common: usize = 0;
    for (0..active_slots) |s| {
        if ((busy_mask & (@as(u8, 1) << @as(u3, @intCast(s)))) != 0) continue;
        const kvt = slotKvTokens(s);
        const cap = @min(kv_lens[s], n_prompt - 1);
        var c: usize = 0;
        while (c < cap and kvt[c] == dst_prompt_ids[c]) : (c += 1) {}
        if (best_slot == null or c > best_common) {
            best_slot = @intCast(s);
            best_common = c;
        }
    }
    return .{
        .n_prompt = n_prompt,
        .kv_slot = best_slot orelse return error.NotReady,
        .common = best_common,
    };
}

pub fn initSlotWork(
    work: *SlotWork,
    kv_slot: u32,
    params: *const http.ApiParams,
    prompt_buf_ids: []u32,
    n_prompt: usize,
    common: usize,
    out_text: []u8,
    out_ids: []u32,
    out_logprobs: ?[]LogprobStep,
) void {
    work.* = .{
        .kv_slot = kv_slot,
        .params = params.*,
        .prompt_ids = prompt_buf_ids,
        .n_prompt = n_prompt,
        .common_prefix = common,
        .pos = @intCast(common),
        .prefill_done = false,
        .max_gen = @min(@min(@as(usize, params.max_tokens), out_ids.len), active_ctx - @as(u32, @intCast(n_prompt))),
        .gen_n = 0,
        .text_len = 0,
        .lp_steps = 0,
        .rng = if (params.seed == 0) 1 else params.seed,
        .next_tok = 0,
        .finish_reason = "length",
        .t_start_us = clock.uptimeUs(),
        .t_pre_done_us = 0,
        .out_text = out_text,
        .out_ids = out_ids,
        .out_logprobs = out_logprobs,
    };
}

fn sampleForWork(w: *SlotWork) void {
    const s = w.kv_slot;
    const kvt = slotKvTokens(s);
    const kvl = kv_lens[s];
    const recent_window: usize = @min(kvl, 64);
    const recent_ptr: ?[*]const u32 = if (recent_window > 0) kvt[kvl - recent_window ..].ptr else null;
    w.next_tok = nixless_engine_sample_slot_ex(
        &engine_state,
        s,
        w.params.temp_x1000,
        w.params.top_p_x1000,
        w.params.top_k,
        w.params.min_p_x1000,
        w.params.rep_penalty_x1000,
        recent_ptr,
        recent_window,
        &w.rng,
    );
    if (w.params.logprobs_top > 0) {
        if (w.out_logprobs) |lp_buf| {
            if (w.lp_steps < lp_buf.len) {
                const cnt = @min(nixless_engine_top_logprobs_slot(
                    &engine_state,
                    s,
                    w.params.logprobs_top,
                    &lp_buf[w.lp_steps].ids,
                    &lp_buf[w.lp_steps].lp_x10000,
                ), http.MAX_LOGPROBS_TOP);
                lp_buf[w.lp_steps].count = @intCast(cnt);
                w.lp_steps += 1;
            }
        }
    }
}

/// Prefill one chunk (up to 64 tokens) for `w`. Returns true once prompt prefill finishes and
/// the first token is sampled in `w.next_tok`.
pub fn stepPrefillChunk(w: *SlotWork) bool {
    if (w.prefill_done) return true;
    const rem = w.n_prompt - w.pos;
    const chunk = @min(rem, 64);
    const is_last = (w.pos + chunk == w.n_prompt);
    const kvt = slotKvTokens(w.kv_slot);
    pmu.begin();
    _ = nixless_engine_prefill_slot(&engine_state, w.kv_slot, w.prompt_ids[w.pos..].ptr, chunk, w.pos, if (is_last) 1 else 0);
    pmu.end();
    @memcpy(kvt[w.pos .. w.pos + chunk], w.prompt_ids[w.pos .. w.pos + chunk]);
    w.pos += @intCast(chunk);
    kv_lens[w.kv_slot] = w.pos;
    if (is_last) {
        const now = clock.uptimeUs();
        const pre_us = now - w.t_start_us;
        w.t_pre_done_us = now;
        last_ttft_us = pre_us;
        if (w.n_prompt > w.common_prefix) {
            last_prefill_x10 = rateX10(w.n_prompt - w.common_prefix, pre_us);
            last_prefill_us = pre_us;
        }
        sampleForWork(w);
        w.prefill_done = true;
        return true;
    }
    return false;
}

/// Step `works[0..works.len]` (`1..MAX_SLOTS`) concurrently through a single `decodeBatch` weight
/// stream, advancing each slot's KV cache and sampling its next token into `w.next_tok`.
pub fn stepDecodeBatch(works: []*SlotWork) void {
    const n = works.len;
    if (n == 0 or n > MAX_SLOTS) return;
    batch_slots_active = n;

    var tokens: [MAX_SLOTS]u32 = undefined;
    var slots: [MAX_SLOTS]u32 = undefined;
    var positions: [MAX_SLOTS]u32 = undefined;
    var out_arg: [MAX_SLOTS]u32 = undefined;
    for (works, 0..) |w, i| {
        tokens[i] = w.next_tok;
        slots[i] = w.kv_slot;
        positions[i] = w.pos;
    }

    pmu.begin();
    const t0 = clock.uptimeUs();
    nixless_engine_decode_batch(&engine_state, &tokens, &slots, &positions, &out_arg, n);
    const step_us = clock.uptimeUs() - t0;
    pmu.end();

    batch_decode_steps_total += 1;
    batch_decode_tokens_total += n;
    if (n == 1) updateDecodeBwMetrics(1, step_us);

    for (works, 0..) |w, i| {
        const s = w.kv_slot;
        slotKvTokens(s)[w.pos] = tokens[i];
        w.pos += 1;
        kv_lens[s] = w.pos;
        sampleForWork(w);
    }
}

pub fn finishSlotStats(w: *const SlotWork) void {
    const dec_us = if (w.t_pre_done_us > 0) clock.uptimeUs() -| w.t_pre_done_us else 0;
    requests_total += 1;
    prompt_tokens_total += w.n_prompt;
    generated_tokens_total += w.gen_n;
    if (w.gen_n > 0 and dec_us > 0) {
        last_decode_x10 = rateX10(w.gen_n, dec_us);
        last_decode_us = dec_us;
        updateDecodeBwMetrics(w.gen_n, dec_us);
    }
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
    const kv0 = slotKvTokens(0);
    var common: usize = 0;
    const reuse_cap = @min(kv_lens[0], n_prompt - 1);
    while (common < reuse_cap and kv0[common] == prompt_ids[common]) : (common += 1) {}

    const t_pre0 = clock.uptimeUs();
    var pos: u32 = @intCast(common);
    var aborted = false;
    while (pos < n_prompt) {
        const rem = n_prompt - pos;
        const chunk = @min(rem, 64);
        const need_logits: u32 = if (pos + chunk == n_prompt) 1 else 0;
        _ = nixless_engine_prefill_slot(&engine_state, 0, prompt_ids[pos..].ptr, chunk, pos, need_logits);
        @memcpy(kv0[pos .. pos + chunk], prompt_ids[pos .. pos + chunk]);
        pos += @intCast(chunk);
        kv_lens[0] = pos;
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
        const recent_window: usize = @min(kv_lens[0], 64);
        const recent_ptr: ?[*]const u32 = if (recent_window > 0) kv0[kv_lens[0] - recent_window ..].ptr else null;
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
            kv0[pos] = next_id;
            pos += 1;
            kv_lens[0] = pos;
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

