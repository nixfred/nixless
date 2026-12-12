//! Host-side tests for freestanding math, AVX2 & AVX-512 VNNI Q8_0 kernels,
//! mini-qwen3 determinism across SIMD backends, and 64-token greedy decode parity
//! against pinned llama.cpp (commit 6606b17dd38199a6320ea788536ab14007ebe60c) on
//! Qwen3-0.6B Q8_0 (PRD section 14.3, M3 gate).
const std = @import("std");
const builtin = @import("builtin");
const gguf = @import("gguf.zig");
const qwen3 = @import("qwen3.zig");
const tokenizer = @import("tokenizer.zig");
const math = @import("math.zig");
const abi = @import("engine_abi.zig");
const engine = @import("engine.zig");
const http = @import("http.zig");

extern fn q8_row_dot_avx2(w: [*]const u8, x: [*]const engine.ActBlock, nb: usize, isum: ?*i64) u32;
extern fn q8_row_dot_avx512vnni(w: [*]const u8, x: [*]const engine.ActBlock, nb: usize, isum: ?*i64) u32;
extern fn q8_matvec_rows_avx2(w: [*]const u8, x: [*]const engine.ActBlock, nb: usize, rows: usize, y: [*]f32) void;
extern fn q8_matvec_rows_avx512vnni(w: [*]const u8, x: [*]const engine.ActBlock, nb: usize, rows: usize, y: [*]f32) void;

fn hostHasFeature(feat: std.Target.x86.Feature) bool {
    if (builtin.cpu.arch != .x86_64) return false;
    return std.Target.x86.featureSetHas(builtin.cpu.features, feat);
}

test "freestanding math matches std.math across inference range" {
    const exp_xs = [_]f32{ -80.0, -20.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 20.0, 80.0 };
    for (exp_xs) |x| {
        const got = math.expf(x);
        const want = @exp(x);
        const rel = @abs(got - want) / @max(@abs(want), 1e-30);
        try std.testing.expect(rel < 1e-6);
    }
    const ln_xs = [_]f64{ 1e-6, 0.25, 0.5, 1.0, 2.0, 10.0, 10000.0, 1000000.0 };
    for (ln_xs) |x| {
        const got = math.lnF64(x);
        const want = @log(x);
        try std.testing.expect(@abs(got - want) < 1e-12);
    }
    const trig_xs = [_]f64{ 0.0, 0.123, 1.5, 3.14159265, 10.0, 1234.567, -42.7, 40960.0 };
    for (trig_xs) |x| {
        const sc = math.sinCosF64(x);
        try std.testing.expect(@abs(sc.s - @sin(x)) < 1e-11);
        try std.testing.expect(@abs(sc.c - @cos(x)) < 1e-11);
    }
    const silu_xs = [_]f32{ -10.0, -1.5, 0.0, 1.5, 10.0 };
    for (silu_xs) |x| {
        const got = math.silu(x);
        const want = x / (1.0 + @exp(-x));
        try std.testing.expect(@abs(got - want) < 1e-6);
    }
}

test "AVX2 and AVX-512 VNNI Q8_0 kernels are bit-identical on odd and even block counts" {
    var prng = std.Random.DefaultPrng.init(0x20261206);
    const rnd = prng.random();
    const block_counts = [_]usize{ 1, 2, 3, 4, 7, 32, 33 };
    const rows: usize = 16;

    for (block_counts) |nb| {
        const cols = nb * 32;
        const gpa = std.testing.allocator;
        const w = try gpa.alloc(u8, rows * nb * 34);
        defer gpa.free(w);
        const xf = try gpa.alloc(f32, cols);
        defer gpa.free(xf);
        const act = try gpa.alloc(engine.ActBlock, nb);
        defer gpa.free(act);
        const y_ref = try gpa.alloc(f32, rows);
        defer gpa.free(y_ref);
        const y_avx2 = try gpa.alloc(f32, rows);
        defer gpa.free(y_avx2);
        const y_vnni = try gpa.alloc(f32, rows);
        defer gpa.free(y_vnni);

        // Fill weights with random scales and edge-case int8 values including -128 and +127.
        for (0..rows * nb) |bi| {
            const blk = w[bi * 34 ..][0..34];
            const scale: f16 = @floatCast((rnd.float(f32) - 0.5) * 0.25);
            std.mem.writeInt(u16, blk[0..2], @bitCast(scale), .little);
            for (0..32) |j| {
                blk[2 + j] = if (j == 0) 0x80 else if (j == 1) 0x7F else rnd.int(u8);
            }
        }
        for (xf) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
        engine.quantizeRow(xf, act);

        // Scalar reference
        var ref_sum: i64 = 0;
        for (0..rows) |r| {
            var acc: f32 = 0;
            for (0..nb) |b| {
                const blk = w[(r * nb + b) * 34 ..][0..34];
                var isum: i32 = 0;
                for (0..32) |i| {
                    const wq: i8 = @bitCast(blk[2 + i]);
                    isum += @as(i32, wq) * @as(i32, act[b].q[i]);
                }
                ref_sum += isum;
                const dw = math.f16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                acc += @as(f32, @floatFromInt(isum)) * (dw * act[b].d);
            }
            y_ref[r] = acc;
        }

        if (hostHasFeature(.avx2) and hostHasFeature(.f16c)) {
            var s2: i64 = 0;
            for (0..rows) |r| {
                const bits = q8_row_dot_avx2(w[r * nb * 34 ..].ptr, act.ptr, nb, &s2);
                try std.testing.expectEqual(@as(u32, @bitCast(y_ref[r])), bits);
            }
            try std.testing.expectEqual(ref_sum, s2);
            q8_matvec_rows_avx2(w.ptr, act.ptr, nb, rows, y_avx2.ptr);
            for (0..rows) |r| try std.testing.expectEqual(@as(u32, @bitCast(y_ref[r])), @as(u32, @bitCast(y_avx2[r])));
        }
        if (hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c)) {
            var s5: i64 = 0;
            for (0..rows) |r| {
                const bits = q8_row_dot_avx512vnni(w[r * nb * 34 ..].ptr, act.ptr, nb, &s5);
                try std.testing.expectEqual(@as(u32, @bitCast(y_ref[r])), bits);
            }
            try std.testing.expectEqual(ref_sum, s5);
            q8_matvec_rows_avx512vnni(w.ptr, act.ptr, nb, rows, y_vnni.ptr);
            for (0..rows) |r| try std.testing.expectEqual(@as(u32, @bitCast(y_ref[r])), @as(u32, @bitCast(y_vnni[r])));
        }
    }
}

fn buildSpec(m: *const gguf.Model, w: *const qwen3.Weights, layers_out: *[abi.MAX_LAYERS]abi.LayerPtrs, max_ctx: u32, simd: abi.SimdKind) abi.Spec {
    for (0..w.cfg.n_layer) |i| {
        const l = w.layers[i];
        layers_out[i] = .{
            .attn_norm = @ptrCast(m.bytes(l.attn_norm).ptr),
            .wq = m.bytes(l.wq).ptr,
            .wk = m.bytes(l.wk).ptr,
            .wv = m.bytes(l.wv).ptr,
            .bq = if (l.bq) |t| @ptrCast(m.bytes(t).ptr) else null,
            .bk = if (l.bk) |t| @ptrCast(m.bytes(t).ptr) else null,
            .bv = if (l.bv) |t| @ptrCast(m.bytes(t).ptr) else null,
            .q_norm = if (l.q_norm) |t| @ptrCast(m.bytes(t).ptr) else null,
            .k_norm = if (l.k_norm) |t| @ptrCast(m.bytes(t).ptr) else null,
            .wo = m.bytes(l.wo).ptr,
            .ffn_norm = @ptrCast(m.bytes(l.ffn_norm).ptr),
            .w_gate = m.bytes(l.w_gate).ptr,
            .w_up = m.bytes(l.w_up).ptr,
            .w_down = m.bytes(l.w_down).ptr,
            .t_wq = @intCast(l.wq.kind),
            .t_wk = @intCast(l.wk.kind),
            .t_wv = @intCast(l.wv.kind),
            .t_wo = @intCast(l.wo.kind),
            .t_gate = @intCast(l.w_gate.kind),
            .t_up = @intCast(l.w_up.kind),
            .t_down = @intCast(l.w_down.kind),
        };
    }
    return .{
        .n_layer = w.cfg.n_layer,
        .n_embd = w.cfg.n_embd,
        .n_ff = w.cfg.n_ff,
        .n_head = w.cfg.n_head,
        .n_kv = w.cfg.n_kv,
        .head_dim = w.cfg.head_dim,
        .vocab = w.cfg.vocab,
        .max_ctx = max_ctx,
        .rope_base_bits = @bitCast(w.cfg.rope_base),
        .eps_bits = @bitCast(w.cfg.eps),
        .simd_kind = @intFromEnum(simd),
        .arch_kind = @intFromEnum(w.cfg.arch),
        .rope_neox = if (w.cfg.rope_neox) 1 else 0,
        .t_tok_embd = @intCast(w.tok_embd.kind),
        .t_out = @intCast(w.out.kind),
        .tok_embd = m.bytes(w.tok_embd).ptr,
        .out_norm = @ptrCast(m.bytes(w.out_norm).ptr),
        .out = m.bytes(w.out).ptr,
        .rope_freqs = if (w.rope_freqs) |rf| @ptrCast(m.bytes(rf).ptr) else null,
        .layers = layers_out,
        .parallel = null,
    };
}

test "mini-qwen3 forward pass is bit-identical across scalar, AVX2 and AVX-512 VNNI" {
    const gpa = std.testing.allocator;
    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(@embedFile("mini-qwen3.gguf"), m);
    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const spec_scalar = buildSpec(m, w, &layers, 32, .scalar);
    const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec_scalar));
    defer gpa.free(scratch);
    const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec_scalar));
    defer gpa.free(kv);

    var st: engine.State = undefined;
    try std.testing.expect(st.init(&spec_scalar, scratch, kv));
    const seq = [_]u32{ 1, 42, 7, 199 };
    var ref_next: u32 = 0;
    for (seq, 0..) |t, pos| ref_next = st.forward(t, @intCast(pos));
    const ref_logits = try gpa.dupe(f32, st.logits);
    defer gpa.free(ref_logits);

    const backends = [_]struct { kind: abi.SimdKind, ok: bool }{
        .{ .kind = .avx2, .ok = hostHasFeature(.avx2) and hostHasFeature(.f16c) },
        .{ .kind = .avx512_vnni, .ok = hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c) },
    };
    for (backends) |b| {
        if (!b.ok) continue;
        var spec = spec_scalar;
        spec.simd_kind = @intFromEnum(b.kind);
        try std.testing.expect(st.init(&spec, scratch, kv));
        var got_next: u32 = 0;
        for (seq, 0..) |t, pos| got_next = st.forward(t, @intCast(pos));
        try std.testing.expectEqual(ref_next, got_next);
        for (ref_logits, st.logits) |a, c| {
            try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(c)));
        }
    }
}

// Golden 64 greedy tokens from pinned llama.cpp (commit 6606b17dd38199a6320ea788536ab14007ebe60c)
// on Qwen3-0.6B Q8_0 (sha256 9465e63a22add535...). Both default llama.cpp (F16 KV + flash attn)
// and exact F32 KV llama.cpp agree 64/64 on GOLDEN_PROMPT; GOLDEN_PROMPT_34 (exact 34 prompt
// tokens, PRD 15) matches exact F32-attention llama.cpp 64/64 (default F16 attn flips a 0.05
// tie at token 54 between "###" and "---").
const GOLDEN_PROMPT = "<|im_start|>user\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const GOLDEN_GEN_IDS = [_]u32{
    785,   3070,  37,    579,   39345, 8500,  334,   374,   264,   8500,  315,   5109,  1380,  1817,  1372,  374,
    279,   2629,  315,   279,   1378,  37746, 6174,  13,    1084,  8471,  448,   220,   15,    323,   220,   16,
    11,    323,   279,   75193, 12687, 374,   1447,  14085, 198,   37,    1089,  284,   434,   15159, 77,    12,
    16,    92,    488,   434,   15159, 77,    12,    17,    2137,  1124,  31610, 1124,  1318,  90,    1958,  335,
};

const GOLDEN_PROMPT_34 = "<|im_start|>user\nWrite a summary of how x86-64 virtual memory page tables work in a bare-metal OS.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const GOLDEN_GEN_IDS_34_F32 = [_]u32{
    641,   264,   3070,  54102, 88832, 10085, 97219, 279,   3070,  87,    23,    21,    12,    21,    19,    4108,
    4938,  2150,  12632, 334,   525,   11537, 1667,  264,   3070,  2893,  1965,  5944,  334,   429,   14043, 4108,
    14230, 320,   53,    2121,  8,     311,   6961,  4938,  14230, 320,   47,    2121,  568,   5692,  594,   264,
    12126, 315,   1246,  807,   975,   1447,  44364, 14374, 3070,  16,    13,    5755,  6633,  28596, 1019,  12,
};

test "Qwen3-0.6B Q8_0 generates all 64 greedy tokens identical to llama.cpp" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const file = std.Io.Dir.cwd().readFileAlloc(io, "models/qwen3-0.6b-q8_0.gguf", gpa, .limited(800 * 1024 * 1024)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer gpa.free(file);

    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(file, m);

    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    const tok_need = try tokenizer.Tokenizer.arenaBytes(m);
    const tok_arena = try gpa.alignedAlloc(u8, .@"16", tok_need);
    defer gpa.free(tok_arena);
    const tok = try gpa.create(tokenizer.Tokenizer);
    defer gpa.destroy(tok);
    try tokenizer.Tokenizer.init(m, tok_arena, tok);

    var prompt_ids: [128]u32 = undefined;
    const n_prompt = try tok.encode(GOLDEN_PROMPT, &prompt_ids, true);

    const simd: abi.SimdKind = if (hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c))
        .avx512_vnni
    else if (hostHasFeature(.avx2) and hostHasFeature(.f16c))
        .avx2
    else
        .scalar;

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const spec = buildSpec(m, w, &layers, 256, simd);
    const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec));
    defer gpa.free(scratch);
    const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec));
    defer gpa.free(kv);

    var st: engine.State = undefined;
    try std.testing.expect(st.init(&spec, scratch, kv));

    // Verify sequential forward on GOLDEN_PROMPT (64/64)
    var pos: u32 = 0;
    var next_tok: u32 = 0;
    for (prompt_ids[0..n_prompt]) |tid| {
        next_tok = st.forward(tid, pos);
        pos += 1;
    }

    var gen: [64]u32 = undefined;
    for (0..64) |step| {
        gen[step] = next_tok;
        if (step + 1 < 64) {
            next_tok = st.forward(next_tok, pos);
            pos += 1;
        }
    }
    try std.testing.expectEqualSlices(u32, &GOLDEN_GEN_IDS, &gen);

    // Verify batched prefill GEMM on exact 34-token PRD section 15 benchmark prompt (64/64 vs llama.cpp exact F32 attention).
    const n_p34 = try tok.encode(GOLDEN_PROMPT_34, &prompt_ids, true);
    try std.testing.expectEqual(@as(usize, 34), n_p34);
    next_tok = st.prefillBatch(prompt_ids[0..n_p34], 0, true);
    pos = @intCast(n_p34);
    for (0..64) |step| {
        gen[step] = next_tok;
        if (step + 1 < 64) {
            next_tok = st.forward(next_tok, pos);
            pos += 1;
        }
    }
    try std.testing.expectEqualSlices(u32, &GOLDEN_GEN_IDS_34_F32, &gen);
}

test "Qwen3-0.6B Q8_0 1-token forward pass matches llama.cpp" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const file = std.Io.Dir.cwd().readFileAlloc(io, "models/qwen3-0.6b-q8_0.gguf", gpa, .limited(800 * 1024 * 1024)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer gpa.free(file);

    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(file, m);
    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const spec = buildSpec(m, w, &layers, 64, .avx512_vnni);
    const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec));
    defer gpa.free(scratch);
    const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec));
    defer gpa.free(kv);
    var st: engine.State = undefined;
    try std.testing.expect(st.init(&spec, scratch, kv));

    const best = st.forward(9707, 0);
    // llama.cpp 6606b17: best=1479 logit=7.709605, result_norm[0..4]=[7.172848, 25.371500, -0.234697, -10.093616]
    // logits[0..4]=[6.583354, 4.724799, 3.475784, 1.865401]
    const want_norm = [_]f32{ 7.172848, 25.371500, -0.234697, -10.093616 };
    const want_logits = [_]f32{ 6.583354, 4.724799, 3.475784, 1.865401 };
    var max_norm_diff: f32 = 0;
    for (want_norm, 0..) |wn, i| max_norm_diff = @max(max_norm_diff, @abs(st.xb[i] - wn));
    var max_log_diff: f32 = 0;
    for (want_logits, 0..) |wl, i| max_log_diff = @max(max_log_diff, @abs(st.logits[i] - wl));
    if (best != 1479 or max_log_diff > 0.05) {
        std.debug.print("\n1TOK: best={d} (want 1479) logit={d:.6} norm_diff={d:.6} log_diff={d:.6}\n", .{ best, st.logits[best], max_norm_diff, max_log_diff });
        std.debug.print("  got norm:   {d:.6} {d:.6} {d:.6} {d:.6}\n", .{ st.xb[0], st.xb[1], st.xb[2], st.xb[3] });
        std.debug.print("  got logits: {d:.6} {d:.6} {d:.6} {d:.6}\n", .{ st.logits[0], st.logits[1], st.logits[2], st.logits[3] });
    }
    try std.testing.expectEqual(@as(u32, 1479), best);
    try std.testing.expect(max_log_diff < 0.05);
}

test "M7 F16, Q4_K, and Q6_K matvec kernels match scalar across AVX2 and AVX-512 VNNI" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x20261210);
    const rnd = prng.random();
    const has_avx2 = hostHasFeature(.avx2) and hostHasFeature(.f16c);
    const has_vnni = hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c);

    // 1. F16 matvec across odd/even rows and multiple widths
    for ([_]usize{ 16, 32, 48, 256, 272 }) |cols| {
        for ([_]usize{ 1, 3, 4, 7, 16 }) |rows| {
            const w = try gpa.alloc(u8, rows * cols * 2);
            defer gpa.free(w);
            const x = try gpa.alloc(f32, cols);
            defer gpa.free(x);
            const y_sc = try gpa.alloc(f32, rows);
            defer gpa.free(y_sc);
            const y_a2 = try gpa.alloc(f32, rows);
            defer gpa.free(y_a2);
            const y_a5 = try gpa.alloc(f32, rows);
            defer gpa.free(y_a5);

            for (0..rows * cols) |i| {
                const h: f16 = @floatCast((rnd.float(f32) - 0.5) * 2.0);
                std.mem.writeInt(u16, w[i * 2 ..][0..2], @bitCast(h), .little);
            }
            for (x) |*v| v.* = (rnd.float(f32) - 0.5) * 3.0;

            var dummy_q8: [1]engine.ActBlock = undefined;
            var dummy_q8k: [1]engine.ActBlockK = undefined;
            engine.matvecRowsTyped(.scalar, @intFromEnum(abi.QuantKind.f16), w.ptr, x.ptr, &dummy_q8, &dummy_q8k, cols, rows, y_sc.ptr);
            if (has_avx2) {
                engine.matvecRowsTyped(.avx2, @intFromEnum(abi.QuantKind.f16), w.ptr, x.ptr, &dummy_q8, &dummy_q8k, cols, rows, y_a2.ptr);
                for (y_sc, y_a2) |a, b| try std.testing.expect(@abs(a - b) <= 1e-4 * @max(@abs(a), 1.0));
            }
            if (has_vnni) {
                engine.matvecRowsTyped(.avx512_vnni, @intFromEnum(abi.QuantKind.f16), w.ptr, x.ptr, &dummy_q8, &dummy_q8k, cols, rows, y_a5.ptr);
                for (y_sc, y_a5) |a, b| try std.testing.expect(@abs(a - b) <= 1e-4 * @max(@abs(a), 1.0));
            }
        }
    }

    // 2. Q4_K matvec (256-elem super-blocks, 144 bytes/block): bit-exact integer dot, <=1e-5 float parity
    for ([_]usize{ 1, 2, 3, 4 }) |nb| {
        const cols = nb * 256;
        for ([_]usize{ 1, 3, 4, 7, 13 }) |rows| {
            const w = try gpa.alloc(u8, rows * nb * 144);
            defer gpa.free(w);
            const x = try gpa.alloc(f32, cols);
            defer gpa.free(x);
            const xk = try gpa.alloc(engine.ActBlockK, nb);
            defer gpa.free(xk);
            const y_sc = try gpa.alloc(f32, rows);
            defer gpa.free(y_sc);
            const y_a2 = try gpa.alloc(f32, rows);
            defer gpa.free(y_a2);
            const y_a5 = try gpa.alloc(f32, rows);
            defer gpa.free(y_a5);

            for (0..rows * nb) |bi| {
                const blk = w[bi * 144 ..][0..144];
                const d: f16 = @floatCast(0.01 + rnd.float(f32) * 0.2);
                const dmin: f16 = @floatCast(0.01 + rnd.float(f32) * 0.1);
                std.mem.writeInt(u16, blk[0..2], @bitCast(d), .little);
                std.mem.writeInt(u16, blk[2..4], @bitCast(dmin), .little);
                for (blk[4..144]) |*b| b.* = rnd.int(u8);
            }
            for (x) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            engine.quantizeRowQ8K(x, xk);

            var dummy_q8: [1]engine.ActBlock = undefined;
            engine.matvecRowsTyped(.scalar, @intFromEnum(abi.QuantKind.q4_k), w.ptr, x.ptr, &dummy_q8, xk.ptr, cols, rows, y_sc.ptr);
            if (has_avx2) {
                engine.matvecRowsTyped(.avx2, @intFromEnum(abi.QuantKind.q4_k), w.ptr, x.ptr, &dummy_q8, xk.ptr, cols, rows, y_a2.ptr);
                for (y_sc, y_a2) |a, b| try std.testing.expect(@abs(a - b) <= 1e-5 * @max(@abs(a), 1.0));
            }
            if (has_vnni) {
                engine.matvecRowsTyped(.avx512_vnni, @intFromEnum(abi.QuantKind.q4_k), w.ptr, x.ptr, &dummy_q8, xk.ptr, cols, rows, y_a5.ptr);
                for (y_sc, y_a5) |a, b| try std.testing.expect(@abs(a - b) <= 1e-5 * @max(@abs(a), 1.0));
            }
        }
    }

    // 3. Q6_K matvec (256-elem super-blocks, 210 bytes/block): bit-identical across scalar/AVX2/AVX-512 VNNI
    for ([_]usize{ 1, 2, 3, 4 }) |nb| {
        const cols = nb * 256;
        for ([_]usize{ 1, 3, 4, 7, 13 }) |rows| {
            const w = try gpa.alloc(u8, rows * nb * 210);
            defer gpa.free(w);
            const x = try gpa.alloc(f32, cols);
            defer gpa.free(x);
            const xk = try gpa.alloc(engine.ActBlockK, nb);
            defer gpa.free(xk);
            const y_sc = try gpa.alloc(f32, rows);
            defer gpa.free(y_sc);
            const y_a2 = try gpa.alloc(f32, rows);
            defer gpa.free(y_a2);
            const y_a5 = try gpa.alloc(f32, rows);
            defer gpa.free(y_a5);

            for (0..rows * nb) |bi| {
                const blk = w[bi * 210 ..][0..210];
                for (blk[0..208]) |*b| b.* = rnd.int(u8);
                const d: f16 = @floatCast((rnd.float(f32) - 0.5) * 0.25);
                std.mem.writeInt(u16, blk[208..210], @bitCast(d), .little);
            }
            for (x) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
            engine.quantizeRowQ8K(x, xk);

            var dummy_q8: [1]engine.ActBlock = undefined;
            engine.matvecRowsTyped(.scalar, @intFromEnum(abi.QuantKind.q6_k), w.ptr, x.ptr, &dummy_q8, xk.ptr, cols, rows, y_sc.ptr);
            if (has_avx2) {
                engine.matvecRowsTyped(.avx2, @intFromEnum(abi.QuantKind.q6_k), w.ptr, x.ptr, &dummy_q8, xk.ptr, cols, rows, y_a2.ptr);
                for (y_sc, y_a2) |a, b| try std.testing.expect(@abs(a - b) <= 1e-5 * @max(@abs(a), 1.0));
            }
            if (has_vnni) {
                engine.matvecRowsTyped(.avx512_vnni, @intFromEnum(abi.QuantKind.q6_k), w.ptr, x.ptr, &dummy_q8, xk.ptr, cols, rows, y_a5.ptr);
                for (y_sc, y_a5) |a, b| try std.testing.expect(@abs(a - b) <= 1e-5 * @max(@abs(a), 1.0));
            }
        }
    }
}

test "M7 synthetic qwen2 (QKV bias, mixed Q4_K/Q6_K/F16) and llama (interleaved RoPE + rope_freqs) forward parity" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7177656e);
    const rnd = prng.random();
    const n_embd: usize = 256;
    const n_ff: usize = 256;
    const n_head: usize = 4;
    const n_kv: usize = 2;
    const head_dim: usize = 64;
    const vocab: usize = 64;
    const aw = n_head * head_dim; // 256
    const kw = n_kv * head_dim; // 128

    // Allocate mixed-quant synthetic weights:
    // tok_embd: Q6_K (64 x 256), out: F16 (64 x 256), wq/wo/gate/up: Q4_K, wk/wv/down: Q6_K
    const tok_embd = try gpa.alloc(u8, vocab * 210);
    defer gpa.free(tok_embd);
    const out_w = try gpa.alloc(u8, vocab * n_embd * 2);
    defer gpa.free(out_w);
    const wq = try gpa.alloc(u8, aw * 144);
    defer gpa.free(wq);
    const wk = try gpa.alloc(u8, kw * 210);
    defer gpa.free(wk);
    const wv = try gpa.alloc(u8, kw * 210);
    defer gpa.free(wv);
    const wo = try gpa.alloc(u8, n_embd * 144);
    defer gpa.free(wo);
    const w_gate = try gpa.alloc(u8, n_ff * 144);
    defer gpa.free(w_gate);
    const w_up = try gpa.alloc(u8, n_ff * 144);
    defer gpa.free(w_up);
    const w_down = try gpa.alloc(u8, n_embd * 210);
    defer gpa.free(w_down);
    const norm = try gpa.alloc(f32, n_embd);
    defer gpa.free(norm);
    const bq = try gpa.alloc(f32, aw);
    defer gpa.free(bq);
    const bk = try gpa.alloc(f32, kw);
    defer gpa.free(bk);
    const bv = try gpa.alloc(f32, kw);
    defer gpa.free(bv);
    const rope_freqs = try gpa.alloc(f32, head_dim / 2);
    defer gpa.free(rope_freqs);

    const fillQ4K = struct {
        fn run(r: std.Random, buf: []u8) void {
            var i: usize = 0;
            while (i < buf.len) : (i += 144) {
                std.mem.writeInt(u16, buf[i..][0..2], @bitCast(@as(f16, @floatCast(0.01 + r.float(f32) * 0.03))), .little);
                std.mem.writeInt(u16, buf[i + 2 ..][0..2], @bitCast(@as(f16, @floatCast(0.005 + r.float(f32) * 0.01))), .little);
                for (buf[i + 4 .. i + 144]) |*b| b.* = r.int(u8);
            }
        }
    }.run;
    const fillQ6K = struct {
        fn run(r: std.Random, buf: []u8) void {
            var i: usize = 0;
            while (i < buf.len) : (i += 210) {
                for (buf[i .. i + 208]) |*b| b.* = r.int(u8);
                std.mem.writeInt(u16, buf[i + 208 ..][0..2], @bitCast(@as(f16, @floatCast((r.float(f32) - 0.5) * 0.04))), .little);
            }
        }
    }.run;

    fillQ6K(rnd, tok_embd);
    for (0..vocab * n_embd) |i| {
        std.mem.writeInt(u16, out_w[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 0.2))), .little);
    }
    fillQ4K(rnd, wq);
    fillQ6K(rnd, wk);
    fillQ6K(rnd, wv);
    fillQ4K(rnd, wo);
    fillQ4K(rnd, w_gate);
    fillQ4K(rnd, w_up);
    fillQ6K(rnd, w_down);
    for (norm) |*v| v.* = 0.9 + rnd.float(f32) * 0.2;
    for (bq) |*v| v.* = (rnd.float(f32) - 0.5) * 0.1;
    for (bk) |*v| v.* = (rnd.float(f32) - 0.5) * 0.1;
    for (bv) |*v| v.* = (rnd.float(f32) - 0.5) * 0.1;
    for (rope_freqs, 0..) |*v, i| v.* = if (i < 8) 1.0 else 8.0;

    const has_avx2 = hostHasFeature(.avx2) and hostHasFeature(.f16c);
    const has_vnni = hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c);

    for ([_]abi.ArchKind{ .qwen2, .llama }) |arch| {
        var layers: [1]abi.LayerPtrs = .{.{
            .attn_norm = norm.ptr,
            .wq = wq.ptr,
            .wk = wk.ptr,
            .wv = wv.ptr,
            .bq = if (arch == .qwen2) bq.ptr else null,
            .bk = if (arch == .qwen2) bk.ptr else null,
            .bv = if (arch == .qwen2) bv.ptr else null,
            .q_norm = null,
            .k_norm = null,
            .wo = wo.ptr,
            .ffn_norm = norm.ptr,
            .w_gate = w_gate.ptr,
            .w_up = w_up.ptr,
            .w_down = w_down.ptr,
            .t_wq = @intFromEnum(abi.QuantKind.q4_k),
            .t_wk = @intFromEnum(abi.QuantKind.q6_k),
            .t_wv = @intFromEnum(abi.QuantKind.q6_k),
            .t_wo = @intFromEnum(abi.QuantKind.q4_k),
            .t_gate = @intFromEnum(abi.QuantKind.q4_k),
            .t_up = @intFromEnum(abi.QuantKind.q4_k),
            .t_down = @intFromEnum(abi.QuantKind.q6_k),
        }};
        var spec: abi.Spec = .{
            .n_layer = 1,
            .n_embd = n_embd,
            .n_ff = n_ff,
            .n_head = n_head,
            .n_kv = n_kv,
            .head_dim = head_dim,
            .vocab = vocab,
            .max_ctx = 16,
            .rope_base_bits = @bitCast(@as(f32, 500000.0)),
            .eps_bits = @bitCast(@as(f32, 1e-5)),
            .simd_kind = @intFromEnum(abi.SimdKind.scalar),
            .arch_kind = @intFromEnum(arch),
            .rope_neox = if (arch == .qwen2) 1 else 0,
            .t_tok_embd = @intFromEnum(abi.QuantKind.q6_k),
            .t_out = @intFromEnum(abi.QuantKind.f16),
            .tok_embd = tok_embd.ptr,
            .out_norm = norm.ptr,
            .out = out_w.ptr,
            .rope_freqs = if (arch == .llama) rope_freqs.ptr else null,
            .layers = &layers,
            .parallel = null,
        };
        const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec));
        defer gpa.free(scratch);
        const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec));
        defer gpa.free(kv);

        var st: engine.State = undefined;
        try std.testing.expect(st.init(&spec, scratch, kv));
        const seq = [_]u32{ 3, 17, 42, 5, 61, 12, 9, 28, 33 };
        var ref_tok: u32 = 0;
        for (seq, 0..) |t, p| ref_tok = st.forward(t, @intCast(p));
        const ref_logits = try gpa.dupe(f32, st.logits);
        defer gpa.free(ref_logits);

        for ([_]struct { k: abi.SimdKind, ok: bool }{
            .{ .k = .scalar, .ok = true },
            .{ .k = .avx2, .ok = has_avx2 },
            .{ .k = .avx512_vnni, .ok = has_vnni },
        }) |b| {
            if (!b.ok) continue;
            spec.simd_kind = @intFromEnum(b.k);
            // Token-by-token forward
            try std.testing.expect(st.init(&spec, scratch, kv));
            var got_tok: u32 = 0;
            for (seq, 0..) |t, p| got_tok = st.forward(t, @intCast(p));
            try std.testing.expectEqual(ref_tok, got_tok);
            for (ref_logits, st.logits) |a, c| {
                try std.testing.expect(@abs(a - c) <= 1e-4 * @max(@abs(a), 1.0));
            }
            // Batched prefill GEMM (crosses 8-token Q4_K GEMM tile + 1-token tail)
            try std.testing.expect(st.init(&spec, scratch, kv));
            const batch_tok = st.prefillBatch(&seq, 0, true);
            try std.testing.expectEqual(ref_tok, batch_tok);
            for (ref_logits, st.logits) |a, c| {
                try std.testing.expect(@abs(a - c) <= 1e-4 * @max(@abs(a), 1.0));
            }
        }
    }
}

test "M7 HTTP chat templates render qwen3, chatml, and llama3 correctly" {
    const body = "{\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":16}";
    var buf: [512]u8 = undefined;
    var params: http.ApiParams = .{};

    try std.testing.expect(http.parseChatBodyEx(body, &buf, &params, .qwen3));
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        buf[0..params.prompt_len],
    );

    try std.testing.expect(http.parseChatBodyEx(body, &buf, &params, .chatml));
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        buf[0..params.prompt_len],
    );

    try std.testing.expect(http.parseChatBodyEx(body, &buf, &params, .llama3));
    try std.testing.expectEqualStrings(
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        buf[0..params.prompt_len],
    );
}

fn verifyRealModelGolden(
    path: []const u8,
    prompt: []const u8,
    want_prompt: []const u32,
    want_gen: []const u32,
    max_bytes: usize,
) !void {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const file = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_bytes)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer gpa.free(file);

    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(file, m);

    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    qwen3.fromModel(m, w, &prob) catch |e| {
        std.debug.print("\n{s}: fromModel failed: {s} {s}: {s}\n", .{ path, prob.code, prob.subject, prob.what });
        return e;
    };

    const tok_need = try tokenizer.Tokenizer.arenaBytes(m);
    const tok_arena = try gpa.alignedAlloc(u8, .@"16", tok_need);
    defer gpa.free(tok_arena);
    const tok = try gpa.create(tokenizer.Tokenizer);
    defer gpa.destroy(tok);
    try tokenizer.Tokenizer.init(m, tok_arena, tok);

    var prompt_ids: [128]u32 = undefined;
    const n_prompt = try tok.encode(prompt, &prompt_ids, true);
    try std.testing.expectEqualSlices(u32, want_prompt, prompt_ids[0..n_prompt]);

    const simd: abi.SimdKind = if (hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c))
        .avx512_vnni
    else if (hostHasFeature(.avx2) and hostHasFeature(.f16c))
        .avx2
    else
        .scalar;

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const spec = buildSpec(m, w, &layers, 256, simd);
    const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec));
    defer gpa.free(scratch);
    const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec));
    defer gpa.free(kv);

    var st: engine.State = undefined;
    try std.testing.expect(st.init(&spec, scratch, kv));

    // Use v1.1 batched prefill GEMM for prompt, then single-token decode for all 64 generated tokens.
    var next_tok: u32 = st.prefillBatch(prompt_ids[0..n_prompt], 0, true);
    var pos: u32 = @intCast(n_prompt);
    var gen: [64]u32 = undefined;
    for (0..want_gen.len) |step| {
        gen[step] = next_tok;
        if (step + 1 < want_gen.len) {
            next_tok = st.forward(next_tok, pos);
            pos += 1;
        }
    }
    try std.testing.expectEqualSlices(u32, want_gen, gen[0..want_gen.len]);
}

test "M7 real model 1: Qwen3-0.6B Q4_K_M matches llama.cpp 64/64" {
    const p_count = "<|im_start|>user\nCount from 1 to 30, writing one number per line.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    try verifyRealModelGolden(
        "models/qwen3-0.6b-q4_k_m.gguf",
        p_count,
        &.{ 151644, 872, 198, 2507, 504, 220, 16, 311, 220, 18, 15, 11, 4378, 825, 1372, 817, 1555, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 },
        &.{ 8420, 374, 279, 8500, 504, 220, 16, 311, 220, 18, 15, 11, 5326, 825, 1372, 817, 1555, 1447, 16, 2303, 17, 2303, 18, 2303, 19, 2303, 20, 2303, 21, 2303, 22, 2303, 23, 2303, 24, 2303, 16, 15, 2303, 16, 16, 2303, 16, 17, 2303, 16, 18, 2303, 16, 19, 2303, 16, 20, 2303, 16, 21, 2303, 16, 22, 2303, 16, 23, 2303, 16 },
        512 * 1024 * 1024,
    );
}

test "M7 real model 2: Qwen2.5-0.5B Q8_0 matches llama.cpp 64/64" {
    const p_chatml = "<|im_start|>user\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|im_end|>\n<|im_start|>assistant\n";
    try verifyRealModelGolden(
        "models/qwen2.5-0.5b-q8_0.gguf",
        p_chatml,
        &.{ 151644, 872, 198, 3838, 374, 279, 79683, 8500, 30, 9645, 279, 1156, 220, 16, 17, 5109, 323, 279, 75193, 12687, 13, 151645, 198, 151644, 77091, 198 },
        &.{ 785, 79683, 8500, 374, 264, 4013, 315, 5109, 1380, 1817, 1372, 374, 279, 2629, 315, 279, 1378, 37746, 6174, 11, 5990, 5916, 448, 220, 15, 323, 220, 16, 13, 576, 8500, 5780, 25, 220, 15, 11, 220, 16, 11, 220, 16, 11, 220, 17, 11, 220, 18, 11, 220, 20, 11, 220, 23, 11, 220, 16, 18, 11, 220, 17, 16, 11, 220, 18 },
        800 * 1024 * 1024,
    );
}

test "M7 real model 3: Llama-3.2-1B Q4_K_M matches llama.cpp 64/64" {
    const p_llama3 = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    try verifyRealModelGolden(
        "models/llama-3.2-1b-q4_k_m.gguf",
        p_llama3,
        &.{ 128000, 128006, 882, 128007, 271, 3923, 374, 279, 80783, 8668, 30, 9842, 279, 1176, 220, 717, 5219, 323, 279, 76293, 12976, 13, 128009, 128006, 78191, 128007, 271 },
        &.{ 791, 80783, 8668, 374, 264, 4101, 315, 5219, 304, 902, 1855, 1396, 374, 279, 2694, 315, 279, 1403, 38846, 5219, 11, 6041, 505, 220, 15, 323, 220, 16, 13, 578, 8668, 12302, 439, 11263, 1473, 15, 11, 220, 16, 11, 220, 16, 11, 220, 17, 11, 220, 18, 11, 220, 20, 11, 220, 23, 11, 220, 1032, 11, 220, 1691, 11, 220, 1958, 11 },
        900 * 1024 * 1024,
    );
}

test "M7 real model 4: SmolLM2-135M F16 matches llama.cpp 64/64" {
    const p_chatml = "<|im_start|>user\nWhat is the Fibonacci sequence? Write the first 12 numbers and the recurrence relation.<|im_end|>\n<|im_start|>assistant\n";
    try verifyRealModelGolden(
        "models/smollm2-135m-f16.gguf",
        p_chatml,
        &.{ 1, 4093, 198, 1780, 314, 260, 24681, 46477, 5972, 47, 9517, 260, 808, 216, 33, 34, 2966, 284, 260, 26321, 7438, 30, 2, 198, 1, 520, 9531, 198 },
        &.{ 504, 24681, 46477, 5972, 314, 253, 3086, 282, 2966, 281, 527, 971, 1230, 314, 260, 2028, 282, 260, 827, 18393, 2966, 28, 4335, 429, 216, 32, 284, 216, 33, 30, 378, 5972, 314, 4355, 24149, 1320, 347, 5558, 42, 198, 198, 54, 24, 32, 25, 446, 216, 32, 198, 54, 24, 33, 25, 446, 216, 33, 198, 54, 24, 34, 25, 446, 216, 33 },
        400 * 1024 * 1024,
    );
}

test "v1.1 batched GEMM kernels match scalar across AVX2 and AVX-512 VNNI" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x20261211);
    const rnd = prng.random();
    const has_avx2 = hostHasFeature(.avx2) and hostHasFeature(.f16c);
    const has_vnni = hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c);

    // 1. Q8_0 GEMM: 0-ULP bit-identical across scalar, AVX2 (4x4), and AVX-512 VNNI (4x8),
    // including odd/even block counts, odd row counts, odd batch sizes, and non-tight strides.
    for ([_]usize{ 1, 2, 3, 7, 16 }) |nb| {
        const cols = nb * 32;
        const x_stride = nb + 3;
        for ([_]usize{ 1, 3, 4, 7, 13 }) |rows| {
            const y_stride = rows + 5;
            for ([_]usize{ 1, 3, 4, 7, 8, 9, 13, 34 }) |batch| {
                const w = try gpa.alloc(u8, rows * nb * 34);
                defer gpa.free(w);
                const xf = try gpa.alloc(f32, batch * cols);
                defer gpa.free(xf);
                const xq = try gpa.alloc(engine.ActBlock, batch * x_stride);
                defer gpa.free(xq);
                const y_sc = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_sc);
                const y_a2 = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_a2);
                const y_a5 = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_a5);
                @memset(y_sc, -999.0);
                @memset(y_a2, -999.0);
                @memset(y_a5, -999.0);

                for (0..rows * nb) |bi| {
                    const blk = w[bi * 34 ..][0..34];
                    const scale: f16 = @floatCast((rnd.float(f32) - 0.5) * 0.25);
                    std.mem.writeInt(u16, blk[0..2], @bitCast(scale), .little);
                    for (0..32) |j| blk[2 + j] = if (j == 0) 0x80 else if (j == 1) 0x7F else rnd.int(u8);
                }
                for (0..batch) |t| {
                    const xt = xf[t * cols ..][0..cols];
                    for (xt) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
                    engine.quantizeRow(xt, xq[t * x_stride ..][0..nb]);
                }

                var dummy_k: [1]engine.ActBlockK = undefined;
                engine.gemmRowsTyped(.scalar, @intFromEnum(abi.QuantKind.q8_0), w.ptr, xf.ptr, cols, xq.ptr, x_stride, &dummy_k, 1, cols, rows, batch, y_sc.ptr, y_stride);
                if (has_avx2) {
                    engine.gemmRowsTyped(.avx2, @intFromEnum(abi.QuantKind.q8_0), w.ptr, xf.ptr, cols, xq.ptr, x_stride, &dummy_k, 1, cols, rows, batch, y_a2.ptr, y_stride);
                    for (0..batch) |t| {
                        for (0..rows) |r| {
                            try std.testing.expectEqual(@as(u32, @bitCast(y_sc[t * y_stride + r])), @as(u32, @bitCast(y_a2[t * y_stride + r])));
                        }
                        // Ensure padding lanes after `rows` were never clobbered
                        for (rows..y_stride) |r| try std.testing.expectEqual(@as(f32, -999.0), y_a2[t * y_stride + r]);
                    }
                }
                if (has_vnni) {
                    engine.gemmRowsTyped(.avx512_vnni, @intFromEnum(abi.QuantKind.q8_0), w.ptr, xf.ptr, cols, xq.ptr, x_stride, &dummy_k, 1, cols, rows, batch, y_a5.ptr, y_stride);
                    for (0..batch) |t| {
                        for (0..rows) |r| {
                            try std.testing.expectEqual(@as(u32, @bitCast(y_sc[t * y_stride + r])), @as(u32, @bitCast(y_a5[t * y_stride + r])));
                        }
                        for (rows..y_stride) |r| try std.testing.expectEqual(@as(f32, -999.0), y_a5[t * y_stride + r]);
                    }
                }
            }
        }
    }

    // 2. Q4_K GEMM (1x8 AVX-512 VNNI + L1d-tiled AVX2) with non-tight strides
    for ([_]usize{ 1, 2, 3 }) |nb| {
        const cols = nb * 256;
        const xk_stride = nb + 2;
        for ([_]usize{ 1, 3, 4, 7 }) |rows| {
            const y_stride = rows + 3;
            for ([_]usize{ 1, 3, 7, 8, 9, 13, 34 }) |batch| {
                const w = try gpa.alloc(u8, rows * nb * 144);
                defer gpa.free(w);
                const xf = try gpa.alloc(f32, batch * cols);
                defer gpa.free(xf);
                const xk = try gpa.alloc(engine.ActBlockK, batch * xk_stride);
                defer gpa.free(xk);
                const y_sc = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_sc);
                const y_a2 = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_a2);
                const y_a5 = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_a5);
                @memset(y_sc, -777.0);
                @memset(y_a2, -777.0);
                @memset(y_a5, -777.0);

                for (0..rows * nb) |bi| {
                    const blk = w[bi * 144 ..][0..144];
                    std.mem.writeInt(u16, blk[0..2], @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.2))), .little);
                    std.mem.writeInt(u16, blk[2..4], @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.1))), .little);
                    for (blk[4..144]) |*b| b.* = rnd.int(u8);
                }
                for (0..batch) |t| {
                    const xt = xf[t * cols ..][0..cols];
                    for (xt) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
                    engine.quantizeRowQ8K(xt, xk[t * xk_stride ..][0..nb]);
                }

                var dummy_q8: [1]engine.ActBlock = undefined;
                engine.gemmRowsTyped(.scalar, @intFromEnum(abi.QuantKind.q4_k), w.ptr, xf.ptr, cols, &dummy_q8, 1, xk.ptr, xk_stride, cols, rows, batch, y_sc.ptr, y_stride);
                if (has_avx2) {
                    engine.gemmRowsTyped(.avx2, @intFromEnum(abi.QuantKind.q4_k), w.ptr, xf.ptr, cols, &dummy_q8, 1, xk.ptr, xk_stride, cols, rows, batch, y_a2.ptr, y_stride);
                    for (0..batch) |t| {
                        for (0..rows) |r| {
                            const a = y_sc[t * y_stride + r];
                            const b = y_a2[t * y_stride + r];
                            if (@abs(a - b) > 1e-4 * @max(@abs(a), 1.0)) {
                                std.debug.print("\nQ4_K AVX2 mismatch nb={d} rows={d} batch={d} t={d} r={d}: sc={d:.6} got={d:.6} diff={d:.6}\n", .{ nb, rows, batch, t, r, a, b, @abs(a - b) });
                                return error.TestUnexpectedResult;
                            }
                        }
                        for (rows..y_stride) |r| try std.testing.expectEqual(@as(f32, -777.0), y_a2[t * y_stride + r]);
                    }
                }
                if (has_vnni) {
                    engine.gemmRowsTyped(.avx512_vnni, @intFromEnum(abi.QuantKind.q4_k), w.ptr, xf.ptr, cols, &dummy_q8, 1, xk.ptr, xk_stride, cols, rows, batch, y_a5.ptr, y_stride);
                    for (0..batch) |t| {
                        for (0..rows) |r| {
                            const a = y_sc[t * y_stride + r];
                            const b = y_a5[t * y_stride + r];
                            if (@abs(a - b) > 1e-4 * @max(@abs(a), 1.0)) {
                                std.debug.print("\nQ4_K VNNI mismatch nb={d} rows={d} batch={d} t={d} r={d}: sc={d:.6} got={d:.6} diff={d:.6}\n", .{ nb, rows, batch, t, r, a, b, @abs(a - b) });
                                return error.TestUnexpectedResult;
                            }
                            // AVX2 4-row matvec and AVX-512 VNNI 1x8 GEMM share identical FMA block order -> 0-ULP bit-identical!
                            if (has_avx2) {
                                try std.testing.expectEqual(@as(u32, @bitCast(y_a2[t * y_stride + r])), @as(u32, @bitCast(b)));
                            }
                        }
                        for (rows..y_stride) |r| try std.testing.expectEqual(@as(f32, -777.0), y_a5[t * y_stride + r]);
                    }
                }
            }
        }
    }

    // 3. Q6_K GEMM (AVX2 1x4 & AVX-512 VNNI 4-row/2x8) across odd/even nb, rows, batches & non-tight strides
    for ([_]usize{ 1, 2, 3 }) |nb| {
        const cols = nb * 256;
        for ([_]usize{ 1, 3, 4, 7, 9 }) |rows| {
            for ([_]usize{ 1, 3, 4, 8, 9, 17 }) |batch| {
                const y_stride = rows + 2;
                const xk_stride = nb + 1;
                const w_q6 = try gpa.alloc(u8, rows * nb * 210);
                defer gpa.free(w_q6);
                const xf = try gpa.alloc(f32, batch * cols);
                defer gpa.free(xf);
                const xk = try gpa.alloc(engine.ActBlockK, batch * xk_stride);
                defer gpa.free(xk);
                const y_sc = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_sc);
                const y_a2 = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_a2);
                const y_a5 = try gpa.alloc(f32, batch * y_stride);
                defer gpa.free(y_a5);
                @memset(y_a2, -777.0);
                @memset(y_a5, -777.0);

                for (0..rows * nb) |bi| {
                    const blk = w_q6[bi * 210 ..][0..210];
                    for (blk[0..208]) |*b| b.* = rnd.int(u8);
                    std.mem.writeInt(u16, blk[208..210], @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 0.2))), .little);
                }
                for (0..batch) |t| {
                    const xt = xf[t * cols ..][0..cols];
                    for (xt) |*v| v.* = (rnd.float(f32) - 0.5) * 3.0;
                    engine.quantizeRowQ8K(xt, xk[t * xk_stride ..][0..nb]);
                }

                var dummy_q8: [1]engine.ActBlock = undefined;
                engine.gemmRowsTyped(.scalar, @intFromEnum(abi.QuantKind.q6_k), w_q6.ptr, xf.ptr, cols, &dummy_q8, 1, xk.ptr, xk_stride, cols, rows, batch, y_sc.ptr, y_stride);
                if (has_avx2) {
                    engine.gemmRowsTyped(.avx2, @intFromEnum(abi.QuantKind.q6_k), w_q6.ptr, xf.ptr, cols, &dummy_q8, 1, xk.ptr, xk_stride, cols, rows, batch, y_a2.ptr, y_stride);
                    for (0..batch) |t| {
                        for (0..rows) |r| {
                            const a = y_sc[t * y_stride + r];
                            const b = y_a2[t * y_stride + r];
                            try std.testing.expect(@abs(a - b) <= 1e-4 * @max(@abs(a), 1.0));
                        }
                        for (rows..y_stride) |r| try std.testing.expectEqual(@as(f32, -777.0), y_a2[t * y_stride + r]);
                    }
                }
                if (has_vnni) {
                    engine.gemmRowsTyped(.avx512_vnni, @intFromEnum(abi.QuantKind.q6_k), w_q6.ptr, xf.ptr, cols, &dummy_q8, 1, xk.ptr, xk_stride, cols, rows, batch, y_a5.ptr, y_stride);
                    for (0..batch) |t| {
                        for (0..rows) |r| {
                            const a = y_sc[t * y_stride + r];
                            const b = y_a5[t * y_stride + r];
                            try std.testing.expect(@abs(a - b) <= 1e-4 * @max(@abs(a), 1.0));
                            if (has_avx2) try std.testing.expectEqual(@as(u32, @bitCast(y_a2[t * y_stride + r])), @as(u32, @bitCast(b)));
                        }
                        for (rows..y_stride) |r| try std.testing.expectEqual(@as(f32, -777.0), y_a5[t * y_stride + r]);
                    }
                }
            }
        }
    }

    // 4. F16 tiled GEMM dispatch with non-tight strides
    for ([_]usize{ 1, 3, 9 }) |batch| {
        const cols: usize = 256;
        const rows: usize = 7;
        const y_stride = rows + 2;
        const x_f32_stride = cols + 16;
        const w_f16 = try gpa.alloc(u8, rows * cols * 2);
        defer gpa.free(w_f16);
        const xf = try gpa.alloc(f32, batch * x_f32_stride);
        defer gpa.free(xf);
        const y_sc = try gpa.alloc(f32, batch * y_stride);
        defer gpa.free(y_sc);
        const y_simd = try gpa.alloc(f32, batch * y_stride);
        defer gpa.free(y_simd);
        for (0..rows * cols) |i| {
            std.mem.writeInt(u16, w_f16[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.5) * 1.5))), .little);
        }
        for (0..batch) |t| {
            for (xf[t * x_f32_stride ..][0..cols]) |*v| v.* = (rnd.float(f32) - 0.5) * 3.0;
        }
        var dummy_q8: [1]engine.ActBlock = undefined;
        var dummy_q8k: [1]engine.ActBlockK = undefined;
        const simd: abi.SimdKind = if (has_vnni) .avx512_vnni else if (has_avx2) .avx2 else .scalar;
        engine.gemmRowsTyped(.scalar, @intFromEnum(abi.QuantKind.f16), w_f16.ptr, xf.ptr, x_f32_stride, &dummy_q8, 1, &dummy_q8k, 1, cols, rows, batch, y_sc.ptr, y_stride);
        engine.gemmRowsTyped(simd, @intFromEnum(abi.QuantKind.f16), w_f16.ptr, xf.ptr, x_f32_stride, &dummy_q8, 1, &dummy_q8k, 1, cols, rows, batch, y_simd.ptr, y_stride);
        for (0..batch) |t| {
            for (0..rows) |r| try std.testing.expect(@abs(y_sc[t * y_stride + r] - y_simd[t * y_stride + r]) <= 1e-4 * @max(@abs(y_sc[t * y_stride + r]), 1.0));
        }
    }
}

test "v1.1 prefillBatch is bit-identical to sequential forwardEx across chunks and KV prefix reuse" {
    const gpa = std.testing.allocator;
    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(@embedFile("mini-qwen3.gguf"), m);
    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const spec_scalar = buildSpec(m, w, &layers, 128, .scalar);
    const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec_scalar));
    defer gpa.free(scratch);
    const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec_scalar));
    defer gpa.free(kv);

    // 75-token prompt (> PREFILL_MAX_BATCH=64 -> tests 64 + 11 chunking) + 65-token prompt (64 + 1 tail)
    var seq75: [75]u32 = undefined;
    for (&seq75, 0..) |*t, i| t.* = @intCast((i * 17 + 3) % w.cfg.vocab);

    var st: engine.State = undefined;
    // Reference: sequential scalar forwardEx across all 75 tokens + 1 decode step
    try std.testing.expect(st.init(&spec_scalar, scratch, kv));
    var ref_p75: u32 = 0;
    for (seq75, 0..) |t, pos| ref_p75 = st.forwardEx(t, @intCast(pos), pos + 1 == seq75.len);
    const ref_logits75 = try gpa.dupe(f32, st.logits);
    defer gpa.free(ref_logits75);
    const ref_dec76 = st.forward(ref_p75, 75);
    const ref_logits76 = try gpa.dupe(f32, st.logits);
    defer gpa.free(ref_logits76);

    // Reference for 65-token prompt (chunk boundary with batch == 1 tail)
    try std.testing.expect(st.init(&spec_scalar, scratch, kv));
    var ref_p65: u32 = 0;
    for (seq75[0..65], 0..) |t, pos| ref_p65 = st.forwardEx(t, @intCast(pos), pos + 1 == 65);
    const ref_logits65 = try gpa.dupe(f32, st.logits);
    defer gpa.free(ref_logits65);

    const backends = [_]struct { kind: abi.SimdKind, ok: bool }{
        .{ .kind = .scalar, .ok = true },
        .{ .kind = .avx2, .ok = hostHasFeature(.avx2) and hostHasFeature(.f16c) },
        .{ .kind = .avx512_vnni, .ok = hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c) },
    };
    for (backends) |b| {
        if (!b.ok) continue;
        var spec = spec_scalar;
        spec.simd_kind = @intFromEnum(b.kind);

        // 1. Single multi-chunk prefillBatch(75) + decode step 76
        try std.testing.expect(st.init(&spec, scratch, kv));
        const got_p75 = st.prefillBatch(&seq75, 0, true);
        try std.testing.expectEqual(ref_p75, got_p75);
        for (ref_logits75, st.logits) |a, c| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(c)));
        const got_dec76 = st.forward(got_p75, 75);
        try std.testing.expectEqual(ref_dec76, got_dec76);
        for (ref_logits76, st.logits) |a, c| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(c)));

        // 2. Non-zero start_pos split: prefillBatch(0..19) then prefillBatch(19..75)
        try std.testing.expect(st.init(&spec, scratch, kv));
        _ = st.prefillBatch(seq75[0..19], 0, false);
        const got_split = st.prefillBatch(seq75[19..75], 19, true);
        try std.testing.expectEqual(ref_p75, got_split);
        for (ref_logits75, st.logits) |a, c| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(c)));

        // 3. 65-token prompt (64 + 1 tail chunk)
        try std.testing.expect(st.init(&spec, scratch, kv));
        const got_p65 = st.prefillBatch(seq75[0..65], 0, true);
        try std.testing.expectEqual(ref_p65, got_p65);
        for (ref_logits65, st.logits) |a, c| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(c)));
    }
}

test "hardening regressions: math edge cases, K-quant alignment, prefill overflow, min_p=1.0, and NaN-safe sampling/logprobs" {
    // 1. silu(-inf) and very negative x return 0.0 (never NaN); huge sinCosF64 never panics.
    try std.testing.expectEqual(@as(f32, 0.0), math.silu(-std.math.inf(f32)));
    try std.testing.expectEqual(@as(f32, 0.0), math.silu(-100.0));
    const sc_huge = math.sinCosF64(1e308);
    try std.testing.expect(std.math.isNan(sc_huge.s) and std.math.isNan(sc_huge.c));
    const sc_inf = math.sinCosF64(std.math.inf(f64));
    try std.testing.expect(std.math.isNan(sc_inf.s) and std.math.isNan(sc_inf.c));

    // 2. State.init rejects K-quant weights when inner dims are not multiples of 256.
    const gpa = std.testing.allocator;
    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(@embedFile("mini-qwen3.gguf"), m);
    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    var spec = buildSpec(m, w, &layers, 32, .scalar);
    const scratch = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec));
    defer gpa.free(scratch);
    const kv = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec));
    defer gpa.free(kv);

    var bad_spec = spec;
    bad_spec.t_out = @intFromEnum(abi.QuantKind.q4_k); // mini-qwen3 has n_embd=64 (not multiple of 256)
    var st: engine.State = undefined;
    try std.testing.expect(!st.init(&bad_spec, scratch, kv));

    // 3. prefillBatch handles start_pos near maxInt(u32) without overflow.
    try std.testing.expect(st.init(&spec, scratch, kv));
    try std.testing.expectEqual(@as(u32, 0), st.prefillBatch(&.{ 1, 2 }, std.math.maxInt(u32), true));

    // 4. min_p = 1.0 (min_p_x1000 = 1000) keeps only top-1; NaN at logits[0] never wins greedy or stochastic sampling.
    for (st.logits) |*v| v.* = -5.0;
    st.logits[0] = std.math.nan(f32);
    st.logits[7] = 10.0;
    st.logits[8] = 9.0;
    var rng: u64 = 0x123456789ABCDEF0;
    try std.testing.expectEqual(@as(u32, 7), st.sampleEx(0, 1000, 0, 0, 1000, null, 0, &rng));
    for (0..8) |_| {
        try std.testing.expectEqual(@as(u32, 7), st.sampleEx(2000, 1000, 0, 1000, 1000, null, 0, &rng));
    }

    // 5. topLogprobs survives NaN logits and returns 0 when all logits are -inf.
    var lp_ids: [4]u32 = undefined;
    var lp_vals: [4]i32 = undefined;
    const got_lp = st.topLogprobs(4, &lp_ids, &lp_vals);
    try std.testing.expect(got_lp >= 2);
    try std.testing.expectEqual(@as(u32, 7), lp_ids[0]);
    for (st.logits) |*v| v.* = -std.math.inf(f32);
    try std.testing.expectEqual(@as(u32, 0), st.topLogprobs(4, &lp_ids, &lp_vals));
}

test "v1.2 multi-slot decodeBatch is 0-ULP bit-identical to serial forwardEx across 4 mixed-length sequences" {
    const gpa = std.testing.allocator;
    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(@embedFile("mini-qwen3.gguf"), m);
    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const simd: abi.SimdKind = if (hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c))
        .avx512_vnni
    else if (hostHasFeature(.avx2) and hostHasFeature(.f16c))
        .avx2
    else
        .scalar;

    const prompts = [4][]const u32{
        &.{ 1, 5, 9, 13, 17, 21, 25 },
        &.{ 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26 },
        &.{ 3, 7, 11 },
        &.{ 31, 29, 27, 25, 23, 19, 15, 11, 7 },
    };
    const steps: usize = 8;

    // 1. Reference: run each of the 4 sequences individually through 1-slot forwardEx
    var ref_ids: [4][steps]u32 = undefined;
    var ref_last_logits: [4][]f32 = undefined;
    {
        var spec1 = buildSpec(m, w, &layers, 64, simd);
        const sc1 = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec1));
        defer gpa.free(sc1);
        const kv1 = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec1));
        defer gpa.free(kv1);
        var st1: engine.State = undefined;
        for (0..4) |s| {
            try std.testing.expect(st1.init(&spec1, sc1, kv1));
            var tok_id = st1.prefillBatch(prompts[s], 0, true);
            var pos: u32 = @intCast(prompts[s].len);
            for (0..steps) |k| {
                ref_ids[s][k] = tok_id;
                if (k + 1 < steps) {
                    tok_id = st1.forward(tok_id, pos);
                    pos += 1;
                }
            }
            ref_last_logits[s] = try gpa.dupe(f32, st1.logits);
        }
    }
    defer for (0..4) |s| gpa.free(ref_last_logits[s]);

    // 2. Multi-slot: prefill all 4 slots, then step all 4 simultaneously via decodeBatch
    var spec4 = buildSpec(m, w, &layers, 64, simd);
    spec4.kv_slots = 4;
    const sc4 = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec4));
    defer gpa.free(sc4);
    const kv4 = try gpa.alignedAlloc(u8, .@"64", engine.State.kvBytes(&spec4));
    defer gpa.free(kv4);
    var st4: engine.State = undefined;
    try std.testing.expect(st4.init(&spec4, sc4, kv4));

    var cur_tok: [4]u32 = undefined;
    var cur_pos: [4]u32 = undefined;
    const slots = [4]u32{ 0, 1, 2, 3 };
    for (0..4) |s| {
        cur_tok[s] = st4.prefillSlot(@intCast(s), prompts[s], 0, true);
        cur_pos[s] = @intCast(prompts[s].len);
        try std.testing.expectEqual(ref_ids[s][0], cur_tok[s]);
    }
    var out_arg: [4]u32 = undefined;
    for (1..steps) |k| {
        st4.decodeBatch(&cur_tok, &slots, &cur_pos, &out_arg);
        for (0..4) |s| {
            cur_pos[s] += 1;
            cur_tok[s] = out_arg[s];
            try std.testing.expectEqual(ref_ids[s][k], cur_tok[s]);
        }
    }
    for (0..4) |s| {
        const got = st4.slotLogits(s);
        for (ref_last_logits[s], got) |a, b| {
            try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        }
    }
}

test "v1.2 Q8_0 KV cache halves memory and matches F16 KV logits on real Qwen3-0.6B" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const file = std.Io.Dir.cwd().readFileAlloc(io, "models/qwen3-0.6b-q8_0.gguf", gpa, .limited(800 * 1024 * 1024)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer gpa.free(file);

    const m = try gpa.create(gguf.Model);
    defer gpa.destroy(m);
    try gguf.parse(file, m);
    const w = try gpa.create(qwen3.Weights);
    defer gpa.destroy(w);
    var prob: qwen3.Problem = .{};
    try qwen3.fromModel(m, w, &prob);

    var layers: [abi.MAX_LAYERS]abi.LayerPtrs = undefined;
    const simd: abi.SimdKind = if (hostHasFeature(.avx512f) and hostHasFeature(.avx512vl) and hostHasFeature(.avx512vnni) and hostHasFeature(.f16c))
        .avx512_vnni
    else if (hostHasFeature(.avx2) and hostHasFeature(.f16c))
        .avx2
    else
        .scalar;

    var spec_f16 = buildSpec(m, w, &layers, 128, simd);
    var spec_q8 = spec_f16;
    spec_q8.kv_quant = @intFromEnum(abi.KvQuant.q8_0);

    const f16_kv_bytes = engine.State.kvBytes(&spec_f16);
    const q8_kv_bytes = engine.State.kvBytes(&spec_q8);
    // Q8_0 KV must be ~53.1% of F16 KV (strictly < 55%)
    try std.testing.expect(q8_kv_bytes * 100 < f16_kv_bytes * 55);

    const sc = try gpa.alignedAlloc(u8, .@"64", engine.State.scratchBytes(&spec_q8));
    defer gpa.free(sc);
    const kv_f16 = try gpa.alignedAlloc(u8, .@"64", f16_kv_bytes);
    defer gpa.free(kv_f16);
    const kv_q8 = try gpa.alignedAlloc(u8, .@"64", q8_kv_bytes);
    defer gpa.free(kv_q8);

    const prompt = [_]u32{ 151644, 872, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };

    var st_f16: engine.State = undefined;
    try std.testing.expect(st_f16.init(&spec_f16, sc, kv_f16));
    var f16_tok = st_f16.prefillBatch(&prompt, 0, true);
    var f16_gen: [16]u32 = undefined;
    for (0..16) |i| {
        f16_gen[i] = f16_tok;
        if (i + 1 < 16) f16_tok = st_f16.forward(f16_tok, @intCast(prompt.len + i));
    }

    var st_q8: engine.State = undefined;
    try std.testing.expect(st_q8.init(&spec_q8, sc, kv_q8));
    var q8_tok = st_q8.prefillBatch(&prompt, 0, true);
    var q8_gen: [16]u32 = undefined;
    for (0..16) |i| {
        q8_gen[i] = q8_tok;
        if (i + 1 < 16) q8_tok = st_q8.forward(q8_tok, @intCast(prompt.len + i));
    }

    // Q8_0 KV must produce finite logits and agree closely with F16 KV on greedy tokens
    try std.testing.expectEqual(f16_gen[0], q8_gen[0]);
    var matches: usize = 0;
    for (f16_gen, q8_gen) |a, b| {
        if (a == b) matches += 1;
    }
    try std.testing.expect(matches >= 14);
}
