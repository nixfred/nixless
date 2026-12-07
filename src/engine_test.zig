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
            .q_norm = @ptrCast(m.bytes(l.q_norm).ptr),
            .k_norm = @ptrCast(m.bytes(l.k_norm).ptr),
            .wo = m.bytes(l.wo).ptr,
            .ffn_norm = @ptrCast(m.bytes(l.ffn_norm).ptr),
            .w_gate = m.bytes(l.w_gate).ptr,
            .w_up = m.bytes(l.w_up).ptr,
            .w_down = m.bytes(l.w_down).ptr,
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
        .tok_embd = m.bytes(w.tok_embd).ptr,
        .out_norm = @ptrCast(m.bytes(w.out_norm).ptr),
        .out = m.bytes(w.out).ptr,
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

    // Also verify the exact 34-token PRD section 15 benchmark prompt (64/64 vs llama.cpp exact F32 attention).
    const n_p34 = try tok.encode(GOLDEN_PROMPT_34, &prompt_ids, true);
    try std.testing.expectEqual(@as(usize, 34), n_p34);
    pos = 0;
    for (prompt_ids[0..n_p34]) |tid| {
        next_tok = st.forward(tid, pos);
        pos += 1;
    }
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
