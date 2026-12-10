//! Qwen3 SIMD inference engine (PRD sections 10-11, M3 steps c-d).
//! Compiled as its own AVX2/FMA/F16C object and linked into the soft-float kernel
//! behind the integer/pointer C ABI in `engine_abi.zig`. Also imported directly by
//! host-side unit tests (`zig build test`).
const std = @import("std");
const abi = @import("engine_abi.zig");
const math = @import("math.zig");

const BLOCK = 32;
const BLOCK_BYTES = 34;

/// Must match `quant.ActBlock` and `simd.S` (40 bytes: f32 d, i32 bias, [32]i8 q).
pub const ActBlock = extern struct {
    d: f32,
    bias: i32,
    q: [BLOCK]i8,
};

extern fn q8_matvec_rows_avx2(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, y: [*]f32) void;
extern fn q8_matvec_rows_avx512vnni(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, y: [*]f32) void;

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

/// AVX2 vectorized activation quantizer (exact ggml Q8_0 recipe + VNNI bias).
/// Uses hardware `vcvtps2dq` for exact IEEE round-to-nearest-even on 8 floats/cycle.
pub fn quantizeRow(x: []const f32, out: []ActBlock) void {
    const nb = out.len;
    const sign_mask: @Vector(8, u32) = @splat(0x7FFF_FFFF);
    const v_lo: @Vector(8, i32) = @splat(-127);
    const v_hi: @Vector(8, i32) = @splat(127);
    for (0..nb) |i| {
        const src = x[i * BLOCK ..][0..BLOCK];
        const v0: @Vector(8, f32) = src[0..8].*;
        const v1: @Vector(8, f32) = src[8..16].*;
        const v2: @Vector(8, f32) = src[16..24].*;
        const v3: @Vector(8, f32) = src[24..32].*;

        const a0: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @bitCast(v0)) & sign_mask);
        const a1: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @bitCast(v1)) & sign_mask);
        const a2: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @bitCast(v2)) & sign_mask);
        const a3: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), @bitCast(v3)) & sign_mask);
        const amax = @reduce(.Max, @max(@max(a0, a1), @max(a2, a3)));
        if (amax == 0.0 or !std.math.isFinite(amax)) {
            out[i].d = 0.0;
            out[i].bias = 0;
            @memset(&out[i].q, 0);
            continue;
        }
        const d = amax / 127.0;
        const id: f32 = 127.0 / amax;
        out[i].d = math.f16ToF32(math.f32ToF16Bits(d));
        const vid: @Vector(8, f32) = @splat(id);

        const s0 = v0 * vid;
        const s1 = v1 * vid;
        const s2 = v2 * vid;
        const s3 = v3 * vid;

        const q0 = std.math.clamp(asm ("vcvtps2dq %[in], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [in] "x" (s0),
        ), v_lo, v_hi);
        const q1 = std.math.clamp(asm ("vcvtps2dq %[in], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [in] "x" (s1),
        ), v_lo, v_hi);
        const q2 = std.math.clamp(asm ("vcvtps2dq %[in], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [in] "x" (s2),
        ), v_lo, v_hi);
        const q3 = std.math.clamp(asm ("vcvtps2dq %[in], %[out]"
            : [out] "=x" (-> @Vector(8, i32)),
            : [in] "x" (s3),
        ), v_lo, v_hi);

        inline for (0..8) |j| {
            out[i].q[j] = @intCast(q0[j]);
            out[i].q[8 + j] = @intCast(q1[j]);
            out[i].q[16 + j] = @intCast(q2[j]);
            out[i].q[24 + j] = @intCast(q3[j]);
        }
        const qsum: i32 = @reduce(.Add, (q0 + q1) + (q2 + q3));
        out[i].bias = qsum * 128;
    }
}

fn matvecRowsScalar(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, y: [*]f32) void {
    const row_bytes = nb * BLOCK_BYTES;
    for (0..rows) |r| {
        var acc: f32 = 0.0;
        const row_ptr = w + r * row_bytes;
        for (0..nb) |b| {
            const blk = row_ptr + b * BLOCK_BYTES;
            var isum: i32 = 0;
            for (0..BLOCK) |i| {
                const wq: i8 = @bitCast(blk[2 + i]);
                isum += @as(i32, wq) * @as(i32, x[b].q[i]);
            }
            const dw = math.f16ToF32(std.mem.readInt(u16, blk[0..2], .little));
            acc += @as(f32, @floatFromInt(isum)) * (dw * x[b].d);
        }
        y[r] = acc;
    }
}

fn matvecRows(simd: abi.SimdKind, w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, y: [*]f32) void {
    if (rows == 0) return;
    switch (simd) {
        .avx512_vnni => q8_matvec_rows_avx512vnni(w, x, nb, rows, y),
        .avx2 => q8_matvec_rows_avx2(w, x, nb, rows, y),
        .scalar => matvecRowsScalar(w, x, nb, rows, y),
    }
}

/// Dequantize one Q8_0 embedding row into f32.
fn dequantRowQ8(w: [*]const u8, row: usize, cols: usize, out: []f32) void {
    const nb = cols / BLOCK;
    const base = w + row * nb * BLOCK_BYTES;
    for (0..nb) |b| {
        const blk = base + b * BLOCK_BYTES;
        const d = math.f16ToF32(std.mem.readInt(u16, blk[0..2], .little));
        for (0..BLOCK) |i| {
            const q: i8 = @bitCast(blk[2 + i]);
            out[b * BLOCK + i] = d * @as(f32, @floatFromInt(q));
        }
    }
}

fn rmsnorm(out: []f32, x: []const f32, weight: [*]align(1) const f32, eps: f32) void {
    var ss: f64 = 0.0;
    for (x) |v| ss += @as(f64, v * v);
    const mean: f32 = @floatCast(ss / @as(f64, @floatFromInt(x.len)));
    const scale = 1.0 / math.sqrtf(mean + eps);
    const vscale: @Vector(8, f32) = @splat(scale);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: @Vector(8, f32) = x[i..][0..8].*;
        var wtmp: [8]f32 = undefined;
        @memcpy(&wtmp, weight[i .. i + 8]);
        const wv: @Vector(8, f32) = wtmp;
        out[i..][0..8].* = xv * vscale * wv;
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * scale * weight[i];
}

fn rmsnormInPlace(x: []f32, weight: [*]align(1) const f32, eps: f32) void {
    var ss: f64 = 0.0;
    for (x) |v| ss += @as(f64, v * v);
    const mean: f32 = @floatCast(ss / @as(f64, @floatFromInt(x.len)));
    const scale = 1.0 / math.sqrtf(mean + eps);
    const vscale: @Vector(8, f32) = @splat(scale);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const xv: @Vector(8, f32) = x[i..][0..8].*;
        var wtmp: [8]f32 = undefined;
        @memcpy(&wtmp, weight[i .. i + 8]);
        const wv: @Vector(8, f32) = wtmp;
        x[i..][0..8].* = xv * vscale * wv;
    }
    while (i < x.len) : (i += 1) x[i] = x[i] * scale * weight[i];
}

pub const State = struct {
    spec: abi.Spec,
    rope_base: f32,
    eps: f32,
    simd: abi.SimdKind,

    // Scratch buffers (all carved from caller-provided scratch arena)
    x: []f32,
    xb: []f32,
    xb2: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    hb: []f32,
    hb2: []f32,
    att: []f32, // [n_head * max_ctx] so attention heads run in parallel safely
    logits: []f32,
    act: []ActBlock,
    inv_freq: []f64, // [head_dim / 2]

    // KV cache: [n_layer][n_kv][max_ctx][head_dim] stored as f16 bits (u16)
    k_cache: [*]u16,
    v_cache: [*]u16,
    kv_layer_elems: usize,
    kv_head_elems: usize,

    fn bumpChecked(off: usize, align_bytes: usize, count: usize, elem_size: usize) ?usize {
        const aligned = std.math.add(usize, off, align_bytes - 1) catch return null;
        const start = aligned & ~(align_bytes - 1);
        const bytes = std.math.mul(usize, count, elem_size) catch return null;
        return std.math.add(usize, start, bytes) catch null;
    }

    pub fn scratchBytes(spec: *const abi.Spec) usize {
        const d: usize = spec.n_embd;
        const ff: usize = spec.n_ff;
        const aw = std.math.mul(usize, spec.n_head, spec.head_dim) catch return std.math.maxInt(usize);
        const kw = std.math.mul(usize, spec.n_kv, spec.head_dim) catch return std.math.maxInt(usize);
        const hd: usize = spec.head_dim;
        const max_act_cols = @max(@max(d, ff), aw);
        const max_act_blocks = max_act_cols / BLOCK;
        const att_elems = std.math.mul(usize, spec.n_head, spec.max_ctx) catch return std.math.maxInt(usize);

        var off: usize = 0;
        off = bumpChecked(off, 64, d, @sizeOf(f32)) orelse return std.math.maxInt(usize); // x
        off = bumpChecked(off, 64, d, @sizeOf(f32)) orelse return std.math.maxInt(usize); // xb
        off = bumpChecked(off, 64, @max(d, aw), @sizeOf(f32)) orelse return std.math.maxInt(usize); // xb2
        off = bumpChecked(off, 64, aw, @sizeOf(f32)) orelse return std.math.maxInt(usize); // q
        off = bumpChecked(off, 64, kw, @sizeOf(f32)) orelse return std.math.maxInt(usize); // k
        off = bumpChecked(off, 64, kw, @sizeOf(f32)) orelse return std.math.maxInt(usize); // v
        off = bumpChecked(off, 64, ff, @sizeOf(f32)) orelse return std.math.maxInt(usize); // hb
        off = bumpChecked(off, 64, ff, @sizeOf(f32)) orelse return std.math.maxInt(usize); // hb2
        off = bumpChecked(off, 64, att_elems, @sizeOf(f32)) orelse return std.math.maxInt(usize); // att
        off = bumpChecked(off, 64, spec.vocab, @sizeOf(f32)) orelse return std.math.maxInt(usize); // logits
        off = bumpChecked(off, 64, max_act_blocks, @sizeOf(ActBlock)) orelse return std.math.maxInt(usize); // act
        off = bumpChecked(off, 64, hd / 2, @sizeOf(f64)) orelse return std.math.maxInt(usize); // inv_freq
        const total = std.math.add(usize, off, 4095) catch return std.math.maxInt(usize);
        return total & ~@as(usize, 4095);
    }

    pub fn kvBytes(spec: *const abi.Spec) usize {
        const a = std.math.mul(usize, spec.n_layer, spec.n_kv) catch return std.math.maxInt(usize);
        const b = std.math.mul(usize, a, spec.max_ctx) catch return std.math.maxInt(usize);
        const elems = std.math.mul(usize, b, spec.head_dim) catch return std.math.maxInt(usize);
        const raw = std.math.mul(usize, elems, @sizeOf(u16) * 2) catch return std.math.maxInt(usize);
        const total = std.math.add(usize, raw, 4095) catch return std.math.maxInt(usize);
        return total & ~@as(usize, 4095);
    }

    fn carve(comptime T: type, arena: []u8, cur: *usize, count: usize) ?[]T {
        const a: usize = @max(@alignOf(T), 64);
        const aligned = std.math.add(usize, cur.*, a - 1) catch return null;
        const start = aligned & ~(a - 1);
        const bytes = std.math.mul(usize, count, @sizeOf(T)) catch return null;
        const end = std.math.add(usize, start, bytes) catch return null;
        if (end > arena.len) return null;
        cur.* = end;
        return @as([*]T, @ptrCast(@alignCast(arena[start..].ptr)))[0..count];
    }

    pub fn init(self: *State, spec: *const abi.Spec, scratch: []u8, kv: []u8) bool {
        if (spec.n_layer == 0 or spec.n_layer > abi.MAX_LAYERS) return false;
        if (spec.n_kv == 0 or spec.n_head == 0 or spec.n_head % spec.n_kv != 0) return false;
        if (spec.head_dim == 0 or spec.head_dim > 256 or (spec.head_dim & 1) != 0) return false;
        if (spec.n_embd == 0 or spec.n_embd % BLOCK != 0) return false;
        if (spec.n_ff == 0 or spec.n_ff % BLOCK != 0) return false;
        if (spec.vocab == 0 or spec.max_ctx == 0) return false;
        const aw_check = std.math.mul(usize, spec.n_head, spec.head_dim) catch return false;
        if (aw_check % BLOCK != 0) return false;
        if (spec.simd_kind > @intFromEnum(abi.SimdKind.avx512_vnni)) return false;

        const rope_base: f32 = @bitCast(spec.rope_base_bits);
        const eps: f32 = @bitCast(spec.eps_bits);
        if (!std.math.isFinite(rope_base) or rope_base <= 0.0) return false;
        if (!std.math.isFinite(eps) or eps < 0.0) return false;

        const need_scratch = scratchBytes(spec);
        const need_kv = kvBytes(spec);
        if (need_scratch == std.math.maxInt(usize) or need_kv == std.math.maxInt(usize)) return false;
        if (scratch.len < need_scratch or kv.len < need_kv) return false;
        const d: usize = spec.n_embd;
        const ff: usize = spec.n_ff;
        const aw: usize = aw_check;
        const kw: usize = @as(usize, spec.n_kv) * spec.head_dim;
        const hd: usize = spec.head_dim;
        const max_act_blocks = @max(@max(d, ff), aw) / BLOCK;

        var cur: usize = 0;
        const x = carve(f32, scratch, &cur, d) orelse return false;
        const xb = carve(f32, scratch, &cur, d) orelse return false;
        const xb2 = carve(f32, scratch, &cur, @max(d, aw)) orelse return false;
        const q = carve(f32, scratch, &cur, aw) orelse return false;
        const k = carve(f32, scratch, &cur, kw) orelse return false;
        const v = carve(f32, scratch, &cur, kw) orelse return false;
        const hb = carve(f32, scratch, &cur, ff) orelse return false;
        const hb2 = carve(f32, scratch, &cur, ff) orelse return false;
        const att = carve(f32, scratch, &cur, @as(usize, spec.n_head) * spec.max_ctx) orelse return false;
        const logits = carve(f32, scratch, &cur, spec.vocab) orelse return false;
        const act = carve(ActBlock, scratch, &cur, max_act_blocks) orelse return false;
        const inv_freq = carve(f64, scratch, &cur, hd / 2) orelse return false;

        const ln_base = math.lnF64(@as(f64, rope_base));
        const hd_f: f64 = @floatFromInt(hd);
        for (0..hd / 2) |i| {
            const exp_arg = -2.0 * @as(f64, @floatFromInt(i)) / hd_f * ln_base;
            inv_freq[i] = math.expF64(exp_arg);
        }

        const kv_head_elems = @as(usize, spec.max_ctx) * hd;
        const kv_layer_elems = @as(usize, spec.n_kv) * kv_head_elems;
        const total_kv_elems = @as(usize, spec.n_layer) * kv_layer_elems;
        const kv_u16: [*]u16 = @ptrCast(@alignCast(kv.ptr));

        self.* = .{
            .spec = spec.*,
            .rope_base = rope_base,
            .eps = eps,
            .simd = @enumFromInt(spec.simd_kind),
            .x = x,
            .xb = xb,
            .xb2 = xb2,
            .q = q,
            .k = k,
            .v = v,
            .hb = hb,
            .hb2 = hb2,
            .att = att,
            .logits = logits,
            .act = act,
            .inv_freq = inv_freq,
            .k_cache = kv_u16,
            .v_cache = kv_u16 + total_kv_elems,
            .kv_layer_elems = kv_layer_elems,
            .kv_head_elems = kv_head_elems,
        };
        return true;
    }

    // --- Parallel work descriptors (zero allocation, fixed contiguous chunks -> deterministic) ---

    const MatvecJob = struct {
        simd: abi.SimdKind,
        w: [*]const u8,
        x: [*]const ActBlock,
        nb: usize,
        rows: usize,
        y: [*]f32,
    };

    fn matvecWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const MatvecJob = @ptrFromInt(ctx);
        const start = j.rows * idx / count;
        const end = j.rows * (idx + 1) / count;
        if (start >= end) return;
        const row_bytes = j.nb * BLOCK_BYTES;
        matvecRows(j.simd, j.w + start * row_bytes, j.x, j.nb, end - start, j.y + start);
    }

    fn dispatchMatvec(self: *State, w: [*]const u8, cols: usize, rows: usize, y: [*]f32) void {
        const nb = cols / BLOCK;
        var job: MatvecJob = .{ .simd = self.simd, .w = w, .x = self.act.ptr, .nb = nb, .rows = rows, .y = y };
        if (self.spec.parallel) |par| {
            par(matvecWorker, @intFromPtr(&job));
        } else {
            matvecRows(self.simd, w, self.act.ptr, nb, rows, y);
        }
    }

    /// Fused multi-matrix job (2 or 3 matrices sharing the same quantized activation `x`).
    /// Cuts 3 barriers (Q, K, V) -> 1 barrier and 2 barriers (gate, up) -> 1 barrier per layer.
    const MultiMatvecJob = struct {
        simd: abi.SimdKind,
        x: [*]const ActBlock,
        nb: usize,
        n_mats: usize,
        w: [3][*]const u8,
        y: [3][*]f32,
        rows: [3]usize,
        total_rows: usize,
    };

    fn multiMatvecWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const MultiMatvecJob = @ptrFromInt(ctx);
        const g_start = j.total_rows * idx / count;
        const g_end = j.total_rows * (idx + 1) / count;
        if (g_start >= g_end) return;
        const row_bytes = j.nb * BLOCK_BYTES;
        var base: usize = 0;
        for (0..j.n_mats) |m| {
            const m_end = base + j.rows[m];
            const lo = @max(g_start, base);
            const hi = @min(g_end, m_end);
            if (lo < hi) {
                const local_start = lo - base;
                matvecRows(j.simd, j.w[m] + local_start * row_bytes, j.x, j.nb, hi - lo, j.y[m] + local_start);
            }
            base = m_end;
        }
    }

    fn dispatchQkv(self: *State, layer: *const abi.LayerPtrs) void {
        const aw: usize = @as(usize, self.spec.n_head) * self.spec.head_dim;
        const kw: usize = @as(usize, self.spec.n_kv) * self.spec.head_dim;
        const nb = self.spec.n_embd / BLOCK;
        var job: MultiMatvecJob = .{
            .simd = self.simd,
            .x = self.act.ptr,
            .nb = nb,
            .n_mats = 3,
            .w = .{ layer.wq, layer.wk, layer.wv },
            .y = .{ self.q.ptr, self.k.ptr, self.v.ptr },
            .rows = .{ aw, kw, kw },
            .total_rows = aw + kw + kw,
        };
        if (self.spec.parallel) |par| {
            par(multiMatvecWorker, @intFromPtr(&job));
        } else {
            multiMatvecWorker(0, 1, @intFromPtr(&job));
        }
    }

    /// Fused parallel SwiGLU job: each core computes its contiguous slice of `w_gate` and `w_up`
    /// and immediately applies `hb[i] = silu(hb[i]) * hb2[i]` while hot in L1d (0-ULP bit-identical,
    /// 16x speedup on the 86k exp calls/token, zero extra barrier).
    const GateUpSiluJob = struct {
        simd: abi.SimdKind,
        x: [*]const ActBlock,
        nb: usize,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        hb: [*]f32,
        hb2: [*]f32,
        ff: usize,
    };

    fn gateUpSiluWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const GateUpSiluJob = @ptrFromInt(ctx);
        const start = j.ff * idx / count;
        const end = j.ff * (idx + 1) / count;
        if (start >= end) return;
        const rows = end - start;
        const row_bytes = j.nb * BLOCK_BYTES;
        matvecRows(j.simd, j.w_gate + start * row_bytes, j.x, j.nb, rows, j.hb + start);
        matvecRows(j.simd, j.w_up + start * row_bytes, j.x, j.nb, rows, j.hb2 + start);
        for (start..end) |i| {
            j.hb[i] = math.silu(j.hb[i]) * j.hb2[i];
        }
    }

    fn dispatchGateUpSilu(self: *State, layer: *const abi.LayerPtrs) void {
        const ff: usize = self.spec.n_ff;
        const nb = self.spec.n_embd / BLOCK;
        var job: GateUpSiluJob = .{
            .simd = self.simd,
            .x = self.act.ptr,
            .nb = nb,
            .w_gate = layer.w_gate,
            .w_up = layer.w_up,
            .hb = self.hb.ptr,
            .hb2 = self.hb2.ptr,
            .ff = ff,
        };
        if (self.spec.parallel) |par| {
            par(gateUpSiluWorker, @intFromPtr(&job));
        } else {
            gateUpSiluWorker(0, 1, @intFromPtr(&job));
        }
    }

    const AttnJob = struct {
        self: *State,
        layer_idx: usize,
        pos: usize,
        scale: f32,
    };

    fn attnWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const AttnJob = @ptrFromInt(ctx);
        const s = j.self;
        const n_head: usize = s.spec.n_head;
        const h_start = n_head * idx / count;
        const h_end = n_head * (idx + 1) / count;
        const hd: usize = s.spec.head_dim;
        const kv_mul: usize = n_head / s.spec.n_kv;
        const seq_len = j.pos + 1;
        const k_layer = s.k_cache + j.layer_idx * s.kv_layer_elems;
        const v_layer = s.v_cache + j.layer_idx * s.kv_layer_elems;

        for (h_start..h_end) |h| {
            const q_h = s.q[h * hd ..][0..hd];
            const kv_h = h / kv_mul;
            const k_head = k_layer + kv_h * s.kv_head_elems;
            const v_head = v_layer + kv_h * s.kv_head_elems;
            const att_h = s.att[h * s.spec.max_ctx ..][0..seq_len];

            var max_score: f32 = -std.math.inf(f32);
            for (0..seq_len) |t| {
                const kt = k_head + t * hd;
                var dot: f32 = 0.0;
                var i: usize = 0;
                while (i + 8 <= hd) : (i += 8) {
                    const qv: @Vector(8, f32) = q_h[i..][0..8].*;
                    const kv16: @Vector(8, f16) = @bitCast(kt[i..][0..8].*);
                    const kv: @Vector(8, f32) = @floatCast(kv16);
                    const prod: [8]f32 = qv * kv;
                    inline for (0..8) |lane| dot += prod[lane];
                }
                while (i < hd) : (i += 1) dot += q_h[i] * math.f16ToF32(kt[i]);
                const sc = dot * j.scale;
                att_h[t] = sc;
                if (sc > max_score) max_score = sc;
            }

            var sum: f32 = 0.0;
            for (0..seq_len) |t| {
                const e = math.expf(att_h[t] - max_score);
                att_h[t] = e;
                sum += e;
            }
            const inv_sum = 1.0 / sum;
            for (0..seq_len) |t| att_h[t] *= inv_sum;

            const out_h = s.xb2[h * hd ..][0..hd];
            @memset(out_h, 0.0);
            for (0..seq_len) |t| {
                const a = att_h[t];
                const av: @Vector(8, f32) = @splat(a);
                const vt = v_head + t * hd;
                var i: usize = 0;
                while (i + 8 <= hd) : (i += 8) {
                    const ov: @Vector(8, f32) = out_h[i..][0..8].*;
                    const vv16: @Vector(8, f16) = @bitCast(vt[i..][0..8].*);
                    const vv: @Vector(8, f32) = @floatCast(vv16);
                    out_h[i..][0..8].* = ov + av * vv;
                }
                while (i < hd) : (i += 1) out_h[i] += a * math.f16ToF32(vt[i]);
            }
        }
    }

    /// Run one token through all layers. When `compute_logits` is false (intermediate prefill tokens),
    /// skips the final RMSNorm + LM head projection (~26% of weights) for a lossless prefill speedup.
    pub fn forwardEx(self: *State, token: u32, pos: u32, compute_logits: bool) u32 {
        if (pos >= self.spec.max_ctx or token >= self.spec.vocab) return 0;
        const d: usize = self.spec.n_embd;
        const ff: usize = self.spec.n_ff;
        const n_head: usize = self.spec.n_head;
        const n_kv: usize = self.spec.n_kv;
        const hd: usize = self.spec.head_dim;
        const half_hd = hd / 2;
        const aw = n_head * hd;
        const attn_scale: f32 = 1.0 / math.sqrtf(@as(f32, @floatFromInt(hd)));
        const pos_f: f64 = @floatFromInt(pos);

        // Precompute RoPE sin/cos once for this position (reused across all layers & heads).
        var cos_buf: [128]f32 = undefined;
        var sin_buf: [128]f32 = undefined;
        for (0..half_hd) |i| {
            const sc = math.sinCosF64(pos_f * self.inv_freq[i]);
            cos_buf[i] = @floatCast(sc.c);
            sin_buf[i] = @floatCast(sc.s);
        }

        // 1. Token embedding lookup (Q8_0 dequant of one row)
        dequantRowQ8(self.spec.tok_embd, token, d, self.x);

        // 2. Transformer blocks
        for (0..self.spec.n_layer) |l| {
            const layer = &self.spec.layers[l];

            // Pre-attention RMSNorm + fused QKV projection
            rmsnorm(self.xb, self.x, layer.attn_norm, self.eps);
            quantizeRow(self.xb, self.act[0 .. d / BLOCK]);
            self.dispatchQkv(layer);

            // Qwen3 per-head Q-norm & K-norm, then NeoX half-split RoPE
            for (0..n_head) |h| {
                const qh = self.q[h * hd ..][0..hd];
                rmsnormInPlace(qh, layer.q_norm, self.eps);
                for (0..half_hd) |i| {
                    const x0 = qh[i];
                    const x1 = qh[i + half_hd];
                    const c = cos_buf[i];
                    const s = sin_buf[i];
                    qh[i] = x0 * c - x1 * s;
                    qh[i + half_hd] = x0 * s + x1 * c;
                }
            }
            const k_layer = self.k_cache + l * self.kv_layer_elems;
            const v_layer = self.v_cache + l * self.kv_layer_elems;
            for (0..n_kv) |h| {
                const kh = self.k[h * hd ..][0..hd];
                const vh = self.v[h * hd ..][0..hd];
                rmsnormInPlace(kh, layer.k_norm, self.eps);
                for (0..half_hd) |i| {
                    const x0 = kh[i];
                    const x1 = kh[i + half_hd];
                    const c = cos_buf[i];
                    const s = sin_buf[i];
                    kh[i] = x0 * c - x1 * s;
                    kh[i + half_hd] = x0 * s + x1 * c;
                }
                // Store into F16 KV cache at [l][h][pos][0..hd]
                const kt = k_layer + h * self.kv_head_elems + @as(usize, pos) * hd;
                const vt = v_layer + h * self.kv_head_elems + @as(usize, pos) * hd;
                for (0..hd) |i| {
                    kt[i] = math.f32ToF16Bits(kh[i]);
                    vt[i] = math.f32ToF16Bits(vh[i]);
                }
            }

            // Grouped-query attention across heads
            var ajob: AttnJob = .{ .self = self, .layer_idx = l, .pos = pos, .scale = attn_scale };
            if (self.spec.parallel != null and pos >= 4) {
                self.spec.parallel.?(attnWorker, @intFromPtr(&ajob));
            } else {
                attnWorker(0, 1, @intFromPtr(&ajob));
            }

            // Attention output projection + residual
            quantizeRow(self.xb2[0..aw], self.act[0 .. aw / BLOCK]);
            self.dispatchMatvec(layer.wo, aw, d, self.xb.ptr);
            for (0..d) |i| self.x[i] += self.xb[i];

            // Pre-FFN RMSNorm + fused parallel SwiGLU (gate + up + silu*up in L1d) + down + residual
            rmsnorm(self.xb, self.x, layer.ffn_norm, self.eps);
            quantizeRow(self.xb, self.act[0 .. d / BLOCK]);
            self.dispatchGateUpSilu(layer);
            quantizeRow(self.hb, self.act[0 .. ff / BLOCK]);
            self.dispatchMatvec(layer.w_down, ff, d, self.xb.ptr);
            for (0..d) |i| self.x[i] += self.xb[i];
        }

        // 3. Final RMSNorm + LM head projection (skipped on non-final prefill tokens)
        if (!compute_logits) return 0;
        rmsnorm(self.xb, self.x, self.spec.out_norm, self.eps);
        quantizeRow(self.xb, self.act[0 .. d / BLOCK]);
        self.dispatchMatvec(self.spec.out, d, self.spec.vocab, self.logits.ptr);

        // 4. Greedy argmax (strictly greater => lowest ID wins ties, PRD 10.4)
        var best_id: u32 = 0;
        var best_val: f32 = self.logits[0];
        for (1..self.spec.vocab) |i| {
            if (self.logits[i] > best_val) {
                best_val = self.logits[i];
                best_id = @intCast(i);
            }
        }
        return best_id;
    }

    pub fn forward(self: *State, token: u32, pos: u32) u32 {
        return self.forwardEx(token, pos, true);
    }
    fn isRecent(tid: u32, recent: ?[*]const u32, recent_len: usize) bool {
        const ptr = recent orelse return false;
        for (0..recent_len) |i| {
            if (ptr[i] == tid) return true;
        }
        return false;
    }

    fn penalizedLogit(v: f32, tid: u32, pen: f32, inv_pen: f32, recent: ?[*]const u32, recent_len: usize) f32 {
        if (recent_len == 0 or !isRecent(tid, recent, recent_len)) return v;
        return if (v > 0.0) v * inv_pen else v * pen;
    }

    /// Sample next token from `self.logits` using integer-scaled temperature, top_p, top_k, min_p,
    /// and repetition_penalty. `temp_x1000 == 0` with `rep_penalty_x1000 == 1000` is exact greedy argmax.
    pub fn sampleEx(
        self: *const State,
        temp_x1000: u32,
        top_p_x1000: u32,
        top_k_in: u32,
        min_p_x1000: u32,
        rep_penalty_x1000: u32,
        recent: ?[*]const u32,
        recent_len: usize,
        rng_state: *u64,
    ) u32 {
        const vocab = self.spec.vocab;
        if (vocab <= 1) return 0;

        const use_rep = rep_penalty_x1000 != 1000 and rep_penalty_x1000 > 0 and recent != null and recent_len > 0;
        const pen: f32 = if (use_rep) @as(f32, @floatFromInt(rep_penalty_x1000)) / 1000.0 else 1.0;
        const inv_pen: f32 = if (use_rep) 1000.0 / @as(f32, @floatFromInt(rep_penalty_x1000)) else 1.0;

        if (temp_x1000 == 0) {
            var best_id: u32 = 0;
            var best_val: f32 = if (use_rep) penalizedLogit(self.logits[0], 0, pen, inv_pen, recent, recent_len) else self.logits[0];
            for (1..vocab) |i| {
                const v = if (use_rep) penalizedLogit(self.logits[i], @intCast(i), pen, inv_pen, recent, recent_len) else self.logits[i];
                if (v > best_val) {
                    best_val = v;
                    best_id = @intCast(i);
                }
            }
            return best_id;
        }

        // Fast bounded top-K selection (up to 64 candidates) -> O(vocab) with zero heap.
        const MAX_K = 64;
        const k: usize = @min(if (top_k_in == 0 or top_k_in > MAX_K) MAX_K else top_k_in, vocab);
        var top_ids: [MAX_K]u32 = [_]u32{0} ** MAX_K;
        var top_vals: [MAX_K]f32 = [_]f32{-std.math.inf(f32)} ** MAX_K;
        var count: usize = 0;
        var min_idx: usize = 0;
        var min_val: f32 = -std.math.inf(f32);

        for (0..vocab) |i| {
            const v = if (use_rep) penalizedLogit(self.logits[i], @intCast(i), pen, inv_pen, recent, recent_len) else self.logits[i];
            if (count < k) {
                top_ids[count] = @intCast(i);
                top_vals[count] = v;
                count += 1;
                if (count == k) {
                    min_idx = 0;
                    min_val = top_vals[0];
                    for (1..k) |j| {
                        if (top_vals[j] < min_val) {
                            min_val = top_vals[j];
                            min_idx = j;
                        }
                    }
                }
            } else if (v > min_val) {
                top_ids[min_idx] = @intCast(i);
                top_vals[min_idx] = v;
                min_idx = 0;
                min_val = top_vals[0];
                for (1..k) |j| {
                    if (top_vals[j] < min_val) {
                        min_val = top_vals[j];
                        min_idx = j;
                    }
                }
            }
        }

        // Insertion-sort descending by logit (ties to lowest token ID).
        for (1..count) |i| {
            const kv = top_vals[i];
            const ki = top_ids[i];
            var j = i;
            while (j > 0 and (top_vals[j - 1] < kv or (top_vals[j - 1] == kv and top_ids[j - 1] > ki))) : (j -= 1) {
                top_vals[j] = top_vals[j - 1];
                top_ids[j] = top_ids[j - 1];
            }
            top_vals[j] = kv;
            top_ids[j] = ki;
        }

        const inv_temp: f32 = 1000.0 / @as(f32, @floatFromInt(temp_x1000));
        const max_l = top_vals[0];
        var probs: [MAX_K]f32 = undefined;
        var sum: f32 = 0.0;
        for (0..count) |i| {
            const e = math.expf((top_vals[i] - max_l) * inv_temp);
            probs[i] = e;
            sum += e;
        }
        if (sum <= 0.0 or !std.math.isFinite(sum)) return top_ids[0];

        // Optional min-p filter (keep candidates with p >= min_p * p_max, always keeping top-1).
        var eff_count = count;
        if (min_p_x1000 > 0 and min_p_x1000 < 1000) {
            const thresh = probs[0] * (@as(f32, @floatFromInt(min_p_x1000)) / 1000.0);
            eff_count = 1;
            var new_sum = probs[0];
            for (1..count) |i| {
                if (probs[i] >= thresh) {
                    eff_count = i + 1;
                    new_sum += probs[i];
                } else break;
            }
            sum = new_sum;
        }

        // Optional nucleus (top_p) truncation.
        const top_p: f32 = if (top_p_x1000 == 0 or top_p_x1000 >= 1000) 1.0 else @as(f32, @floatFromInt(top_p_x1000)) / 1000.0;
        var cut = eff_count;
        var cdf: f32 = 0.0;
        for (0..eff_count) |i| {
            probs[i] /= sum;
            cdf += probs[i];
            if (cdf >= top_p) {
                cut = i + 1;
                break;
            }
        }

        // SplitMix64 step -> uniform float in [0, cdf).
        var z = rng_state.* +% 0x9E3779B97F4A7C15;
        rng_state.* = z;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z = z ^ (z >> 31);
        const u: f32 = @as(f32, @floatFromInt(z >> 40)) * (1.0 / 16777216.0);
        var r = u * cdf;
        for (0..cut) |i| {
            r -= probs[i];
            if (r <= 0.0) return top_ids[i];
        }
        return top_ids[cut - 1];
    }

    pub fn sample(self: *const State, temp_x1000: u32, top_p_x1000: u32, top_k_in: u32, rng_state: *u64) u32 {
        return self.sampleEx(temp_x1000, top_p_x1000, top_k_in, 0, 1000, null, 0, rng_state);
    }

    /// Compute exact top-K token IDs and log-probabilities scaled by 10000 (`-0.1234` -> `-1234`).
    pub fn topLogprobs(self: *const State, k_in: u32, out_ids: [*]u32, out_lp_x10000: [*]i32) u32 {
        const MAX_LP = 16;
        const vocab = self.spec.vocab;
        if (k_in == 0 or vocab == 0) return 0;
        const k: usize = @min(@min(@as(usize, k_in), MAX_LP), vocab);

        var top_ids: [MAX_LP]u32 = [_]u32{0} ** MAX_LP;
        var top_vals: [MAX_LP]f32 = [_]f32{-std.math.inf(f32)} ** MAX_LP;
        var count: usize = 0;
        var min_idx: usize = 0;
        var min_val: f32 = -std.math.inf(f32);
        var max_l: f32 = -std.math.inf(f32);

        for (0..vocab) |i| {
            const v = self.logits[i];
            if (v > max_l) max_l = v;
            if (count < k) {
                top_ids[count] = @intCast(i);
                top_vals[count] = v;
                count += 1;
                if (count == k) {
                    min_idx = 0;
                    min_val = top_vals[0];
                    for (1..k) |j| {
                        if (top_vals[j] < min_val) {
                            min_val = top_vals[j];
                            min_idx = j;
                        }
                    }
                }
            } else if (v > min_val) {
                top_ids[min_idx] = @intCast(i);
                top_vals[min_idx] = v;
                min_idx = 0;
                min_val = top_vals[0];
                for (1..k) |j| {
                    if (top_vals[j] < min_val) {
                        min_val = top_vals[j];
                        min_idx = j;
                    }
                }
            }
        }

        // Exact full-vocab log-sum-exp in f64 for golden logprob accuracy (PRD 14.3).
        var sum_exp: f64 = 0.0;
        for (0..vocab) |i| {
            sum_exp += math.expF64(@as(f64, self.logits[i] - max_l));
        }
        const lse: f64 = @as(f64, max_l) + math.lnF64(sum_exp);

        for (1..count) |i| {
            const kv = top_vals[i];
            const ki = top_ids[i];
            var j = i;
            while (j > 0 and (top_vals[j - 1] < kv or (top_vals[j - 1] == kv and top_ids[j - 1] > ki))) : (j -= 1) {
                top_vals[j] = top_vals[j - 1];
                top_ids[j] = top_ids[j - 1];
            }
            top_vals[j] = kv;
            top_ids[j] = ki;
        }

        for (0..count) |i| {
            out_ids[i] = top_ids[i];
            const lp = @as(f64, top_vals[i]) - lse;
            const scaled = std.math.clamp(lp * 10000.0, -2_000_000_000.0, 2_000_000_000.0);
            out_lp_x10000[i] = @intFromFloat(@round(scaled));
        }
        return @intCast(count);
    }
};

comptime {
    if (@sizeOf(State) > abi.STATE_BYTES) @compileError("engine.State exceeds abi.STATE_BYTES");
}

// --- C-ABI exports for the soft-float kernel ---

export fn nixless_engine_scratch_bytes(spec: *const abi.Spec) callconv(.c) usize {
    return State.scratchBytes(spec);
}

export fn nixless_engine_kv_bytes(spec: *const abi.Spec) callconv(.c) usize {
    return State.kvBytes(spec);
}

export fn nixless_engine_init(
    state_mem: *anyopaque,
    spec: *const abi.Spec,
    scratch: [*]u8,
    scratch_len: usize,
    kv: [*]u8,
    kv_len: usize,
) callconv(.c) i32 {
    const st: *State = @ptrCast(@alignCast(state_mem));
    return if (st.init(spec, scratch[0..scratch_len], kv[0..kv_len])) 0 else -1;
}

export fn nixless_engine_forward(state_mem: *anyopaque, token: u32, pos: u32) callconv(.c) u32 {
    const st: *State = @ptrCast(@alignCast(state_mem));
    return st.forwardEx(token, pos, true);
}

export fn nixless_engine_forward_ex(state_mem: *anyopaque, token: u32, pos: u32, compute_logits: u32) callconv(.c) u32 {
    const st: *State = @ptrCast(@alignCast(state_mem));
    return st.forwardEx(token, pos, compute_logits != 0);
}

export fn nixless_engine_sample(
    state_mem: *const anyopaque,
    temp_x1000: u32,
    top_p_x1000: u32,
    top_k: u32,
    rng_state: *u64,
) callconv(.c) u32 {
    const st: *const State = @ptrCast(@alignCast(state_mem));
    return st.sample(temp_x1000, top_p_x1000, top_k, rng_state);
}

export fn nixless_engine_sample_ex(
    state_mem: *const anyopaque,
    temp_x1000: u32,
    top_p_x1000: u32,
    top_k: u32,
    min_p_x1000: u32,
    rep_penalty_x1000: u32,
    recent: ?[*]const u32,
    recent_len: usize,
    rng_state: *u64,
) callconv(.c) u32 {
    const st: *const State = @ptrCast(@alignCast(state_mem));
    return st.sampleEx(temp_x1000, top_p_x1000, top_k, min_p_x1000, rep_penalty_x1000, recent, recent_len, rng_state);
}

export fn nixless_engine_top_logprobs(
    state_mem: *const anyopaque,
    k: u32,
    out_ids: [*]u32,
    out_lp_x10000: [*]i32,
) callconv(.c) u32 {
    const st: *const State = @ptrCast(@alignCast(state_mem));
    return st.topLogprobs(k, out_ids, out_lp_x10000);
}

export fn nixless_engine_logits(state_mem: *const anyopaque) callconv(.c) [*]const u32 {
    const st: *const State = @ptrCast(@alignCast(state_mem));
    return @ptrCast(st.logits.ptr);
}
