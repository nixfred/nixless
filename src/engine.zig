//! Qwen3 SIMD inference engine (PRD sections 10-11, M3 steps c-d).
//! Compiled as its own AVX2/FMA/F16C object and linked into the soft-float kernel
//! behind the integer/pointer C ABI in `engine_abi.zig`. Also imported directly by
//! host-side unit tests (`zig build test`).
const std = @import("std");
const abi = @import("engine_abi.zig");
const math = @import("math.zig");

const BLOCK = 32;
const BLOCK_BYTES = 34;
const BLOCK_K = 256;
const Q4K_BLOCK_BYTES = 144;
const Q6K_BLOCK_BYTES = 210;
pub const PREFILL_MAX_BATCH = 64;

/// Must match `quant.ActBlock` and `simd.S` (40 bytes: f32 d, i32 bias, [32]i8 q).
pub const ActBlock = extern struct {
    d: f32,
    bias: i32,
    q: [BLOCK]i8,
};

/// Must match `simd.S` (320 bytes: +0 f32 d, +32 [256]i8 qs, +288 [16]i16 bsums).
pub const ActBlockK = extern struct {
    d: f32,
    _pad: [7]u32 = [_]u32{0} ** 7,
    qs: [BLOCK_K]i8,
    bsums: [BLOCK_K / 16]i16,
};

comptime {
    if (@sizeOf(ActBlockK) != 320 or @offsetOf(ActBlockK, "qs") != 32 or @offsetOf(ActBlockK, "bsums") != 288) {
        @compileError("ActBlockK layout mismatch with simd.S");
    }
}

extern fn q8_matvec_rows_avx2(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, y: [*]f32) void;
extern fn q8_matvec_rows_avx512vnni(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, y: [*]f32) void;
extern fn f16_matvec_rows_avx2(w: [*]const u8, x: [*]const f32, cols: usize, rows: usize, y: [*]f32) void;
extern fn f16_matvec_rows_avx512(w: [*]const u8, x: [*]const f32, cols: usize, rows: usize, y: [*]f32) void;
extern fn q4k_matvec_rows_avx2(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, y: [*]f32) void;
extern fn q4k_matvec_rows_avx512vnni(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, y: [*]f32) void;
extern fn q6k_matvec_rows_avx2(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, y: [*]f32) void;
extern fn q6k_matvec_rows_avx512vnni(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, y: [*]f32) void;
extern fn q8_gemm_rows_avx2(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, batch: usize, y: [*]f32, y_stride_bytes: usize, x_stride_bytes: usize) void;
extern fn q8_gemm_rows_avx512vnni(w: [*]const u8, x: [*]const ActBlock, nb: usize, rows: usize, batch: usize, y: [*]f32, y_stride_bytes: usize, x_stride_bytes: usize) void;
extern fn q4k_gemm_rows_avx512vnni(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, batch: usize, y: [*]f32, y_stride_bytes: usize, x_stride_bytes: usize) void;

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

/// Quantize f32 activation vector into Q8_K super-blocks (256 elems, exact ggml Q8_K recipe).
pub fn quantizeRowQ8K(x: []const f32, out: []ActBlockK) void {
    const v_lo: @Vector(8, i32) = @splat(-128);
    const v_hi: @Vector(8, i32) = @splat(127);
    for (0..out.len) |i| {
        const src = x[i * BLOCK_K ..][0..BLOCK_K];
        var max_v: f32 = 0.0;
        var amax: f32 = 0.0;
        var has_nonfinite = false;
        for (src) |v| {
            if (!std.math.isFinite(v)) {
                has_nonfinite = true;
                break;
            }
            const ax = if (v < 0.0) -v else v;
            if (ax > amax) {
                amax = ax;
                max_v = v;
            }
        }
        if (has_nonfinite or amax == 0.0 or !std.math.isFinite(amax)) {
            out[i].d = 0.0;
            @memset(&out[i].qs, 0);
            @memset(&out[i].bsums, 0);
            continue;
        }
        const iscale: f32 = -127.0 / max_v;
        out[i].d = 1.0 / iscale;
        const vis: @Vector(8, f32) = @splat(iscale);
        var k: usize = 0;
        while (k < 16) : (k += 1) {
            const base = k * 16;
            const v0: @Vector(8, f32) = src[base..][0..8].*;
            const v1: @Vector(8, f32) = src[base + 8 ..][0..8].*;
            const q0 = std.math.clamp(asm ("vcvtps2dq %[in], %[out]"
                : [out] "=x" (-> @Vector(8, i32)),
                : [in] "x" (v0 * vis),
            ), v_lo, v_hi);
            const q1 = std.math.clamp(asm ("vcvtps2dq %[in], %[out]"
                : [out] "=x" (-> @Vector(8, i32)),
                : [in] "x" (v1 * vis),
            ), v_lo, v_hi);
            inline for (0..8) |j| {
                out[i].qs[base + j] = @intCast(q0[j]);
                out[i].qs[base + 8 + j] = @intCast(q1[j]);
            }
            const s: i32 = @reduce(.Add, q0 + q1);
            out[i].bsums[k] = @intCast(s);
        }
    }
}

fn matvecRowsF16Scalar(w: [*]const u8, x: [*]const f32, cols: usize, rows: usize, y: [*]f32) void {
    const row_bytes = cols * 2;
    for (0..rows) |r| {
        const rp = w + r * row_bytes;
        var acc: f32 = 0.0;
        for (0..cols) |c| {
            const h = math.f16ToF32(std.mem.readInt(u16, rp[c * 2 ..][0..2], .little));
            acc += h * x[c];
        }
        y[r] = acc;
    }
}

inline fn getScaleMinK4(j: usize, q: [*]const u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    }
    return .{
        .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

fn matvecRowsQ4KScalar(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, y: [*]f32) void {
    const row_bytes = nb * Q4K_BLOCK_BYTES;
    for (0..rows) |r| {
        var acc: f32 = 0.0;
        const rp = w + r * row_bytes;
        for (0..nb) |b| {
            const blk = rp + b * Q4K_BLOCK_BYTES;
            const d = math.f16ToF32(std.mem.readInt(u16, blk[0..2], .little));
            const dmin = math.f16ToF32(std.mem.readInt(u16, blk[2..4], .little));
            const sc_ptr = blk + 4;
            const qs = blk + 16;

            var min_sum: i32 = 0;
            for (0..8) |j| {
                const sm = getScaleMinK4(j, sc_ptr);
                min_sum += @as(i32, sm.m) * (@as(i32, x[b].bsums[2 * j]) + @as(i32, x[b].bsums[2 * j + 1]));
            }
            acc -= (dmin * x[b].d) * @as(f32, @floatFromInt(min_sum));

            var isum: i32 = 0;
            for (0..4) |g| {
                const sm0 = getScaleMinK4(2 * g, sc_ptr);
                const sm1 = getScaleMinK4(2 * g + 1, sc_ptr);
                var s0: i32 = 0;
                var s1: i32 = 0;
                for (0..32) |l| {
                    const byte = qs[g * 32 + l];
                    s0 += @as(i32, byte & 0x0F) * @as(i32, x[b].qs[g * 64 + l]);
                    s1 += @as(i32, byte >> 4) * @as(i32, x[b].qs[g * 64 + 32 + l]);
                }
                isum += @as(i32, sm0.sc) * s0 + @as(i32, sm1.sc) * s1;
            }
            acc += (d * x[b].d) * @as(f32, @floatFromInt(isum));
        }
        y[r] = acc;
    }
}

fn matvecRowsQ6KScalar(w: [*]const u8, x: [*]const ActBlockK, nb: usize, rows: usize, y: [*]f32) void {
    const row_bytes = nb * Q6K_BLOCK_BYTES;
    for (0..rows) |r| {
        var acc: f32 = 0.0;
        const rp = w + r * row_bytes;
        for (0..nb) |b| {
            const blk = rp + b * Q6K_BLOCK_BYTES;
            const ql_base = blk;
            const qh_base = blk + 128;
            const sc_base = blk + 192;
            const d = math.f16ToF32(std.mem.readInt(u16, blk[208..210], .little));

            var isum: i32 = 0;
            for (0..2) |half| {
                const ql = ql_base + half * 64;
                const qh = qh_base + half * 32;
                const sc = sc_base + half * 8;
                const xq = x[b].qs[half * 128 ..];
                for (0..32) |l| {
                    const is_off = l / 16;
                    const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    isum += @as(i32, @as(i8, @bitCast(sc[is_off + 0]))) * q1 * @as(i32, xq[l + 0]);
                    isum += @as(i32, @as(i8, @bitCast(sc[is_off + 2]))) * q2 * @as(i32, xq[l + 32]);
                    isum += @as(i32, @as(i8, @bitCast(sc[is_off + 4]))) * q3 * @as(i32, xq[l + 64]);
                    isum += @as(i32, @as(i8, @bitCast(sc[is_off + 6]))) * q4 * @as(i32, xq[l + 96]);
                }
            }
            acc += (d * x[b].d) * @as(f32, @floatFromInt(isum));
        }
        y[r] = acc;
    }
}

fn rowBytesFor(kind: u8, cols: usize) usize {
    return switch (kind) {
        @intFromEnum(abi.QuantKind.f16) => cols * 2,
        @intFromEnum(abi.QuantKind.q8_0) => (cols / BLOCK) * BLOCK_BYTES,
        @intFromEnum(abi.QuantKind.q4_k) => (cols / BLOCK_K) * Q4K_BLOCK_BYTES,
        @intFromEnum(abi.QuantKind.q6_k) => (cols / BLOCK_K) * Q6K_BLOCK_BYTES,
        else => unreachable,
    };
}

pub fn matvecRowsTyped(
    simd: abi.SimdKind,
    kind: u8,
    w: [*]const u8,
    x_f32: [*]const f32,
    x_q8: [*]const ActBlock,
    x_q8k: [*]const ActBlockK,
    cols: usize,
    rows: usize,
    y: [*]f32,
) void {
    if (rows == 0) return;
    switch (kind) {
        @intFromEnum(abi.QuantKind.f16) => switch (simd) {
            .avx512_vnni => f16_matvec_rows_avx512(w, x_f32, cols, rows, y),
            .avx2 => f16_matvec_rows_avx2(w, x_f32, cols, rows, y),
            .scalar => matvecRowsF16Scalar(w, x_f32, cols, rows, y),
        },
        @intFromEnum(abi.QuantKind.q8_0) => matvecRows(simd, w, x_q8, cols / BLOCK, rows, y),
        @intFromEnum(abi.QuantKind.q4_k) => switch (simd) {
            .avx512_vnni => q4k_matvec_rows_avx512vnni(w, x_q8k, cols / BLOCK_K, rows, y),
            .avx2 => q4k_matvec_rows_avx2(w, x_q8k, cols / BLOCK_K, rows, y),
            .scalar => matvecRowsQ4KScalar(w, x_q8k, cols / BLOCK_K, rows, y),
        },
        @intFromEnum(abi.QuantKind.q6_k) => switch (simd) {
            .avx512_vnni => q6k_matvec_rows_avx512vnni(w, x_q8k, cols / BLOCK_K, rows, y),
            .avx2 => q6k_matvec_rows_avx2(w, x_q8k, cols / BLOCK_K, rows, y),
            .scalar => matvecRowsQ6KScalar(w, x_q8k, cols / BLOCK_K, rows, y),
        },
        else => unreachable,
    }
}

/// Batched matrix multiplication across `batch` tokens (`y[t * y_stride + r] = dot(w[r], x[t])`).
/// Uses register-blocked 4x8 / 4x4 / 1x8 assembly GEMM kernels for Q8_0 (AVX-512 VNNI & AVX2)
/// and Q4_K (AVX-512 VNNI), and L1d-tiled 4-row-outer / token-inner loops for all other paths so
/// every weight matrix streams from DRAM ONCE per batch instead of `batch` times.
pub fn gemmRowsTyped(
    simd: abi.SimdKind,
    kind: u8,
    w: [*]const u8,
    x_f32: [*]const f32,
    x_f32_stride: usize,
    x_q8: [*]const ActBlock,
    x_q8_stride: usize,
    x_q8k: [*]const ActBlockK,
    x_q8k_stride: usize,
    cols: usize,
    rows: usize,
    batch: usize,
    y: [*]f32,
    y_stride: usize,
) void {
    if (rows == 0 or batch == 0) return;
    if (batch == 1) {
        matvecRowsTyped(simd, kind, w, x_f32, x_q8, x_q8k, cols, rows, y);
        return;
    }
    const y_stride_bytes = y_stride * @sizeOf(f32);
    if (kind == @intFromEnum(abi.QuantKind.q8_0)) {
        const x_stride_bytes = x_q8_stride * @sizeOf(ActBlock);
        switch (simd) {
            .avx512_vnni => {
                q8_gemm_rows_avx512vnni(w, x_q8, cols / BLOCK, rows, batch, y, y_stride_bytes, x_stride_bytes);
                return;
            },
            .avx2 => {
                q8_gemm_rows_avx2(w, x_q8, cols / BLOCK, rows, batch, y, y_stride_bytes, x_stride_bytes);
                return;
            },
            .scalar => {},
        }
    } else if (kind == @intFromEnum(abi.QuantKind.q4_k) and simd == .avx512_vnni) {
        const x_stride_bytes = x_q8k_stride * @sizeOf(ActBlockK);
        q4k_gemm_rows_avx512vnni(w, x_q8k, cols / BLOCK_K, rows, batch, y, y_stride_bytes, x_stride_bytes);
        return;
    }

    // L1d-tiled fallback (F16, Q6_K, AVX2 Q4_K, scalar): 4 weight rows (~2-8 KiB) stay L1d-hot across all `batch` tokens.
    const rb = rowBytesFor(kind, cols);
    var r: usize = 0;
    while (r < rows) {
        const chunk = @min(rows - r, 4);
        const wr = w + r * rb;
        for (0..batch) |t| {
            matvecRowsTyped(
                simd,
                kind,
                wr,
                x_f32 + t * x_f32_stride,
                x_q8 + t * x_q8_stride,
                x_q8k + t * x_q8k_stride,
                cols,
                chunk,
                y + t * y_stride + r,
            );
        }
        r += chunk;
    }
}

/// Dequantize one embedding row of any supported quant type (F16, Q8_0, Q4_K, Q6_K) into f32.
fn dequantRow(w: [*]const u8, kind: u8, row: usize, cols: usize, out: []f32) void {
    switch (kind) {
        @intFromEnum(abi.QuantKind.f16) => {
            const base = w + row * cols * 2;
            for (0..cols) |i| out[i] = math.f16ToF32(std.mem.readInt(u16, base[i * 2 ..][0..2], .little));
        },
        @intFromEnum(abi.QuantKind.q8_0) => dequantRowQ8(w, row, cols, out),
        @intFromEnum(abi.QuantKind.q4_k) => {
            const nb = cols / BLOCK_K;
            const base = w + row * nb * Q4K_BLOCK_BYTES;
            for (0..nb) |b| {
                const blk = base + b * Q4K_BLOCK_BYTES;
                const d = math.f16ToF32(std.mem.readInt(u16, blk[0..2], .little));
                const dmin = math.f16ToF32(std.mem.readInt(u16, blk[2..4], .little));
                const sc_ptr = blk + 4;
                const qs = blk + 16;
                for (0..4) |g| {
                    const sm0 = getScaleMinK4(2 * g, sc_ptr);
                    const sm1 = getScaleMinK4(2 * g + 1, sc_ptr);
                    const d1 = d * @as(f32, @floatFromInt(sm0.sc));
                    const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
                    const d2 = d * @as(f32, @floatFromInt(sm1.sc));
                    const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
                    const off = b * BLOCK_K + g * 64;
                    for (0..32) |l| {
                        const byte = qs[g * 32 + l];
                        out[off + l] = d1 * @as(f32, @floatFromInt(byte & 0x0F)) - m1;
                        out[off + 32 + l] = d2 * @as(f32, @floatFromInt(byte >> 4)) - m2;
                    }
                }
            }
        },
        @intFromEnum(abi.QuantKind.q6_k) => {
            const nb = cols / BLOCK_K;
            const base = w + row * nb * Q6K_BLOCK_BYTES;
            for (0..nb) |b| {
                const blk = base + b * Q6K_BLOCK_BYTES;
                const ql_base = blk;
                const qh_base = blk + 128;
                const sc_base = blk + 192;
                const d = math.f16ToF32(std.mem.readInt(u16, blk[208..210], .little));
                for (0..2) |half| {
                    const ql = ql_base + half * 64;
                    const qh = qh_base + half * 32;
                    const sc = sc_base + half * 8;
                    const off = b * BLOCK_K + half * 128;
                    for (0..32) |l| {
                        const is_off = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        out[off + l + 0] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc[is_off + 0])))) * @as(f32, @floatFromInt(q1));
                        out[off + l + 32] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc[is_off + 2])))) * @as(f32, @floatFromInt(q2));
                        out[off + l + 64] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc[is_off + 4])))) * @as(f32, @floatFromInt(q3));
                        out[off + l + 96] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(sc[is_off + 6])))) * @as(f32, @floatFromInt(q4));
                    }
                }
            }
        },
        else => unreachable,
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

    // Scratch buffers (token 0 aliases the start of each batch buffer)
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
    act_k: []ActBlockK,
    inv_freq: []f64, // [head_dim / 2]

    // Batched prefill scratch (up to `batch_cap` tokens processed per layer pass)
    batch_cap: usize,
    xb2_stride: usize,
    act_stride: usize,
    act_k_stride: usize,
    bx: [*]f32,
    bxb: [*]f32,
    bxb2: [*]f32,
    bq: [*]f32,
    bk: [*]f32,
    bv: [*]f32,
    bhb: [*]f32,
    bhb2: [*]f32,
    bact: [*]ActBlock,
    bact_k: [*]ActBlockK,
    bcos: [*]f32,
    bsin: [*]f32,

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
        const max_act_k_blocks = @max(max_act_cols / BLOCK_K, 1);
        const att_elems = std.math.mul(usize, spec.n_head, spec.max_ctx) catch return std.math.maxInt(usize);
        const bcap: usize = @min(@as(usize, PREFILL_MAX_BATCH), @max(@as(usize, spec.max_ctx), 1));
        const xb2_w = @max(d, aw);

        var off: usize = 0;
        off = bumpChecked(off, 64, bcap * d, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bx
        off = bumpChecked(off, 64, bcap * d, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bxb
        off = bumpChecked(off, 64, bcap * xb2_w, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bxb2
        off = bumpChecked(off, 64, bcap * aw, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bq
        off = bumpChecked(off, 64, bcap * kw, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bk
        off = bumpChecked(off, 64, bcap * kw, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bv
        off = bumpChecked(off, 64, bcap * ff, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bhb
        off = bumpChecked(off, 64, bcap * ff, @sizeOf(f32)) orelse return std.math.maxInt(usize); // bhb2
        off = bumpChecked(off, 64, att_elems, @sizeOf(f32)) orelse return std.math.maxInt(usize); // att
        off = bumpChecked(off, 64, spec.vocab, @sizeOf(f32)) orelse return std.math.maxInt(usize); // logits
        off = bumpChecked(off, 64, bcap * max_act_blocks, @sizeOf(ActBlock)) orelse return std.math.maxInt(usize); // bact
        off = bumpChecked(off, 64, bcap * max_act_k_blocks, @sizeOf(ActBlockK)) orelse return std.math.maxInt(usize); // bact_k
        off = bumpChecked(off, 64, hd / 2, @sizeOf(f64)) orelse return std.math.maxInt(usize); // inv_freq
        off = bumpChecked(off, 64, bcap * (hd / 2), @sizeOf(f32)) orelse return std.math.maxInt(usize); // bcos
        off = bumpChecked(off, 64, bcap * (hd / 2), @sizeOf(f32)) orelse return std.math.maxInt(usize); // bsin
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

        // K-quant (Q4_K / Q6_K) weight matrices require 256-element super-block alignment on their inner dim.
        if ((isKQuant(spec.t_tok_embd) or isKQuant(spec.t_out)) and spec.n_embd % BLOCK_K != 0) return false;
        for (0..spec.n_layer) |li| {
            const lp = &spec.layers[li];
            if ((isKQuant(lp.t_wq) or isKQuant(lp.t_wk) or isKQuant(lp.t_wv) or isKQuant(lp.t_gate) or isKQuant(lp.t_up)) and spec.n_embd % BLOCK_K != 0) return false;
            if (isKQuant(lp.t_wo) and aw_check % BLOCK_K != 0) return false;
            if (isKQuant(lp.t_down) and spec.n_ff % BLOCK_K != 0) return false;
        }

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
        const max_act_cols = @max(@max(d, ff), aw);
        const max_act_blocks = max_act_cols / BLOCK;
        const max_act_k_blocks = @max(max_act_cols / BLOCK_K, 1);
        const bcap: usize = @min(@as(usize, PREFILL_MAX_BATCH), @max(@as(usize, spec.max_ctx), 1));
        const xb2_w = @max(d, aw);

        var cur: usize = 0;
        const bx = carve(f32, scratch, &cur, bcap * d) orelse return false;
        const bxb = carve(f32, scratch, &cur, bcap * d) orelse return false;
        const bxb2 = carve(f32, scratch, &cur, bcap * xb2_w) orelse return false;
        const bq = carve(f32, scratch, &cur, bcap * aw) orelse return false;
        const bk = carve(f32, scratch, &cur, bcap * kw) orelse return false;
        const bv = carve(f32, scratch, &cur, bcap * kw) orelse return false;
        const bhb = carve(f32, scratch, &cur, bcap * ff) orelse return false;
        const bhb2 = carve(f32, scratch, &cur, bcap * ff) orelse return false;
        const att = carve(f32, scratch, &cur, @as(usize, spec.n_head) * spec.max_ctx) orelse return false;
        const logits = carve(f32, scratch, &cur, spec.vocab) orelse return false;
        const bact = carve(ActBlock, scratch, &cur, bcap * max_act_blocks) orelse return false;
        const bact_k = carve(ActBlockK, scratch, &cur, bcap * max_act_k_blocks) orelse return false;
        const inv_freq = carve(f64, scratch, &cur, hd / 2) orelse return false;
        const bcos = carve(f32, scratch, &cur, bcap * (hd / 2)) orelse return false;
        const bsin = carve(f32, scratch, &cur, bcap * (hd / 2)) orelse return false;

        const ln_base = math.lnF64(@as(f64, rope_base));
        const hd_f: f64 = @floatFromInt(hd);
        for (0..hd / 2) |i| {
            const exp_arg = -2.0 * @as(f64, @floatFromInt(i)) / hd_f * ln_base;
            var f = math.expF64(exp_arg);
            if (spec.rope_freqs) |rf| {
                const freq_factor: f64 = @as(f64, rf[i]);
                if (freq_factor > 0.0 and std.math.isFinite(freq_factor)) f /= freq_factor;
            }
            inv_freq[i] = f;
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
            .x = bx[0..d],
            .xb = bxb[0..d],
            .xb2 = bxb2[0..xb2_w],
            .q = bq[0..aw],
            .k = bk[0..kw],
            .v = bv[0..kw],
            .hb = bhb[0..ff],
            .hb2 = bhb2[0..ff],
            .att = att,
            .logits = logits,
            .act = bact[0..max_act_blocks],
            .act_k = bact_k[0..max_act_k_blocks],
            .inv_freq = inv_freq,
            .batch_cap = bcap,
            .xb2_stride = xb2_w,
            .act_stride = max_act_blocks,
            .act_k_stride = max_act_k_blocks,
            .bx = bx.ptr,
            .bxb = bxb.ptr,
            .bxb2 = bxb2.ptr,
            .bq = bq.ptr,
            .bk = bk.ptr,
            .bv = bv.ptr,
            .bhb = bhb.ptr,
            .bhb2 = bhb2.ptr,
            .bact = bact.ptr,
            .bact_k = bact_k.ptr,
            .bcos = bcos.ptr,
            .bsin = bsin.ptr,
            .k_cache = kv_u16,
            .v_cache = kv_u16 + total_kv_elems,
            .kv_layer_elems = kv_layer_elems,
            .kv_head_elems = kv_head_elems,
        };
        return true;
    }

    // --- Parallel work descriptors (zero allocation, fixed contiguous chunks -> deterministic) ---

    fn prepareAct(self: *State, src: []const f32, need_q8: bool, need_q8k: bool) void {
        if (need_q8) quantizeRow(src, self.act[0 .. src.len / BLOCK]);
        if (need_q8k) quantizeRowQ8K(src, self.act_k[0 .. src.len / BLOCK_K]);
    }

    fn isKQuant(kind: u8) bool {
        return kind == @intFromEnum(abi.QuantKind.q4_k) or kind == @intFromEnum(abi.QuantKind.q6_k);
    }

    const MatvecJob = struct {
        simd: abi.SimdKind,
        kind: u8,
        w: [*]const u8,
        x_f32: [*]const f32,
        x_q8: [*]const ActBlock,
        x_q8k: [*]const ActBlockK,
        cols: usize,
        rows: usize,
        y: [*]f32,
    };

    fn matvecWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const MatvecJob = @ptrFromInt(ctx);
        const start = j.rows * idx / count;
        const end = j.rows * (idx + 1) / count;
        if (start >= end) return;
        const rb = rowBytesFor(j.kind, j.cols);
        matvecRowsTyped(j.simd, j.kind, j.w + start * rb, j.x_f32, j.x_q8, j.x_q8k, j.cols, end - start, j.y + start);
    }

    fn dispatchMatvec(self: *State, w: [*]const u8, kind: u8, src: []const f32, rows: usize, y: [*]f32) void {
        self.prepareAct(src, kind == @intFromEnum(abi.QuantKind.q8_0), isKQuant(kind));
        var job: MatvecJob = .{
            .simd = self.simd,
            .kind = kind,
            .w = w,
            .x_f32 = src.ptr,
            .x_q8 = self.act.ptr,
            .x_q8k = self.act_k.ptr,
            .cols = src.len,
            .rows = rows,
            .y = y,
        };
        if (self.spec.parallel) |par| {
            par(matvecWorker, @intFromPtr(&job));
        } else {
            matvecRowsTyped(self.simd, kind, w, src.ptr, self.act.ptr, self.act_k.ptr, src.len, rows, y);
        }
    }

    /// Fused multi-matrix job (Q, K, V sharing one input activation, supporting mixed per-tensor quants).
    const MultiMatvecJob = struct {
        simd: abi.SimdKind,
        x_f32: [*]const f32,
        x_q8: [*]const ActBlock,
        x_q8k: [*]const ActBlockK,
        cols: usize,
        n_mats: usize,
        kinds: [3]u8,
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
        var base: usize = 0;
        for (0..j.n_mats) |m| {
            const m_end = base + j.rows[m];
            const lo = @max(g_start, base);
            const hi = @min(g_end, m_end);
            if (lo < hi) {
                const local_start = lo - base;
                const rb = rowBytesFor(j.kinds[m], j.cols);
                matvecRowsTyped(j.simd, j.kinds[m], j.w[m] + local_start * rb, j.x_f32, j.x_q8, j.x_q8k, j.cols, hi - lo, j.y[m] + local_start);
            }
            base = m_end;
        }
    }

    fn dispatchQkv(self: *State, layer: *const abi.LayerPtrs) void {
        const aw: usize = @as(usize, self.spec.n_head) * self.spec.head_dim;
        const kw: usize = @as(usize, self.spec.n_kv) * self.spec.head_dim;
        const need_q8 = layer.t_wq == 8 or layer.t_wk == 8 or layer.t_wv == 8;
        const need_k = isKQuant(layer.t_wq) or isKQuant(layer.t_wk) or isKQuant(layer.t_wv);
        self.prepareAct(self.xb, need_q8, need_k);
        var job: MultiMatvecJob = .{
            .simd = self.simd,
            .x_f32 = self.xb.ptr,
            .x_q8 = self.act.ptr,
            .x_q8k = self.act_k.ptr,
            .cols = self.spec.n_embd,
            .n_mats = 3,
            .kinds = .{ layer.t_wq, layer.t_wk, layer.t_wv },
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
    /// (supporting mixed per-tensor quants) and immediately applies `hb[i] = silu(hb[i]) * hb2[i]` in L1d.
    const GateUpSiluJob = struct {
        simd: abi.SimdKind,
        t_gate: u8,
        t_up: u8,
        x_f32: [*]const f32,
        x_q8: [*]const ActBlock,
        x_q8k: [*]const ActBlockK,
        cols: usize,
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
        const rb_g = rowBytesFor(j.t_gate, j.cols);
        const rb_u = rowBytesFor(j.t_up, j.cols);
        matvecRowsTyped(j.simd, j.t_gate, j.w_gate + start * rb_g, j.x_f32, j.x_q8, j.x_q8k, j.cols, rows, j.hb + start);
        matvecRowsTyped(j.simd, j.t_up, j.w_up + start * rb_u, j.x_f32, j.x_q8, j.x_q8k, j.cols, rows, j.hb2 + start);
        for (start..end) |i| {
            j.hb[i] = math.silu(j.hb[i]) * j.hb2[i];
        }
    }

    fn dispatchGateUpSilu(self: *State, layer: *const abi.LayerPtrs) void {
        const need_q8 = layer.t_gate == 8 or layer.t_up == 8;
        const need_k = isKQuant(layer.t_gate) or isKQuant(layer.t_up);
        self.prepareAct(self.xb, need_q8, need_k);
        var job: GateUpSiluJob = .{
            .simd = self.simd,
            .t_gate = layer.t_gate,
            .t_up = layer.t_up,
            .x_f32 = self.xb.ptr,
            .x_q8 = self.act.ptr,
            .x_q8k = self.act_k.ptr,
            .cols = self.spec.n_embd,
            .w_gate = layer.w_gate,
            .w_up = layer.w_up,
            .hb = self.hb.ptr,
            .hb2 = self.hb2.ptr,
            .ff = self.spec.n_ff,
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

        // 1. Token embedding lookup (F16, Q8_0, Q4_K, or Q6_K)
        dequantRow(self.spec.tok_embd, self.spec.t_tok_embd, token, d, self.x);

        // 2. Transformer blocks (qwen3, qwen2, llama)
        const kw = n_kv * hd;
        const neox = self.spec.rope_neox != 0;
        for (0..self.spec.n_layer) |l| {
            const layer = &self.spec.layers[l];

            // Pre-attention RMSNorm + fused QKV projection + optional QKV bias (qwen2)
            rmsnorm(self.xb, self.x, layer.attn_norm, self.eps);
            self.dispatchQkv(layer);
            if (layer.bq) |bq| {
                for (0..aw) |i| self.q[i] += bq[i];
            }
            if (layer.bk) |bk| {
                for (0..kw) |i| self.k[i] += bk[i];
            }
            if (layer.bv) |bv| {
                for (0..kw) |i| self.v[i] += bv[i];
            }

            // Optional per-head Q-norm & K-norm (qwen3), then NeoX (qwen2/qwen3) or interleaved (llama) RoPE
            for (0..n_head) |h| {
                const qh = self.q[h * hd ..][0..hd];
                if (layer.q_norm) |qn| rmsnormInPlace(qh, qn, self.eps);
                if (neox) {
                    for (0..half_hd) |i| {
                        const x0 = qh[i];
                        const x1 = qh[i + half_hd];
                        const c = cos_buf[i];
                        const s = sin_buf[i];
                        qh[i] = x0 * c - x1 * s;
                        qh[i + half_hd] = x0 * s + x1 * c;
                    }
                } else {
                    for (0..half_hd) |i| {
                        const x0 = qh[2 * i];
                        const x1 = qh[2 * i + 1];
                        const c = cos_buf[i];
                        const s = sin_buf[i];
                        qh[2 * i] = x0 * c - x1 * s;
                        qh[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
            const k_layer = self.k_cache + l * self.kv_layer_elems;
            const v_layer = self.v_cache + l * self.kv_layer_elems;
            for (0..n_kv) |h| {
                const kh = self.k[h * hd ..][0..hd];
                const vh = self.v[h * hd ..][0..hd];
                if (layer.k_norm) |kn| rmsnormInPlace(kh, kn, self.eps);
                if (neox) {
                    for (0..half_hd) |i| {
                        const x0 = kh[i];
                        const x1 = kh[i + half_hd];
                        const c = cos_buf[i];
                        const s = sin_buf[i];
                        kh[i] = x0 * c - x1 * s;
                        kh[i + half_hd] = x0 * s + x1 * c;
                    }
                } else {
                    for (0..half_hd) |i| {
                        const x0 = kh[2 * i];
                        const x1 = kh[2 * i + 1];
                        const c = cos_buf[i];
                        const s = sin_buf[i];
                        kh[2 * i] = x0 * c - x1 * s;
                        kh[2 * i + 1] = x0 * s + x1 * c;
                    }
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
            self.dispatchMatvec(layer.wo, layer.t_wo, self.xb2[0..aw], d, self.xb.ptr);
            for (0..d) |i| self.x[i] += self.xb[i];

            // Pre-FFN RMSNorm + fused parallel SwiGLU (gate + up + silu*up in L1d) + down + residual
            rmsnorm(self.xb, self.x, layer.ffn_norm, self.eps);
            self.dispatchGateUpSilu(layer);
            self.dispatchMatvec(layer.w_down, layer.t_down, self.hb[0..ff], d, self.xb.ptr);
            for (0..d) |i| self.x[i] += self.xb[i];
        }

        // 3. Final RMSNorm + LM head projection (skipped on non-final prefill tokens)
        if (!compute_logits) return 0;
        rmsnorm(self.xb, self.x, self.spec.out_norm, self.eps);
        self.dispatchMatvec(self.spec.out, self.spec.t_out, self.xb[0..d], self.spec.vocab, self.logits.ptr);

        // 4. Greedy argmax (strictly greater => lowest ID wins ties, PRD 10.4; NaN-safe)
        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (0..self.spec.vocab) |i| {
            const v = self.logits[i];
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(i);
            }
        }
        return best_id;
    }

    pub fn forward(self: *State, token: u32, pos: u32) u32 {
        return self.forwardEx(token, pos, true);
    }

    // --- Batched prefill GEMM workers (v1.1) ---

    const NormQuantBatchJob = struct {
        self: *State,
        src: [*]const f32,
        src_stride: usize,
        dst: [*]f32,
        dst_stride: usize,
        weight: ?[*]align(1) const f32,
        cols: usize,
        batch: usize,
        need_q8: bool,
        need_q8k: bool,
    };

    fn normQuantBatchWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const NormQuantBatchJob = @ptrFromInt(ctx);
        const s = j.self;
        const t_start = j.batch * idx / count;
        const t_end = j.batch * (idx + 1) / count;
        for (t_start..t_end) |t| {
            const x_in = j.src[t * j.src_stride ..][0..j.cols];
            var q_src: []const f32 = x_in;
            if (j.weight) |w| {
                const dst_t = j.dst[t * j.dst_stride ..][0..j.cols];
                rmsnorm(dst_t, x_in, w, s.eps);
                q_src = dst_t;
            }
            if (j.need_q8) {
                quantizeRow(q_src, s.bact[t * s.act_stride ..][0 .. j.cols / BLOCK]);
            }
            if (j.need_q8k) {
                quantizeRowQ8K(q_src, s.bact_k[t * s.act_k_stride ..][0 .. j.cols / BLOCK_K]);
            }
        }
    }

    fn dispatchNormQuantBatch(
        self: *State,
        src: [*]const f32,
        src_stride: usize,
        dst: [*]f32,
        dst_stride: usize,
        weight: ?[*]align(1) const f32,
        cols: usize,
        batch: usize,
        need_q8: bool,
        need_q8k: bool,
    ) void {
        var job: NormQuantBatchJob = .{
            .self = self,
            .src = src,
            .src_stride = src_stride,
            .dst = dst,
            .dst_stride = dst_stride,
            .weight = weight,
            .cols = cols,
            .batch = batch,
            .need_q8 = need_q8,
            .need_q8k = need_q8k,
        };
        if (self.spec.parallel) |par| {
            par(normQuantBatchWorker, @intFromPtr(&job));
        } else {
            normQuantBatchWorker(0, 1, @intFromPtr(&job));
        }
    }

    const GemmJob = struct {
        simd: abi.SimdKind,
        kind: u8,
        w: [*]const u8,
        x_f32: [*]const f32,
        x_f32_stride: usize,
        x_q8: [*]const ActBlock,
        x_q8_stride: usize,
        x_q8k: [*]const ActBlockK,
        x_q8k_stride: usize,
        cols: usize,
        rows: usize,
        batch: usize,
        y: [*]f32,
        y_stride: usize,
    };

    fn gemmWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const GemmJob = @ptrFromInt(ctx);
        const start = j.rows * idx / count;
        const end = j.rows * (idx + 1) / count;
        if (start >= end) return;
        const rb = rowBytesFor(j.kind, j.cols);
        gemmRowsTyped(
            j.simd,
            j.kind,
            j.w + start * rb,
            j.x_f32,
            j.x_f32_stride,
            j.x_q8,
            j.x_q8_stride,
            j.x_q8k,
            j.x_q8k_stride,
            j.cols,
            end - start,
            j.batch,
            j.y + start,
            j.y_stride,
        );
    }

    fn dispatchGemm(
        self: *State,
        w: [*]const u8,
        kind: u8,
        x_f32: [*]const f32,
        x_f32_stride: usize,
        cols: usize,
        rows: usize,
        batch: usize,
        y: [*]f32,
        y_stride: usize,
    ) void {
        var job: GemmJob = .{
            .simd = self.simd,
            .kind = kind,
            .w = w,
            .x_f32 = x_f32,
            .x_f32_stride = x_f32_stride,
            .x_q8 = self.bact,
            .x_q8_stride = self.act_stride,
            .x_q8k = self.bact_k,
            .x_q8k_stride = self.act_k_stride,
            .cols = cols,
            .rows = rows,
            .batch = batch,
            .y = y,
            .y_stride = y_stride,
        };
        if (self.spec.parallel) |par| {
            par(gemmWorker, @intFromPtr(&job));
        } else {
            gemmWorker(0, 1, @intFromPtr(&job));
        }
    }

    const MultiGemmJob = struct {
        simd: abi.SimdKind,
        x_f32: [*]const f32,
        x_f32_stride: usize,
        x_q8: [*]const ActBlock,
        x_q8_stride: usize,
        x_q8k: [*]const ActBlockK,
        x_q8k_stride: usize,
        cols: usize,
        batch: usize,
        n_mats: usize,
        kinds: [3]u8,
        w: [3][*]const u8,
        y: [3][*]f32,
        y_strides: [3]usize,
        rows: [3]usize,
        total_rows: usize,
    };

    fn multiGemmWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const MultiGemmJob = @ptrFromInt(ctx);
        const g_start = j.total_rows * idx / count;
        const g_end = j.total_rows * (idx + 1) / count;
        if (g_start >= g_end) return;
        var base: usize = 0;
        for (0..j.n_mats) |m| {
            const m_end = base + j.rows[m];
            const lo = @max(g_start, base);
            const hi = @min(g_end, m_end);
            if (lo < hi) {
                const local_start = lo - base;
                const rb = rowBytesFor(j.kinds[m], j.cols);
                gemmRowsTyped(
                    j.simd,
                    j.kinds[m],
                    j.w[m] + local_start * rb,
                    j.x_f32,
                    j.x_f32_stride,
                    j.x_q8,
                    j.x_q8_stride,
                    j.x_q8k,
                    j.x_q8k_stride,
                    j.cols,
                    hi - lo,
                    j.batch,
                    j.y[m] + local_start,
                    j.y_strides[m],
                );
            }
            base = m_end;
        }
    }

    const GateUpSiluBatchJob = struct {
        simd: abi.SimdKind,
        t_gate: u8,
        t_up: u8,
        x_f32: [*]const f32,
        x_f32_stride: usize,
        x_q8: [*]const ActBlock,
        x_q8_stride: usize,
        x_q8k: [*]const ActBlockK,
        x_q8k_stride: usize,
        cols: usize,
        w_gate: [*]const u8,
        w_up: [*]const u8,
        bhb: [*]f32,
        bhb2: [*]f32,
        ff: usize,
        batch: usize,
    };

    fn gateUpSiluBatchWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const GateUpSiluBatchJob = @ptrFromInt(ctx);
        const start = j.ff * idx / count;
        const end = j.ff * (idx + 1) / count;
        if (start >= end) return;
        const rows = end - start;
        const rb_g = rowBytesFor(j.t_gate, j.cols);
        const rb_u = rowBytesFor(j.t_up, j.cols);
        gemmRowsTyped(j.simd, j.t_gate, j.w_gate + start * rb_g, j.x_f32, j.x_f32_stride, j.x_q8, j.x_q8_stride, j.x_q8k, j.x_q8k_stride, j.cols, rows, j.batch, j.bhb + start, j.ff);
        gemmRowsTyped(j.simd, j.t_up, j.w_up + start * rb_u, j.x_f32, j.x_f32_stride, j.x_q8, j.x_q8_stride, j.x_q8k, j.x_q8k_stride, j.cols, rows, j.batch, j.bhb2 + start, j.ff);
        for (0..j.batch) |t| {
            const g_row = j.bhb + t * j.ff;
            const u_row = j.bhb2 + t * j.ff;
            for (start..end) |i| {
                g_row[i] = math.silu(g_row[i]) * u_row[i];
            }
        }
    }

    const RopeKvBatchJob = struct {
        self: *State,
        layer: *const abi.LayerPtrs,
        layer_idx: usize,
        start_pos: usize,
        batch: usize,
    };

    fn ropeKvBatchWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const RopeKvBatchJob = @ptrFromInt(ctx);
        const s = j.self;
        const layer = j.layer;
        const t_start = j.batch * idx / count;
        const t_end = j.batch * (idx + 1) / count;
        const n_head: usize = s.spec.n_head;
        const n_kv: usize = s.spec.n_kv;
        const hd: usize = s.spec.head_dim;
        const half_hd = hd / 2;
        const aw = n_head * hd;
        const kw = n_kv * hd;
        const neox = s.spec.rope_neox != 0;
        const k_layer = s.k_cache + j.layer_idx * s.kv_layer_elems;
        const v_layer = s.v_cache + j.layer_idx * s.kv_layer_elems;

        for (t_start..t_end) |t| {
            const qt = s.bq[t * aw ..][0..aw];
            const kt_buf = s.bk[t * kw ..][0..kw];
            const vt_buf = s.bv[t * kw ..][0..kw];
            const cos_t = s.bcos[t * half_hd ..][0..half_hd];
            const sin_t = s.bsin[t * half_hd ..][0..half_hd];

            if (layer.bq) |bq_w| {
                for (0..aw) |i| qt[i] += bq_w[i];
            }
            if (layer.bk) |bk_w| {
                for (0..kw) |i| kt_buf[i] += bk_w[i];
            }
            if (layer.bv) |bv_w| {
                for (0..kw) |i| vt_buf[i] += bv_w[i];
            }

            for (0..n_head) |h| {
                const qh = qt[h * hd ..][0..hd];
                if (layer.q_norm) |qn| rmsnormInPlace(qh, qn, s.eps);
                if (neox) {
                    for (0..half_hd) |i| {
                        const x0 = qh[i];
                        const x1 = qh[i + half_hd];
                        qh[i] = x0 * cos_t[i] - x1 * sin_t[i];
                        qh[i + half_hd] = x0 * sin_t[i] + x1 * cos_t[i];
                    }
                } else {
                    for (0..half_hd) |i| {
                        const x0 = qh[2 * i];
                        const x1 = qh[2 * i + 1];
                        qh[2 * i] = x0 * cos_t[i] - x1 * sin_t[i];
                        qh[2 * i + 1] = x0 * sin_t[i] + x1 * cos_t[i];
                    }
                }
            }

            const pos = j.start_pos + t;
            for (0..n_kv) |h| {
                const kh = kt_buf[h * hd ..][0..hd];
                const vh = vt_buf[h * hd ..][0..hd];
                if (layer.k_norm) |kn| rmsnormInPlace(kh, kn, s.eps);
                if (neox) {
                    for (0..half_hd) |i| {
                        const x0 = kh[i];
                        const x1 = kh[i + half_hd];
                        kh[i] = x0 * cos_t[i] - x1 * sin_t[i];
                        kh[i + half_hd] = x0 * sin_t[i] + x1 * cos_t[i];
                    }
                } else {
                    for (0..half_hd) |i| {
                        const x0 = kh[2 * i];
                        const x1 = kh[2 * i + 1];
                        kh[2 * i] = x0 * cos_t[i] - x1 * sin_t[i];
                        kh[2 * i + 1] = x0 * sin_t[i] + x1 * cos_t[i];
                    }
                }
                const kc = k_layer + h * s.kv_head_elems + pos * hd;
                const vc = v_layer + h * s.kv_head_elems + pos * hd;
                for (0..hd) |i| {
                    kc[i] = math.f32ToF16Bits(kh[i]);
                    vc[i] = math.f32ToF16Bits(vh[i]);
                }
            }
        }
    }

    const AttnBatchJob = struct {
        self: *State,
        layer_idx: usize,
        start_pos: usize,
        batch: usize,
        scale: f32,
    };

    fn attnBatchWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
        const j: *const AttnBatchJob = @ptrFromInt(ctx);
        const s = j.self;
        const n_head: usize = s.spec.n_head;
        const h_start = n_head * idx / count;
        const h_end = n_head * (idx + 1) / count;
        const hd: usize = s.spec.head_dim;
        const aw = n_head * hd;
        const kv_mul: usize = n_head / s.spec.n_kv;
        const k_layer = s.k_cache + j.layer_idx * s.kv_layer_elems;
        const v_layer = s.v_cache + j.layer_idx * s.kv_layer_elems;

        for (h_start..h_end) |h| {
            const kv_h = h / kv_mul;
            const k_head = k_layer + kv_h * s.kv_head_elems;
            const v_head = v_layer + kv_h * s.kv_head_elems;
            const att_base = s.att[h * s.spec.max_ctx ..];

            for (0..j.batch) |bt| {
                const seq_len = j.start_pos + bt + 1;
                const q_h = s.bq[bt * aw + h * hd ..][0..hd];
                const att_h = att_base[0..seq_len];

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

                const out_h = s.bxb2[bt * s.xb2_stride + h * hd ..][0..hd];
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
    }

    /// Batched causal prompt prefill: streams each layer's weight matrices from DRAM ONCE per
    /// chunk of up to `PREFILL_MAX_BATCH` (64) tokens instead of once per token.
    /// Produces 0-ULP bit-identical KV states and logits to sequential `forwardEx` on Q8_0.
    pub fn prefillBatch(self: *State, tokens: []const u32, start_pos: u32, compute_logits: bool) u32 {
        if (tokens.len == 0) return 0;
        const end_pos = std.math.add(usize, start_pos, tokens.len) catch return 0;
        if (end_pos > self.spec.max_ctx) return 0;
        if (tokens.len == 1) return self.forwardEx(tokens[0], start_pos, compute_logits);

        const d: usize = self.spec.n_embd;
        const ff: usize = self.spec.n_ff;
        const n_head: usize = self.spec.n_head;
        const n_kv: usize = self.spec.n_kv;
        const hd: usize = self.spec.head_dim;
        const half_hd = hd / 2;
        const aw = n_head * hd;
        const kw = n_kv * hd;
        const attn_scale: f32 = 1.0 / math.sqrtf(@as(f32, @floatFromInt(hd)));

        var offset: usize = 0;
        while (offset < tokens.len) {
            const batch = @min(tokens.len - offset, self.batch_cap);
            const is_last_chunk = (offset + batch == tokens.len);
            const cur_pos: usize = @as(usize, start_pos) + offset;
            if (batch == 1) {
                const res = self.forwardEx(tokens[offset], @intCast(cur_pos), is_last_chunk and compute_logits);
                if (is_last_chunk) return res;
                offset += 1;
                continue;
            }

            // 1. Embeddings + RoPE sin/cos for all tokens in this chunk
            for (0..batch) |t| {
                const tid = tokens[offset + t];
                if (tid >= self.spec.vocab) return 0;
                dequantRow(self.spec.tok_embd, self.spec.t_tok_embd, tid, d, self.bx[t * d ..][0..d]);
                const pos_f: f64 = @floatFromInt(cur_pos + t);
                const cos_t = self.bcos[t * half_hd ..][0..half_hd];
                const sin_t = self.bsin[t * half_hd ..][0..half_hd];
                for (0..half_hd) |i| {
                    const sc = math.sinCosF64(pos_f * self.inv_freq[i]);
                    cos_t[i] = @floatCast(sc.c);
                    sin_t[i] = @floatCast(sc.s);
                }
            }

            // 2. Transformer layers (each weight matrix read ONCE per chunk)
            for (0..self.spec.n_layer) |l| {
                const layer = &self.spec.layers[l];

                // Pre-attention RMSNorm + quantize + fused QKV GEMM
                const qkv_q8 = layer.t_wq == 8 or layer.t_wk == 8 or layer.t_wv == 8;
                const qkv_k = isKQuant(layer.t_wq) or isKQuant(layer.t_wk) or isKQuant(layer.t_wv);
                self.dispatchNormQuantBatch(self.bx, d, self.bxb, d, layer.attn_norm, d, batch, qkv_q8, qkv_k);

                var qkv_job: MultiGemmJob = .{
                    .simd = self.simd,
                    .x_f32 = self.bxb,
                    .x_f32_stride = d,
                    .x_q8 = self.bact,
                    .x_q8_stride = self.act_stride,
                    .x_q8k = self.bact_k,
                    .x_q8k_stride = self.act_k_stride,
                    .cols = d,
                    .batch = batch,
                    .n_mats = 3,
                    .kinds = .{ layer.t_wq, layer.t_wk, layer.t_wv },
                    .w = .{ layer.wq, layer.wk, layer.wv },
                    .y = .{ self.bq, self.bk, self.bv },
                    .y_strides = .{ aw, kw, kw },
                    .rows = .{ aw, kw, kw },
                    .total_rows = aw + kw + kw,
                };
                if (self.spec.parallel) |par| {
                    par(multiGemmWorker, @intFromPtr(&qkv_job));
                } else {
                    multiGemmWorker(0, 1, @intFromPtr(&qkv_job));
                }

                // QKV bias + Q/K norm + RoPE + KV cache store
                var rk_job: RopeKvBatchJob = .{ .self = self, .layer = layer, .layer_idx = l, .start_pos = cur_pos, .batch = batch };
                if (self.spec.parallel) |par| {
                    par(ropeKvBatchWorker, @intFromPtr(&rk_job));
                } else {
                    ropeKvBatchWorker(0, 1, @intFromPtr(&rk_job));
                }

                // Causal GQA attention across heads & all tokens in chunk
                var att_job: AttnBatchJob = .{ .self = self, .layer_idx = l, .start_pos = cur_pos, .batch = batch, .scale = attn_scale };
                if (self.spec.parallel) |par| {
                    par(attnBatchWorker, @intFromPtr(&att_job));
                } else {
                    attnBatchWorker(0, 1, @intFromPtr(&att_job));
                }

                // Attention output projection (`wo`) + residual
                self.dispatchNormQuantBatch(self.bxb2, self.xb2_stride, self.bxb2, self.xb2_stride, null, aw, batch, layer.t_wo == 8, isKQuant(layer.t_wo));
                self.dispatchGemm(layer.wo, layer.t_wo, self.bxb2, self.xb2_stride, aw, d, batch, self.bxb, d);
                for (0..batch * d) |i| self.bx[i] += self.bxb[i];

                // Pre-FFN RMSNorm + fused Gate+Up+SwiGLU GEMM + Down GEMM + residual
                const ffn_q8 = layer.t_gate == 8 or layer.t_up == 8;
                const ffn_k = isKQuant(layer.t_gate) or isKQuant(layer.t_up);
                self.dispatchNormQuantBatch(self.bx, d, self.bxb, d, layer.ffn_norm, d, batch, ffn_q8, ffn_k);

                var gu_job: GateUpSiluBatchJob = .{
                    .simd = self.simd,
                    .t_gate = layer.t_gate,
                    .t_up = layer.t_up,
                    .x_f32 = self.bxb,
                    .x_f32_stride = d,
                    .x_q8 = self.bact,
                    .x_q8_stride = self.act_stride,
                    .x_q8k = self.bact_k,
                    .x_q8k_stride = self.act_k_stride,
                    .cols = d,
                    .w_gate = layer.w_gate,
                    .w_up = layer.w_up,
                    .bhb = self.bhb,
                    .bhb2 = self.bhb2,
                    .ff = ff,
                    .batch = batch,
                };
                if (self.spec.parallel) |par| {
                    par(gateUpSiluBatchWorker, @intFromPtr(&gu_job));
                } else {
                    gateUpSiluBatchWorker(0, 1, @intFromPtr(&gu_job));
                }

                self.dispatchNormQuantBatch(self.bhb, ff, self.bhb, ff, null, ff, batch, layer.t_down == 8, isKQuant(layer.t_down));
                self.dispatchGemm(layer.w_down, layer.t_down, self.bhb, ff, ff, d, batch, self.bxb, d);
                for (0..batch * d) |i| self.bx[i] += self.bxb[i];
            }

            if (is_last_chunk and compute_logits) {
                const last_x = self.bx[(batch - 1) * d ..][0..d];
                rmsnorm(self.xb, last_x, self.spec.out_norm, self.eps);
                self.dispatchMatvec(self.spec.out, self.spec.t_out, self.xb[0..d], self.spec.vocab, self.logits.ptr);

                var best_id: u32 = 0;
                var best_val: f32 = -std.math.inf(f32);
                for (0..self.spec.vocab) |i| {
                    const v = self.logits[i];
                    if (v > best_val) {
                        best_val = v;
                        best_id = @intCast(i);
                    }
                }
                return best_id;
            }
            offset += batch;
        }
        return 0;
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
            var best_val: f32 = -std.math.inf(f32);
            for (0..vocab) |i| {
                const v = if (use_rep) penalizedLogit(self.logits[i], @intCast(i), pen, inv_pen, recent, recent_len) else self.logits[i];
                if (v > best_val) {
                    best_val = v;
                    best_id = @intCast(i);
                }
            }
            return best_id;
        }

        // Fast bounded top-K selection (zero-heap fixed top-64 candidate window; top_k=0 uses MAX_K=64).
        const MAX_K = 64;
        const k: usize = @min(if (top_k_in == 0 or top_k_in > MAX_K) MAX_K else top_k_in, vocab);
        var top_ids: [MAX_K]u32 = [_]u32{0} ** MAX_K;
        var top_vals: [MAX_K]f32 = [_]f32{-std.math.inf(f32)} ** MAX_K;
        var count: usize = 0;
        var min_idx: usize = 0;
        var min_val: f32 = -std.math.inf(f32);

        for (0..vocab) |i| {
            const v = if (use_rep) penalizedLogit(self.logits[i], @intCast(i), pen, inv_pen, recent, recent_len) else self.logits[i];
            if (std.math.isNan(v)) continue;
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

        if (count == 0) return 0;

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
        if (min_p_x1000 > 0 and min_p_x1000 <= 1000) {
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
            if (std.math.isNan(v)) continue;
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
        if (count == 0 or !std.math.isFinite(max_l)) return 0;
        var sum_exp: f64 = 0.0;
        for (0..vocab) |i| {
            const v = self.logits[i];
            if (std.math.isNan(v)) continue;
            sum_exp += math.expF64(@as(f64, v - max_l));
        }
        const lse: f64 = @as(f64, max_l) + math.lnF64(sum_exp);
        if (!std.math.isFinite(lse)) return 0;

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

export fn nixless_engine_prefill_batch(
    state_mem: *anyopaque,
    tokens: [*]const u32,
    count: usize,
    start_pos: u32,
    compute_logits: u32,
) callconv(.c) u32 {
    const st: *State = @ptrCast(@alignCast(state_mem));
    return st.prefillBatch(tokens[0..count], start_pos, compute_logits != 0);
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
