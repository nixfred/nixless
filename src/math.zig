//! Freestanding math routines for the SIMD inference engine (no libc).
//! Built inside the AVX2/FMA/F16C engine object (never in the soft-float kernel).
const std = @import("std");

pub inline fn sqrtf(x: f32) f32 {
    return @sqrt(x);
}

pub inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub inline fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

/// Accurate exp(x) in f32 (< 1 ULP across normal range, safe underflow/overflow).
pub fn expf(x: f32) f32 {
    if (x <= -88.722839) return 0.0;
    if (x >= 88.722839) return std.math.inf(f32);
    return @floatCast(expF64(@as(f64, x)));
}

/// Accurate exp(x) in f64 via Cody-Waite range reduction and degree-11 Taylor polynomial.
pub fn expF64(x: f64) f64 {
    if (std.math.isNan(x)) return x;
    if (x <= -709.0) return 0.0;
    if (x >= 709.0) return std.math.inf(f64);

    const inv_ln2: f64 = 1.44269504088896340736;
    const ln2_hi: f64 = 6.93147180369123816490e-01;
    const ln2_lo: f64 = 1.90821492927058770002e-10;

    const kf = @round(x * inv_ln2);
    const k: i64 = @intFromFloat(kf);
    const r = (x - kf * ln2_hi) - kf * ln2_lo;

    // Horner evaluation of sum_{i=0..11} r^i / i! (max |r| <= 0.347 => error < 1e-16)
    var p: f64 = 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;

    // Scale by 2^k safely (split if k near subnormal/huge bounds)
    if (k >= -1022 and k <= 1023) {
        const scale_bits: u64 = @as(u64, @intCast(k + 1023)) << 52;
        return p * @as(f64, @bitCast(scale_bits));
    }
    const k1 = @divTrunc(k, 2);
    const k2 = k - k1;
    const s1: f64 = @bitCast(@as(u64, @intCast(k1 + 1023)) << 52);
    const s2: f64 = @bitCast(@as(u64, @intCast(k2 + 1023)) << 52);
    return (p * s1) * s2;
}

/// Natural logarithm in f64 for positive finite x (handles subnormals, Inf, NaN cleanly).
pub fn lnF64(x: f64) f64 {
    if (std.math.isNan(x) or x < 0.0) return std.math.nan(f64);
    if (x == 0.0) return -std.math.inf(f64);
    if (std.math.isInf(x)) return std.math.inf(f64);
    var v = x;
    var sub_shift: i64 = 0;
    var bits: u64 = @bitCast(v);
    if (((bits >> 52) & 0x7FF) == 0) {
        // Subnormal: normalize by multiplying by 2^54.
        v *= @as(f64, @bitCast(@as(u64, 1023 + 54) << 52));
        sub_shift = -54;
        bits = @bitCast(v);
    }
    var e: i64 = @as(i64, @intCast((bits >> 52) & 0x7FF)) - 1023 + sub_shift;
    var m: f64 = @bitCast((bits & 0x000F_FFFF_FFFF_FFFF) | (@as(u64, 1023) << 52));
    // Bring m into [sqrt(0.5), sqrt(2)] so |u| = |(m-1)/(m+1)| <= 0.1716
    if (m > 1.41421356237309504880) {
        m *= 0.5;
        e += 1;
    }
    const u = (m - 1.0) / (m + 1.0);
    const uu = u * u;
    var poly: f64 = 1.0 / 15.0;
    poly = poly * uu + 1.0 / 13.0;
    poly = poly * uu + 1.0 / 11.0;
    poly = poly * uu + 1.0 / 9.0;
    poly = poly * uu + 1.0 / 7.0;
    poly = poly * uu + 1.0 / 5.0;
    poly = poly * uu + 1.0 / 3.0;
    poly = poly * uu + 1.0;
    const ln_m = 2.0 * u * poly;
    const ln2: f64 = 0.693147180559945309417232121458176568;
    return ln_m + @as(f64, @floatFromInt(e)) * ln2;
}

pub const SinCos = struct { s: f64, c: f64 };

/// Simultaneous sin(x) and cos(x) in f64 via quadrant reduction + degree-13/14 Taylor.
pub fn sinCosF64(x: f64) SinCos {
    if (!std.math.isFinite(x)) return .{ .s = std.math.nan(f64), .c = std.math.nan(f64) };
    const inv_pio2: f64 = 0.636619772367581343075535053490057448;
    const pio2_hi: f64 = 1.57079632673412561417e+00;
    const pio2_mid: f64 = 6.07710050650619224932e-11;
    const pio2_lo: f64 = 2.02226624879595063154e-21;

    const qf = @round(x * inv_pio2);
    if (!std.math.isFinite(qf) or @abs(qf) >= 9.0e18) return .{ .s = std.math.nan(f64), .c = std.math.nan(f64) };
    const q: i64 = @intFromFloat(qf);
    const r = ((x - qf * pio2_hi) - qf * pio2_mid) - qf * pio2_lo;
    const r2 = r * r;

    // sin(r) = r * (1 - r^2/3! + r^4/5! - r^6/7! + r^8/9! - r^10/11! + r^12/13!)
    var ps: f64 = 1.0 / 6227020800.0;
    ps = ps * r2 - 1.0 / 39916800.0;
    ps = ps * r2 + 1.0 / 362880.0;
    ps = ps * r2 - 1.0 / 5040.0;
    ps = ps * r2 + 1.0 / 120.0;
    ps = ps * r2 - 1.0 / 6.0;
    ps = ps * r2 + 1.0;
    const sr = r * ps;

    // cos(r) = 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! - r^10/10! + r^12/12!
    var pc: f64 = 1.0 / 479001600.0;
    pc = pc * r2 - 1.0 / 3628800.0;
    pc = pc * r2 + 1.0 / 40320.0;
    pc = pc * r2 - 1.0 / 720.0;
    pc = pc * r2 + 1.0 / 24.0;
    pc = pc * r2 - 0.5;
    pc = pc * r2 + 1.0;
    const cr = pc;

    return switch (@as(u2, @truncate(@as(u64, @bitCast(q))))) {
        0 => .{ .s = sr, .c = cr },
        1 => .{ .s = cr, .c = -sr },
        2 => .{ .s = -sr, .c = -cr },
        3 => .{ .s = -cr, .c = sr },
    };
}

pub inline fn silu(x: f32) f32 {
    if (x <= -88.0) return 0.0;
    return x / (1.0 + expf(-x));
}
