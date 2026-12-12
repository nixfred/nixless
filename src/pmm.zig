//! Physical frame allocator: one bit per 4 KiB frame (set = used).
//! Memory below 1 MiB stays reserved (AP trampoline, BIOS areas later).
const std = @import("std");
const mb2 = @import("mb2.zig");
const serial = @import("serial.zig");

pub const FRAME: u64 = 4096;

const sym = @import("sym.zig");

var bitmap: [*]u64 = undefined;
var frames: u64 = 0;
var total_ram_frames: u64 = 0;
var free_frames: u64 = 0;
var hint: u64 = 0;

inline fn isUsed(f: u64) bool {
    return bitmap[f >> 6] & (@as(u64, 1) << @as(u6, @intCast(f & 63))) != 0;
}
inline fn setUsed(f: u64) void {
    bitmap[f >> 6] |= @as(u64, 1) << @as(u6, @intCast(f & 63));
}
inline fn setFree(f: u64) void {
    bitmap[f >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(f & 63)));
}

fn reserve(base: u64, len: u64) void {
    if (len == 0) return;
    var f = base / FRAME;
    const end_bytes = std.math.add(u64, base, len) catch std.math.maxInt(u64);
    const end = if (end_bytes > std.math.maxInt(u64) - (FRAME - 1)) frames else (end_bytes + FRAME - 1) / FRAME;
    while (f < end and f < frames) : (f += 1) {
        if (!isUsed(f)) {
            setUsed(f);
            free_frames -= 1;
        }
    }
}

pub fn init(info: mb2.Info) void {
    const kstart: u64 = sym.kernelStart();
    const kend: u64 = sym.kernelEnd();
    const info_total: u64 = @as(*const u32, @ptrFromInt(info.base)).*;

    var top: u64 = 0;
    for (info.mmap) |r| {
        if (r.kind != @intFromEnum(mb2.MemType.available)) continue;
        const r_end = std.math.add(u64, r.base, r.length) catch continue;
        if (r_end > top) top = r_end;
    }
    frames = (top + FRAME - 1) / FRAME;
    const bitmap_bytes = (((frames + 63) / 64) * 8 + FRAME - 1) & ~(FRAME - 1);

    // Put the bitmap in the first usable region below 4 GiB above the kernel, boot info,
    // and any modules that sit below 4 GiB. (Modules above 4 GiB are reserved below.)
    var floor = kend;
    if (info.base + info_total > floor and info.base + info_total < 0x1_0000_0000) floor = info.base + info_total;
    for (info.modules[0..info.module_count]) |m| {
        if (m.end < 0x1_0000_0000 and m.end > floor) floor = m.end;
    }
    floor = (floor + FRAME - 1) & ~(FRAME - 1);
    var placed = false;
    for (info.mmap) |r| {
        if (r.kind != @intFromEnum(mb2.MemType.available)) continue;
        const r_end = std.math.add(u64, r.base, r.length) catch continue;
        const start = if (r.base > floor) r.base else floor;
        const bm_end = std.math.add(u64, start, bitmap_bytes) catch continue;
        if (bm_end <= r_end and bm_end <= 0x1_0000_0000) {
            bitmap = @ptrFromInt(start);
            placed = true;
            break;
        }
    }
    if (!placed) @panic("E_OOM: no room for the frame bitmap");
    const bm_base = @intFromPtr(bitmap);

    // Everything used, then free what is really available and not reserved.
    for (0..bitmap_bytes / 8) |i| bitmap[i] = ~@as(u64, 0);
    free_frames = 0;
    for (info.mmap) |r| {
        if (r.kind != @intFromEnum(mb2.MemType.available)) continue;
        const r_end = std.math.add(u64, r.base, r.length) catch continue;
        const f_start = std.math.add(u64, r.base, FRAME - 1) catch continue;
        var f = f_start / FRAME;
        const end = r_end / FRAME;
        while (f < end) : (f += 1) {
            if (isUsed(f)) {
                setFree(f);
                free_frames += 1;
            }
        }
    }
    total_ram_frames = free_frames;
    reserve(0, 0x100000); // low 1 MiB
    reserve(kstart, kend - kstart);
    reserve(info.base, info_total);
    for (info.modules[0..info.module_count]) |m| reserve(m.start, m.end - m.start);
    reserve(bm_base, bitmap_bytes);

    serial.write("pmm: ");
    serial.dec(free_frames * FRAME >> 20);
    serial.write(" MiB free, bitmap ");
    serial.dec(bitmap_bytes >> 10);
    serial.write(" KiB\n");
}

/// A zeroed frame below 4 GiB (page tables early on are reached by identity).
pub fn alloc() ?u64 {
    const limit = @min(frames, 0x1_0000_0000 / FRAME);
    if (limit == 0) return null;
    var scanned: u64 = 0;
    var f = if (hint < limit) hint else 0;
    while (scanned < limit) : (scanned += 1) {
        if (f >= limit) f = 0;
        if (!isUsed(f)) {
            setUsed(f);
            free_frames -= 1;
            hint = if (f + 1 < limit) f + 1 else 0;
            const pa = f * FRAME;
            const p: [*]volatile u64 = @ptrFromInt(pa);
            for (0..512) |i| p[i] = 0;
            return pa;
        }
        f += 1;
    }
    return null;
}

/// `n` physically contiguous frames below 4 GiB, not zeroed. Returns the base.
pub fn allocContig(n: u64) ?u64 {
    if (n == 0) return null;
    var f: u64 = 256; // skip low 1 MiB
    const limit = @min(frames, 0x1_0000_0000 / FRAME);
    while (f + n <= limit) {
        var ok = true;
        var k: u64 = 0;
        while (k < n) : (k += 1) {
            if (isUsed(f + k)) {
                f = f + k + 1;
                ok = false;
                break;
            }
        }
        if (ok) {
            k = 0;
            while (k < n) : (k += 1) setUsed(f + k);
            free_frames -= n;
            return f * FRAME;
        }
    }
    return null;
}

/// `n` physically contiguous frames anywhere in mapped RAM (below or above 4 GiB), not zeroed.
pub fn allocContigAny(n: u64) ?u64 {
    if (n == 0) return null;
    var f: u64 = 256; // skip low 1 MiB
    while (f + n <= frames) {
        var ok = true;
        var k: u64 = 0;
        while (k < n) : (k += 1) {
            if (isUsed(f + k)) {
                f = f + k + 1;
                ok = false;
                break;
            }
        }
        if (ok) {
            k = 0;
            while (k < n) : (k += 1) setUsed(f + k);
            free_frames -= n;
            return f * FRAME;
        }
    }
    return null;
}

/// Highest free frame (any address), not zeroed. For the direct-map self test.
pub fn allocTop() ?u64 {
    var f = frames;
    while (f > 0) {
        f -= 1;
        if (!isUsed(f)) {
            setUsed(f);
            free_frames -= 1;
            return f * FRAME;
        }
    }
    return null;
}

pub fn free(pa: u64) void {
    const f = pa / FRAME;
    if (f < frames and isUsed(f)) {
        setFree(f);
        free_frames += 1;
    }
}

pub fn freeBytes() u64 {
    return free_frames * FRAME;
}

pub fn totalBytes() u64 {
    return total_ram_frames * FRAME;
}
