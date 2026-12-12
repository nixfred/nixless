//! Multiboot2-format boot information builder (PRD section 4.2 step 10).
//! Builds the exact binary tag stream `src/mb2.zig` expects, so the kernel runs
//! identically whether booted via GRUB (path A) or Nixless firmware (path B).
const std = @import("std");
const fwcfg = @import("fwcfg.zig");

const TAG_END: u32 = 0;
const TAG_CMDLINE: u32 = 1;
const TAG_MODULE: u32 = 3;
const TAG_MMAP: u32 = 6;
const TAG_ACPI_OLD: u32 = 14;
const TAG_ACPI_NEW: u32 = 15;
const TAG_MODULE64: u32 = 0x58494E01;

pub const MemRegion = extern struct {
    base: u64,
    length: u64,
    kind: u32,
    reserved: u32 = 0,
};

pub const Builder = struct {
    buf: []u8,
    pos: usize = 8, // bytes 0..8 hold total_size + reserved

    pub fn init(buf: []u8) Builder {
        @memset(buf[0..8], 0);
        return .{ .buf = buf, .pos = 8 };
    }

    fn pad8(self: *Builder) void {
        while (self.pos & 7 != 0) : (self.pos += 1) self.buf[self.pos] = 0;
    }

    fn writeU32(self: *Builder, v: u32) void {
        std.mem.writeInt(u32, self.buf[self.pos..][0..4], v, .little);
        self.pos += 4;
    }

    fn writeU64(self: *Builder, v: u64) void {
        std.mem.writeInt(u64, self.buf[self.pos..][0..8], v, .little);
        self.pos += 8;
    }

    fn writeBytes(self: *Builder, s: []const u8) void {
        @memcpy(self.buf[self.pos .. self.pos + s.len], s);
        self.pos += s.len;
    }

    pub fn addCmdline(self: *Builder, cmdline: []const u8) void {
        self.pad8();
        const sz: u32 = @intCast(8 + cmdline.len + 1);
        self.writeU32(TAG_CMDLINE);
        self.writeU32(sz);
        self.writeBytes(cmdline);
        self.buf[self.pos] = 0;
        self.pos += 1;
    }

    pub fn addMmap(self: *Builder, regions: []const MemRegion) void {
        self.pad8();
        const sz: u32 = @intCast(16 + regions.len * @sizeOf(MemRegion));
        self.writeU32(TAG_MMAP);
        self.writeU32(sz);
        self.writeU32(@sizeOf(MemRegion));
        self.writeU32(0); // entry_version
        for (regions) |r| {
            self.writeU64(r.base);
            self.writeU64(r.length);
            self.writeU32(r.kind);
            self.writeU32(0);
        }
    }

    pub fn addAcpiRsdp(self: *Builder, rsdp_bytes: []const u8) void {
        self.pad8();
        const rev = if (rsdp_bytes.len > 15) rsdp_bytes[15] else 0;
        const kind: u32 = if (rev >= 2 and rsdp_bytes.len >= 36) TAG_ACPI_NEW else TAG_ACPI_OLD;
        const copy_len: usize = if (kind == TAG_ACPI_NEW) 36 else @min(rsdp_bytes.len, 20);
        self.writeU32(kind);
        self.writeU32(@intCast(8 + copy_len));
        self.writeBytes(rsdp_bytes[0..copy_len]);
    }

    pub fn addModule(self: *Builder, start: u64, end: u64, cmdline: []const u8) void {
        self.pad8();
        if (end <= 0xFFFF_FFFF) {
            const sz: u32 = @intCast(16 + cmdline.len + 1);
            self.writeU32(TAG_MODULE);
            self.writeU32(sz);
            self.writeU32(@intCast(start));
            self.writeU32(@intCast(end));
        } else {
            const sz: u32 = @intCast(24 + cmdline.len + 1);
            self.writeU32(TAG_MODULE64);
            self.writeU32(sz);
            self.writeU64(start);
            self.writeU64(end);
        }
        self.writeBytes(cmdline);
        self.buf[self.pos] = 0;
        self.pos += 1;
    }

    pub fn finish(self: *Builder) usize {
        self.pad8();
        self.writeU32(TAG_END);
        self.writeU32(8);
        std.mem.writeInt(u32, self.buf[0..4], @intCast(self.pos), .little);
        std.mem.writeInt(u32, self.buf[4..8], 0, .little);
        return self.pos;
    }
};

fn carveOne(in: []const MemRegion, lo: u64, hi: u64, kind: u32, out: []MemRegion) usize {
    var n: usize = 0;
    for (in) |e| {
        if (e.length == 0) continue;
        const r_start = e.base;
        const r_end = std.math.add(u64, e.base, e.length) catch continue;
        if (e.kind == 1 and hi > lo and r_start < hi and r_end > lo) {
            if (r_start < lo and n < out.len) {
                out[n] = .{ .base = r_start, .length = lo - r_start, .kind = 1 };
                n += 1;
            }
            const ov_lo = @max(r_start, lo);
            const ov_hi = @min(r_end, hi);
            if (ov_hi > ov_lo and n < out.len) {
                out[n] = .{ .base = ov_lo, .length = ov_hi - ov_lo, .kind = kind };
                n += 1;
            }
            if (r_end > hi and n < out.len) {
                out[n] = .{ .base = hi, .length = r_end - hi, .kind = 1 };
                n += 1;
            }
        } else if (n < out.len) {
            out[n] = e;
            n += 1;
        }
    }
    return n;
}

/// Build a clean memory map from QEMU's `etc/e820`, carving out firmware low-RAM
/// (page tables, firmware image, stack, MB2 info: `fw_base..fw_end`) as RESERVED (type 2)
/// and `acpi_base..acpi_end` as ACPI_RECLAIMABLE (type 3).
pub fn buildRegions(
    e820_list: []const fwcfg.E820Entry,
    fw_base: u64,
    fw_end: u64,
    acpi_base: u64,
    acpi_end: u64,
    out: []MemRegion,
) usize {
    var tmp1: [fwcfg.MAX_E820 + 16]MemRegion = undefined;
    var tmp2: [fwcfg.MAX_E820 + 16]MemRegion = undefined;
    var n0: usize = 0;
    for (e820_list) |e| {
        if (e.length == 0 or n0 >= tmp1.len) continue;
        tmp1[n0] = .{ .base = e.base, .length = e.length, .kind = e.kind };
        n0 += 1;
    }
    const n1 = carveOne(tmp1[0..n0], fw_base, fw_end, 2, &tmp2);
    return carveOne(tmp2[0..n1], acpi_base, acpi_end, 3, out);
}
