//! Multiboot2 boot information (spec section 3.6). Both boot paths hand the
//! kernel this structure, so the kernel never knows which path it came from.
const serial = @import("serial.zig");

const Tag = extern struct { kind: u32, size: u32 };

const TAG_END = 0;
const TAG_CMDLINE = 1;
const TAG_MODULE = 3;
const TAG_MMAP = 6;
const TAG_ACPI_OLD = 14;
const TAG_ACPI_NEW = 15;
/// Nixless 64-bit module tag (path B): allows models placed above 4 GiB.
pub const TAG_MODULE64: u32 = 0x58494E01;

pub const MemType = enum(u32) { available = 1, reserved = 2, acpi_reclaimable = 3, nvs = 4, bad = 5, _ };

pub const MemRegion = extern struct { base: u64, length: u64, kind: u32, reserved: u32 };

pub const MAX_MODULES = 4;

/// A boot module (`module2` in grub.cfg): the model file on the GRUB path.
pub const Module = struct { start: u64, end: u64, cmdline: []const u8 };

pub const Info = struct {
    base: usize,
    mmap: []align(1) const MemRegion = &.{},
    rsdp: ?usize = null, // physical address of the RSDP copy inside the info
    cmdline: []const u8 = &.{},
    modules: [MAX_MODULES]Module = undefined,
    module_count: usize = 0,
};

fn tagData(t: *const Tag) usize {
    return @intFromPtr(t) + @sizeOf(Tag);
}

/// Walk the tag list. `addr` is the physical address GRUB or Nixless firmware passed.
pub fn parse(addr: usize) Info {
    var info: Info = .{ .base = addr };
    const total = @as(*const u32, @ptrFromInt(addr)).*;
    if (total < 8) return info;
    const end = addr + total;
    var p = addr + 8;
    while (p + @sizeOf(Tag) <= end) {
        const t: *const Tag = @ptrFromInt(p);
        if (t.kind == TAG_END) break;
        if (t.size < @sizeOf(Tag)) break;
        const tag_end = p + t.size;
        if (tag_end > end) break;
        switch (t.kind) {
            TAG_MMAP => if (t.size >= @sizeOf(Tag) + 8) {
                const entry_size = @as(*const u32, @ptrFromInt(tagData(t))).*;
                if (entry_size == @sizeOf(MemRegion)) {
                    const first = tagData(t) + 8;
                    const n = (t.size - @sizeOf(Tag) - 8) / entry_size;
                    info.mmap = @as([*]align(1) const MemRegion, @ptrFromInt(first))[0..n];
                }
            },
            TAG_ACPI_OLD, TAG_ACPI_NEW => if (t.size >= @sizeOf(Tag) + 20) {
                info.rsdp = tagData(t);
            },
            TAG_MODULE => if (info.module_count < MAX_MODULES and t.size >= @sizeOf(Tag) + 8) {
                const hdr: [*]align(1) const u32 = @ptrFromInt(tagData(t));
                const s: [*]const u8 = @ptrFromInt(tagData(t) + 8);
                const max_s = t.size - @sizeOf(Tag) - 8;
                var n: usize = 0;
                while (n < max_s and s[n] != 0) n += 1;
                info.modules[info.module_count] = .{ .start = hdr[0], .end = hdr[1], .cmdline = s[0..n] };
                info.module_count += 1;
            },
            TAG_MODULE64 => if (info.module_count < MAX_MODULES and t.size >= @sizeOf(Tag) + 16) {
                const hdr: [*]align(1) const u64 = @ptrFromInt(tagData(t));
                const s: [*]const u8 = @ptrFromInt(tagData(t) + 16);
                const max_s = t.size - @sizeOf(Tag) - 16;
                var n: usize = 0;
                while (n < max_s and s[n] != 0) n += 1;
                info.modules[info.module_count] = .{ .start = hdr[0], .end = hdr[1], .cmdline = s[0..n] };
                info.module_count += 1;
            },
            TAG_CMDLINE => {
                const s: [*]const u8 = @ptrFromInt(tagData(t));
                const max_s = t.size - @sizeOf(Tag);
                var n: usize = 0;
                while (n < max_s and s[n] != 0) n += 1;
                info.cmdline = s[0..n];
            },
            else => {},
        }
        const step = (@as(usize, t.size) + 7) & ~@as(usize, 7);
        if (step == 0 or step > end - p) break;
        p += step;
    }
    return info;
}

pub fn printMemory(info: Info) void {
    var usable: u64 = 0;
    var regions: u64 = 0;
    var top: u64 = 0;
    for (info.mmap) |r| {
        if (r.kind == @intFromEnum(MemType.available)) {
            usable += r.length;
            regions += 1;
            if (r.base + r.length > top) top = r.base + r.length;
        }
    }
    serial.write("mem: usable ");
    serial.dec(usable >> 20);
    serial.write(" MiB in ");
    serial.dec(regions);
    serial.write(" regions, top ");
    serial.hex(top);
    serial.write("\n");
    if (info.rsdp) |a| {
        serial.write("acpi: rsdp tag at ");
        serial.hex(a);
        serial.write("\n");
    } else serial.write("acpi: no rsdp tag\n");
}
