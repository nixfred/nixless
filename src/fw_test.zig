//! Host-side unit tests for Nixless firmware modules: ELF64 + NIXLESS note parser
//! and Multiboot2-format handoff builder + e820 ACPI carve-out (PRD 14.2).
const std = @import("std");
const fw = @import("fw_pkg");
const fw_elf = fw.elf;
const fw_mb2 = fw.mb2_build;
const fw_cfg = fw.fwcfg;
const mb2 = @import("mb2.zig");

test "mb2 builder produces a stream that kernel mb2.parse decodes cleanly (32-bit and 64-bit modules)" {
    var buf: [4096]u8 align(8) = undefined;
    const e820 = [_]fw_cfg.E820Entry{
        .{ .base = 0, .length = 0x2000_0000, .kind = 1 },
        .{ .base = 0x1_0000_0000, .length = 0x1_0000_0000, .kind = 1 },
    };
    var regions: [12]fw_mb2.MemRegion = undefined;
    const n_reg = fw_mb2.buildRegions(&e820, 0x10000, 0x94000, 0x1FE0_0000, 0x1FE2_0000, &regions);
    try std.testing.expectEqual(@as(usize, 6), n_reg);
    try std.testing.expectEqual(@as(u32, 1), regions[0].kind);
    try std.testing.expectEqual(@as(u64, 0x10000), regions[0].length);
    try std.testing.expectEqual(@as(u32, 2), regions[1].kind); // firmware + PTs + MB2 reserved
    try std.testing.expectEqual(@as(u64, 0x84000), regions[1].length);
    try std.testing.expectEqual(@as(u32, 1), regions[2].kind);
    try std.testing.expectEqual(@as(u32, 3), regions[3].kind); // ACPI reclaimable
    try std.testing.expectEqual(@as(u64, 0x20000), regions[3].length);
    try std.testing.expectEqual(@as(u32, 1), regions[4].kind);
    try std.testing.expectEqual(@as(u64, 0x1_0000_0000), regions[5].base);

    var b = fw_mb2.Builder.init(&buf);
    b.addCmdline("boot=nixless-fw");
    b.addMmap(regions[0..n_reg]);
    const fake_rsdp = "RSD PTR \x00\x00\x00\x00\x00\x00\x00\x02" ++ [_]u8{0} ** 20;
    b.addAcpiRsdp(fake_rsdp);
    b.addModule(0x1_0000_0000, 0x1_2600_0000, "model");
    const total = b.finish();
    try std.testing.expect(total > 64 and total < buf.len);

    const parsed = mb2.parse(@intFromPtr(&buf));
    try std.testing.expectEqualStrings("boot=nixless-fw", parsed.cmdline);
    try std.testing.expectEqual(@as(usize, 6), parsed.mmap.len);
    try std.testing.expect(parsed.rsdp != null);
    try std.testing.expectEqual(@as(usize, 1), parsed.module_count);
    try std.testing.expectEqual(@as(u64, 0x1_0000_0000), parsed.modules[0].start);
    try std.testing.expectEqual(@as(u64, 0x1_2600_0000), parsed.modules[0].end);
    try std.testing.expectEqualStrings("model", parsed.modules[0].cmdline);
}

test "firmware ELF64 parser rejects bad magic and truncated files" {
    try std.testing.expectError(error.Truncated, fw_elf.parseEntry64("ELF", 0x1000_0000));
    var bad = [_]u8{0} ** 128;
    try std.testing.expectError(error.BadMagic, fw_elf.parseEntry64(&bad, 0x1000_0000));
    @memcpy(bad[0..4], "\x7fELF");
    try std.testing.expectError(error.BadFormat, fw_elf.parseEntry64(&bad, 0x1000_0000));
}
