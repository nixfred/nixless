//! Nixless firmware main entry (PRD section 4.2 steps 5-11, M5).
//! Replaces SeaBIOS, OVMF, and GRUB on QEMU q35: initializes the q35 chipset,
//! enumerates PCI and assigns BARs, reads e820 / ACPI / kernel / model via fw_cfg DMA,
//! constructs a Multiboot2-format info block, and jumps directly to kernel _start64.
const std = @import("std");
const build_options = @import("build_options");
const elf = @import("elf.zig");
const fwcfg = @import("fwcfg.zig");
const io = @import("io.zig");
const mb2_build = @import("mb2_build.zig");
const pci = @import("pci.zig");
const q35 = @import("q35.zig");

const MB2_INFO_PA: u64 = 0x0009_0000;
const ACPI_POOL_SIZE: u64 = 2 * 1024 * 1024;
const FW_PD_EXTRA_BASE: u64 = 0x0008_0000; // up to 12 PDs = +12 GiB extra identity map above 4 GiB

fn hasPdpe1Gb() bool {
    var eax: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [a] "={eax}" (eax),
        : [leaf] "{eax}" (@as(u32, 0x8000_0000)),
        : .{ .ebx = true, .ecx = true, .edx = true });
    if (eax < 0x8000_0001) return false;
    asm volatile ("cpuid"
        : [d] "={edx}" (edx),
        : [leaf] "{eax}" (@as(u32, 0x8000_0001)),
        : .{ .eax = true, .ebx = true, .ecx = true });
    return (edx & (1 << 26)) != 0;
}

/// Extend the temporary identity map at 0x10000 above 4 GiB when RAM > 4 GiB,
/// so the firmware can DMA large models directly above 4 GiB (PRD 4.2 step 9).
/// Returns the highest physical address covered by the firmware page tables.
fn mapRamAbove4G(top_ram: u64) u64 {
    if (top_ram <= 0x1_0000_0000) return 0x1_0000_0000;
    const pdpt: [*]u64 = @ptrFromInt(0x0001_1000);
    if (hasPdpe1Gb()) {
        const max_gb = @min((top_ram + 0x3FFF_FFFF) >> 30, 512);
        var gb: u64 = 4;
        while (gb < max_gb) : (gb += 1) {
            pdpt[@intCast(gb)] = (gb << 30) | 0x83; // P | RW | PS (1 GiB page)
        }
        asm volatile ("mov %[cr3], %%cr3"
            :
            : [cr3] "r" (@as(u64, 0x0001_0000)),
            : .{ .memory = true });
        return @as(u64, max_gb) << 30;
    }
    const max_gb: u64 = @min((top_ram + 0x3FFF_FFFF) >> 30, 16);
    var gb: u64 = 4;
    while (gb < max_gb) : (gb += 1) {
        const pd_pa = FW_PD_EXTRA_BASE + (gb - 4) * 4096;
        const pd: [*]u64 = @ptrFromInt(pd_pa);
        for (0..512) |i| {
            const pa = (gb << 30) | (@as(u64, @intCast(i)) << 21);
            pd[i] = pa | 0x83; // P | RW | PS (2 MiB page)
        }
        pdpt[@intCast(gb)] = pd_pa | 0x03;
    }
    asm volatile ("mov %[cr3], %%cr3"
        :
        : [cr3] "r" (@as(u64, 0x0001_0000)),
        : .{ .memory = true });
    return max_gb << 30;
}

fn findLowRamTop() u64 {
    var top: u64 = 0;
    for (fwcfg.e820[0..fwcfg.e820_count]) |e| {
        if (e.kind == 1 and e.base < 0x1_0000_0000) {
            const r_end = std.math.add(u64, e.base, e.length) catch continue;
            const end = @min(r_end, 0x1_0000_0000);
            if (end > top) top = end;
        }
    }
    return top & ~@as(u64, 0xFFFFF); // 1 MiB aligned
}

fn findTopRam() u64 {
    var top: u64 = 0;
    for (fwcfg.e820[0..fwcfg.e820_count]) |e| {
        if (e.kind == 1) {
            const end = std.math.add(u64, e.base, e.length) catch continue;
            if (end > top) top = end;
        }
    }
    return top;
}

/// Choose a physical address for a `size`-byte model: prefer RAM above 4 GiB when
/// present, mapped, and large enough, else place below 4 GiB inside a type-1 e820 RAM region
/// above `min_low` and below `acpi_base`.
fn placeModel(size: u64, min_low: u64, acpi_base: u64, mapped_top: u64) ?u64 {
    const aligned_sz = (std.math.add(u64, size, 4095) catch return null) & ~@as(u64, 4095);
    // Pass 1: prefer RAM >= 4 GiB so multi-GiB models never compete with low memory.
    for (fwcfg.e820[0..fwcfg.e820_count]) |e| {
        if (e.kind == 1 and e.base >= 0x1_0000_0000) {
            const start = (std.math.add(u64, e.base, 4095) catch continue) & ~@as(u64, 4095);
            const end = std.math.add(u64, e.base, e.length) catch continue;
            const need_end = std.math.add(u64, start, aligned_sz) catch continue;
            if (need_end <= end and need_end <= mapped_top) return start;
        }
    }
    // Pass 2: below 4 GiB, inside a usable type-1 e820 entry between min_low and acpi_base.
    for (fwcfg.e820[0..fwcfg.e820_count]) |e| {
        if (e.kind != 1 or e.base >= acpi_base) continue;
        const r_end = @min(std.math.add(u64, e.base, e.length) catch continue, acpi_base);
        const lo = @max(e.base, min_low);
        const start = (std.math.add(u64, lo, 0x1F_FFFF) catch continue) & ~@as(u64, 0x1F_FFFF); // 2 MiB aligned
        const need_end = std.math.add(u64, start, aligned_sz) catch continue;
        if (need_end <= r_end) return start;
    }
    return null;
}

fn panicImpl(msg: []const u8, _: ?usize) noreturn {
    io.fatal("E_FW_PANIC", msg);
}
pub const panic = std.debug.FullPanic(panicImpl);

export fn fw_main() callconv(.c) noreturn {
    io.serialInit();
    io.write("nixless-fw " ++ build_options.version ++ " " ++ build_options.git_hash ++ "\n");

    // Step 6: q35 chipset init, then Step 8a: fw_cfg + e820 RAM map (so PCI knows low RAM top).
    q35.init();
    fwcfg.init();
    fwcfg.loadE820();

    const low_top = findLowRamTop();
    const top_ram = findTopRam();
    if (low_top < 32 * 1024 * 1024) io.fatal("E_NO_E820", "less than 32 MiB usable low RAM");
    const mapped_top = mapRamAbove4G(top_ram);

    // Step 7: PCI enumeration (including Type-1 bridges) & BAR assignment above low RAM and ECAM.
    _ = pci.enumerate(low_top);

    io.write("fw-mem: low top ");
    io.hex(low_top);
    io.write(", ram top ");
    io.hex(top_ram);
    io.write("\n");

    const acpi_pool = low_top - ACPI_POOL_SIZE;
    const acpi_res = fwcfg.loadAcpi(acpi_pool, ACPI_POOL_SIZE);
    io.write("fw-acpi: rsdp at ");
    io.hex(acpi_res.rsdp_pa);
    io.write(", tables ");
    io.hex(acpi_res.high_base);
    io.write("..");
    io.hex(acpi_res.high_end);
    io.write("\n");

    // Step 9a: Load kernel ELF64 from fw_cfg (`opt/nixless/kernel`).
    const kf = fwcfg.findFile("opt/nixless/kernel") orelse io.fatal("E_NO_KERNEL", "opt/nixless/kernel missing from fw_cfg");
    if (kf.size == 0 or kf.size > 16 * 1024 * 1024) io.fatal("E_BAD_KERNEL", "kernel ELF size out of range");
    const elf_tmp_pa = acpi_pool - ((@as(u64, kf.size) + 0x1F_FFFF) & ~@as(u64, 0x1F_FFFF));
    if (elf_tmp_pa < 0x0040_0000) io.fatal("E_OOM", "not enough low RAM to stage kernel ELF");
    if (!fwcfg.dmaRead(kf.select, elf_tmp_pa, kf.size)) io.fatal("E_BAD_KERNEL", "kernel ELF DMA failed");

    const elf_bytes: []const u8 = @as([*]const u8, @ptrFromInt(elf_tmp_pa))[0..kf.size];
    const loaded = elf.loadIntoMemory(elf_bytes, elf_tmp_pa) catch io.fatal("E_BAD_KERNEL", "invalid kernel ELF64 or missing NIXLESS entry64 note");
    io.write("fw-elf: loaded ");
    io.hex(loaded.min_addr);
    io.write("..");
    io.hex(loaded.max_addr);
    io.write(", entry64 ");
    io.hex(loaded.entry64);
    io.write("\n");

    // Step 9b: DMA model GGUF from fw_cfg (`opt/nixless/model`) if attached.
    var mod_start: u64 = 0;
    var mod_end: u64 = 0;
    if (fwcfg.findFile("opt/nixless/model")) |mf| {
        const min_low = @max(loaded.max_addr + 0x0020_0000, 0x0040_0000);
        const pa = placeModel(mf.size, min_low, acpi_pool, mapped_top) orelse io.fatal("E_OOM", "not enough RAM for opt/nixless/model");
        io.write("fw-model: DMA ");
        io.dec(mf.size);
        io.write(" bytes to ");
        io.hex(pa);
        io.write("...\n");
        if (!fwcfg.dmaRead(mf.select, pa, mf.size)) io.fatal("E_BAD_MODEL", "model DMA failed");
        mod_start = pa;
        mod_end = pa + mf.size;
    }

    // Step 10: Build Multiboot2-format handoff structure at MB2_INFO_PA and jump to _start64.
    // Reserve firmware low RAM (PTs 0x10000, firmware 0x20000..0x7C000, extra PDs 0x80000, MB2 0x90000..0x94000).
    var regions: [fwcfg.MAX_E820 + 16]mb2_build.MemRegion = undefined;
    const n_regions = mb2_build.buildRegions(fwcfg.e820[0..fwcfg.e820_count], 0x0001_0000, MB2_INFO_PA + 16384, acpi_res.high_base, acpi_res.high_end, &regions);

    const mb2_buf: []u8 = @as([*]u8, @ptrFromInt(MB2_INFO_PA))[0..16384];
    var b = mb2_build.Builder.init(mb2_buf);
    var cmdline_buf: [512]u8 = undefined;
    const prefix = "boot=nixless-fw";
    @memcpy(cmdline_buf[0..prefix.len], prefix);
    var cmdline_len: usize = prefix.len;
    if (fwcfg.findFile("opt/nixless/cmdline")) |cf| {
        const take: usize = @min(@as(usize, cf.size), cmdline_buf.len - cmdline_len - 1);
        if (take > 0) {
            cmdline_buf[cmdline_len] = ' ';
            if (fwcfg.dmaRead(cf.select, @intFromPtr(&cmdline_buf[cmdline_len + 1]), @intCast(take))) {
                var end = cmdline_len + 1 + take;
                while (end > cmdline_len + 1 and (cmdline_buf[end - 1] == '\n' or cmdline_buf[end - 1] == '\r' or cmdline_buf[end - 1] == 0)) : (end -= 1) {}
                cmdline_len = end;
            }
        }
    }
    b.addCmdline(cmdline_buf[0..cmdline_len]);
    b.addMmap(regions[0..n_regions]);
    const rsdp_slice: []const u8 = @as([*]const u8, @ptrFromInt(acpi_res.rsdp_pa))[0..acpi_res.rsdp_size];
    b.addAcpiRsdp(rsdp_slice);
    if (mod_end > mod_start) b.addModule(mod_start, mod_end, "model");
    const mb2_len = b.finish();

    io.write("fw-handoff: mb2 info ");
    io.dec(mb2_len);
    io.write(" bytes at ");
    io.hex(MB2_INFO_PA);
    io.write(" -> kernel\n");

    const entry_fn: *const fn (u64) callconv(.c) noreturn = @ptrFromInt(loaded.entry64);
    entry_fn(MB2_INFO_PA);
}
