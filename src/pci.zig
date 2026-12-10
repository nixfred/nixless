//! Kernel PCIe ECAM configuration access, device discovery, BAR decoding, and MSI-X setup
//! (PRD section 7). Uses ACPI MCFG ECAM base (fallback 0xB0000000 on q35) and maps
//! high 64-bit BARs uncached via `vmm.mapMmio` so OVMF, SeaBIOS, and Nixless BIOS all work.
const acpi = @import("acpi.zig");
const serial = @import("serial.zig");
const vmm = @import("vmm.zig");

pub const VIRTIO_VENDOR: u16 = 0x1AF4;
pub const VIRTIO_NET_TRANSITIONAL: u16 = 0x1000;
pub const VIRTIO_NET_MODERN: u16 = 0x1041;
pub const VIRTIO_BLK_TRANSITIONAL: u16 = 0x1001;
pub const VIRTIO_BLK_MODERN: u16 = 0x1042;

pub const CAP_ID_VENDOR: u8 = 0x09;
pub const CAP_ID_MSIX: u8 = 0x11;

var ecam_base: u64 = 0xB000_0000;
var max_bus: u8 = 31;

pub const Device = struct {
    bus: u8,
    dev: u8,
    func: u8,
    vendor: u16,
    device: u16,
};

pub const Bar = struct {
    addr: u64,
    is_io: bool,
    is_64: bool,
};

pub fn init(info: *const acpi.Info) void {
    if (info.mcfg_base != 0) {
        ecam_base = info.mcfg_base;
        max_bus = @min(info.mcfg_bus_end, 31);
    } else {
        ecam_base = 0xB000_0000;
        max_bus = 31;
    }
    const ecam_len = (@as(u64, max_bus) + 1) << 20;
    vmm.mapMmio(ecam_base, ecam_len);
}

inline fn cfgAddr(bus: u8, dev: u8, func: u8, off: u16) u64 {
    return ecam_base +
        ((@as(u64, bus) << 20) |
        (@as(u64, dev) << 15) |
        (@as(u64, func) << 12) |
        (off & 0xFFF));
}

pub fn read32(d: Device, off: u16) u32 {
    return @as(*const volatile u32, @ptrFromInt(cfgAddr(d.bus, d.dev, d.func, off & 0xFFC))).*;
}

pub fn write32(d: Device, off: u16, val: u32) void {
    @as(*volatile u32, @ptrFromInt(cfgAddr(d.bus, d.dev, d.func, off & 0xFFC))).* = val;
}

pub fn read16(d: Device, off: u16) u16 {
    const v = read32(d, off & 0xFFC);
    const shift: u5 = @intCast((off & 2) * 8);
    return @truncate(v >> shift);
}

pub fn write16(d: Device, off: u16, val: u16) void {
    const aligned = off & 0xFFC;
    const shift: u5 = @intCast((off & 2) * 8);
    const mask: u32 = @as(u32, 0xFFFF) << shift;
    const cur = read32(d, aligned);
    write32(d, aligned, (cur & ~mask) | (@as(u32, val) << shift));
}

pub fn read8(d: Device, off: u16) u8 {
    const v = read32(d, off & 0xFFC);
    const shift: u5 = @intCast((off & 3) * 8);
    return @truncate(v >> shift);
}

pub fn enableBusMasterAndMem(d: Device) void {
    const cmd = read16(d, 0x04);
    write16(d, 0x04, (cmd | 0x06) & ~@as(u16, 0x0400)); // MEM + Bus Master
}

/// Decode BAR `idx` (0..5) and ensure MMIO BARs (including >4 GiB 64-bit BARs) are mapped uncached.
pub fn readBar(d: Device, idx: u8, map_len: u64) ?Bar {
    if (idx >= 6) return null;
    const off: u16 = 0x10 + @as(u16, idx) * 4;
    const lo = read32(d, off);
    if (lo == 0 or lo == 0xFFFF_FFFF) return null;
    if ((lo & 1) != 0) {
        return .{ .addr = lo & 0xFFFF_FFFC, .is_io = true, .is_64 = false };
    }
    const is_64 = ((lo >> 1) & 3) == 2;
    var addr: u64 = lo & 0xFFFF_FFF0;
    if (is_64) {
        if (idx + 1 >= 6) return null;
        const hi = read32(d, off + 4);
        addr |= @as(u64, hi) << 32;
    }
    if (addr == 0) return null;
    vmm.mapMmio(addr, @max(map_len, 4096));
    return .{ .addr = addr, .is_io = false, .is_64 = is_64 };
}

fn findVirtio(modern_id: u16, transitional_id: u16) ?Device {
    var bus: u16 = 0;
    while (bus <= max_bus) : (bus += 1) {
        const b: u8 = @intCast(bus);
        for (0..32) |dev_i| {
            const dev: u8 = @intCast(dev_i);
            const probe: Device = .{ .bus = b, .dev = dev, .func = 0, .vendor = 0, .device = 0 };
            const id0 = read32(probe, 0x00);
            if (id0 == 0xFFFF_FFFF) continue;
            const hdr0 = read8(probe, 0x0E);
            const max_fn: usize = if ((hdr0 & 0x80) != 0) 8 else 1;
            for (0..max_fn) |fn_i| {
                const f: u8 = @intCast(fn_i);
                const cand: Device = .{ .bus = b, .dev = dev, .func = f, .vendor = 0, .device = 0 };
                const id = read32(cand, 0x00);
                if (id == 0xFFFF_FFFF) continue;
                const vendor: u16 = @truncate(id);
                const device: u16 = @truncate(id >> 16);
                if (vendor == VIRTIO_VENDOR and (device == modern_id or device == transitional_id)) {
                    return .{ .bus = b, .dev = dev, .func = f, .vendor = vendor, .device = device };
                }
            }
        }
    }
    return null;
}

/// Find the first VirtIO 1.x network device (`0x1041` modern or `0x1000` transitional with modern caps).
pub fn findVirtioNet() ?Device {
    return findVirtio(VIRTIO_NET_MODERN, VIRTIO_NET_TRANSITIONAL);
}

/// Find the first VirtIO 1.x block device (`0x1042` modern or `0x1001` transitional with modern caps).
pub fn findVirtioBlk() ?Device {
    return findVirtio(VIRTIO_BLK_MODERN, VIRTIO_BLK_TRANSITIONAL);
}

/// Program MSI-X entries `0..count-1` to deliver `vector` to LAPIC `dest_apic_id` and enable MSI-X.
pub fn setupMsix(d: Device, vector: u8, dest_apic_id: u32, count: u16) bool {
    const status = read16(d, 0x06);
    if ((status & 0x10) == 0) return false; // no capability list
    var cap = read8(d, 0x34) & 0xFC;
    var guard: usize = 0;
    while (cap >= 0x34 and guard < 64) : (guard += 1) {
        const cap_id = read8(d, cap);
        const next = read8(d, cap + 1) & 0xFC;
        if (cap_id == CAP_ID_MSIX) {
            const msg_ctrl = read16(d, cap + 2);
            const table_size: u16 = (msg_ctrl & 0x07FF) + 1;
            if (count == 0 or count > table_size) return false;
            const tbl_info = read32(d, cap + 4);
            const bir: u8 = @truncate(tbl_info & 0x7);
            const tbl_off: u64 = tbl_info & 0xFFFF_FFF8;
            const bar = readBar(d, bir, tbl_off + @as(u64, table_size) * 16) orelse return false;
            if (bar.is_io) return false;

            // Enable MSI-X with Function Mask set while programming entries.
            write16(d, cap + 2, msg_ctrl | 0xC000);
            // Disable legacy INTx.
            write16(d, 0x04, read16(d, 0x04) | 0x0400);

            const msg_addr: u32 = 0xFEE0_0000 | ((dest_apic_id & 0xFF) << 12);
            const msg_data: u32 = @as(u32, vector); // Fixed delivery, edge-triggered
            for (0..count) |i| {
                const ent = bar.addr + tbl_off + @as(u64, @intCast(i)) * 16;
                @as(*volatile u32, @ptrFromInt(ent + 0)).* = msg_addr;
                @as(*volatile u32, @ptrFromInt(ent + 4)).* = 0;
                @as(*volatile u32, @ptrFromInt(ent + 8)).* = msg_data;
                @as(*volatile u32, @ptrFromInt(ent + 12)).* = 0; // unmasked
            }
            // Clear Function Mask (keep MSI-X Enable bit 15 set).
            write16(d, cap + 2, (msg_ctrl | 0x8000) & ~@as(u16, 0x4000));
            return true;
        }
        cap = next;
    }
    return false;
}

pub fn printDevice(tag: []const u8, d: Device) void {
    serial.write(tag);
    serial.dec(d.bus);
    serial.write(":");
    serial.dec(d.dev);
    serial.write(".");
    serial.dec(d.func);
    serial.write(" vendor ");
    serial.hex(d.vendor);
    serial.write(" device ");
    serial.hex(d.device);
    serial.write("\n");
}
