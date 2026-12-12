//! PCI bus enumeration, recursive Type-1 bridge walking, and 32/64-bit BAR
//! assignment via q35 ECAM (PRD section 4.2 step 7).
const std = @import("std");
const io = @import("io.zig");
const q35 = @import("q35.zig");

const MMIO32_START: u64 = 0xC000_0000;
const MMIO32_LIMIT: u64 = 0xFE00_0000;
const IO_START: u64 = 0xC000;
const IO_LIMIT: u64 = 0xF000;

fn ecamPtr(bus: u8, dev: u8, func: u8, offset: u16) *volatile u32 {
    const addr = q35.ECAM_BASE +
        ((@as(u64, bus) << 20) |
        (@as(u64, dev) << 15) |
        (@as(u64, func) << 12) |
        (offset & 0xFFC));
    return @ptrFromInt(addr);
}

fn ecamPtr16(bus: u8, dev: u8, func: u8, offset: u16) *volatile u16 {
    const addr = q35.ECAM_BASE +
        ((@as(u64, bus) << 20) |
        (@as(u64, dev) << 15) |
        (@as(u64, func) << 12) |
        (offset & 0xFFE));
    return @ptrFromInt(addr);
}

fn alignUp64(v: u64, a: u64) ?u64 {
    if (a == 0 or (a & (a - 1)) != 0) return null;
    const added = std.math.add(u64, v, a - 1) catch return null;
    return added & ~(a - 1);
}

pub const Summary = struct {
    devices: u32 = 0,
    bridges: u32 = 0,
    virtio: u32 = 0,
    bars: u32 = 0,
};

const AllocState = struct {
    mmio_cur: u64,
    io_cur: u64,
    next_bus: u8,
    sum: Summary,
};

fn assignEndpointBars(bus: u8, dev: u8, func: u8, st: *AllocState) void {
    // 16-bit Command access at offset 0x04 so W1C Status bits at 0x06 are never cleared.
    const cmd_ptr = ecamPtr16(bus, dev, func, 0x04);
    const orig_cmd = cmd_ptr.*;
    cmd_ptr.* = orig_cmd & ~@as(u16, 0x03); // disable IO/MEM decode while sizing

    var bar_i: u8 = 0;
    var need_io = false;
    var need_mem = false;
    while (bar_i < 6) {
        const off: u16 = 0x10 + @as(u16, bar_i) * 4;
        const bp = ecamPtr(bus, dev, func, off);
        const orig = bp.*;
        bp.* = 0xFFFF_FFFF;
        const mask = bp.*;
        bp.* = orig;

        if (mask == 0 or mask == 0xFFFF_FFFF) {
            bar_i += 1;
            continue;
        }

        if (orig & 1 != 0) {
            // I/O BAR (16-bit I/O port space)
            const mask16: u16 = @truncate(mask & 0xFFFC);
            const size: u64 = if (mask16 != 0) @as(u16, (~mask16) +% 1) else 0;
            if (size > 0 and size <= 0x1000) {
                if (alignUp64(st.io_cur, size)) |base| {
                    const end = std.math.add(u64, base, size) catch IO_LIMIT + 1;
                    if (end <= IO_LIMIT) {
                        bp.* = @as(u32, @truncate(base)) | 1;
                        st.io_cur = end;
                        need_io = true;
                        st.sum.bars += 1;
                    }
                }
            }
            bar_i += 1;
        } else {
            const is_64 = ((orig >> 1) & 0x3) == 2 and (bar_i + 1 < 6);
            var size64: u64 = 0;
            if (is_64) {
                const bp_hi = ecamPtr(bus, dev, func, off + 4);
                const orig_hi = bp_hi.*;
                bp.* = 0xFFFF_FFFF;
                bp_hi.* = 0xFFFF_FFFF;
                const m_lo = bp.*;
                const m_hi = bp_hi.*;
                bp.* = orig;
                bp_hi.* = orig_hi;
                const mask64 = (@as(u64, m_hi) << 32) | (m_lo & 0xFFFF_FFF0);
                if (mask64 != 0) size64 = (~mask64) +% 1;
            } else {
                size64 = @as(u32, (~(mask & 0xFFFF_FFF0)) +% 1);
            }

            if (size64 > 0 and size64 <= 0x1000_0000) {
                if (alignUp64(st.mmio_cur, @max(size64, 4096))) |base| {
                    const end = std.math.add(u64, base, size64) catch MMIO32_LIMIT + 1;
                    if (end <= MMIO32_LIMIT) {
                        bp.* = @as(u32, @truncate(base)) | (orig & 0xF);
                        if (is_64) ecamPtr(bus, dev, func, off + 4).* = @truncate(base >> 32);
                        st.mmio_cur = end;
                        need_mem = true;
                        st.sum.bars += 1;
                    }
                }
            }
            bar_i += if (is_64) 2 else 1;
        }
    }

    var new_cmd: u16 = orig_cmd | 0x04; // Bus Master
    if (need_io) new_cmd |= 0x01;
    if (need_mem) new_cmd |= 0x02;
    cmd_ptr.* = new_cmd;
}

fn scanBus(bus: u8, st: *AllocState) void {
    for (0..32) |d| {
        const dev: u8 = @intCast(d);
        const id0 = ecamPtr(bus, dev, 0, 0x00).*;
        if (id0 == 0xFFFF_FFFF) continue;
        const hdr0 = (ecamPtr(bus, dev, 0, 0x0C).* >> 16) & 0xFF;
        const max_fn: usize = if (hdr0 & 0x80 != 0) 8 else 1;

        for (0..max_fn) |f| {
            const func: u8 = @intCast(f);
            const id = ecamPtr(bus, dev, func, 0x00).*;
            if (id == 0xFFFF_FFFF) continue;
            const vendor: u16 = @truncate(id);
            const device: u16 = @truncate(id >> 16);
            const hdr_type = (ecamPtr(bus, dev, func, 0x0C).* >> 16) & 0x7F;
            st.sum.devices += 1;
            if (vendor == 0x1AF4) st.sum.virtio += 1;

            if (hdr_type == 1) {
                // PCI-to-PCI bridge (e.g. q35 PCIe root ports 00:1c.x): assign bus numbers & windows.
                if (st.next_bus == 0) continue; // exhausted 255 buses
                const sec_bus = st.next_bus;
                st.next_bus +%= 1;
                st.sum.bridges += 1;

                const bus_reg = ecamPtr(bus, dev, func, 0x18);
                bus_reg.* = (bus_reg.* & 0xFF00_0000) |
                    @as(u32, bus) |
                    (@as(u32, sec_bus) << 8) |
                    (@as(u32, 0xFF) << 16);

                const io_lo = alignUp64(st.io_cur, 0x1000) orelse IO_LIMIT;
                const mmio_lo = alignUp64(st.mmio_cur, 0x10_0000) orelse MMIO32_LIMIT;
                st.io_cur = io_lo;
                st.mmio_cur = mmio_lo;

                scanBus(sec_bus, st);

                const sub_bus: u8 = if (st.next_bus == 0) 0xFF else st.next_bus - 1;
                bus_reg.* = (bus_reg.* & 0xFF00_0000) |
                    @as(u32, bus) |
                    (@as(u32, sec_bus) << 8) |
                    (@as(u32, sub_bus) << 16);

                var br_cmd: u16 = ecamPtr16(bus, dev, func, 0x04).* | 0x04;
                if (st.io_cur > io_lo) {
                    const io_hi = (alignUp64(st.io_cur, 0x1000) orelse st.io_cur) - 1;
                    st.io_cur = io_hi + 1;
                    const io_reg = ecamPtr(bus, dev, func, 0x1C);
                    io_reg.* = (io_reg.* & 0xFFFF_0000) | ((@as(u32, @truncate(io_lo >> 8)) & 0xF0)) | ((@as(u32, @truncate(io_hi >> 8)) & 0xF0) << 8);
                    ecamPtr(bus, dev, func, 0x30).* = 0;
                    br_cmd |= 0x01;
                } else {
                    const io_reg = ecamPtr(bus, dev, func, 0x1C);
                    io_reg.* = (io_reg.* & 0xFFFF_0000) | 0x00F0; // base > limit -> disabled
                }
                if (st.mmio_cur > mmio_lo) {
                    const mmio_hi = (alignUp64(st.mmio_cur, 0x10_0000) orelse st.mmio_cur) - 1;
                    st.mmio_cur = mmio_hi + 1;
                    ecamPtr(bus, dev, func, 0x20).* = ((@as(u32, @truncate(mmio_lo >> 16)) & 0xFFF0)) | ((@as(u32, @truncate(mmio_hi >> 16)) & 0xFFF0) << 16);
                    br_cmd |= 0x02;
                } else {
                    ecamPtr(bus, dev, func, 0x20).* = 0x0000_FFF0; // disabled
                }
                ecamPtr(bus, dev, func, 0x24).* = 0x0000_FFF0; // prefetchable window disabled
                ecamPtr16(bus, dev, func, 0x04).* = br_cmd;
                continue;
            }

            if (hdr_type != 0 or (bus == 0 and ((dev == 0 and func == 0) or (dev == 31 and func == 0)))) continue;
            assignEndpointBars(bus, dev, func, st);

            if (vendor == 0x1AF4) {
                io.write("fw-pci: virtio ");
                io.hex(device);
                io.write(" at ");
                io.dec(bus);
                io.write(":");
                io.dec(dev);
                io.write(".");
                io.dec(func);
                io.write("\n");
            }
        }
    }
}

/// Enumerate all PCI buses starting at bus 0, respecting `low_ram_top` and ECAM bounds.
pub fn enumerate(low_ram_top: u64) Summary {
    const ecam_end = q35.ECAM_BASE + 256 * 1024 * 1024;
    const mmio_start = @max(@max(MMIO32_START, low_ram_top), ecam_end);
    var st: AllocState = .{
        .mmio_cur = alignUp64(mmio_start, 0x10_0000) orelse MMIO32_LIMIT,
        .io_cur = IO_START,
        .next_bus = 1,
        .sum = .{},
    };

    scanBus(0, &st);

    io.write("fw-pci: ");
    io.dec(st.sum.devices);
    io.write(" devices, ");
    io.dec(st.sum.bridges);
    io.write(" bridges, ");
    io.dec(st.sum.bars);
    io.write(" BARs assigned, ");
    io.dec(st.sum.virtio);
    io.write(" virtio\n");
    return st.sum;
}
