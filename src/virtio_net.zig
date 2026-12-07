//! Modern VirtIO 1.2 PCI network driver (OASIS VIRTIO 1.2 sections 4.1 and 5.1, PRD section 7).
//! Binds to VirtIO 1.x modern (`0x1041`) and transitional (`0x1000`) PCI devices via their
//! VirtIO PCI capabilities (never legacy I/O BAR0). Uses one split RX/TX virtqueue pair,
//! zero offloads (12-byte virtio_net_hdr_v1), and MSI-X RX interrupts to wake the BSP from HLT.
const std = @import("std");
const cpu = @import("cpu.zig");
const lapic = @import("lapic.zig");
const pci = @import("pci.zig");
const pmm = @import("pmm.zig");
const serial = @import("serial.zig");

const CAP_COMMON: u8 = 1;
const CAP_NOTIFY: u8 = 2;
const CAP_ISR: u8 = 3;
const CAP_DEVICE: u8 = 4;

const STATUS_ACK: u8 = 1;
const STATUS_DRIVER: u8 = 2;
const STATUS_DRIVER_OK: u8 = 4;
const STATUS_FEATURES_OK: u8 = 8;

const VIRTIO_NET_F_MAC: u32 = 1 << 5;
const VIRTIO_NET_F_STATUS: u32 = 1 << 16;
const VIRTIO_F_VERSION_1_HI: u32 = 1 << 0; // feature bit 32

const VRING_DESC_F_WRITE: u16 = 2;
const VRING_AVAIL_F_NO_INTERRUPT: u16 = 1;
const NO_VECTOR: u16 = 0xFFFF;

const MAX_QSIZE: usize = 64;
const BUF_STRIDE: usize = 2048;
pub const NET_HDR_LEN: usize = 12;
pub const MAX_FRAME: usize = 1518;

const CommonCfg = extern struct {
    device_feature_select: u32,
    device_feature: u32,
    driver_feature_select: u32,
    driver_feature: u32,
    msix_config: u16,
    num_queues: u16,
    device_status: u8,
    config_generation: u8,
    queue_select: u16,
    queue_size: u16,
    queue_msix_vector: u16,
    queue_enable: u16,
    queue_notify_off: u16,
    queue_desc: u64,
    queue_driver: u64,
    queue_device: u64,
};

const VringDesc = extern struct {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
};

const VringUsedElem = extern struct {
    id: u32,
    len: u32,
};

const Queue = struct {
    size: u16 = 0,
    desc: [*]volatile VringDesc = undefined,
    avail_flags: *volatile u16 = undefined,
    avail_idx: *volatile u16 = undefined,
    avail_ring: [*]volatile u16 = undefined,
    used_flags: *volatile u16 = undefined,
    used_idx: *volatile u16 = undefined,
    used_ring: [*]volatile VringUsedElem = undefined,
    buf_base: u64 = 0,
    notify: *volatile u16 = undefined,
    last_used: u16 = 0,
    avail_shadow: u16 = 0,
};

pub var ready: bool = false;
pub var msix_enabled: bool = false;
pub var mac_addr: [6]u8 = [_]u8{0} ** 6;
pub var rx_packets: u64 = 0;
pub var tx_packets: u64 = 0;
pub var rx_bytes: u64 = 0;
pub var tx_bytes: u64 = 0;

var common: *volatile CommonCfg = undefined;
var isr_status: ?*volatile u8 = null;
var dev_cfg_addr: u64 = 0;
var notify_base: u64 = 0;
var notify_mult: u32 = 0;
var rxq: Queue = .{};
var txq: Queue = .{};

// Simple stack of free TX descriptor IDs + in-flight bitmask to prevent double-free.
var tx_free: [MAX_QSIZE]u16 = undefined;
var tx_free_count: usize = 0;
var tx_in_use: u64 = 0;

inline fn fence() void {
    asm volatile ("mfence" ::: .{ .memory = true });
}

fn findCap(d: pci.Device, want_type: u8) ?struct { addr: u64, notify_mult: u32 } {
    const status = pci.read16(d, 0x06);
    if ((status & 0x10) == 0) return null;
    var cap = pci.read8(d, 0x34) & 0xFC;
    var guard: usize = 0;
    while (cap >= 0x34 and guard < 64) : (guard += 1) {
        const cap_id = pci.read8(d, cap);
        const next = pci.read8(d, cap + 1) & 0xFC;
        const cap_len = pci.read8(d, cap + 2);
        if (cap_id == pci.CAP_ID_VENDOR and cap_len >= 16) {
            const cfg_type = pci.read8(d, cap + 3);
            if (cfg_type == want_type) {
                const bar_idx = pci.read8(d, cap + 4);
                const off: u64 = pci.read32(d, cap + 8);
                const len: u64 = pci.read32(d, cap + 12);
                if (pci.readBar(d, bar_idx, off + len)) |bar| {
                    if (!bar.is_io) {
                        const mult: u32 = if (want_type == CAP_NOTIFY and cap_len >= 20) pci.read32(d, cap + 16) else 0;
                        return .{ .addr = bar.addr + off, .notify_mult = mult };
                    }
                }
            }
        }
        cap = next;
    }
    return null;
}

fn setupQueue(q_idx: u16, q: *Queue, msix_vec: u16, no_interrupt: bool) bool {
    common.queue_select = q_idx;
    fence();
    const hw_max = common.queue_size;
    if (hw_max == 0) return false;
    var qsz: u16 = @min(hw_max, MAX_QSIZE);
    // Round down to power of two.
    var p: u16 = 1;
    while (p * 2 <= qsz) p *= 2;
    qsz = p;

    // 2 contiguous frames (<4 GiB): page 0 = desc (+0) + avail (+2048); page 1 = used (+4096).
    const ring_pa = pmm.allocContig(2) orelse return false;
    @memset(@as([*]u8, @ptrFromInt(ring_pa))[0 .. 2 * pmm.FRAME], 0);

    const buf_bytes: u64 = @as(u64, qsz) * BUF_STRIDE;
    const buf_frames = (buf_bytes + pmm.FRAME - 1) / pmm.FRAME;
    const buf_pa = pmm.allocContig(buf_frames) orelse return false;
    @memset(@as([*]u8, @ptrFromInt(buf_pa))[0 .. buf_frames * pmm.FRAME], 0);

    const desc_pa = ring_pa;
    const avail_pa = ring_pa + 2048;
    const used_pa = ring_pa + 4096;

    common.queue_size = qsz;
    common.queue_desc = desc_pa;
    common.queue_driver = avail_pa;
    common.queue_device = used_pa;

    if (msix_enabled) {
        common.queue_msix_vector = msix_vec;
        fence();
        if (msix_vec != NO_VECTOR and common.queue_msix_vector == NO_VECTOR) {
            msix_enabled = false;
        }
    }

    const notify_off = common.queue_notify_off;
    common.queue_enable = 1;
    fence();

    q.* = .{
        .size = qsz,
        .desc = @ptrFromInt(desc_pa),
        .avail_flags = @ptrFromInt(avail_pa),
        .avail_idx = @ptrFromInt(avail_pa + 2),
        .avail_ring = @ptrFromInt(avail_pa + 4),
        .used_flags = @ptrFromInt(used_pa),
        .used_idx = @ptrFromInt(used_pa + 2),
        .used_ring = @ptrFromInt(used_pa + 4),
        .buf_base = buf_pa,
        .notify = @ptrFromInt(notify_base + @as(u64, notify_off) * notify_mult),
        .last_used = 0,
        .avail_shadow = 0,
    };
    q.avail_flags.* = if (no_interrupt) VRING_AVAIL_F_NO_INTERRUPT else 0;
    return true;
}

fn printHexByte(b: u8) void {
    const hex = "0123456789abcdef";
    const s = [2]u8{ hex[b >> 4], hex[b & 0x0F] };
    serial.write(&s);
}

/// Probe and initialize the VirtIO 1.2 network adapter. Returns true if online.
pub fn init() bool {
    const dev = pci.findVirtioNet() orelse {
        serial.write("net: no virtio-net device found\n");
        return false;
    };
    pci.printDevice("net: pci virtio-net at ", dev);
    pci.enableBusMasterAndMem(dev);

    const c_cap = findCap(dev, CAP_COMMON) orelse {
        serial.write("net: missing virtio COMMON_CFG capability\n");
        return false;
    };
    const n_cap = findCap(dev, CAP_NOTIFY) orelse {
        serial.write("net: missing virtio NOTIFY_CFG capability\n");
        return false;
    };
    const d_cap = findCap(dev, CAP_DEVICE) orelse {
        serial.write("net: missing virtio DEVICE_CFG capability\n");
        return false;
    };
    if (findCap(dev, CAP_ISR)) |ic| {
        isr_status = @ptrFromInt(ic.addr);
    }

    common = @ptrFromInt(c_cap.addr);
    notify_base = n_cap.addr;
    notify_mult = n_cap.notify_mult;
    dev_cfg_addr = d_cap.addr;

    // 1. Reset device
    common.device_status = 0;
    fence();
    var spins: u32 = 0;
    while (common.device_status != 0 and spins < 100_000) : (spins += 1) cpu.pause();

    // 2. ACKNOWLEDGE | DRIVER
    common.device_status = STATUS_ACK;
    fence();
    common.device_status = STATUS_ACK | STATUS_DRIVER;
    fence();

    // 3. Negotiate features: VERSION_1 (mandatory) + MAC + STATUS; zero offloads.
    common.device_feature_select = 0;
    fence();
    const feat_lo = common.device_feature;
    common.device_feature_select = 1;
    fence();
    const feat_hi = common.device_feature;
    if ((feat_hi & VIRTIO_F_VERSION_1_HI) == 0) {
        serial.write("net: device does not offer VIRTIO_F_VERSION_1\n");
        return false;
    }

    const want_lo = feat_lo & (VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS);
    common.driver_feature_select = 0;
    common.driver_feature = want_lo;
    common.driver_feature_select = 1;
    common.driver_feature = VIRTIO_F_VERSION_1_HI;
    fence();

    // 4. FEATURES_OK
    common.device_status = STATUS_ACK | STATUS_DRIVER | STATUS_FEATURES_OK;
    fence();
    if ((common.device_status & STATUS_FEATURES_OK) == 0) {
        serial.write("net: device rejected FEATURES_OK\n");
        return false;
    }

    // 5. MSI-X setup (vector 0 = config, vector 1 = RX queue -> lapic.VEC_NET).
    msix_enabled = pci.setupMsix(dev, lapic.VEC_NET, lapic.id(), 2);
    if (msix_enabled) {
        common.msix_config = 0;
        fence();
        if (common.msix_config == NO_VECTOR) msix_enabled = false;
    }

    // 6. Setup RX queue (0, interrupts ON) and TX queue (1, interrupts OFF).
    if (!setupQueue(0, &rxq, 1, false) or !setupQueue(1, &txq, NO_VECTOR, true)) {
        serial.write("net: failed to initialize virtqueues\n");
        return false;
    }

    // Populate all RX buffers.
    for (0..rxq.size) |i| {
        const idx: u16 = @intCast(i);
        rxq.desc[idx] = .{
            .addr = rxq.buf_base + @as(u64, idx) * BUF_STRIDE,
            .len = BUF_STRIDE,
            .flags = VRING_DESC_F_WRITE,
            .next = 0,
        };
        rxq.avail_ring[idx] = idx;
    }
    rxq.avail_shadow = rxq.size;
    fence();
    rxq.avail_idx.* = rxq.avail_shadow;

    // Initialize TX free stack.
    tx_free_count = txq.size;
    tx_in_use = 0;
    for (0..txq.size) |i| tx_free[i] = @intCast(txq.size - 1 - i);

    // 7. Read MAC address from device config.
    if ((want_lo & VIRTIO_NET_F_MAC) != 0) {
        const mp: [*]const volatile u8 = @ptrFromInt(dev_cfg_addr);
        for (0..6) |i| mac_addr[i] = mp[i];
    } else {
        mac_addr = .{ 0x52, 0x54, 0x00, 0x12, 0x34, 0x56 };
    }

    // 8. DRIVER_OK and notify RX queue that buffers are ready.
    fence();
    common.device_status = STATUS_ACK | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK;
    fence();
    rxq.notify.* = 0;
    fence();

    ready = true;
    serial.write("net: virtio-net up, mac ");
    for (mac_addr, 0..) |b, i| {
        if (i > 0) serial.write(":");
        printHexByte(b);
    }
    serial.write(", qsz ");
    serial.dec(rxq.size);
    serial.write(if (msix_enabled) ", irq msi-x\n" else ", irq poll-fallback\n");
    return true;
}

/// True when at least one completed RX descriptor is waiting in the used ring.
pub fn hasRx() bool {
    if (!ready) return false;
    fence();
    return rxq.last_used != rxq.used_idx.*;
}

/// Pop one received Ethernet frame (without the 12-byte VirtIO net header) into `dst`.
/// Immediately recycles the RX descriptor back to the device.
pub fn pollRx(dst: []u8) ?usize {
    if (!ready) return null;
    fence();
    if (rxq.last_used == rxq.used_idx.*) return null;

    const slot = rxq.last_used & (rxq.size - 1);
    const elem = rxq.used_ring[slot];
    rxq.last_used +%= 1;

    const id: u16 = @truncate(elem.id);
    const total: usize = elem.len;
    var out_len: ?usize = null;
    if (id < rxq.size and total > NET_HDR_LEN and total <= BUF_STRIDE) {
        const cap = BUF_STRIDE - NET_HDR_LEN;
        const frame_len = @min(total - NET_HDR_LEN, @min(dst.len, cap));
        const src: [*]const u8 = @ptrFromInt(rxq.buf_base + @as(u64, id) * BUF_STRIDE + NET_HDR_LEN);
        @memcpy(dst[0..frame_len], src[0..frame_len]);
        rx_packets += 1;
        rx_bytes += frame_len;
        out_len = frame_len;
    }

    // Recycle buffer into RX avail ring.
    if (id < rxq.size) {
        rxq.desc[id] = .{
            .addr = rxq.buf_base + @as(u64, id) * BUF_STRIDE,
            .len = BUF_STRIDE,
            .flags = VRING_DESC_F_WRITE,
            .next = 0,
        };
        const a_slot = rxq.avail_shadow & (rxq.size - 1);
        rxq.avail_ring[a_slot] = id;
        rxq.avail_shadow +%= 1;
        fence();
        rxq.avail_idx.* = rxq.avail_shadow;
        fence();
        rxq.notify.* = 0;
    }
    return out_len;
}

pub fn reclaimTx() void {
    if (!ready) return;
    fence();
    while (txq.last_used != txq.used_idx.*) {
        const slot = txq.last_used & (txq.size - 1);
        const elem = txq.used_ring[slot];
        txq.last_used +%= 1;
        const id: u16 = @truncate(elem.id);
        if (id < txq.size) {
            const bit = @as(u64, 1) << @as(u6, @intCast(id));
            if ((tx_in_use & bit) != 0 and tx_free_count < txq.size) {
                tx_in_use &= ~bit;
                tx_free[tx_free_count] = id;
                tx_free_count += 1;
            }
        }
    }
}

/// Transmit one Ethernet frame (prepends zeroed 12-byte VirtIO net header).
pub fn sendTx(frame: []const u8) bool {
    if (!ready or frame.len == 0 or frame.len > MAX_FRAME) return false;
    reclaimTx();
    var spins: u32 = 0;
    while (tx_free_count == 0 and spins < 200_000) : (spins += 1) {
        cpu.pause();
        reclaimTx();
    }
    if (tx_free_count == 0) return false;

    tx_free_count -= 1;
    const id = tx_free[tx_free_count];
    tx_in_use |= @as(u64, 1) << @as(u6, @intCast(id));
    const buf_pa = txq.buf_base + @as(u64, id) * BUF_STRIDE;
    const dst: [*]u8 = @ptrFromInt(buf_pa);
    @memset(dst[0..NET_HDR_LEN], 0);
    @memcpy(dst[NET_HDR_LEN .. NET_HDR_LEN + frame.len], frame);

    txq.desc[id] = .{
        .addr = buf_pa,
        .len = @intCast(NET_HDR_LEN + frame.len),
        .flags = 0,
        .next = 0,
    };
    const a_slot = txq.avail_shadow & (txq.size - 1);
    txq.avail_ring[a_slot] = id;
    txq.avail_shadow +%= 1;
    fence();
    txq.avail_idx.* = txq.avail_shadow;
    fence();
    txq.notify.* = 1;
    tx_packets += 1;
    tx_bytes += frame.len;
    return true;
}

pub fn ackIsrIfLegacy() void {
    if (!msix_enabled) {
        if (isr_status) |p| _ = p.*;
    }
}
