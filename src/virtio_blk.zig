//! Modern VirtIO 1.2 PCI block driver (OASIS VIRTIO 1.2 §4.1 & §5.2, PRD M7).
//! Read-only raw GGUF loader: binds to VirtIO 1.x modern (`0x1042`) or transitional (`0x1001`)
//! PCI devices via VirtIO PCI capabilities (never legacy I/O BAR0), streams LBA 0..capacity
//! synchronously into PMM-allocated physical RAM, then resets the device silent.
const std = @import("std");
const clock = @import("clock.zig");
const cpu = @import("cpu.zig");
const pci = @import("pci.zig");
const pmm = @import("pmm.zig");
const serial = @import("serial.zig");

const CAP_COMMON: u8 = 1;
const CAP_NOTIFY: u8 = 2;
const CAP_DEVICE: u8 = 4;

const STATUS_ACK: u8 = 1;
const STATUS_DRIVER: u8 = 2;
const STATUS_DRIVER_OK: u8 = 4;
const STATUS_FEATURES_OK: u8 = 8;

const VIRTIO_BLK_F_SIZE_MAX: u32 = 1 << 1;
const VIRTIO_BLK_F_RO: u32 = 1 << 5;
const VIRTIO_F_VERSION_1_HI: u32 = 1 << 0; // feature bit 32

const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_S_OK: u8 = 0;

const VRING_DESC_F_NEXT: u16 = 1;
const VRING_DESC_F_WRITE: u16 = 2;
const VRING_AVAIL_F_NO_INTERRUPT: u16 = 1;

const SECTOR_BYTES: u64 = 512;
const MAX_QSIZE: u16 = 64;
const DEFAULT_CHUNK_BYTES: u32 = 256 * 1024; // 512 sectors per VirtIO request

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

const BlkReqHdr = extern struct {
    req_type: u32,
    reserved: u32,
    sector: u64,
};

pub const LoadResult = struct {
    data: []const u8,
    load_ms: u64,
};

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

fn fatalBlk(code: []const u8, detail: []const u8) noreturn {
    serial.write("nixless: FATAL ");
    serial.write(code);
    serial.write(": ");
    serial.write(detail);
    serial.write("\n");
    cpu.haltForever();
}

/// If a VirtIO 1.2 block device is present, read the entire raw disk into contiguous PMM RAM
/// and return the byte slice + load time. Returns `null` if no VirtIO-blk device is attached.
pub fn loadModel() ?LoadResult {
    const dev = pci.findVirtioBlk() orelse return null;
    pci.printDevice("virtio-blk: pci at ", dev);
    pci.enableBusMasterAndMem(dev);

    const c_cap = findCap(dev, CAP_COMMON) orelse fatalBlk("E_DISK_IO", "missing virtio COMMON_CFG capability");
    const n_cap = findCap(dev, CAP_NOTIFY) orelse fatalBlk("E_DISK_IO", "missing virtio NOTIFY_CFG capability");
    const d_cap = findCap(dev, CAP_DEVICE) orelse fatalBlk("E_DISK_IO", "missing virtio DEVICE_CFG capability");

    const common: *volatile CommonCfg = @ptrFromInt(c_cap.addr);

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

    // 3. Negotiate features: VERSION_1 mandatory; optional RO and SIZE_MAX.
    common.device_feature_select = 0;
    fence();
    const feat_lo = common.device_feature;
    common.device_feature_select = 1;
    fence();
    const feat_hi = common.device_feature;
    if ((feat_hi & VIRTIO_F_VERSION_1_HI) == 0) {
        fatalBlk("E_DISK_IO", "virtio-blk device does not offer VIRTIO_F_VERSION_1");
    }

    const want_lo = feat_lo & (VIRTIO_BLK_F_RO | VIRTIO_BLK_F_SIZE_MAX);
    common.driver_feature_select = 0;
    common.driver_feature = want_lo;
    common.driver_feature_select = 1;
    common.driver_feature = VIRTIO_F_VERSION_1_HI;
    fence();

    common.device_status = STATUS_ACK | STATUS_DRIVER | STATUS_FEATURES_OK;
    fence();
    if ((common.device_status & STATUS_FEATURES_OK) == 0) {
        fatalBlk("E_DISK_IO", "virtio-blk device rejected FEATURES_OK");
    }

    // 4. Read capacity (sectors) and optional size_max from DEVICE_CFG.
    const cap_lo: u64 = @as(*const volatile u32, @ptrFromInt(d_cap.addr + 0)).*;
    const cap_hi: u64 = @as(*const volatile u32, @ptrFromInt(d_cap.addr + 4)).*;
    const capacity = (cap_hi << 32) | cap_lo;
    if (capacity == 0) fatalBlk("E_DISK_IO", "virtio-blk disk has zero capacity");
    const disk_bytes = std.math.mul(u64, capacity, SECTOR_BYTES) catch fatalBlk("E_OOM", "virtio-blk disk size overflows u64");

    var chunk_bytes: u32 = DEFAULT_CHUNK_BYTES;
    if ((want_lo & VIRTIO_BLK_F_SIZE_MAX) != 0) {
        const smax = @as(*const volatile u32, @ptrFromInt(d_cap.addr + 8)).*;
        if (smax >= SECTOR_BYTES and smax < chunk_bytes) {
            chunk_bytes = smax & ~@as(u32, SECTOR_BYTES - 1);
        }
    }
    const max_chunk_sectors: u64 = chunk_bytes / SECTOR_BYTES;

    // 5. Setup requestq (queue 0, polled synchronously without IRQs).
    common.queue_select = 0;
    fence();
    const hw_max = common.queue_size;
    if (hw_max < 4) fatalBlk("E_DISK_IO", "virtio-blk queue size < 4");
    var qsz: u16 = @min(hw_max, MAX_QSIZE);
    var p: u16 = 1;
    while (p * 2 <= qsz) p *= 2;
    qsz = p;

    // 3 contiguous frames (<4 GiB): page 0 = desc + avail, page 1 = used, page 2 = req_hdr + status.
    const ring_pa = pmm.allocContig(3) orelse fatalBlk("E_OOM", "cannot allocate virtio-blk ring frames");
    @memset(@as([*]u8, @ptrFromInt(ring_pa))[0 .. 3 * pmm.FRAME], 0);

    const desc_pa = ring_pa;
    const avail_pa = ring_pa + 2048;
    const used_pa = ring_pa + 4096;
    const hdr_pa = ring_pa + 8192;
    const status_pa = ring_pa + 8192 + 64;

    common.queue_size = qsz;
    common.queue_desc = desc_pa;
    common.queue_driver = avail_pa;
    common.queue_device = used_pa;
    const notify_off = common.queue_notify_off;
    common.queue_enable = 1;
    fence();

    const desc: [*]volatile VringDesc = @ptrFromInt(desc_pa);
    const avail_flags: *volatile u16 = @ptrFromInt(avail_pa);
    const avail_idx: *volatile u16 = @ptrFromInt(avail_pa + 2);
    const avail_ring: [*]volatile u16 = @ptrFromInt(avail_pa + 4);
    const used_idx: *volatile u16 = @ptrFromInt(used_pa + 2);
    const notify: *volatile u16 = @ptrFromInt(n_cap.addr + @as(u64, notify_off) * n_cap.notify_mult);
    const req_hdr: *volatile BlkReqHdr = @ptrFromInt(hdr_pa);
    const req_status: *volatile u8 = @ptrFromInt(status_pa);

    avail_flags.* = VRING_AVAIL_F_NO_INTERRUPT;
    fence();
    common.device_status = STATUS_ACK | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK;
    fence();

    // 6. Allocate contiguous PMM backing for the full model disk (supports >4 GiB RAM).
    const frames = (disk_bytes + pmm.FRAME - 1) / pmm.FRAME;
    const dst_pa = pmm.allocContigAny(frames) orelse {
        serial.write("nixless: FATAL E_OOM: need=");
        serial.dec(disk_bytes);
        serial.write(" have=");
        serial.dec(pmm.freeBytes());
        serial.write(" (virtio-blk model)\n");
        cpu.haltForever();
    };

    const t0 = clock.uptimeUs();
    var avail_shadow: u16 = 0;
    var last_used: u16 = 0;
    var sector: u64 = 0;
    while (sector < capacity) {
        const n_sec = @min(capacity - sector, max_chunk_sectors);
        const byte_len: u32 = @intCast(n_sec * SECTOR_BYTES);

        req_hdr.req_type = VIRTIO_BLK_T_IN;
        req_hdr.reserved = 0;
        req_hdr.sector = sector;
        req_status.* = 0xFF;

        desc[0] = .{ .addr = hdr_pa, .len = @sizeOf(BlkReqHdr), .flags = VRING_DESC_F_NEXT, .next = 1 };
        desc[1] = .{ .addr = dst_pa + sector * SECTOR_BYTES, .len = byte_len, .flags = VRING_DESC_F_WRITE | VRING_DESC_F_NEXT, .next = 2 };
        desc[2] = .{ .addr = status_pa, .len = 1, .flags = VRING_DESC_F_WRITE, .next = 0 };

        avail_ring[avail_shadow & (qsz - 1)] = 0;
        avail_shadow +%= 1;
        fence();
        avail_idx.* = avail_shadow;
        fence();
        notify.* = 0;

        const deadline = clock.uptimeUs() + 10_000_000;
        while (used_idx.* == last_used) {
            cpu.pause();
            fence();
            if (clock.uptimeUs() >= deadline) {
                common.device_status = 0;
                fatalBlk("E_DISK_IO", "virtio-blk read timed out");
            }
        }
        last_used +%= 1;
        fence();
        if (req_status.* != VIRTIO_BLK_S_OK) {
            common.device_status = 0;
            fatalBlk("E_DISK_IO", "virtio-blk read returned non-zero status");
        }
        sector += n_sec;
    }

    // 7. Reset device silent once model is in RAM (no background DMA or IRQs).
    common.device_status = 0;
    fence();

    const elapsed_us = clock.uptimeUs() - t0;
    const elapsed_ms = elapsed_us / 1000;
    const mb_s: u64 = if (elapsed_us > 0) (disk_bytes * 1_000_000 / elapsed_us) / (1024 * 1024) else 0;

    serial.write("virtio-blk: read ");
    serial.dec(disk_bytes >> 20);
    serial.write(" MiB (");
    serial.dec(disk_bytes);
    serial.write(" bytes) in ");
    serial.dec(elapsed_ms);
    serial.write(" ms (");
    serial.dec(mb_s);
    serial.write(" MiB/s)\n");

    return .{
        .data = @as([*]const u8, @ptrFromInt(dst_pa))[0..@intCast(disk_bytes)],
        .load_ms = elapsed_ms,
    };
}
