//! QEMU fw_cfg reader, DMA engine, e820 discovery, and ACPI table-loader
//! (PRD section 4.2 step 8; QEMU docs/specs/fw_cfg.rst).
const std = @import("std");
const io = @import("io.zig");

const PORT_SEL: u16 = 0x510;
const PORT_DATA: u16 = 0x511;
const PORT_DMA_HI: u16 = 0x514;
const PORT_DMA_LO: u16 = 0x518;

const SEL_SIGNATURE: u16 = 0x0000;
const SEL_ID: u16 = 0x0001;
const SEL_FILE_DIR: u16 = 0x0019;

const DMA_ERROR: u32 = 0x01;
const DMA_READ: u32 = 0x02;
const DMA_SKIP: u32 = 0x04;
const DMA_SELECT: u32 = 0x08;
const DMA_WRITE: u32 = 0x10;

/// Big-endian DMA control block passed to QEMU at I/O 0x514/0x518.
const DmaAccess = extern struct {
    control: u32,
    length: u32,
    address: u64,
};

var dma_req: DmaAccess align(16) = .{ .control = 0, .length = 0, .address = 0 };

pub const FileEntry = struct {
    size: u32,
    select: u16,
    name: [56]u8,
    name_len: usize,

    pub fn nameSlice(self: *const FileEntry) []const u8 {
        return self.name[0..self.name_len];
    }
};

pub const MAX_FILES = 256;
var files: [MAX_FILES]FileEntry = undefined;
var file_count: usize = 0;

pub const E820Entry = extern struct {
    base: u64,
    length: u64,
    kind: u32,
};

pub const MAX_E820 = 64;
pub var e820: [MAX_E820]E820Entry = undefined;
pub var e820_count: usize = 0;

fn select(sel: u16) void {
    io.outw(PORT_SEL, sel);
}

fn readBytesLegacy(buf: []u8) void {
    for (buf) |*b| b.* = io.inb(PORT_DATA);
}

fn dmaOp(control: u32, length: u32, address: u64) bool {
    dma_req = .{
        .control = @byteSwap(control),
        .length = @byteSwap(length),
        .address = @byteSwap(address),
    };
    const p = @intFromPtr(&dma_req);
    io.outl(PORT_DMA_HI, @byteSwap(@as(u32, @truncate(p >> 32))));
    io.outl(PORT_DMA_LO, @byteSwap(@as(u32, @truncate(p))));

    var spins: u32 = 0;
    while (spins < 10_000_000) : (spins += 1) {
        const st = @byteSwap(@as(*volatile u32, @ptrCast(&dma_req.control)).*);
        if (st == 0) return true;
        if (st & DMA_ERROR != 0) return false;
        io.pause();
    }
    return false;
}

/// Bulk DMA read of a full fw_cfg item into guest physical memory `dst_pa`.
pub fn dmaRead(sel: u16, dst_pa: u64, total_len: usize) bool {
    if (total_len == 0) return true;
    const CHUNK: usize = 16 * 1024 * 1024;
    var done: usize = 0;
    var first = true;
    while (done < total_len) {
        const n = @min(CHUNK, total_len - done);
        const ctrl: u32 = if (first) ((@as(u32, sel) << 16) | DMA_SELECT | DMA_READ) else DMA_READ;
        if (!dmaOp(ctrl, @intCast(n), dst_pa + done)) return false;
        done += n;
        first = false;
    }
    return true;
}

/// Probe QEMU fw_cfg signature, require DMA support, and load the file directory.
pub fn init() void {
    select(SEL_SIGNATURE);
    var sig: [4]u8 = undefined;
    readBytesLegacy(&sig);
    if (!std.mem.eql(u8, &sig, "QEMU")) io.fatal("E_NO_FWCFG", "QEMU fw_cfg signature not found");

    select(SEL_ID);
    var id_bytes: [4]u8 = undefined;
    readBytesLegacy(&id_bytes);
    const feats = std.mem.readInt(u32, &id_bytes, .little);
    if (feats & 0x02 == 0) io.fatal("E_NO_FWCFG", "fw_cfg DMA interface not available");

    // Read file directory count (4-byte big-endian) then entries (64 bytes each).
    var cnt_be: u32 = 0;
    if (!dmaOp((@as(u32, SEL_FILE_DIR) << 16) | DMA_SELECT | DMA_READ, 4, @intFromPtr(&cnt_be))) {
        io.fatal("E_NO_FWCFG", "failed to read fw_cfg file directory");
    }
    const count = @byteSwap(cnt_be);
    file_count = 0;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        var raw: [64]u8 = undefined;
        if (!dmaOp(DMA_READ, 64, @intFromPtr(&raw))) io.fatal("E_NO_FWCFG", "directory DMA read failed");
        if (file_count < MAX_FILES) {
            const sz = std.mem.readInt(u32, raw[0..4], .big);
            const sel = std.mem.readInt(u16, raw[4..6], .big);
            var nlen: usize = 0;
            while (nlen < 56 and raw[8 + nlen] != 0) nlen += 1;
            var ent: FileEntry = .{ .size = sz, .select = sel, .name = undefined, .name_len = nlen };
            @memcpy(&ent.name, raw[8..64]);
            files[file_count] = ent;
            file_count += 1;
        }
    }

    io.write("fw-cfg: QEMU DMA ok, ");
    io.dec(file_count);
    io.write(" files\n");
}

pub fn findFile(name: []const u8) ?*const FileEntry {
    for (files[0..file_count]) |*f| {
        if (std.mem.eql(u8, f.nameSlice(), name)) return f;
    }
    return null;
}

/// Read `etc/e820` into `e820[0..e820_count]`.
/// QEMU's `etc/e820` uses 20-byte packed entries (u64 base, u64 length, u32 type) with no tail padding.
pub fn loadE820() void {
    const f = findFile("etc/e820") orelse io.fatal("E_NO_E820", "etc/e820 missing from fw_cfg");
    const RAW_SZ = 20;
    if (f.size == 0 or f.size % RAW_SZ != 0) io.fatal("E_NO_E820", "etc/e820 invalid size");
    const n = @min(f.size / RAW_SZ, MAX_E820);
    var raw: [MAX_E820 * RAW_SZ]u8 = undefined;
    if (!dmaRead(f.select, @intFromPtr(&raw), n * RAW_SZ)) {
        io.fatal("E_NO_E820", "failed to DMA etc/e820");
    }
    for (0..n) |i| {
        const off = i * RAW_SZ;
        e820[i] = .{
            .base = std.mem.readInt(u64, raw[off..][0..8], .little),
            .length = std.mem.readInt(u64, raw[off + 8 ..][0..8], .little),
            .kind = std.mem.readInt(u32, raw[off + 16 ..][0..4], .little),
        };
    }
    e820_count = n;
    // Sort by base address so carve-outs are clean.
    var i: usize = 1;
    while (i < e820_count) : (i += 1) {
        const key = e820[i];
        var j = i;
        while (j > 0 and e820[j - 1].base > key.base) : (j -= 1) e820[j] = e820[j - 1];
        e820[j] = key;
    }
}

// --- QEMU ACPI linker/loader (`etc/table-loader`, 128-byte commands) ---

const ALLOC_ZONE_HIGH: u8 = 1;
const ALLOC_ZONE_FSEG: u8 = 2;

const AcpiBlob = struct {
    name: [56]u8,
    name_len: usize,
    pa: u64,
    size: usize,
};

pub const AcpiResult = struct {
    rsdp_pa: u64,
    rsdp_size: usize,
    high_base: u64,
    high_end: u64,
};

fn cstrLen(b: []const u8) usize {
    var i: usize = 0;
    while (i < b.len and b[i] != 0) i += 1;
    return i;
}

fn findBlob(blobs: []const AcpiBlob, name: []const u8) ?*const AcpiBlob {
    for (blobs) |*b| {
        if (std.mem.eql(u8, b.name[0..b.name_len], name)) return b;
    }
    return null;
}

fn alignUpChecked64(v: u64, a: u64) ?u64 {
    if (a == 0 or (a & (a - 1)) != 0) return null;
    const added = std.math.add(u64, v, a - 1) catch return null;
    return added & ~(a - 1);
}

/// Bulk DMA write into a writable fw_cfg file at byte offset `dst_off` (used by COMMAND_WRITE_POINTER).
fn dmaWriteAt(sel: u16, dst_off: u32, src_pa: u64, len: u32) bool {
    if (dst_off > 0) {
        if (!dmaOp((@as(u32, sel) << 16) | DMA_SELECT | DMA_SKIP, dst_off, 0)) return false;
        return dmaOp(DMA_WRITE, len, src_pa);
    }
    return dmaOp((@as(u32, sel) << 16) | DMA_SELECT | DMA_WRITE, len, src_pa);
}

var acpi_cmd_buf: [16 * 1024]u8 align(16) = undefined;

/// Execute QEMU's `etc/table-loader` commands to install ACPI tables in guest RAM.
/// `high_pool_base .. high_pool_base + high_pool_size` is reserved at the top of low RAM.
pub fn loadAcpi(high_pool_base: u64, high_pool_size: u64) AcpiResult {
    const loader = findFile("etc/table-loader") orelse io.fatal("E_NO_ACPI", "etc/table-loader missing");
    if (loader.size == 0 or loader.size > acpi_cmd_buf.len or loader.size % 128 != 0) {
        io.fatal("E_NO_ACPI", "invalid etc/table-loader size");
    }
    if (!dmaRead(loader.select, @intFromPtr(&acpi_cmd_buf), loader.size)) {
        io.fatal("E_NO_ACPI", "failed to DMA etc/table-loader");
    }
    const cmd_buf = &acpi_cmd_buf;

    var blobs: [16]AcpiBlob = undefined;
    var blob_count: usize = 0;
    var high_cur = high_pool_base;
    const high_limit = high_pool_base + high_pool_size;
    var fseg_cur: u64 = 0x000F_0000;
    const fseg_limit: u64 = 0x000F_F000;

    var off: usize = 0;
    while (off + 128 <= loader.size) : (off += 128) {
        const cmd = cmd_buf[off .. off + 128];
        const kind = std.mem.readInt(u32, cmd[0..4], .little);
        switch (kind) {
            1 => { // COMMAND_ALLOCATE: file[56], align(u32), zone(u8)
                const fname = cmd[4 .. 4 + cstrLen(cmd[4..60])];
                const raw_align = std.mem.readInt(u32, cmd[60..64], .little);
                const alignment: u64 = if (raw_align == 0) 16 else raw_align;
                if ((alignment & (alignment - 1)) != 0) io.fatal("E_NO_ACPI", "table-loader non-pow2 align");
                const zone = cmd[64];
                const f = findFile(fname) orelse io.fatal("E_NO_ACPI", "table-loader file missing");

                var pa: u64 = 0;
                if (zone == ALLOC_ZONE_FSEG) {
                    const aligned = alignUpChecked64(fseg_cur, alignment) orelse io.fatal("E_NO_ACPI", "FSEG align overflow");
                    const end = std.math.add(u64, aligned, f.size) catch io.fatal("E_NO_ACPI", "FSEG size overflow");
                    if (end > fseg_limit) io.fatal("E_NO_ACPI", "FSEG ACPI pool exhausted");
                    pa = aligned;
                    fseg_cur = end;
                } else if (zone == ALLOC_ZONE_HIGH) {
                    const aligned = alignUpChecked64(high_cur, alignment) orelse io.fatal("E_NO_ACPI", "HIGH align overflow");
                    const end = std.math.add(u64, aligned, f.size) catch io.fatal("E_NO_ACPI", "HIGH size overflow");
                    if (end > high_limit) io.fatal("E_NO_ACPI", "HIGH ACPI pool exhausted");
                    pa = aligned;
                    high_cur = end;
                } else {
                    io.fatal("E_NO_ACPI", "unsupported table-loader zone");
                }

                const dst: [*]u8 = @ptrFromInt(pa);
                @memset(dst[0..f.size], 0);
                if (!dmaRead(f.select, pa, f.size)) io.fatal("E_NO_ACPI", "ACPI blob DMA failed");
                if (blob_count >= blobs.len) io.fatal("E_NO_ACPI", "too many ACPI blobs");
                var b: AcpiBlob = .{ .name = undefined, .name_len = fname.len, .pa = pa, .size = f.size };
                @memcpy(b.name[0..fname.len], fname);
                blobs[blob_count] = b;
                blob_count += 1;
            },
            2 => { // COMMAND_ADD_POINTER: dest[56], src[56], offset(u32), size(u8)
                const dname = cmd[4 .. 4 + cstrLen(cmd[4..60])];
                const sname = cmd[60 .. 60 + cstrLen(cmd[60..116])];
                const ptr_off = std.mem.readInt(u32, cmd[116..120], .little);
                const ptr_sz = cmd[120];
                const dst_b = findBlob(blobs[0..blob_count], dname) orelse io.fatal("E_NO_ACPI", "ADD_POINTER dest missing");
                const src_b = findBlob(blobs[0..blob_count], sname) orelse io.fatal("E_NO_ACPI", "ADD_POINTER src missing");
                const ptr_end = std.math.add(usize, ptr_off, ptr_sz) catch io.fatal("E_NO_ACPI", "ADD_POINTER overflow");
                if (ptr_end > dst_b.size) io.fatal("E_NO_ACPI", "ADD_POINTER out of range");
                const p: [*]u8 = @ptrFromInt(dst_b.pa + ptr_off);
                switch (ptr_sz) {
                    1 => p[0] +%= @truncate(src_b.pa),
                    2 => std.mem.writeInt(u16, p[0..2], std.mem.readInt(u16, p[0..2], .little) +% @as(u16, @truncate(src_b.pa)), .little),
                    4 => std.mem.writeInt(u32, p[0..4], std.mem.readInt(u32, p[0..4], .little) +% @as(u32, @truncate(src_b.pa)), .little),
                    8 => std.mem.writeInt(u64, p[0..8], std.mem.readInt(u64, p[0..8], .little) +% src_b.pa, .little),
                    else => io.fatal("E_NO_ACPI", "ADD_POINTER invalid size"),
                }
            },
            3 => { // COMMAND_ADD_CHECKSUM: file[56], offset(u32), start(u32), length(u32)
                const fname = cmd[4 .. 4 + cstrLen(cmd[4..60])];
                const ck_off = std.mem.readInt(u32, cmd[60..64], .little);
                const start = std.mem.readInt(u32, cmd[64..68], .little);
                const length = std.mem.readInt(u32, cmd[68..72], .little);
                const b = findBlob(blobs[0..blob_count], fname) orelse io.fatal("E_NO_ACPI", "ADD_CHECKSUM file missing");
                const range_end = std.math.add(usize, start, length) catch io.fatal("E_NO_ACPI", "ADD_CHECKSUM overflow");
                if (ck_off >= b.size or range_end > b.size) io.fatal("E_NO_ACPI", "ADD_CHECKSUM out of range");
                const bytes: [*]u8 = @ptrFromInt(b.pa);
                var sum: u8 = 0;
                for (bytes[start..range_end]) |v| sum +%= v;
                bytes[ck_off] -%= sum;
            },
            4 => { // COMMAND_WRITE_POINTER: dest_file[56], src_blob[56], dst_offset(u32), src_offset(u32), size(u8)
                const dname = cmd[4 .. 4 + cstrLen(cmd[4..60])];
                const sname = cmd[60 .. 60 + cstrLen(cmd[60..116])];
                const dst_off = std.mem.readInt(u32, cmd[116..120], .little);
                const src_off = std.mem.readInt(u32, cmd[120..124], .little);
                const ptr_sz = cmd[124];
                const dst_f = findFile(dname) orelse io.fatal("E_NO_ACPI", "WRITE_POINTER dest missing");
                const src_b = findBlob(blobs[0..blob_count], sname) orelse io.fatal("E_NO_ACPI", "WRITE_POINTER src missing");
                const dst_end = std.math.add(u64, dst_off, ptr_sz) catch io.fatal("E_NO_ACPI", "WRITE_POINTER overflow");
                if (dst_end > dst_f.size or src_off > src_b.size) io.fatal("E_NO_ACPI", "WRITE_POINTER out of range");
                if (ptr_sz != 1 and ptr_sz != 2 and ptr_sz != 4 and ptr_sz != 8) io.fatal("E_NO_ACPI", "WRITE_POINTER bad size");
                const ptr_val = std.math.add(u64, src_b.pa, src_off) catch io.fatal("E_NO_ACPI", "WRITE_POINTER pa overflow");
                var val_buf: [8]u8 align(8) = [_]u8{0} ** 8;
                std.mem.writeInt(u64, &val_buf, ptr_val, .little);
                if (!dmaWriteAt(dst_f.select, dst_off, @intFromPtr(&val_buf), ptr_sz)) {
                    io.fatal("E_NO_ACPI", "WRITE_POINTER DMA failed");
                }
            },
            else => {},
        }
    }

    const rsdp = findBlob(blobs[0..blob_count], "etc/acpi/rsdp") orelse io.fatal("E_NO_ACPI", "etc/acpi/rsdp not allocated");
    return .{
        .rsdp_pa = rsdp.pa,
        .rsdp_size = rsdp.size,
        .high_base = high_pool_base,
        .high_end = (high_cur + 4095) & ~@as(u64, 4095),
    };
}
