//! ELF64 kernel loader and Nixless 64-bit entry note parser (PRD 4.2 steps 9-10).
const std = @import("std");

pub const Error = error{
    BadMagic,
    BadFormat,
    Truncated,
    NoEntryNote,
    BadSegment,
};

const PT_LOAD: u32 = 1;
const PT_NOTE: u32 = 4;
const NIXLESS_NOTE_ENTRY64: u32 = 1;

const Elf64Ehdr = extern struct {
    e_ident: [16]u8,
    e_type: u16,
    e_machine: u16,
    e_version: u32,
    e_entry: u64,
    e_phoff: u64,
    e_shoff: u64,
    e_flags: u32,
    e_ehsize: u16,
    e_phentsize: u16,
    e_phnum: u16,
    e_shentsize: u16,
    e_shnum: u16,
    e_shstrndx: u16,
};

const Elf64Phdr = extern struct {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
};

pub const Loaded = struct {
    entry64: u64,
    min_addr: u64,
    max_addr: u64,
};

const MAX_LOAD_SEGS = 16;

fn alignUpChecked(v: usize, a: usize) Error!usize {
    const added = std.math.add(usize, v, a - 1) catch return error.BadFormat;
    return added & ~(a - 1);
}

/// Parse ELF64 headers, find the NIXLESS PT_NOTE entry64 address, and validate ranges.
/// Rejects segments below 1 MiB, above `max_load_pa`, or overlapping another PT_LOAD.
pub fn parseEntry64(file: []const u8, max_load_pa: u64) Error!Loaded {
    if (file.len < @sizeOf(Elf64Ehdr)) return error.Truncated;
    const eh: *align(1) const Elf64Ehdr = @ptrCast(file.ptr);
    if (!std.mem.eql(u8, eh.e_ident[0..4], "\x7fELF")) return error.BadMagic;
    if (eh.e_ident[4] != 2 or eh.e_ident[5] != 1 or eh.e_machine != 62) return error.BadFormat; // 64-bit LE x86_64
    if (eh.e_phentsize < @sizeOf(Elf64Phdr) or eh.e_phnum == 0) return error.BadFormat;

    const ph_total = std.math.mul(u64, eh.e_phnum, eh.e_phentsize) catch return error.Truncated;
    const ph_end = std.math.add(u64, eh.e_phoff, ph_total) catch return error.Truncated;
    if (ph_end > file.len) return error.Truncated;

    var entry64: ?u64 = null;
    var min_addr: u64 = std.math.maxInt(u64);
    var max_addr: u64 = 0;
    var seg_lo: [MAX_LOAD_SEGS]u64 = undefined;
    var seg_hi: [MAX_LOAD_SEGS]u64 = undefined;
    var n_loads: usize = 0;

    for (0..eh.e_phnum) |i| {
        const poff: usize = @intCast(eh.e_phoff + i * eh.e_phentsize);
        const ph: *align(1) const Elf64Phdr = @ptrCast(file[poff..].ptr);
        const seg_end = std.math.add(u64, ph.p_offset, ph.p_filesz) catch return error.Truncated;
        if (seg_end > file.len) return error.Truncated;

        if (ph.p_type == PT_LOAD and ph.p_memsz > 0) {
            if (ph.p_filesz > ph.p_memsz) return error.BadSegment;
            const mem_end = std.math.add(u64, ph.p_paddr, ph.p_memsz) catch return error.BadSegment;
            if (ph.p_paddr < 0x100000 or mem_end > max_load_pa) return error.BadSegment;
            if (n_loads >= MAX_LOAD_SEGS) return error.BadSegment;
            for (0..n_loads) |j| {
                if (ph.p_paddr < seg_hi[j] and mem_end > seg_lo[j]) return error.BadSegment;
            }
            seg_lo[n_loads] = ph.p_paddr;
            seg_hi[n_loads] = mem_end;
            n_loads += 1;
            if (ph.p_paddr < min_addr) min_addr = ph.p_paddr;
            if (mem_end > max_addr) max_addr = mem_end;
        } else if (ph.p_type == PT_NOTE) {
            const note_bytes = file[@intCast(ph.p_offset) .. @intCast(seg_end)];
            var pos: usize = 0;
            while (pos + 12 <= note_bytes.len) {
                const namesz: usize = std.mem.readInt(u32, note_bytes[pos..][0..4], .little);
                const descsz: usize = std.mem.readInt(u32, note_bytes[pos + 4 ..][0..4], .little);
                const ntype = std.mem.readInt(u32, note_bytes[pos + 8 ..][0..4], .little);
                const name_start = pos + 12;
                const name_end = std.math.add(usize, name_start, namesz) catch break;
                if (name_end > note_bytes.len) break;
                const desc_start = alignUpChecked(name_end, 4) catch break;
                const desc_end = std.math.add(usize, desc_start, descsz) catch break;
                if (desc_end > note_bytes.len) break;
                const next_pos = alignUpChecked(desc_end, 4) catch break;
                const name = note_bytes[name_start..name_end];
                if (ntype == NIXLESS_NOTE_ENTRY64 and descsz == 8 and std.mem.eql(u8, name, "NIXLESS\x00")) {
                    entry64 = std.mem.readInt(u64, note_bytes[desc_start..][0..8], .little);
                }
                if (next_pos <= pos) break;
                pos = next_pos;
            }
        }
    }

    const e64 = entry64 orelse return error.NoEntryNote;
    if (min_addr >= max_addr or e64 < min_addr or e64 >= max_addr) return error.BadSegment;
    return .{ .entry64 = e64, .min_addr = min_addr, .max_addr = max_addr };
}

/// Validate and copy every PT_LOAD segment into its physical memory address, zeroing BSS.
pub fn loadIntoMemory(file: []const u8, max_load_pa: u64) Error!Loaded {
    const info = try parseEntry64(file, max_load_pa);
    const eh: *align(1) const Elf64Ehdr = @ptrCast(file.ptr);
    for (0..eh.e_phnum) |i| {
        const poff: usize = @intCast(eh.e_phoff + i * eh.e_phentsize);
        const ph: *align(1) const Elf64Phdr = @ptrCast(file[poff..].ptr);
        if (ph.p_type != PT_LOAD or ph.p_memsz == 0) continue;
        const dst: [*]u8 = @ptrFromInt(ph.p_paddr);
        const filesz: usize = @intCast(ph.p_filesz);
        const memsz: usize = @intCast(ph.p_memsz);
        const src = file[@intCast(ph.p_offset)..][0..filesz];
        @memcpy(dst[0..filesz], src);
        if (memsz > filesz) @memset(dst[filesz..memsz], 0);
    }
    return info;
}
