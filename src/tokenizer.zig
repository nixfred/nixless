//! Byte-level BPE tokenizer loaded in place from GGUF metadata (PRD section 9, M3 + M7).
//! Supports Qwen2/Qwen3 (`pre = "qwen2"`), Llama-3 (`pre = "llama-bpe"` / `"llama3"`),
//! and SmolLM2/GPT-2 (`pre = "smollm"` / `"gpt-2"`).
//! Zero general heap: all lookup tables live in a caller-provided arena slice,
//! and token strings point directly into the GGUF bytes. Pure integer logic
//! (no floating point), so it runs both inside the soft-float kernel and on host tests.
const std = @import("std");
const gguf = @import("gguf.zig");
const serial = @import("serial.zig");
const uni = @import("unicode_tables.zig");

pub const Error = error{
    MissingMetadata,
    UnsupportedModel,
    ArenaTooSmall,
    BadTokenizer,
    OutputTooSmall,
};

pub const TokenKind = enum(u8) {
    normal = 1,
    unknown = 2,
    control = 3,
    user_defined = 4,
    unused = 5,
    byte = 6,
    _,
};

const TokenEntry = extern struct {
    off: u32,
    len: u16,
    kind: u8,
    _pad: u8 = 0,
};

const MergeSlot = extern struct {
    key: u64,
    rank: u32,
    merged: u32,
};

const EMPTY_RANK: u32 = 0xFFFF_FFFF;
const MAX_SPECIALS: usize = 512;
const BPE_WORK_CAP: usize = 2048;

pub const PreKind = enum(u8) {
    qwen2,
    llama3,
    smollm,
    gpt2,
};

const Gpt2Tables = struct {
    byte_to_cp: [256]u16,
    /// Indexed by Unicode codepoint `0..=323`. High bit (0x100) marks valid entry; low 8 bits are raw byte.
    cp_to_byte: [324]u16,
};

const gpt2_tables: Gpt2Tables = blk: {
    @setEvalBranchQuota(10_000);
    var b2c = [_]u16{0} ** 256;
    var c2b = [_]u16{0} ** 324;
    var used = [_]bool{false} ** 256;
    for (33..127) |b| {
        b2c[b] = @intCast(b);
        c2b[b] = @intCast(0x100 | b);
        used[b] = true;
    }
    for (161..173) |b| {
        b2c[b] = @intCast(b);
        c2b[b] = @intCast(0x100 | b);
        used[b] = true;
    }
    for (174..256) |b| {
        b2c[b] = @intCast(b);
        c2b[b] = @intCast(0x100 | b);
        used[b] = true;
    }
    var n: u16 = 0;
    for (0..256) |b| {
        if (!used[b]) {
            const cp: u16 = 256 + n;
            b2c[b] = cp;
            c2b[cp] = @intCast(0x100 | b);
            n += 1;
        }
    }
    break :blk .{ .byte_to_cp = b2c, .cp_to_byte = c2b };
};

const MAX_VOCAB: usize = 1 << 20;
const MAX_MERGES: usize = 1 << 22;

fn nextPow2(n: usize) Error!usize {
    var p: usize = 16;
    while (p < n) {
        if (p > std.math.maxInt(usize) / 2) return error.BadTokenizer;
        p <<= 1;
    }
    return p;
}

fn alignUpChecked(v: usize, a: usize) Error!usize {
    const added = std.math.add(usize, v, a - 1) catch return error.BadTokenizer;
    return added & ~(a - 1);
}

fn hashBytes(s: []const u8) u64 {
    // FNV-1a 64-bit
    var h: u64 = 0xcbf29ce484222325;
    for (s) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn hashPair(key: u64) u64 {
    // SplitMix64 finalizer
    var x = key;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

fn encodeUtf8Cp(cp: u16, buf: *[4]u8) []const u8 {
    if (cp < 0x80) {
        buf[0] = @intCast(cp);
        return buf[0..1];
    }
    buf[0] = @intCast(0xC0 | (cp >> 6));
    buf[1] = @intCast(0x80 | (cp & 0x3F));
    return buf[0..2];
}

const DecodedCp = struct { cp: u21, len: usize };

fn decodeUtf8(s: []const u8) DecodedCp {
    const b0 = s[0];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    if (b0 & 0xE0 == 0xC0 and s.len >= 2 and (s[1] & 0xC0) == 0x80) {
        const cp: u21 = (@as(u21, b0 & 0x1F) << 6) | (s[1] & 0x3F);
        if (cp >= 0x80) return .{ .cp = cp, .len = 2 };
    } else if (b0 & 0xF0 == 0xE0 and s.len >= 3 and (s[1] & 0xC0) == 0x80 and (s[2] & 0xC0) == 0x80) {
        const cp: u21 = (@as(u21, b0 & 0x0F) << 12) | (@as(u21, s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        if (cp >= 0x800 and (cp < 0xD800 or cp > 0xDFFF)) return .{ .cp = cp, .len = 3 };
    } else if (b0 & 0xF8 == 0xF0 and s.len >= 4 and (s[1] & 0xC0) == 0x80 and (s[2] & 0xC0) == 0x80 and (s[3] & 0xC0) == 0x80) {
        const cp: u21 = (@as(u21, b0 & 0x07) << 18) | (@as(u21, s[1] & 0x3F) << 12) | (@as(u21, s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        if (cp >= 0x10000 and cp <= 0x10FFFF) return .{ .cp = cp, .len = 4 };
    }
    return .{ .cp = 0xFFFD, .len = 1 };
}

fn asciiLower(b: u8) u8 {
    return if (b >= 'A' and b <= 'Z') b + 32 else b;
}

pub const Tokenizer = struct {
    file: []const u8,
    tokens: []TokenEntry,
    /// Open-addressed string -> (token_id + 1) table; 0 means empty.
    tok_table: []u32,
    tok_mask: usize,
    /// Open-addressed (left_id << 32 | right_id) -> (rank, merged_id) table.
    merges: []MergeSlot,
    merge_mask: usize,
    merge_count: usize,
    /// Direct lookup for the 256 GPT-2 byte-level single-byte tokens.
    byte_tok_id: [256]u32,
    /// Special tokens (CONTROL and USER_DEFINED) for parse_special splitting.
    specials: [MAX_SPECIALS]u32,
    special_count: usize,
    bos_id: u32,
    eos_id: u32,
    unk_id: u32,
    add_bos: bool,
    ignore_merges: bool,
    pre_kind: PreKind,
    /// Scratch buffers inside the arena so BPE never stresses the 16 KiB kernel stack.
    work_ids: []u32,
    work_ranks: []u32,
    work_merged: []u32,

    /// Bytes required in `arena` to initialize a Tokenizer for `m`.
    pub fn arenaBytes(m: *const gguf.Model) Error!usize {
        const toks_iter = m.stringArray("tokenizer.ggml.tokens") orelse return error.MissingMetadata;
        if (toks_iter.remaining == 0 or toks_iter.remaining > MAX_VOCAB) return error.BadTokenizer;
        const n_vocab: usize = @intCast(toks_iter.remaining);
        const raw_merges: u64 = if (m.stringArray("tokenizer.ggml.merges")) |mi| mi.remaining else 0;
        if (raw_merges > MAX_MERGES) return error.BadTokenizer;
        const n_merges: usize = @intCast(raw_merges);
        const tok_cap = try nextPow2(n_vocab * 2);
        const merge_cap = try nextPow2(@max(n_merges * 2, 16));

        var off: usize = 0;
        const s0 = std.math.mul(usize, n_vocab, @sizeOf(TokenEntry)) catch return error.BadTokenizer;
        off = std.math.add(usize, try alignUpChecked(off, @alignOf(TokenEntry)), s0) catch return error.BadTokenizer;
        const s1 = std.math.mul(usize, tok_cap, @sizeOf(u32)) catch return error.BadTokenizer;
        off = std.math.add(usize, try alignUpChecked(off, @alignOf(u32)), s1) catch return error.BadTokenizer;
        const s2 = std.math.mul(usize, merge_cap, @sizeOf(MergeSlot)) catch return error.BadTokenizer;
        off = std.math.add(usize, try alignUpChecked(off, @alignOf(MergeSlot)), s2) catch return error.BadTokenizer;
        off = std.math.add(usize, try alignUpChecked(off, @alignOf(u32)), BPE_WORK_CAP * @sizeOf(u32) * 3) catch return error.BadTokenizer;
        return alignUpChecked(off, 4096);
    }

    /// Build the tokenizer tables inside `arena` from `m`'s GGUF metadata.
    pub fn init(m: *const gguf.Model, arena: []u8, out: *Tokenizer) Error!void {
        const model_kind = m.findString("tokenizer.ggml.model") orelse return error.MissingMetadata;
        if (!std.mem.eql(u8, model_kind, "gpt2")) return error.UnsupportedModel;
        var pre_kind: PreKind = .qwen2;
        var default_add_bos = false;
        var ignore_merges = false;
        if (m.findString("tokenizer.ggml.pre")) |pre| {
            if (std.mem.eql(u8, pre, "qwen2") or std.mem.eql(u8, pre, "qwen3") or std.mem.eql(u8, pre, "default")) {
                pre_kind = .qwen2;
            } else if (std.mem.eql(u8, pre, "llama-bpe") or std.mem.eql(u8, pre, "llama3") or std.mem.eql(u8, pre, "llama-v3")) {
                pre_kind = .llama3;
                default_add_bos = true;
                ignore_merges = true;
            } else if (std.mem.eql(u8, pre, "smollm")) {
                pre_kind = .smollm;
            } else if (std.mem.eql(u8, pre, "gpt-2") or std.mem.eql(u8, pre, "gpt2")) {
                pre_kind = .gpt2;
            } else {
                return error.UnsupportedModel;
            }
        }

        var toks_iter = m.stringArray("tokenizer.ggml.tokens") orelse return error.MissingMetadata;
        if (toks_iter.remaining == 0 or toks_iter.remaining > MAX_VOCAB) return error.BadTokenizer;
        const n_vocab: usize = @intCast(toks_iter.remaining);
        const merges_iter_opt = m.stringArray("tokenizer.ggml.merges");
        const raw_merges: u64 = if (merges_iter_opt) |mi| mi.remaining else 0;
        if (raw_merges > MAX_MERGES) return error.BadTokenizer;
        const n_merges: usize = @intCast(raw_merges);
        const ttypes_opt = m.int32Array("tokenizer.ggml.token_type");
        if (ttypes_opt) |tt| {
            if (tt.count != n_vocab) return error.BadTokenizer;
        }

        const bos_raw = m.findUint("tokenizer.ggml.bos_token_id") orelse 0;
        const eos_raw = m.findUint("tokenizer.ggml.eos_token_id") orelse 0;
        const unk_raw = m.findUint("tokenizer.ggml.unknown_token_id") orelse 0;
        if (bos_raw > std.math.maxInt(u32) or eos_raw > std.math.maxInt(u32) or unk_raw > std.math.maxInt(u32)) return error.BadTokenizer;

        const tok_cap = try nextPow2(n_vocab * 2);
        const merge_cap = try nextPow2(@max(n_merges * 2, 16));

        // Bump-carve typed slices out of `arena`.
        var cur: usize = 0;
        cur = try alignUpChecked(cur, @alignOf(TokenEntry));
        const tok_bytes = std.math.mul(usize, n_vocab, @sizeOf(TokenEntry)) catch return error.BadTokenizer;
        if (cur > arena.len or tok_bytes > arena.len - cur) return error.ArenaTooSmall;
        const tokens: []TokenEntry = @as([*]TokenEntry, @ptrCast(@alignCast(arena[cur..].ptr)))[0..n_vocab];
        cur += tok_bytes;

        cur = try alignUpChecked(cur, @alignOf(u32));
        const tab_bytes = std.math.mul(usize, tok_cap, @sizeOf(u32)) catch return error.BadTokenizer;
        if (cur > arena.len or tab_bytes > arena.len - cur) return error.ArenaTooSmall;
        const tok_table: []u32 = @as([*]u32, @ptrCast(@alignCast(arena[cur..].ptr)))[0..tok_cap];
        @memset(tok_table, 0);
        cur += tab_bytes;

        cur = try alignUpChecked(cur, @alignOf(MergeSlot));
        const merge_bytes = std.math.mul(usize, merge_cap, @sizeOf(MergeSlot)) catch return error.BadTokenizer;
        if (cur > arena.len or merge_bytes > arena.len - cur) return error.ArenaTooSmall;
        const merges: []MergeSlot = @as([*]MergeSlot, @ptrCast(@alignCast(arena[cur..].ptr)))[0..merge_cap];
        for (merges) |*slot| slot.* = .{ .key = 0, .rank = EMPTY_RANK, .merged = 0 };
        cur += merge_bytes;

        cur = try alignUpChecked(cur, @alignOf(u32));
        const work_bytes = BPE_WORK_CAP * @sizeOf(u32);
        if (cur > arena.len or work_bytes * 3 > arena.len - cur) return error.ArenaTooSmall;
        const work_ids: []u32 = @as([*]u32, @ptrCast(@alignCast(arena[cur..].ptr)))[0..BPE_WORK_CAP];
        cur += work_bytes;
        const work_ranks: []u32 = @as([*]u32, @ptrCast(@alignCast(arena[cur..].ptr)))[0..BPE_WORK_CAP];
        cur += work_bytes;
        const work_merged: []u32 = @as([*]u32, @ptrCast(@alignCast(arena[cur..].ptr)))[0..BPE_WORK_CAP];
        cur += work_bytes;

        out.* = .{
            .file = m.file,
            .tokens = tokens,
            .tok_table = tok_table,
            .tok_mask = tok_cap - 1,
            .merges = merges,
            .merge_mask = merge_cap - 1,
            .merge_count = 0,
            .byte_tok_id = [_]u32{EMPTY_RANK} ** 256,
            .specials = [_]u32{0} ** MAX_SPECIALS,
            .special_count = 0,
            .bos_id = @intCast(bos_raw),
            .eos_id = @intCast(eos_raw),
            .unk_id = @intCast(unk_raw),
            .add_bos = m.findBool("tokenizer.ggml.add_bos_token") orelse default_add_bos,
            .ignore_merges = ignore_merges,
            .pre_kind = pre_kind,
            .work_ids = work_ids,
            .work_ranks = work_ranks,
            .work_merged = work_merged,
        };

        const base_addr = @intFromPtr(m.file.ptr);
        for (0..n_vocab) |id| {
            const s = toks_iter.next() orelse return error.BadTokenizer;
            const off_usize = @intFromPtr(s.ptr) - base_addr;
            if (off_usize > std.math.maxInt(u32) or s.len > std.math.maxInt(u16)) return error.BadTokenizer;
            const kind: u8 = if (ttypes_opt) |tt| @intCast(std.math.clamp(tt.get(id), 0, 255)) else @intFromEnum(TokenKind.normal);
            out.tokens[id] = .{ .off = @intCast(off_usize), .len = @intCast(s.len), .kind = kind };
            out.insertToken(@intCast(id), s);
            if ((kind == @intFromEnum(TokenKind.control) or kind == @intFromEnum(TokenKind.user_defined)) and s.len > 0) {
                if (out.special_count < MAX_SPECIALS) {
                    out.specials[out.special_count] = @intCast(id);
                    out.special_count += 1;
                }
            }
        }

        // Precompute direct IDs for all 256 single-byte GPT-2 tokens (fallback to unk_id when
        // a vocab omits unused control / invalid-UTF8 single-byte entries, e.g. SmolLM2).
        for (0..256) |b| {
            var tmp: [4]u8 = undefined;
            const s = encodeUtf8Cp(gpt2_tables.byte_to_cp[b], &tmp);
            out.byte_tok_id[b] = out.findToken(s) orelse out.unk_id;
        }

        // Populate merge hash table: (left_id << 32 | right_id) -> (rank, merged_id).
        if (merges_iter_opt) |mi_init| {
            var mi = mi_init;
            var concat_buf: [512]u8 = undefined;
            var rank: u32 = 0;
            while (mi.next()) |line| : (rank += 1) {
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const a = line[0..sp];
                const b = line[sp + 1 ..];
                if (a.len == 0 or b.len == 0 or a.len + b.len > concat_buf.len) continue;
                const a_id = out.findToken(a) orelse continue;
                const b_id = out.findToken(b) orelse continue;
                @memcpy(concat_buf[0..a.len], a);
                @memcpy(concat_buf[a.len .. a.len + b.len], b);
                const m_id = out.findToken(concat_buf[0 .. a.len + b.len]) orelse continue;
                out.insertMerge(a_id, b_id, rank, m_id);
                out.merge_count += 1;
            }
        }
    }

    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.tokens.len) return &.{};
        const e = self.tokens[id];
        return self.file[e.off .. e.off + e.len];
    }

    pub fn tokenKind(self: *const Tokenizer, id: u32) u8 {
        if (id >= self.tokens.len) return @intFromEnum(TokenKind.unknown);
        return self.tokens[id].kind;
    }

    fn insertToken(self: *Tokenizer, id: u32, s: []const u8) void {
        var slot: usize = @intCast(hashBytes(s) & self.tok_mask);
        for (0..self.tok_table.len) |_| {
            const v = self.tok_table[slot];
            if (v == 0) {
                self.tok_table[slot] = id + 1;
                return;
            }
            if (std.mem.eql(u8, self.tokenBytes(v - 1), s)) return; // keep earliest ID
            slot = (slot + 1) & self.tok_mask;
        }
    }

    pub fn findToken(self: *const Tokenizer, s: []const u8) ?u32 {
        var slot: usize = @intCast(hashBytes(s) & self.tok_mask);
        for (0..self.tok_table.len) |_| {
            const v = self.tok_table[slot];
            if (v == 0) return null;
            if (std.mem.eql(u8, self.tokenBytes(v - 1), s)) return v - 1;
            slot = (slot + 1) & self.tok_mask;
        }
        return null;
    }

    fn insertMerge(self: *Tokenizer, a: u32, b: u32, rank: u32, merged: u32) void {
        const key = (@as(u64, a) << 32) | b;
        var slot: usize = @intCast(hashPair(key) & self.merge_mask);
        for (0..self.merges.len) |_| {
            if (self.merges[slot].rank == EMPTY_RANK) {
                self.merges[slot] = .{ .key = key, .rank = rank, .merged = merged };
                return;
            }
            if (self.merges[slot].key == key) return; // keep earliest (lowest) rank
            slot = (slot + 1) & self.merge_mask;
        }
    }

    fn findMerge(self: *const Tokenizer, a: u32, b: u32) ?struct { rank: u32, merged: u32 } {
        const key = (@as(u64, a) << 32) | b;
        var slot: usize = @intCast(hashPair(key) & self.merge_mask);
        for (0..self.merges.len) |_| {
            const s = self.merges[slot];
            if (s.rank == EMPTY_RANK) return null;
            if (s.key == key) return .{ .rank = s.rank, .merged = s.merged };
            slot = (slot + 1) & self.merge_mask;
        }
        return null;
    }

    /// Hand-written Qwen2/Qwen3 (`max_digits=1`) and Llama-3 (`max_digits=3`) pre-tokenizer.
    /// Regex: (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    ///      | [^\r\n\p{L}\p{N}]?\p{L}+
    ///      | \p{N}{1,max_digits}
    ///      |  ?[^\s\p{L}\p{N}]+[\r\n]*
    ///      | \s*[\r\n]+
    ///      | \s+(?!\S)
    ///      | \s+
    fn nextPieceQwenOrLlama3(text: []const u8, pos: usize, max_digits: usize) usize {
        // Branch 1: English contractions
        if (text[pos] == '\'' and pos + 1 < text.len) {
            const c1 = asciiLower(text[pos + 1]);
            if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return pos + 2;
            if (pos + 2 < text.len) {
                const c2 = asciiLower(text[pos + 2]);
                if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                    return pos + 3;
                }
            }
        }

        const d0 = decodeUtf8(text[pos..]);
        const is_l0 = uni.isLetter(d0.cp);
        const is_n0 = uni.isNumber(d0.cp);
        const is_s0 = uni.isWhitespace(d0.cp);

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_l0) {
            var p = pos + d0.len;
            while (p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (!uni.isLetter(d.cp)) break;
                p += d.len;
            }
            return p;
        }
        if (d0.cp != '\r' and d0.cp != '\n' and !is_n0 and pos + d0.len < text.len) {
            const d1 = decodeUtf8(text[pos + d0.len ..]);
            if (uni.isLetter(d1.cp)) {
                var p = pos + d0.len + d1.len;
                while (p < text.len) {
                    const d = decodeUtf8(text[p..]);
                    if (!uni.isLetter(d.cp)) break;
                    p += d.len;
                }
                return p;
            }
        }

        // Branch 3: \p{N} (Qwen2) or \p{N}{1,3} (Llama-3)
        if (is_n0) {
            var p = pos + d0.len;
            var cnt: usize = 1;
            while (cnt < max_digits and p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (!uni.isNumber(d.cp)) break;
                p += d.len;
                cnt += 1;
            }
            return p;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            var p = pos;
            var matched_punct = false;
            if (d0.cp == ' ' and pos + 1 < text.len) {
                const d1 = decodeUtf8(text[pos + 1 ..]);
                if (!uni.isWhitespace(d1.cp) and !uni.isLetter(d1.cp) and !uni.isNumber(d1.cp)) {
                    p = pos + 1 + d1.len;
                    matched_punct = true;
                }
            } else if (!is_s0 and !is_l0 and !is_n0) {
                p = pos + d0.len;
                matched_punct = true;
            }
            if (matched_punct) {
                while (p < text.len) {
                    const d = decodeUtf8(text[p..]);
                    if (uni.isWhitespace(d.cp) or uni.isLetter(d.cp) or uni.isNumber(d.cp)) break;
                    p += d.len;
                }
                while (p < text.len and (text[p] == '\r' or text[p] == '\n')) p += 1;
                return p;
            }
        }

        // Branch 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_s0) {
            var p = pos;
            var last_rn_end: usize = pos;
            var prev_start: usize = pos;
            var count: usize = 0;
            while (p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (!uni.isWhitespace(d.cp)) break;
                prev_start = p;
                p += d.len;
                count += 1;
                if (d.cp == '\r' or d.cp == '\n') last_rn_end = p;
            }
            if (last_rn_end > pos) return last_rn_end; // Branch 5
            if (p == text.len) return p; // Branch 6 at EOF
            if (count >= 2) return prev_start; // Branch 6: \s+(?!\S) leaves final space
            return p; // Branch 7: single \s before non-matching \S (e.g. digit)
        }

        return pos + d0.len;
    }

    /// Hand-written GPT-2 / SmolLM2 stage-2 pre-tokenizer:
    /// Regex: 's|'t|'re|'ve|'m|'ll|'d |  ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+ | \s+(?!\S) | \s+
    fn nextPieceGpt2(text: []const u8, pos: usize) usize {
        if (text[pos] == '\'' and pos + 1 < text.len) {
            const c1 = text[pos + 1];
            if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return pos + 2;
            if (pos + 2 < text.len) {
                const c2 = text[pos + 2];
                if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                    return pos + 3;
                }
            }
        }

        const d0 = decodeUtf8(text[pos..]);
        const is_l0 = uni.isLetter(d0.cp);
        const is_n0 = uni.isNumber(d0.cp);
        const is_s0 = uni.isWhitespace(d0.cp);

        //  ?\p{L}+
        if (is_l0) {
            var p = pos + d0.len;
            while (p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (!uni.isLetter(d.cp)) break;
                p += d.len;
            }
            return p;
        }
        if (d0.cp == ' ' and pos + 1 < text.len) {
            const d1 = decodeUtf8(text[pos + 1 ..]);
            if (uni.isLetter(d1.cp)) {
                var p = pos + 1 + d1.len;
                while (p < text.len) {
                    const d = decodeUtf8(text[p..]);
                    if (!uni.isLetter(d.cp)) break;
                    p += d.len;
                }
                return p;
            }
            if (uni.isNumber(d1.cp)) {
                var p = pos + 1 + d1.len;
                while (p < text.len) {
                    const d = decodeUtf8(text[p..]);
                    if (!uni.isNumber(d.cp)) break;
                    p += d.len;
                }
                return p;
            }
            if (!uni.isWhitespace(d1.cp)) {
                var p = pos + 1 + d1.len;
                while (p < text.len) {
                    const d = decodeUtf8(text[p..]);
                    if (uni.isWhitespace(d.cp) or uni.isLetter(d.cp) or uni.isNumber(d.cp)) break;
                    p += d.len;
                }
                return p;
            }
        }

        // \p{N}+
        if (is_n0) {
            var p = pos + d0.len;
            while (p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (!uni.isNumber(d.cp)) break;
                p += d.len;
            }
            return p;
        }

        // [^\s\p{L}\p{N}]+
        if (!is_s0 and !is_l0 and !is_n0) {
            var p = pos + d0.len;
            while (p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (uni.isWhitespace(d.cp) or uni.isLetter(d.cp) or uni.isNumber(d.cp)) break;
                p += d.len;
            }
            return p;
        }

        // \s+(?!\S) | \s+
        if (is_s0) {
            var p = pos;
            var prev_start: usize = pos;
            var count: usize = 0;
            while (p < text.len) {
                const d = decodeUtf8(text[p..]);
                if (!uni.isWhitespace(d.cp)) break;
                prev_start = p;
                p += d.len;
                count += 1;
            }
            if (p == text.len) return p;
            if (count >= 2) return prev_start;
            return p;
        }

        return pos + d0.len;
    }

    fn encodeBpeChunk(self: *Tokenizer, piece: []const u8, out: []u32, out_len: *usize) Error!void {
        if (piece.len == 0) return;

        // Llama-3 (`ignore_merges = true`): check exact byte-encoded whole piece in vocab first.
        if (self.ignore_merges and piece.len <= 256) {
            var enc_buf: [512]u8 = undefined;
            var enc_len: usize = 0;
            var tmp: [4]u8 = undefined;
            for (piece) |b| {
                const s = encodeUtf8Cp(gpt2_tables.byte_to_cp[b], &tmp);
                @memcpy(enc_buf[enc_len .. enc_len + s.len], s);
                enc_len += s.len;
            }
            if (self.findToken(enc_buf[0..enc_len])) |whole_id| {
                if (out_len.* + 1 > out.len) return error.OutputTooSmall;
                out[out_len.*] = whole_id;
                out_len.* += 1;
                return;
            }
        }

        const n0 = piece.len;
        for (piece, 0..) |b, i| self.work_ids[i] = self.byte_tok_id[b];

        var n = n0;
        if (n >= 2) {
            for (0..n - 1) |i| {
                if (self.findMerge(self.work_ids[i], self.work_ids[i + 1])) |m| {
                    self.work_ranks[i] = m.rank;
                    self.work_merged[i] = m.merged;
                } else {
                    self.work_ranks[i] = EMPTY_RANK;
                }
            }
            while (n >= 2) {
                var best_rank: u32 = EMPTY_RANK;
                var best_i: usize = 0;
                for (0..n - 1) |i| {
                    const r = self.work_ranks[i];
                    if (r < best_rank) {
                        best_rank = r;
                        best_i = i;
                    }
                }
                if (best_rank == EMPTY_RANK) break;

                self.work_ids[best_i] = self.work_merged[best_i];
                // Compact arrays left by 1 past best_i.
                if (best_i + 2 < n) {
                    std.mem.copyForwards(u32, self.work_ids[best_i + 1 .. n - 1], self.work_ids[best_i + 2 .. n]);
                    std.mem.copyForwards(u32, self.work_ranks[best_i + 1 .. n - 2], self.work_ranks[best_i + 2 .. n - 1]);
                    std.mem.copyForwards(u32, self.work_merged[best_i + 1 .. n - 2], self.work_merged[best_i + 2 .. n - 1]);
                }
                n -= 1;

                // Refresh only the two neighboring pairs affected by the merge.
                if (best_i > 0) {
                    if (self.findMerge(self.work_ids[best_i - 1], self.work_ids[best_i])) |m| {
                        self.work_ranks[best_i - 1] = m.rank;
                        self.work_merged[best_i - 1] = m.merged;
                    } else self.work_ranks[best_i - 1] = EMPTY_RANK;
                }
                if (best_i + 1 < n) {
                    if (self.findMerge(self.work_ids[best_i], self.work_ids[best_i + 1])) |m| {
                        self.work_ranks[best_i] = m.rank;
                        self.work_merged[best_i] = m.merged;
                    } else self.work_ranks[best_i] = EMPTY_RANK;
                }
            }
        }

        if (out_len.* + n > out.len) return error.OutputTooSmall;
        @memcpy(out[out_len.* .. out_len.* + n], self.work_ids[0..n]);
        out_len.* += n;
    }

    fn encodePieceBounded(self: *Tokenizer, piece: []const u8, out: []u32, out_len: *usize) Error!void {
        var seg = piece;
        while (seg.len > BPE_WORK_CAP) {
            try self.encodeBpeChunk(seg[0..BPE_WORK_CAP], out, out_len);
            seg = seg[BPE_WORK_CAP..];
        }
        try self.encodeBpeChunk(seg, out, out_len);
    }

    fn encodeGpt2Span(self: *Tokenizer, text: []const u8, out: []u32, out_len: *usize) Error!void {
        var pos: usize = 0;
        while (pos < text.len) {
            const end = nextPieceGpt2(text, pos);
            try self.encodePieceBounded(text[pos..end], out, out_len);
            pos = end;
        }
    }

    fn encodeNormal(self: *Tokenizer, text: []const u8, out: []u32, out_len: *usize) Error!void {
        switch (self.pre_kind) {
            .qwen2, .llama3 => {
                const max_digits: usize = if (self.pre_kind == .llama3) 3 else 1;
                var pos: usize = 0;
                while (pos < text.len) {
                    const end = nextPieceQwenOrLlama3(text, pos, max_digits);
                    try self.encodePieceBounded(text[pos..end], out, out_len);
                    pos = end;
                }
            },
            .gpt2 => try self.encodeGpt2Span(text, out, out_len),
            .smollm => {
                // Stage 1: isolate each single `\p{N}`; Stage 2: GPT-2 regex on each non-number span.
                var span_start: usize = 0;
                var pos: usize = 0;
                while (pos < text.len) {
                    const d = decodeUtf8(text[pos..]);
                    if (uni.isNumber(d.cp)) {
                        if (pos > span_start) {
                            try self.encodeGpt2Span(text[span_start..pos], out, out_len);
                        }
                        try self.encodePieceBounded(text[pos .. pos + d.len], out, out_len);
                        pos += d.len;
                        span_start = pos;
                    } else {
                        pos += d.len;
                    }
                }
                if (span_start < text.len) {
                    try self.encodeGpt2Span(text[span_start..], out, out_len);
                }
            },
        }
    }

    /// Encode UTF-8 text into token IDs. Returns the number of tokens written to `out`.
    pub fn encode(self: *Tokenizer, text: []const u8, out: []u32, parse_special: bool) Error!usize {
        var out_len: usize = 0;
        if (self.add_bos) {
            const bos_s = self.tokenBytes(self.bos_id);
            const already_has_bos = parse_special and bos_s.len > 0 and std.mem.startsWith(u8, text, bos_s);
            if (!already_has_bos) {
                if (out_len >= out.len) return error.OutputTooSmall;
                out[out_len] = self.bos_id;
                out_len += 1;
            }
        }
        if (!parse_special or self.special_count == 0) {
            try self.encodeNormal(text, out, &out_len);
            return out_len;
        }

        var pos: usize = 0;
        while (pos < text.len) {
            var best_pos: usize = text.len;
            var best_len: usize = 0;
            var best_id: u32 = 0;
            for (self.specials[0..self.special_count]) |sid| {
                const sp = self.tokenBytes(sid);
                if (std.mem.indexOf(u8, text[pos..], sp)) |rel| {
                    const abs = pos + rel;
                    if (abs < best_pos or (abs == best_pos and sp.len > best_len)) {
                        best_pos = abs;
                        best_len = sp.len;
                        best_id = sid;
                    }
                }
            }
            if (best_pos > pos) {
                try self.encodeNormal(text[pos..best_pos], out, &out_len);
            }
            if (best_pos == text.len) break;
            if (out_len >= out.len) return error.OutputTooSmall;
            out[out_len] = best_id;
            out_len += 1;
            pos = best_pos + best_len;
        }
        return out_len;
    }

    /// Decode a single token ID into raw UTF-8 bytes in `buf`. Returns slice written.
    pub fn decodeToken(self: *const Tokenizer, id: u32, buf: []u8, include_special: bool) Error![]const u8 {
        if (id >= self.tokens.len) return error.BadTokenizer;
        const kind = self.tokens[id].kind;
        const raw = self.tokenBytes(id);
        if (kind == @intFromEnum(TokenKind.control) or kind == @intFromEnum(TokenKind.user_defined)) {
            if (!include_special) return buf[0..0];
            if (raw.len > buf.len) return error.OutputTooSmall;
            @memcpy(buf[0..raw.len], raw);
            return buf[0..raw.len];
        }
        var n: usize = 0;
        var pos: usize = 0;
        while (pos < raw.len) {
            const d = decodeUtf8(raw[pos..]);
            pos += d.len;
            if (d.cp < gpt2_tables.cp_to_byte.len) {
                const entry = gpt2_tables.cp_to_byte[d.cp];
                if (entry & 0x100 != 0) {
                    if (n >= buf.len) return error.OutputTooSmall;
                    buf[n] = @truncate(entry);
                    n += 1;
                    continue;
                }
            }
            // Fallback: copy UTF-8 bytes as-is if not in GPT-2 byte table.
            if (n + d.len > buf.len) return error.OutputTooSmall;
            @memcpy(buf[n .. n + d.len], raw[pos - d.len .. pos]);
            n += d.len;
        }
        return buf[0..n];
    }

    pub fn print(self: *const Tokenizer) void {
        serial.write("tok: ");
        serial.dec(self.tokens.len);
        serial.write(" tokens, ");
        serial.dec(self.merge_count);
        serial.write(" merges, ");
        serial.dec(self.special_count);
        serial.write(" specials, eos ");
        serial.dec(self.eos_id);
        serial.write("\n");
    }
};
