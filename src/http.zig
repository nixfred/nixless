//! Pure-Zig, zero-heap, soft-float-safe HTTP/1.1 + JSON + SSE module (PRD sections 8 & 12).
//! Runs inside the kernel and directly in host `zig build test` without panicking on bad input.
const std = @import("std");

pub const MAX_REQ_BYTES: usize = 65536;
pub const MAX_STOP_STRINGS: usize = 4;
pub const MAX_STOP_LEN: usize = 64;

pub const Method = enum { get, post, other };

pub const Request = struct {
    method: Method,
    path: []const u8,
    body: []const u8,
    auth_token: []const u8,
    total_len: usize,
    close: bool,
};

pub const ParseResult = union(enum) {
    incomplete,
    ready: Request,
    err: u16, // 400, 411, 413
};

fn asciiEqIgnoreCase(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        const la = if (ca >= 'A' and ca <= 'Z') ca + 32 else ca;
        const lb = if (cb >= 'A' and cb <= 'Z') cb + 32 else cb;
        if (la != lb) return false;
    }
    return true;
}

fn asciiContainsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > hay.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (asciiEqIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn trimWs(s: []const u8) []const u8 {
    var lo: usize = 0;
    var hi: usize = s.len;
    while (lo < hi and (s[lo] == ' ' or s[lo] == '\t' or s[lo] == '\r')) lo += 1;
    while (hi > lo and (s[hi - 1] == ' ' or s[hi - 1] == '\t' or s[hi - 1] == '\r')) hi -= 1;
    return s[lo..hi];
}

/// Parse an HTTP/1.1 request from `buf` (PRD 8 M4a: Content-Length bodies only, 411 on chunked, 413 on >64 KiB).
pub fn parseRequest(buf: []const u8) ParseResult {
    if (buf.len > MAX_REQ_BYTES) return .{ .err = 413 };
    const hdr_end_pos = std.mem.indexOf(u8, buf, "\r\n\r\n") orelse {
        if (buf.len >= 8192) return .{ .err = 413 };
        return .incomplete;
    };
    const hdr_bytes = buf[0..hdr_end_pos];
    const body_start = hdr_end_pos + 4;

    const first_crlf = std.mem.indexOf(u8, hdr_bytes, "\r\n") orelse hdr_bytes.len;
    const req_line = hdr_bytes[0..first_crlf];
    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return .{ .err = 400 };
    const rest1 = req_line[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest1, ' ') orelse return .{ .err = 400 };

    const method_s = req_line[0..sp1];
    const raw_target = rest1[0..sp2];
    const ver_s = rest1[sp2 + 1 ..];
    if (!std.mem.eql(u8, ver_s, "HTTP/1.1") and !std.mem.eql(u8, ver_s, "HTTP/1.0")) return .{ .err = 400 };
    if (raw_target.len == 0 or raw_target[0] != '/') return .{ .err = 400 };

    const path = if (std.mem.indexOfScalar(u8, raw_target, '?')) |q| raw_target[0..q] else raw_target;
    const method: Method = if (std.mem.eql(u8, method_s, "GET"))
        .get
    else if (std.mem.eql(u8, method_s, "POST"))
        .post
    else
        .other;

    var content_len: usize = 0;
    var has_content_len = false;
    var close = std.mem.eql(u8, ver_s, "HTTP/1.0");
    var auth_token: []const u8 = "";

    var pos = if (first_crlf < hdr_bytes.len) first_crlf + 2 else hdr_bytes.len;
    while (pos < hdr_bytes.len) {
        const next_rel = std.mem.indexOf(u8, hdr_bytes[pos..], "\r\n");
        const line = if (next_rel) |r| hdr_bytes[pos .. pos + r] else hdr_bytes[pos..];
        pos = if (next_rel) |r| pos + r + 2 else hdr_bytes.len;
        if (line.len == 0) continue;
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse return .{ .err = 400 };
        const name = trimWs(line[0..colon]);
        const val = trimWs(line[colon + 1 ..]);
        if (asciiEqIgnoreCase(name, "Content-Length")) {
            if (has_content_len) return .{ .err = 400 };
            const parsed = std.fmt.parseInt(usize, val, 10) catch return .{ .err = 400 };
            content_len = parsed;
            has_content_len = true;
        } else if (asciiEqIgnoreCase(name, "Transfer-Encoding")) {
            if (asciiContainsIgnoreCase(val, "chunked")) return .{ .err = 411 };
            return .{ .err = 400 };
        } else if (asciiEqIgnoreCase(name, "Connection")) {
            if (asciiContainsIgnoreCase(val, "close")) {
                close = true;
            } else if (asciiContainsIgnoreCase(val, "keep-alive")) {
                close = false;
            }
        } else if (asciiEqIgnoreCase(name, "Authorization")) {
            if (val.len > 7 and asciiEqIgnoreCase(val[0..7], "Bearer ")) {
                auth_token = trimWs(val[7..]);
            }
        }
    }

    if (method == .post and !has_content_len) return .{ .err = 411 };
    if (content_len > MAX_REQ_BYTES -| body_start) return .{ .err = 413 };
    const total_len = body_start + content_len;
    if (total_len > MAX_REQ_BYTES) return .{ .err = 413 };
    if (buf.len < total_len) return .incomplete;

    return .{ .ready = .{
        .method = method,
        .path = path,
        .body = buf[body_start..total_len],
        .auth_token = auth_token,
        .total_len = total_len,
        .close = close,
    } };
}

// --- Zero-heap fixed-buffer Writer ---

pub const BufWriter = struct {
    buf: []u8,
    pos: usize = 0,
    overflow: bool = false,

    pub fn init(buf: []u8) BufWriter {
        return .{ .buf = buf };
    }

    pub fn written(self: *const BufWriter) []const u8 {
        return self.buf[0..self.pos];
    }

    pub fn byte(self: *BufWriter, c: u8) void {
        if (self.pos < self.buf.len) {
            self.buf[self.pos] = c;
            self.pos += 1;
        } else {
            self.overflow = true;
        }
    }

    pub fn str(self: *BufWriter, s: []const u8) void {
        if (self.pos + s.len <= self.buf.len) {
            @memcpy(self.buf[self.pos .. self.pos + s.len], s);
            self.pos += s.len;
        } else {
            self.overflow = true;
        }
    }

    pub fn dec(self: *BufWriter, n_in: u64) void {
        var tmp: [24]u8 = undefined;
        var i: usize = tmp.len;
        var n = n_in;
        while (true) {
            i -= 1;
            tmp[i] = '0' + @as(u8, @intCast(n % 10));
            n /= 10;
            if (n == 0) break;
        }
        self.str(tmp[i..]);
    }

    pub fn hex(self: *BufWriter, n_in: u64) void {
        const digits = "0123456789abcdef";
        var tmp: [16]u8 = undefined;
        var i: usize = tmp.len;
        var n = n_in;
        while (true) {
            i -= 1;
            tmp[i] = digits[@intCast(n & 0xF)];
            n >>= 4;
            if (n == 0) break;
        }
        self.str(tmp[i..]);
    }

    pub fn tenths(self: *BufWriter, x10: u64) void {
        self.dec(x10 / 10);
        self.byte('.');
        self.dec(x10 % 10);
    }

    /// Format a signed 4-decimal fixed-point integer (e.g. `-1234` -> `-0.1234`) without floats.
    pub fn fixed4(self: *BufWriter, val_x10000: i32) void {
        var mag: u64 = 0;
        if (val_x10000 < 0) {
            self.byte('-');
            mag = @intCast(-@as(i64, val_x10000));
        } else {
            mag = @intCast(val_x10000);
        }
        self.dec(mag / 10000);
        self.byte('.');
        const frac = mag % 10000;
        self.byte('0' + @as(u8, @intCast((frac / 1000) % 10)));
        self.byte('0' + @as(u8, @intCast((frac / 100) % 10)));
        self.byte('0' + @as(u8, @intCast((frac / 10) % 10)));
        self.byte('0' + @as(u8, @intCast(frac % 10)));
    }

    /// Write a JSON-quoted, properly escaped string (RFC 8259).
    pub fn jsonStr(self: *BufWriter, s: []const u8) void {
        const digits = "0123456789abcdef";
        self.byte('"');
        for (s) |c| {
            switch (c) {
                '"' => self.str("\\\""),
                '\\' => self.str("\\\\"),
                '\n' => self.str("\\n"),
                '\r' => self.str("\\r"),
                '\t' => self.str("\\t"),
                0x08 => self.str("\\b"),
                0x0C => self.str("\\f"),
                else => {
                    if (c < 0x20) {
                        self.str("\\u00");
                        self.byte(digits[c >> 4]);
                        self.byte(digits[c & 0xF]);
                    } else {
                        self.byte(c);
                    }
                },
            }
        }
        self.byte('"');
    }
};

// --- Minimal RFC 8259 JSON parser (soft-float safe: parses decimals as x1000 integers) ---

pub const MAX_LOGPROBS_TOP: usize = 16;

pub const ApiParams = struct {
    prompt_len: usize = 0,
    max_tokens: u32 = 64,
    temp_x1000: u32 = 0, // 0 = greedy
    top_p_x1000: u32 = 1000, // 1.0
    top_k: u32 = 0,
    min_p_x1000: u32 = 0, // 0 = disabled
    rep_penalty_x1000: u32 = 1000, // 1.0 = disabled
    logprobs_top: u32 = 0, // 0 = disabled, max 16
    seed: u64 = 1,
    stream: bool = false,
    return_token_ids: bool = false,
    stop_buf: [MAX_STOP_STRINGS][MAX_STOP_LEN]u8 = undefined,
    stop_lens: [MAX_STOP_STRINGS]usize = [_]usize{0} ** MAX_STOP_STRINGS,
    stop_count: usize = 0,

    pub fn stopSlice(self: *const ApiParams, idx: usize) []const u8 {
        return self.stop_buf[idx][0..self.stop_lens[idx]];
    }
};

const JsonCursor = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipWs(self: *JsonCursor) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => self.pos += 1,
                else => break,
            }
        }
    }

    fn peek(self: *JsonCursor) ?u8 {
        self.skipWs();
        return if (self.pos < self.src.len) self.src[self.pos] else null;
    }

    fn expect(self: *JsonCursor, ch: u8) bool {
        self.skipWs();
        if (self.pos < self.src.len and self.src[self.pos] == ch) {
            self.pos += 1;
            return true;
        }
        return false;
    }

    fn hexDigit(c: u8) ?u16 {
        if (c >= '0' and c <= '9') return c - '0';
        if (c >= 'a' and c <= 'f') return c - 'a' + 10;
        if (c >= 'A' and c <= 'F') return c - 'A' + 10;
        return null;
    }

    fn writeUtf8(w: *BufWriter, cp: u21) void {
        if (cp < 0x80) {
            w.byte(@intCast(cp));
        } else if (cp < 0x800) {
            w.byte(@intCast(0xC0 | (cp >> 6)));
            w.byte(@intCast(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            w.byte(@intCast(0xE0 | (cp >> 12)));
            w.byte(@intCast(0x80 | ((cp >> 6) & 0x3F)));
            w.byte(@intCast(0x80 | (cp & 0x3F)));
        } else {
            w.byte(@intCast(0xF0 | (cp >> 18)));
            w.byte(@intCast(0x80 | ((cp >> 12) & 0x3F)));
            w.byte(@intCast(0x80 | ((cp >> 6) & 0x3F)));
            w.byte(@intCast(0x80 | (cp & 0x3F)));
        }
    }

    fn readStringInto(self: *JsonCursor, w: *BufWriter) bool {
        if (!self.expect('"')) return false;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            self.pos += 1;
            if (c == '"') return true;
            if (c == '\\') {
                if (self.pos >= self.src.len) return false;
                const esc = self.src[self.pos];
                self.pos += 1;
                switch (esc) {
                    '"', '\\', '/' => w.byte(esc),
                    'b' => w.byte(0x08),
                    'f' => w.byte(0x0C),
                    'n' => w.byte('\n'),
                    'r' => w.byte('\r'),
                    't' => w.byte('\t'),
                    'u' => {
                        if (self.pos + 4 > self.src.len) return false;
                        const d0 = hexDigit(self.src[self.pos]) orelse return false;
                        const d1 = hexDigit(self.src[self.pos + 1]) orelse return false;
                        const d2 = hexDigit(self.src[self.pos + 2]) orelse return false;
                        const d3 = hexDigit(self.src[self.pos + 3]) orelse return false;
                        self.pos += 4;
                        var cp: u21 = (@as(u21, d0) << 12) | (@as(u21, d1) << 8) | (@as(u21, d2) << 4) | d3;
                        if (cp >= 0xD800 and cp <= 0xDBFF) {
                            // Combine UTF-16 high + low surrogate pair (\uXXXX\uYYYY) per RFC 8259.
                            if (self.pos + 6 > self.src.len or self.src[self.pos] != '\\' or self.src[self.pos + 1] != 'u') return false;
                            self.pos += 2;
                            const l0 = hexDigit(self.src[self.pos]) orelse return false;
                            const l1 = hexDigit(self.src[self.pos + 1]) orelse return false;
                            const l2 = hexDigit(self.src[self.pos + 2]) orelse return false;
                            const l3 = hexDigit(self.src[self.pos + 3]) orelse return false;
                            self.pos += 4;
                            const lo: u21 = (@as(u21, l0) << 12) | (@as(u21, l1) << 8) | (@as(u21, l2) << 4) | l3;
                            if (lo < 0xDC00 or lo > 0xDFFF) return false;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        } else if (cp >= 0xDC00 and cp <= 0xDFFF) {
                            return false; // lone low surrogate
                        }
                        writeUtf8(w, cp);
                    },
                    else => return false,
                }
            } else {
                if (c < 0x20) return false; // RFC 8259 forbids unescaped control characters
                w.byte(c);
            }
        }
        return false;
    }

    fn readUint(self: *JsonCursor) ?u64 {
        self.skipWs();
        if (self.pos >= self.src.len) return null;
        if (self.src[self.pos] == '-') return null;
        var val: u64 = 0;
        var digits: usize = 0;
        while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
            val = val *| 10 +| (self.src[self.pos] - '0');
            self.pos += 1;
            digits += 1;
        }
        if (digits == 0) return null;
        // Skip optional fractional/exponent part cleanly if caller passed e.g. 64.0
        if (self.pos < self.src.len and self.src[self.pos] == '.') {
            self.pos += 1;
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
        }
        return val;
    }

    /// Parse non-negative JSON decimal into fixed-point thousandths (e.g. `0.7` -> `700`, `1` -> `1000`).
    fn readFixed1000(self: *JsonCursor) ?u32 {
        self.skipWs();
        if (self.pos >= self.src.len or self.src[self.pos] == '-') return null;
        var whole: u32 = 0;
        var digits: usize = 0;
        while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
            whole = whole *| 10 +| (self.src[self.pos] - '0');
            self.pos += 1;
            digits += 1;
        }
        if (digits == 0) return null;
        var frac: u32 = 0;
        if (self.pos < self.src.len and self.src[self.pos] == '.') {
            self.pos += 1;
            var scale: u32 = 100;
            while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') {
                if (scale > 0) {
                    frac += (self.src[self.pos] - '0') * scale;
                    scale /= 10;
                }
                self.pos += 1;
            }
        }
        return whole *| 1000 +| frac;
    }

    fn readBool(self: *JsonCursor) ?bool {
        self.skipWs();
        if (std.mem.startsWith(u8, self.src[self.pos..], "true")) {
            self.pos += 4;
            return true;
        }
        if (std.mem.startsWith(u8, self.src[self.pos..], "false")) {
            self.pos += 5;
            return false;
        }
        return null;
    }

    fn skipValue(self: *JsonCursor, depth: usize) bool {
        if (depth > 16) return false;
        const ch = self.peek() orelse return false;
        switch (ch) {
            '"' => {
                var dummy: [1]u8 = undefined;
                var w = BufWriter.init(&dummy);
                return self.readStringInto(&w);
            },
            '{' => {
                self.pos += 1;
                if (self.expect('}')) return true;
                while (true) {
                    var dummy: [1]u8 = undefined;
                    var w = BufWriter.init(&dummy);
                    if (!self.readStringInto(&w)) return false;
                    if (!self.expect(':')) return false;
                    if (!self.skipValue(depth + 1)) return false;
                    if (self.expect(',')) continue;
                    return self.expect('}');
                }
            },
            '[' => {
                self.pos += 1;
                if (self.expect(']')) return true;
                while (true) {
                    if (!self.skipValue(depth + 1)) return false;
                    if (self.expect(',')) continue;
                    return self.expect(']');
                }
            },
            't' => {
                if (!std.mem.startsWith(u8, self.src[self.pos..], "true")) return false;
                self.pos += 4;
                return true;
            },
            'f' => {
                if (!std.mem.startsWith(u8, self.src[self.pos..], "false")) return false;
                self.pos += 5;
                return true;
            },
            'n' => {
                if (!std.mem.startsWith(u8, self.src[self.pos..], "null")) return false;
                self.pos += 4;
                return true;
            },
            '-', '0'...'9' => {
                if (self.src[self.pos] == '-') self.pos += 1;
                var d: usize = 0;
                while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') : (d += 1) self.pos += 1;
                if (d == 0) return false;
                if (self.pos < self.src.len and self.src[self.pos] == '.') {
                    self.pos += 1;
                    while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
                }
                if (self.pos < self.src.len and (self.src[self.pos] == 'e' or self.src[self.pos] == 'E')) {
                    self.pos += 1;
                    if (self.pos < self.src.len and (self.src[self.pos] == '+' or self.src[self.pos] == '-')) self.pos += 1;
                    while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
                }
                return true;
            },
            else => return false,
        }
    }
};

fn parseCommonField(c: *JsonCursor, key: []const u8, out: *ApiParams) ?bool {
    if (std.mem.eql(u8, key, "max_tokens")) {
        const v = c.readUint() orelse return false;
        out.max_tokens = @intCast(std.math.clamp(v, 1, 2048));
        return true;
    } else if (std.mem.eql(u8, key, "temperature")) {
        const v = c.readFixed1000() orelse return false;
        out.temp_x1000 = @min(v, 10_000);
        return true;
    } else if (std.mem.eql(u8, key, "top_p")) {
        const v = c.readFixed1000() orelse return false;
        out.top_p_x1000 = @min(v, 1000);
        return true;
    } else if (std.mem.eql(u8, key, "top_k")) {
        const v = c.readUint() orelse return false;
        out.top_k = @intCast(@min(v, 1024));
        return true;
    } else if (std.mem.eql(u8, key, "min_p")) {
        const v = c.readFixed1000() orelse return false;
        out.min_p_x1000 = @min(v, 1000);
        return true;
    } else if (std.mem.eql(u8, key, "repetition_penalty")) {
        const v = c.readFixed1000() orelse return false;
        out.rep_penalty_x1000 = std.math.clamp(v, 100, 10_000);
        return true;
    } else if (std.mem.eql(u8, key, "logprobs_top")) {
        const v = c.readUint() orelse return false;
        out.logprobs_top = @intCast(@min(v, MAX_LOGPROBS_TOP));
        return true;
    } else if (std.mem.eql(u8, key, "seed")) {
        const v = c.readUint() orelse return false;
        out.seed = v;
        return true;
    } else if (std.mem.eql(u8, key, "stream")) {
        out.stream = c.readBool() orelse return false;
        return true;
    } else if (std.mem.eql(u8, key, "return_token_ids")) {
        out.return_token_ids = c.readBool() orelse return false;
        return true;
    } else if (std.mem.eql(u8, key, "stop")) {
        const ch = c.peek() orelse return false;
        if (ch == '"') {
            if (out.stop_count < MAX_STOP_STRINGS) {
                var sw = BufWriter.init(&out.stop_buf[out.stop_count]);
                if (!c.readStringInto(&sw) or sw.overflow) return false;
                if (sw.pos > 0) {
                    out.stop_lens[out.stop_count] = sw.pos;
                    out.stop_count += 1;
                }
            } else return false;
            return true;
        } else if (ch == '[') {
            c.pos += 1;
            if (c.expect(']')) return true;
            while (true) {
                if (out.stop_count < MAX_STOP_STRINGS) {
                    var sw = BufWriter.init(&out.stop_buf[out.stop_count]);
                    if (!c.readStringInto(&sw) or sw.overflow) return false;
                    if (sw.pos > 0) {
                        out.stop_lens[out.stop_count] = sw.pos;
                        out.stop_count += 1;
                    }
                } else return false;
                if (c.expect(',')) continue;
                return c.expect(']');
            }
        } else if (ch == 'n') {
            return c.skipValue(1);
        }
        return false;
    }
    return null;
}

/// Parse `POST /v1/completions` JSON body into `prompt_out` + `ApiParams`.
pub fn parseCompletionsBody(body: []const u8, prompt_out: []u8, out: *ApiParams) bool {
    out.* = .{};
    var c: JsonCursor = .{ .src = body };
    if (!c.expect('{')) return false;
    var got_prompt = false;
    if (c.expect('}')) return false;
    while (true) {
        var kbuf: [64]u8 = undefined;
        var kw = BufWriter.init(&kbuf);
        if (!c.readStringInto(&kw) or kw.overflow) return false;
        if (!c.expect(':')) return false;
        const key = kw.written();
        if (std.mem.eql(u8, key, "prompt")) {
            var pw = BufWriter.init(prompt_out);
            if (!c.readStringInto(&pw) or pw.overflow) return false;
            out.prompt_len = pw.pos;
            got_prompt = true;
        } else if (parseCommonField(&c, key, out)) |ok| {
            if (!ok) return false;
        } else {
            if (!c.skipValue(1)) return false;
        }
        if (c.expect(',')) continue;
        if (!c.expect('}')) return false;
        break;
    }
    return got_prompt;
}

pub const ChatFormat = enum(u8) {
    qwen3,
    chatml,
    llama3,
};

/// Parse `POST /v1/chat/completions` JSON body, rendering Qwen3 ChatML directly into `prompt_out`.
pub fn parseChatBody(body: []const u8, prompt_out: []u8, out: *ApiParams) bool {
    return parseChatBodyEx(body, prompt_out, out, .qwen3);
}

/// Parse `POST /v1/chat/completions` JSON body using the active model's chat template.
pub fn parseChatBodyEx(body: []const u8, prompt_out: []u8, out: *ApiParams, fmt: ChatFormat) bool {
    out.* = .{};
    var c: JsonCursor = .{ .src = body };
    if (!c.expect('{')) return false;
    var got_msgs = false;
    var pw = BufWriter.init(prompt_out);
    if (fmt == .llama3) {
        pw.str("<|begin_of_text|>");
    }
    if (c.expect('}')) return false;
    while (true) {
        var kbuf: [64]u8 = undefined;
        var kw = BufWriter.init(&kbuf);
        if (!c.readStringInto(&kw) or kw.overflow) return false;
        if (!c.expect(':')) return false;
        const key = kw.written();
        if (std.mem.eql(u8, key, "messages")) {
            if (!c.expect('[')) return false;
            if (!c.expect(']')) {
                while (true) {
                    if (!c.expect('{')) return false;
                    var role_buf: [32]u8 = undefined;
                    var role_len: usize = 0;
                    var content_start_pos: usize = 0;
                    var content_len: usize = 0;
                    const hdr_reserve: usize = 96;
                    var content_buf_avail = prompt_out[pw.pos..];
                    if (content_buf_avail.len < hdr_reserve + 64) return false;
                    const tmp_slice = content_buf_avail[hdr_reserve..];
                    var cw = BufWriter.init(tmp_slice);

                    if (!c.expect('}')) {
                        while (true) {
                            var mk: [32]u8 = undefined;
                            var mkw = BufWriter.init(&mk);
                            if (!c.readStringInto(&mkw) or mkw.overflow) return false;
                            if (!c.expect(':')) return false;
                            if (std.mem.eql(u8, mkw.written(), "role")) {
                                var rw = BufWriter.init(&role_buf);
                                if (!c.readStringInto(&rw) or rw.overflow) return false;
                                role_len = rw.pos;
                            } else if (std.mem.eql(u8, mkw.written(), "content")) {
                                cw.pos = 0;
                                if (!c.readStringInto(&cw) or cw.overflow) return false;
                                content_start_pos = pw.pos + hdr_reserve;
                                content_len = cw.pos;
                            } else {
                                if (!c.skipValue(3)) return false;
                            }
                            if (c.expect(',')) continue;
                            if (!c.expect('}')) return false;
                            break;
                        }
                    }
                    if (role_len == 0) return false;
                    const start_pos = pw.pos;
                    switch (fmt) {
                        .qwen3, .chatml => {
                            pw.str("<|im_start|>");
                            pw.str(role_buf[0..role_len]);
                            pw.byte('\n');
                        },
                        .llama3 => {
                            pw.str("<|start_header_id|>");
                            pw.str(role_buf[0..role_len]);
                            pw.str("<|end_header_id|>\n\n");
                        },
                    }
                    if (pw.pos - start_pos > hdr_reserve) return false;
                    if (content_len > 0) {
                        if (pw.pos + content_len > prompt_out.len or content_start_pos + content_len > prompt_out.len) return false;
                        std.mem.copyForwards(u8, prompt_out[pw.pos .. pw.pos + content_len], prompt_out[content_start_pos .. content_start_pos + content_len]);
                        pw.pos += content_len;
                    }
                    switch (fmt) {
                        .qwen3, .chatml => pw.str("<|im_end|>\n"),
                        .llama3 => pw.str("<|eot_id|>"),
                    }
                    if (pw.overflow) return false;
                    got_msgs = true;

                    if (c.expect(',')) continue;
                    if (!c.expect(']')) return false;
                    break;
                }
            }
        } else if (parseCommonField(&c, key, out)) |ok| {
            if (!ok) return false;
        } else {
            if (!c.skipValue(1)) return false;
        }
        if (c.expect(',')) continue;
        if (!c.expect('}')) return false;
        break;
    }
    if (!got_msgs) return false;
    switch (fmt) {
        .qwen3 => pw.str("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        .chatml => pw.str("<|im_start|>assistant\n"),
        .llama3 => pw.str("<|start_header_id|>assistant<|end_header_id|>\n\n"),
    }
    if (pw.overflow) return false;
    out.prompt_len = pw.pos;
    return true;
}

pub fn statusText(code: u16) []const u8 {
    return switch (code) {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Content Too Large",
        503 => "Service Unavailable",
        else => "Internal Server Error",
    };
}

/// Format a complete HTTP/1.1 response with `Content-Length` and keep-alive or close.
pub fn formatHttpResponse(
    out: []u8,
    code: u16,
    content_type: []const u8,
    body: []const u8,
    keep_alive: bool,
) []const u8 {
    var w = BufWriter.init(out);
    w.str("HTTP/1.1 ");
    w.dec(code);
    w.byte(' ');
    w.str(statusText(code));
    w.str("\r\nContent-Type: ");
    w.str(content_type);
    w.str("\r\nContent-Length: ");
    w.dec(body.len);
    w.str(if (keep_alive) "\r\nConnection: keep-alive\r\nKeep-Alive: timeout=30\r\n\r\n" else "\r\nConnection: close\r\n\r\n");
    w.str(body);
    return w.written();
}

pub fn formatErrorBody(out: []u8, message: []const u8, err_type: []const u8) []const u8 {
    var w = BufWriter.init(out);
    w.str("{\"error\":{\"message\":");
    w.jsonStr(message);
    w.str(",\"type\":");
    w.jsonStr(err_type);
    w.str("}}\n");
    return w.written();
}

pub const SSE_HEADERS_CLOSE =
    "HTTP/1.1 200 OK\r\n" ++
    "Content-Type: text/event-stream\r\n" ++
    "Cache-Control: no-cache\r\n" ++
    "Transfer-Encoding: chunked\r\n" ++
    "Connection: close\r\n\r\n";

pub const SSE_HEADERS_KEEPALIVE =
    "HTTP/1.1 200 OK\r\n" ++
    "Content-Type: text/event-stream\r\n" ++
    "Cache-Control: no-cache\r\n" ++
    "Transfer-Encoding: chunked\r\n" ++
    "Connection: keep-alive\r\n\r\n";

pub const SSE_HEADERS = SSE_HEADERS_CLOSE;

/// Wrap `payload` into a single HTTP/1.1 chunk (`<hex>\r\n<payload>\r\n`).
pub fn formatChunk(out: []u8, payload: []const u8) []const u8 {
    var w = BufWriter.init(out);
    w.hex(payload.len);
    w.str("\r\n");
    w.str(payload);
    w.str("\r\n");
    return w.written();
}
