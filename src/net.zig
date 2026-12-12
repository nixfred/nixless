//! Minimal zero-heap RFC network stack (PRD section 8, M4a + M4b):
//! Ethernet II, ARP (RFC 826), IPv4 (RFC 791), ICMP Echo (RFC 792),
//! UDP + DHCP client (RFC 2131), and multi-connection TCP server (RFC 9293 + RFC 6298):
//! up to 16 concurrent connections, RTT-estimated RTO with Karn's algorithm & exponential
//! backoff, fast retransmit, 4-segment out-of-order reassembly, zero-window probing,
//! full FIN/RST state transitions, and HTTP/1.1 keep-alive idle timeouts.
//! Transport-agnostic via `TxFn` + caller-supplied buffer arena so all state transitions
//! run identically in host `zig build test` and bare-metal kernel.
const std = @import("std");

pub const ETH_HDR: usize = 14;
pub const IPV4_HDR: usize = 20;
pub const UDP_HDR: usize = 8;
pub const TCP_HDR: usize = 20;

pub const ETH_TYPE_IPV4: u16 = 0x0800;
pub const ETH_TYPE_ARP: u16 = 0x0806;

pub const IP_PROTO_ICMP: u8 = 1;
pub const IP_PROTO_TCP: u8 = 6;
pub const IP_PROTO_UDP: u8 = 17;

pub const TCP_FIN: u8 = 0x01;
pub const TCP_SYN: u8 = 0x02;
pub const TCP_RST: u8 = 0x04;
pub const TCP_PSH: u8 = 0x08;
pub const TCP_ACK: u8 = 0x10;

pub const LISTEN_PORT: u16 = 8080;
pub const MAX_CONNS: usize = 16;
pub const TCP_MSS: usize = 1460;
pub const TCP_RX_CAP: usize = 65536;
pub const TCP_TX_CAP: usize = 65536;
pub const OOO_SLOTS: usize = 4;
pub const MAX_IN_FLIGHT_MSS: usize = 4;

pub const CONN_ARENA_STRIDE: usize = TCP_RX_CAP + TCP_TX_CAP + OOO_SLOTS * TCP_MSS;
pub const ARENA_BYTES: usize = MAX_CONNS * CONN_ARENA_STRIDE;

// RFC 6298 retransmit & connection lifecycle timers (microseconds)
pub const RTO_INIT_US: u64 = 1_000_000;
pub const RTO_MIN_US: u64 = 200_000;
pub const RTO_MAX_US: u64 = 16_000_000;
pub const RTO_US: u64 = RTO_INIT_US;
pub const MAX_RETRIES: u8 = 8;
pub const IDLE_TIMEOUT_US: u64 = 30_000_000;
pub const FIN_WAIT_2_US: u64 = 5_000_000;
pub const TIME_WAIT_US: u64 = 2_000_000;
pub const ZWP_INIT_US: u64 = 250_000;
pub const ZWP_MAX_US: u64 = 4_000_000;
pub const ZWP_MAX_TRIES: u8 = 12;

pub const BROADCAST_MAC = [6]u8{ 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
pub const ZERO_IP = [4]u8{ 0, 0, 0, 0 };
pub const BROADCAST_IP = [4]u8{ 255, 255, 255, 255 };

pub const TxFn = *const fn (ctx: usize, frame: []const u8) bool;

pub fn rd16be(b: []const u8) u16 {
    return (@as(u16, b[0]) << 8) | b[1];
}
pub fn rd32be(b: []const u8) u32 {
    return (@as(u32, b[0]) << 24) | (@as(u32, b[1]) << 16) | (@as(u32, b[2]) << 8) | b[3];
}
pub fn wr16be(b: []u8, v: u16) void {
    b[0] = @truncate(v >> 8);
    b[1] = @truncate(v);
}
pub fn wr32be(b: []u8, v: u32) void {
    b[0] = @truncate(v >> 24);
    b[1] = @truncate(v >> 16);
    b[2] = @truncate(v >> 8);
    b[3] = @truncate(v);
}

/// RFC 1071 ones'-complement internet checksum over `data` (starting from `init_sum`).
pub fn checksumAdd(init_sum: u32, data: []const u8) u32 {
    var sum = init_sum;
    var i: usize = 0;
    while (i + 1 < data.len) : (i += 2) {
        sum += (@as(u32, data[i]) << 8) | data[i + 1];
    }
    if (i < data.len) {
        sum += @as(u32, data[i]) << 8;
    }
    return sum;
}

pub fn checksumFinish(sum_in: u32) u16 {
    var sum = sum_in;
    while ((sum >> 16) != 0) sum = (sum & 0xFFFF) + (sum >> 16);
    return @truncate(~sum);
}

pub fn ipv4Checksum(hdr: []const u8) u16 {
    return checksumFinish(checksumAdd(0, hdr));
}

pub fn transportChecksum(src_ip: [4]u8, dst_ip: [4]u8, proto: u8, seg: []const u8) u16 {
    var sum: u32 = 0;
    sum += (@as(u32, src_ip[0]) << 8) | src_ip[1];
    sum += (@as(u32, src_ip[2]) << 8) | src_ip[3];
    sum += (@as(u32, dst_ip[0]) << 8) | dst_ip[1];
    sum += (@as(u32, dst_ip[2]) << 8) | dst_ip[3];
    sum += proto;
    sum += @intCast(seg.len);
    sum = checksumAdd(sum, seg);
    return checksumFinish(sum);
}

pub fn ipEq(a: [4]u8, b: [4]u8) bool {
    return a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and a[3] == b[3];
}

pub fn isZeroIp(a: [4]u8) bool {
    return ipEq(a, ZERO_IP);
}

/// Parse dotted IPv4 string `a.b.c.d`.
pub fn parseIp(s: []const u8) ?[4]u8 {
    var out: [4]u8 = .{ 0, 0, 0, 0 };
    var part: usize = 0;
    var val: u32 = 0;
    var digits: usize = 0;
    for (s) |ch| {
        if (ch == '.') {
            if (digits == 0 or part >= 3 or val > 255) return null;
            out[part] = @intCast(val);
            part += 1;
            val = 0;
            digits = 0;
        } else if (ch >= '0' and ch <= '9') {
            val = val * 10 + (ch - '0');
            if (val > 255) return null;
            digits += 1;
        } else return null;
    }
    if (part != 3 or digits == 0 or val > 255) return null;
    out[3] = @intCast(val);
    return out;
}

/// Format IPv4 address into `buf` (at least 15 bytes) and return the written slice.
pub fn formatIp(ip: [4]u8, buf: *[16]u8) []const u8 {
    var pos: usize = 0;
    for (ip, 0..) |oct, i| {
        if (i > 0) {
            buf[pos] = '.';
            pos += 1;
        }
        if (oct >= 100) {
            buf[pos] = '0' + oct / 100;
            pos += 1;
            buf[pos] = '0' + (oct / 10) % 10;
            pos += 1;
            buf[pos] = '0' + oct % 10;
            pos += 1;
        } else if (oct >= 10) {
            buf[pos] = '0' + oct / 10;
            pos += 1;
            buf[pos] = '0' + oct % 10;
            pos += 1;
        } else {
            buf[pos] = '0' + oct;
            pos += 1;
        }
    }
    return buf[0..pos];
}

pub const StaticCfg = struct {
    ip: [4]u8,
    mask: [4]u8 = .{ 255, 255, 255, 0 },
    gw: [4]u8 = ZERO_IP,
};

/// Parse optional static IP flags from kernel cmdline (`ip=a.b.c.d[/prefix]`, `gw=x.y.z.w`).
pub fn parseCmdlineStatic(cmdline: []const u8) ?StaticCfg {
    var ip_opt: ?[4]u8 = null;
    var mask: [4]u8 = .{ 255, 255, 255, 0 };
    var gw: [4]u8 = ZERO_IP;
    var it = std.mem.tokenizeScalar(u8, cmdline, ' ');
    while (it.next()) |tok| {
        if (std.mem.startsWith(u8, tok, "ip=")) {
            const v = tok[3..];
            if (std.mem.indexOfScalar(u8, v, '/')) |slash| {
                ip_opt = parseIp(v[0..slash]);
                const pfx = std.fmt.parseInt(u8, v[slash + 1 ..], 10) catch 24;
                const m32: u32 = if (pfx == 0) 0 else if (pfx >= 32) 0xFFFF_FFFF else (~@as(u32, 0)) << @intCast(32 - pfx);
                wr32be(&mask, m32);
            } else {
                ip_opt = parseIp(v);
            }
        } else if (std.mem.startsWith(u8, tok, "gw=")) {
            if (parseIp(tok[3..])) |g| gw = g;
        }
    }
    const ip = ip_opt orelse return null;
    return .{ .ip = ip, .mask = mask, .gw = gw };
}

const ArpEntry = struct {
    ip: [4]u8 = ZERO_IP,
    mac: [6]u8 = [_]u8{0} ** 6,
    valid: bool = false,
};

pub const DhcpState = enum { disabled, idle, discover_sent, request_sent, bound };

pub const TcpState = enum {
    closed,
    syn_rcvd,
    established,
    close_wait,
    fin_wait_1,
    fin_wait_2,
    closing,
    last_ack,
    time_wait,
};

const OooMeta = struct {
    valid: bool = false,
    seq: u32 = 0,
    len: u16 = 0,
};

pub const TcpConn = struct {
    state: TcpState = .closed,
    generation: u64 = 0, // 64-bit monotonic generation bumped on every accept (zero ABA)
    peer_ip: [4]u8 = ZERO_IP,
    peer_mac: [6]u8 = [_]u8{0} ** 6,
    peer_port: u16 = 0,
    rcv_nxt: u32 = 0,
    snd_una: u32 = 0,
    snd_nxt: u32 = 0,
    peer_wnd: u16 = 16384,
    peer_mss: u16 = TCP_MSS,
    peer_fin: bool = false,
    reset_seen: bool = false,

    // Arena-backed RX, TX, and OOO buffers (bound at Stack.init; zero kernel BSS bloat)
    rx_buf: [*]u8 = undefined,
    rx_len: usize = 0,
    tx_buf: [*]u8 = undefined,
    tx_len: usize = 0, // total queued outbound payload bytes starting at snd_una
    tx_sent: usize = 0, // bytes in tx_buf[0..tx_sent] currently transmitted in flight
    ooo_buf: [*]u8 = undefined,
    ooo: [OOO_SLOTS]OooMeta = [_]OooMeta{.{}} ** OOO_SLOTS,
    ooo_fin_seen: bool = false,
    ooo_fin_seq: u32 = 0,

    // Local close & FIN tracking
    fin_queued: bool = false,
    fin_sent: bool = false,
    fin_acked: bool = false,

    // RFC 6298 RTT/RTO estimator (Karn's algorithm + exponential backoff)
    rtt_have: bool = false,
    srtt_us: u64 = 0,
    rttvar_us: u64 = 0,
    rto_us: u64 = RTO_INIT_US,
    rtt_timing: bool = false,
    rtt_seq: u32 = 0,
    rtt_start_us: u64 = 0,

    // Retransmit timer & fast retransmit
    retrans_active: bool = false,
    retrans_at_us: u64 = 0,
    retrans_tries: u8 = 0,
    dup_acks: u8 = 0,
    last_adv_wnd: u16 = 65535,

    // Zero-window persist probing (RFC 9293 §3.8.6.1)
    zwp_active: bool = false,
    zwp_probe_sent: bool = false,
    zwp_at_us: u64 = 0,
    zwp_interval_us: u64 = ZWP_INIT_US,
    zwp_tries: u8 = 0,

    // Lifecycle timestamps
    last_activity_us: u64 = 0,
    state_enter_us: u64 = 0,

    pub fn bindArena(self: *TcpConn, slice: []u8) void {
        self.rx_buf = slice[0..TCP_RX_CAP].ptr;
        self.tx_buf = slice[TCP_RX_CAP .. TCP_RX_CAP + TCP_TX_CAP].ptr;
        self.ooo_buf = slice[TCP_RX_CAP + TCP_TX_CAP .. CONN_ARENA_STRIDE].ptr;
    }

    pub fn reset(self: *TcpConn) void {
        self.state = .closed;
        self.peer_ip = ZERO_IP;
        self.peer_port = 0;
        self.rx_len = 0;
        self.tx_len = 0;
        self.tx_sent = 0;
        self.peer_fin = false;
        self.reset_seen = false;
        self.fin_queued = false;
        self.fin_sent = false;
        self.fin_acked = false;
        self.rtt_have = false;
        self.srtt_us = 0;
        self.rttvar_us = 0;
        self.rto_us = RTO_INIT_US;
        self.rtt_timing = false;
        self.retrans_active = false;
        self.retrans_tries = 0;
        self.dup_acks = 0;
        self.last_adv_wnd = 65535;
        self.zwp_active = false;
        self.zwp_probe_sent = false;
        self.zwp_interval_us = ZWP_INIT_US;
        self.zwp_tries = 0;
        self.ooo_fin_seen = false;
        for (&self.ooo) |*o| o.valid = false;
    }

    pub fn isAliveForApp(self: *const TcpConn) bool {
        return self.state == .established or self.state == .close_wait;
    }

    pub fn rxData(self: *const TcpConn) []const u8 {
        return self.rx_buf[0..self.rx_len];
    }

    pub fn txAvail(self: *const TcpConn) usize {
        return TCP_TX_CAP - self.tx_len;
    }

    pub fn consumeRx(self: *TcpConn, n: usize) void {
        if (n >= self.rx_len) {
            self.rx_len = 0;
            return;
        }
        const rem = self.rx_len - n;
        std.mem.copyForwards(u8, self.rx_buf[0..rem], self.rx_buf[n..self.rx_len]);
        self.rx_len = rem;
    }

    fn oooSlice(self: *TcpConn, idx: usize) []u8 {
        const off = idx * TCP_MSS;
        return self.ooo_buf[off .. off + TCP_MSS];
    }

    fn advertisedWnd(self: *const TcpConn) u16 {
        const avail = TCP_RX_CAP - self.rx_len;
        return @intCast(@min(avail, 65535));
    }

    fn effectiveMss(self: *const TcpConn) usize {
        return @max(@as(usize, @min(self.peer_mss, TCP_MSS)), 536);
    }

    fn hasUnacked(self: *const TcpConn) bool {
        return self.state == .syn_rcvd or self.tx_sent > 0 or (self.fin_sent and !self.fin_acked);
    }
};

pub const Stack = struct {
    mac: [6]u8 = [_]u8{0} ** 6,
    ip: [4]u8 = ZERO_IP,
    mask: [4]u8 = .{ 255, 255, 255, 0 },
    gw: [4]u8 = ZERO_IP,
    listen_port: u16 = LISTEN_PORT,

    tx_fn: TxFn,
    tx_ctx: usize = 0,
    tx_frame: [1520]u8 = undefined,
    ip_id: u16 = 1,
    isn_seed: u32 = 0x4E49_5831,
    next_gen: u64 = 1,

    arp: [16]ArpEntry = [_]ArpEntry{.{}} ** 16,
    arp_next: usize = 0,

    dhcp_state: DhcpState = .idle,
    dhcp_xid: u32 = 0x4E49_5801,
    dhcp_offered_ip: [4]u8 = ZERO_IP,
    dhcp_server_ip: [4]u8 = ZERO_IP,
    dhcp_retry_at_us: u64 = 0,
    dhcp_renew_at_us: u64 = 0,
    dhcp_lease_s: u32 = 3600,
    dhcp_attempts: u32 = 0,

    conns: [MAX_CONNS]TcpConn = [_]TcpConn{.{}} ** MAX_CONNS,

    // Stats for /metrics
    tcp_accepts: u64 = 0,
    tcp_retransmits: u64 = 0,
    tcp_rst_sent: u64 = 0,
    tcp_zwp_sent: u64 = 0,
    tcp_ooo_buffered: u64 = 0,

    pub fn init(mac: [6]u8, tx_fn: TxFn, tx_ctx: usize, static_cfg: ?StaticCfg, arena: []u8) Stack {
        std.debug.assert(arena.len >= ARENA_BYTES);
        var s: Stack = .{
            .mac = mac,
            .tx_fn = tx_fn,
            .tx_ctx = tx_ctx,
            .dhcp_xid = 0x4E49_0000 | (@as(u32, mac[4]) << 8) | mac[5],
            .isn_seed = 0x5A17_0000 | (@as(u32, mac[3]) << 16) | (@as(u32, mac[4]) << 8) | mac[5],
        };
        for (&s.conns, 0..) |*c, i| {
            const start = i * CONN_ARENA_STRIDE;
            c.bindArena(arena[start .. start + CONN_ARENA_STRIDE]);
        }
        if (static_cfg) |sc| {
            s.ip = sc.ip;
            s.mask = sc.mask;
            s.gw = sc.gw;
            s.dhcp_state = .disabled;
        }
        return s;
    }

    pub fn hasIp(self: *const Stack) bool {
        return !isZeroIp(self.ip);
    }

    pub fn activeConnCount(self: *const Stack) usize {
        var n: usize = 0;
        for (&self.conns) |*c| {
            if (c.state != .closed and c.state != .time_wait) n += 1;
        }
        return n;
    }

    fn arpLearn(self: *Stack, ip: [4]u8, mac: [6]u8) void {
        if (isZeroIp(ip)) return;
        for (&self.arp) |*e| {
            if (e.valid and ipEq(e.ip, ip)) {
                e.mac = mac;
                return;
            }
        }
        self.arp[self.arp_next] = .{ .ip = ip, .mac = mac, .valid = true };
        self.arp_next = (self.arp_next + 1) % self.arp.len;
    }

    fn arpLookup(self: *const Stack, ip: [4]u8) ?[6]u8 {
        for (&self.arp) |*e| {
            if (e.valid and ipEq(e.ip, ip)) return e.mac;
        }
        return null;
    }

    fn nextHop(self: *const Stack, dst_ip: [4]u8) [4]u8 {
        if (ipEq(dst_ip, BROADCAST_IP)) return BROADCAST_IP;
        var same_subnet = true;
        for (0..4) |i| {
            if ((dst_ip[i] & self.mask[i]) != (self.ip[i] & self.mask[i])) {
                same_subnet = false;
                break;
            }
        }
        if (same_subnet or isZeroIp(self.gw)) return dst_ip;
        return self.gw;
    }

    fn resolveMac(self: *const Stack, dst_ip: [4]u8, fallback_mac: ?[6]u8) ?[6]u8 {
        if (ipEq(dst_ip, BROADCAST_IP)) return BROADCAST_MAC;
        const hop = self.nextHop(dst_ip);
        if (self.arpLookup(hop)) |m| return m;
        return fallback_mac;
    }

    fn sendEth(self: *Stack, dst_mac: [6]u8, eth_type: u16, payload_len: usize) bool {
        const total = ETH_HDR + payload_len;
        if (total > self.tx_frame.len) return false;
        @memcpy(self.tx_frame[0..6], &dst_mac);
        @memcpy(self.tx_frame[6..12], &self.mac);
        wr16be(self.tx_frame[12..14], eth_type);
        const wire_len = @max(total, 60);
        if (wire_len > total) @memset(self.tx_frame[total..wire_len], 0);
        return self.tx_fn(self.tx_ctx, self.tx_frame[0..wire_len]);
    }

    fn sendArpPacket(self: *Stack, op: u16, target_mac: [6]u8, target_ip: [4]u8, eth_dst: [6]u8) void {
        var p = self.tx_frame[ETH_HDR .. ETH_HDR + 28];
        wr16be(p[0..2], 1); // Ethernet
        wr16be(p[2..4], ETH_TYPE_IPV4);
        p[4] = 6;
        p[5] = 4;
        wr16be(p[6..8], op);
        @memcpy(p[8..14], &self.mac);
        @memcpy(p[14..18], &self.ip);
        @memcpy(p[18..24], &target_mac);
        @memcpy(p[24..28], &target_ip);
        _ = self.sendEth(eth_dst, ETH_TYPE_ARP, 28);
    }

    pub fn sendArpRequest(self: *Stack, target_ip: [4]u8) void {
        self.sendArpPacket(1, [_]u8{0} ** 6, target_ip, BROADCAST_MAC);
    }

    /// Build IPv4 header around payload already written at `self.tx_frame[ETH_HDR + IPV4_HDR ..]`.
    fn sendIpv4InPlace(self: *Stack, dst_mac: [6]u8, src_ip: [4]u8, dst_ip: [4]u8, proto: u8, payload_len: usize) bool {
        const ip_total = IPV4_HDR + payload_len;
        if (ETH_HDR + ip_total > self.tx_frame.len) return false;
        var hdr = self.tx_frame[ETH_HDR .. ETH_HDR + IPV4_HDR];
        hdr[0] = 0x45; // IPv4, IHL=5 (20 bytes)
        hdr[1] = 0;
        wr16be(hdr[2..4], @intCast(ip_total));
        wr16be(hdr[4..6], self.ip_id);
        self.ip_id +%= 1;
        wr16be(hdr[6..8], 0x4000); // DF
        hdr[8] = 64; // TTL
        hdr[9] = proto;
        hdr[10] = 0;
        hdr[11] = 0;
        @memcpy(hdr[12..16], &src_ip);
        @memcpy(hdr[16..20], &dst_ip);
        wr16be(hdr[10..12], ipv4Checksum(hdr));
        return self.sendEth(dst_mac, ETH_TYPE_IPV4, ip_total);
    }

    // --- DHCP client (RFC 2131) ---

    fn sendDhcp(self: *Stack, msg_type: u8, req_ip: ?[4]u8, server_ip: ?[4]u8) void {
        const udp_off = ETH_HDR + IPV4_HDR;
        const bootp_off = udp_off + UDP_HDR;
        const max_dhcp: usize = 300;
        @memset(self.tx_frame[bootp_off .. bootp_off + max_dhcp], 0);
        var d = self.tx_frame[bootp_off..];
        d[0] = 1; // BOOTREQUEST
        d[1] = 1; // Ethernet
        d[2] = 6; // HLEN
        wr32be(d[4..8], self.dhcp_xid);
        wr16be(d[10..12], 0x8000); // Broadcast flag
        @memcpy(d[28..34], &self.mac);
        d[236] = 99;
        d[237] = 130;
        d[238] = 83;
        d[239] = 99;
        var o: usize = 240;
        d[o] = 53;
        d[o + 1] = 1;
        d[o + 2] = msg_type;
        o += 3;
        if (req_ip) |rip| {
            d[o] = 50;
            d[o + 1] = 4;
            @memcpy(d[o + 2 .. o + 6], &rip);
            o += 6;
        }
        if (server_ip) |sip| {
            d[o] = 54;
            d[o + 1] = 4;
            @memcpy(d[o + 2 .. o + 6], &sip);
            o += 6;
        }
        d[o] = 55;
        d[o + 1] = 2;
        d[o + 2] = 1;
        d[o + 3] = 3;
        o += 4;
        d[o] = 255;
        o += 1;

        const dhcp_len = @max(o, 272);
        const udp_len = UDP_HDR + dhcp_len;
        var udp = self.tx_frame[udp_off .. udp_off + UDP_HDR];
        wr16be(udp[0..2], 68);
        wr16be(udp[2..4], 67);
        wr16be(udp[4..6], @intCast(udp_len));
        wr16be(udp[6..8], 0);
        const csum = transportChecksum(ZERO_IP, BROADCAST_IP, IP_PROTO_UDP, self.tx_frame[udp_off .. udp_off + udp_len]);
        wr16be(udp[6..8], if (csum == 0) 0xFFFF else csum);
        _ = self.sendIpv4InPlace(BROADCAST_MAC, ZERO_IP, BROADCAST_IP, IP_PROTO_UDP, udp_len);
    }

    pub fn dhcpStart(self: *Stack, now_us: u64) void {
        if (self.dhcp_state == .disabled) return;
        self.dhcp_xid +%= 1;
        self.dhcp_state = .discover_sent;
        self.dhcp_attempts = 1;
        self.dhcp_retry_at_us = now_us + 1_000_000;
        self.sendDhcp(1, null, null);
    }

    fn handleDhcp(self: *Stack, payload: []const u8, now_us: u64) void {
        if (self.dhcp_state == .disabled or payload.len < 244) return;
        if (payload[0] != 2) return;
        if (rd32be(payload[4..8]) != self.dhcp_xid) return;
        if (!std.mem.eql(u8, payload[28..34], &self.mac)) return;
        if (payload[236] != 99 or payload[237] != 130 or payload[238] != 83 or payload[239] != 99) return;

        var yiaddr: [4]u8 = undefined;
        @memcpy(&yiaddr, payload[16..20]);

        var msg_type: u8 = 0;
        var server_id: [4]u8 = ZERO_IP;
        var mask: [4]u8 = .{ 255, 255, 255, 0 };
        var gw: [4]u8 = ZERO_IP;
        var lease_s: u32 = 3600;

        var o: usize = 240;
        while (o < payload.len) {
            const code = payload[o];
            o += 1;
            if (code == 0) continue;
            if (code == 255) break;
            if (o >= payload.len) break;
            const olen: usize = payload[o];
            o += 1;
            if (o + olen > payload.len) break;
            switch (code) {
                53 => if (olen >= 1) {
                    msg_type = payload[o];
                },
                54 => if (olen >= 4) {
                    @memcpy(&server_id, payload[o .. o + 4]);
                },
                1 => if (olen >= 4) {
                    @memcpy(&mask, payload[o .. o + 4]);
                },
                3 => if (olen >= 4) {
                    @memcpy(&gw, payload[o .. o + 4]);
                },
                51 => if (olen >= 4) {
                    lease_s = rd32be(payload[o .. o + 4]);
                },
                else => {},
            }
            o += olen;
        }

        if (msg_type == 2 and self.dhcp_state == .discover_sent and !isZeroIp(yiaddr)) {
            self.dhcp_offered_ip = yiaddr;
            self.dhcp_server_ip = if (!isZeroIp(server_id)) server_id else gw;
            self.dhcp_state = .request_sent;
            self.dhcp_retry_at_us = now_us + 1_000_000;
            self.sendDhcp(3, yiaddr, if (!isZeroIp(self.dhcp_server_ip)) self.dhcp_server_ip else null);
        } else if (msg_type == 5 and (self.dhcp_state == .request_sent or self.dhcp_state == .bound) and !isZeroIp(yiaddr)) {
            self.ip = yiaddr;
            self.mask = mask;
            self.gw = gw;
            self.dhcp_lease_s = @max(lease_s, 60);
            self.dhcp_state = .bound;
            self.dhcp_renew_at_us = now_us + @as(u64, self.dhcp_lease_s / 2) * 1_000_000;
            if (!isZeroIp(gw)) self.sendArpRequest(gw);
        }
    }

    // --- TCP helpers (M4b, RFC 9293 + RFC 6298) ---

    fn sendTcpRaw(
        self: *Stack,
        dst_mac: [6]u8,
        dst_ip: [4]u8,
        dst_port: u16,
        seq: u32,
        ack: u32,
        flags: u8,
        wnd: u16,
        payload: []const u8,
        include_mss: bool,
    ) bool {
        const opt_len: usize = if (include_mss) 4 else 0;
        const tcp_hdr_len = TCP_HDR + opt_len;
        const tcp_len = tcp_hdr_len + payload.len;
        const tcp_off = ETH_HDR + IPV4_HDR;
        if (tcp_off + tcp_len > self.tx_frame.len) return false;

        var t = self.tx_frame[tcp_off .. tcp_off + tcp_len];
        wr16be(t[0..2], self.listen_port);
        wr16be(t[2..4], dst_port);
        wr32be(t[4..8], seq);
        wr32be(t[8..12], ack);
        t[12] = @as(u8, @intCast(tcp_hdr_len / 4)) << 4;
        t[13] = flags;
        wr16be(t[14..16], wnd);
        t[16] = 0;
        t[17] = 0;
        t[18] = 0;
        t[19] = 0;
        if (include_mss) {
            t[20] = 2; // MSS option
            t[21] = 4;
            wr16be(t[22..24], TCP_MSS);
        }
        if (payload.len > 0) @memcpy(t[tcp_hdr_len..tcp_len], payload);
        wr16be(t[16..18], transportChecksum(self.ip, dst_ip, IP_PROTO_TCP, t));
        return self.sendIpv4InPlace(dst_mac, self.ip, dst_ip, IP_PROTO_TCP, tcp_len);
    }

    fn sendRstFor(self: *Stack, src_mac: [6]u8, src_ip: [4]u8, src_port: u16, seq: u32, ack: u32, flags: u8, payload_len: usize) void {
        if ((flags & TCP_RST) != 0) return;
        const rst_seq = if ((flags & TCP_ACK) != 0) ack else 0;
        const rst_ack = seq +% @as(u32, @intCast(payload_len)) +% @as(u32, if ((flags & (TCP_SYN | TCP_FIN)) != 0) 1 else 0);
        const rst_flags: u8 = if ((flags & TCP_ACK) != 0) TCP_RST else (TCP_RST | TCP_ACK);
        _ = self.sendTcpRaw(src_mac, src_ip, src_port, rst_seq, rst_ack, rst_flags, 0, &.{}, false);
        self.tcp_rst_sent += 1;
    }

    fn tcpAckConn(self: *Stack, c: *TcpConn) void {
        const wnd = c.advertisedWnd();
        c.last_adv_wnd = wnd;
        const mac = self.resolveMac(c.peer_ip, c.peer_mac) orelse c.peer_mac;
        _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_nxt, c.rcv_nxt, TCP_ACK, wnd, &.{}, false);
    }

    fn seqAfter(a: u32, b: u32) bool {
        return @as(i32, @bitCast(a -% b)) > 0;
    }

    fn seqBefore(a: u32, b: u32) bool {
        return @as(i32, @bitCast(a -% b)) < 0;
    }

    /// Update RFC 6298 SRTT, RTTVAR, and RTO from a clean RTT sample `r_us`.
    fn updateRtt(c: *TcpConn, r_us: u64) void {
        if (!c.rtt_have) {
            c.srtt_us = r_us;
            c.rttvar_us = r_us / 2;
            c.rtt_have = true;
        } else {
            const diff = if (c.srtt_us >= r_us) c.srtt_us - r_us else r_us - c.srtt_us;
            c.rttvar_us = (3 * c.rttvar_us + diff) / 4;
            c.srtt_us = (7 * c.srtt_us + r_us) / 8;
        }
        const k_rttvar = @max(@as(u64, 50_000), 4 * c.rttvar_us);
        c.rto_us = std.math.clamp(c.srtt_us + k_rttvar, RTO_MIN_US, RTO_MAX_US);
    }

    /// Retransmit the earliest unacknowledged segment for connection `c`.
    fn retransmitEarliest(self: *Stack, c: *TcpConn) void {
        const mac = self.resolveMac(c.peer_ip, c.peer_mac) orelse c.peer_mac;
        const wnd = c.advertisedWnd();
        c.last_adv_wnd = wnd;
        if (c.state == .syn_rcvd) {
            _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_una, c.rcv_nxt, TCP_SYN | TCP_ACK, wnd, &.{}, true);
        } else if (c.tx_sent > 0) {
            const max_take = if (c.peer_wnd == 0) @as(usize, 1) else c.effectiveMss();
            const take = @min(c.tx_sent, max_take);
            const include_fin = (c.peer_wnd > 0 and take == c.tx_sent and c.tx_sent == c.tx_len and c.fin_sent and !c.fin_acked);
            const flags: u8 = TCP_ACK | (if (c.peer_wnd > 0) TCP_PSH else 0) | (if (include_fin) TCP_FIN else 0);
            _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_una, c.rcv_nxt, flags, wnd, c.tx_buf[0..take], false);
        } else if (c.fin_sent and !c.fin_acked) {
            _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_una, c.rcv_nxt, TCP_FIN | TCP_ACK, wnd, &.{}, false);
        }
        self.tcp_retransmits += 1;
    }

    /// Transmit queued outbound data and/or FIN for connection `c` respecting peer window & MSS.
    pub fn tcpPumpTx(self: *Stack, slot: usize, now_us: u64) void {
        const c = &self.conns[slot];
        if (c.state != .established and c.state != .close_wait and c.state != .fin_wait_1 and c.state != .last_ack) return;
        const mac = self.resolveMac(c.peer_ip, c.peer_mac) orelse c.peer_mac;
        const mss = c.effectiveMss();

        while (c.tx_sent < c.tx_len) {
            if (c.peer_wnd == 0) {
                if (c.tx_sent == 0 and !c.zwp_active) {
                    c.zwp_active = true;
                    c.zwp_probe_sent = false;
                    c.zwp_interval_us = ZWP_INIT_US;
                    c.zwp_tries = 0;
                    c.zwp_at_us = now_us + c.zwp_interval_us;
                }
                return;
            }
            c.zwp_active = false;
            c.zwp_probe_sent = false;
            const max_flight = @min(@as(usize, c.peer_wnd), MAX_IN_FLIGHT_MSS * mss);
            if (c.tx_sent >= max_flight) break;
            const take = @min(@min(max_flight - c.tx_sent, c.tx_len - c.tx_sent), mss);
            if (take == 0) break;

            const seq = c.snd_una +% @as(u32, @intCast(c.tx_sent));
            const is_last = (c.tx_sent + take == c.tx_len);
            const include_fin = is_last and c.fin_queued and !c.fin_sent;
            const flags: u8 = TCP_ACK | (if (is_last) TCP_PSH else 0) | (if (include_fin) TCP_FIN else 0);
            const wnd = c.advertisedWnd();
            c.last_adv_wnd = wnd;

            if (!self.sendTcpRaw(mac, c.peer_ip, c.peer_port, seq, c.rcv_nxt, flags, wnd, c.tx_buf[c.tx_sent .. c.tx_sent + take], false)) break;

            c.tx_sent += take;
            c.snd_nxt = seq +% @as(u32, @intCast(take)) +% @as(u32, if (include_fin) 1 else 0);
            if (include_fin) c.fin_sent = true;
            c.last_activity_us = now_us;

            if (!c.retrans_active) {
                c.retrans_active = true;
                c.retrans_at_us = now_us + c.rto_us;
                c.retrans_tries = 0;
            }
            if (!c.rtt_timing) {
                c.rtt_timing = true;
                c.rtt_seq = c.snd_nxt;
                c.rtt_start_us = now_us;
            }
        }

        // Send standalone FIN once all queued data has been transmitted.
        if (c.tx_sent == c.tx_len and c.fin_queued and !c.fin_sent) {
            const seq = c.snd_nxt;
            const wnd = c.advertisedWnd();
            c.last_adv_wnd = wnd;
            if (self.sendTcpRaw(mac, c.peer_ip, c.peer_port, seq, c.rcv_nxt, TCP_FIN | TCP_ACK, wnd, &.{}, false)) {
                c.snd_nxt +%= 1;
                c.fin_sent = true;
                c.last_activity_us = now_us;
                if (!c.retrans_active) {
                    c.retrans_active = true;
                    c.retrans_at_us = now_us + c.rto_us;
                    c.retrans_tries = 0;
                }
            }
        }
    }

    /// Queue outbound bytes onto connection `slot` and immediately pump TX within peer window.
    pub fn tcpEnqueue(self: *Stack, slot: usize, data: []const u8, now_us: u64) bool {
        if (slot >= MAX_CONNS) return false;
        const c = &self.conns[slot];
        if (!c.isAliveForApp() or c.fin_queued) return false;
        if (data.len > c.txAvail()) return false;
        if (data.len > 0) {
            @memcpy(c.tx_buf[c.tx_len .. c.tx_len + data.len], data);
            c.tx_len += data.len;
        }
        self.tcpPumpTx(slot, now_us);
        return true;
    }

    /// Consume `n` RX bytes and send a window update ACK if buffer space opened significantly.
    pub fn tcpConsumeRx(self: *Stack, slot: usize, n: usize) void {
        if (slot >= MAX_CONNS) return;
        const c = &self.conns[slot];
        const prev_wnd = c.last_adv_wnd;
        c.consumeRx(n);
        const new_wnd = c.advertisedWnd();
        if ((c.state == .established or c.state == .close_wait) and
            ((prev_wnd < TCP_MSS and new_wnd >= TCP_MSS) or (new_wnd >= prev_wnd +| (4 * TCP_MSS))))
        {
            self.tcpAckConn(c);
        }
    }

    /// Initiate graceful close (queues FIN after any buffered TX data).
    pub fn tcpClose(self: *Stack, slot: usize, now_us: u64) void {
        if (slot >= MAX_CONNS) return;
        const c = &self.conns[slot];
        switch (c.state) {
            .established => {
                c.fin_queued = true;
                c.state = .fin_wait_1;
                c.state_enter_us = now_us;
                self.tcpPumpTx(slot, now_us);
            },
            .close_wait => {
                c.fin_queued = true;
                c.state = .last_ack;
                c.state_enter_us = now_us;
                self.tcpPumpTx(slot, now_us);
            },
            .syn_rcvd => self.tcpAbort(slot),
            else => {},
        }
    }

    /// Immediately abort a connection with RST and release its slot.
    pub fn tcpAbort(self: *Stack, slot: usize) void {
        if (slot >= MAX_CONNS) return;
        const c = &self.conns[slot];
        if (c.state != .closed and c.state != .time_wait) {
            const mac = self.resolveMac(c.peer_ip, c.peer_mac) orelse c.peer_mac;
            _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_nxt, c.rcv_nxt, TCP_RST | TCP_ACK, 0, &.{}, false);
            self.tcp_rst_sent += 1;
        }
        c.reset();
    }

    fn findConn(self: *const Stack, ip: [4]u8, port: u16) ?usize {
        for (&self.conns, 0..) |*c, i| {
            if (c.state != .closed and ipEq(c.peer_ip, ip) and c.peer_port == port) return i;
        }
        return null;
    }

    fn allocConnSlot(self: *Stack) ?usize {
        // First look for a genuinely closed slot.
        for (&self.conns, 0..) |*c, i| {
            if (c.state == .closed) return i;
        }
        // Otherwise evict the oldest TIME_WAIT slot so rapid sequential connections never stall.
        var oldest_tw: ?usize = null;
        var oldest_ts: u64 = std.math.maxInt(u64);
        for (&self.conns, 0..) |*c, i| {
            if (c.state == .time_wait and c.state_enter_us < oldest_ts) {
                oldest_ts = c.state_enter_us;
                oldest_tw = i;
            }
        }
        if (oldest_tw) |idx| {
            self.conns[idx].reset();
            return idx;
        }
        // Fallback: evict oldest FIN_WAIT_2 slot (all our data + FIN already ACKed by peer).
        var oldest_fw2: ?usize = null;
        oldest_ts = std.math.maxInt(u64);
        for (&self.conns, 0..) |*c, i| {
            if (c.state == .fin_wait_2 and c.state_enter_us < oldest_ts) {
                oldest_ts = c.state_enter_us;
                oldest_fw2 = i;
            }
        }
        if (oldest_fw2) |idx| {
            self.conns[idx].reset();
            return idx;
        }
        return null;
    }

    fn acceptSyn(self: *Stack, slot: usize, src_mac: [6]u8, src_ip: [4]u8, src_port: u16, seq: u32, wnd: u16, seg: []const u8, data_off: usize, now_us: u64) void {
        const c = &self.conns[slot];
        c.reset();
        c.generation = self.next_gen;
        self.next_gen +%= 1;
        if (self.next_gen == 0) self.next_gen = 1;

        c.peer_ip = src_ip;
        c.peer_mac = src_mac;
        c.peer_port = src_port;
        c.rcv_nxt = seq +% 1;
        self.isn_seed +%= 0x0101_0001 ^ @as(u32, @truncate(now_us)) ^ @as(u32, src_port);
        c.snd_una = self.isn_seed;
        c.snd_nxt = self.isn_seed +% 1;
        c.peer_wnd = wnd;
        c.peer_mss = TCP_MSS;
        var opt: usize = TCP_HDR;
        while (opt < data_off) {
            const kind = seg[opt];
            if (kind == 0) break;
            if (kind == 1) {
                opt += 1;
                continue;
            }
            if (opt + 1 >= data_off) break;
            const olen = seg[opt + 1];
            if (olen < 2 or opt + olen > data_off) break;
            if (kind == 2 and olen == 4) {
                const m = rd16be(seg[opt + 2 .. opt + 4]);
                if (m >= 536) c.peer_mss = @min(m, TCP_MSS);
            }
            opt += olen;
        }
        c.state = .syn_rcvd;
        c.last_activity_us = now_us;
        c.state_enter_us = now_us;
        c.retrans_active = true;
        c.retrans_at_us = now_us + c.rto_us;
        c.retrans_tries = 0;
        c.rtt_timing = true;
        c.rtt_seq = c.snd_nxt;
        c.rtt_start_us = now_us;
        self.tcp_accepts += 1;

        const adv = c.advertisedWnd();
        c.last_adv_wnd = adv;
        const mac = self.resolveMac(c.peer_ip, c.peer_mac) orelse c.peer_mac;
        _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_una, c.rcv_nxt, TCP_SYN | TCP_ACK, adv, &.{}, true);
    }

    /// Drain contiguous buffered out-of-order segments into `c.rx_buf`.
    fn drainOoo(c: *TcpConn) void {
        while (true) {
            var progressed = false;
            for (&c.ooo, 0..) |*meta, i| {
                if (!meta.valid) continue;
                const behind = c.rcv_nxt -% meta.seq;
                if (behind < 0x8000_0000) {
                    const overlap: usize = behind;
                    const seg_len: usize = meta.len;
                    if (overlap < seg_len) {
                        const src = c.oooSlice(i)[overlap..seg_len];
                        const space = TCP_RX_CAP - c.rx_len;
                        const take = @min(src.len, space);
                        if (take > 0) {
                            @memcpy(c.rx_buf[c.rx_len .. c.rx_len + take], src[0..take]);
                            c.rx_len += take;
                            c.rcv_nxt +%= @intCast(take);
                            progressed = true;
                        }
                        if (take < src.len) continue; // keep remaining until space opens
                    }
                    meta.valid = false;
                    progressed = true;
                }
            }
            if (!progressed) break;
        }
    }

    fn applyPeerFin(self: *Stack, c: *TcpConn, now_us: u64) bool {
        c.rcv_nxt +%= 1;
        c.peer_fin = true;
        c.ooo_fin_seen = false;
        switch (c.state) {
            .established => {
                c.state = .close_wait;
                c.state_enter_us = now_us;
                return false;
            },
            .fin_wait_1 => {
                if (c.fin_acked) {
                    c.state = .time_wait;
                    c.state_enter_us = now_us;
                    c.retrans_active = false;
                } else {
                    c.state = .closing;
                    c.state_enter_us = now_us;
                }
                self.tcpAckConn(c);
                return true;
            },
            .fin_wait_2 => {
                c.state = .time_wait;
                c.state_enter_us = now_us;
                c.retrans_active = false;
                self.tcpAckConn(c);
                return true;
            },
            .time_wait => {
                c.state_enter_us = now_us;
                self.tcpAckConn(c);
                return true;
            },
            else => return false,
        }
    }

    fn handleTcp(self: *Stack, src_mac: [6]u8, src_ip: [4]u8, seg: []const u8, now_us: u64) void {
        if (seg.len < TCP_HDR) return;
        if (transportChecksum(src_ip, self.ip, IP_PROTO_TCP, seg) != 0) return;

        const src_port = rd16be(seg[0..2]);
        const dst_port = rd16be(seg[2..4]);
        const seq = rd32be(seg[4..8]);
        const ack = rd32be(seg[8..12]);
        const data_off: usize = @as(usize, seg[12] >> 4) * 4;
        const flags = seg[13];
        const wnd = rd16be(seg[14..16]);
        if (data_off < TCP_HDR or data_off > seg.len) return;
        const payload = seg[data_off..];

        if (dst_port != self.listen_port) {
            self.sendRstFor(src_mac, src_ip, src_port, seq, ack, flags, payload.len);
            return;
        }

        const slot_opt = self.findConn(src_ip, src_port);
        if (slot_opt == null) {
            if ((flags & TCP_SYN) != 0 and (flags & (TCP_ACK | TCP_RST)) == 0) {
                if (self.allocConnSlot()) |slot| {
                    self.acceptSyn(slot, src_mac, src_ip, src_port, seq, wnd, seg, data_off, now_us);
                } else {
                    // All 16 slots busy -> polite RST
                    self.sendRstFor(src_mac, src_ip, src_port, seq, ack, flags, payload.len);
                }
            } else {
                self.sendRstFor(src_mac, src_ip, src_port, seq, ack, flags, payload.len);
            }
            return;
        }

        const slot = slot_opt.?;
        const c = &self.conns[slot];
        c.peer_mac = src_mac;

        // Handle TIME_WAIT: ignore RST (RFC 1337); recycle only on fresh SYN past rcv_nxt; re-ACK stray FIN.
        if (c.state == .time_wait) {
            if ((flags & TCP_RST) != 0) return;
            if ((flags & TCP_SYN) != 0 and (flags & TCP_ACK) == 0) {
                if (seqAfter(seq +% 1, c.rcv_nxt)) {
                    self.acceptSyn(slot, src_mac, src_ip, src_port, seq, wnd, seg, data_off, now_us);
                }
                return;
            }
            if ((flags & TCP_FIN) != 0) {
                c.state_enter_us = now_us;
                self.tcpAckConn(c);
            }
            return;
        }

        // Handle RST (verify sequence plausibility per RFC 9293 §3.10.7.4).
        if ((flags & TCP_RST) != 0) {
            const dist = seq -% c.rcv_nxt;
            const valid_rst = if (c.state == .syn_rcvd)
                (seq == c.rcv_nxt or ((flags & TCP_ACK) != 0 and ack == c.snd_nxt))
            else
                (dist <= TCP_RX_CAP or (c.rcv_nxt -% seq) <= TCP_MSS);
            if (valid_rst) {
                c.reset_seen = true;
                c.reset();
            }
            return;
        }

        c.last_activity_us = now_us;
        const prev_peer_wnd = c.peer_wnd;
        c.peer_wnd = wnd;

        // Duplicate SYN in syn_rcvd -> resend SYN+ACK; SYN in established -> challenge ACK.
        if ((flags & TCP_SYN) != 0) {
            if (c.state == .syn_rcvd and seq +% 1 == c.rcv_nxt) {
                self.retransmitEarliest(c);
                return;
            }
            self.tcpAckConn(c);
            return;
        }

        // Process ACK advancement + RFC 6298 RTT + zero-window recovery + fast retransmit.
        if ((flags & TCP_ACK) != 0) {
            // Special case: 1-byte zero-window probe accepted by peer!
            if (c.zwp_probe_sent and c.tx_sent == 0 and c.tx_len > 0 and ack == c.snd_una +% 1) {
                c.zwp_probe_sent = false;
                c.snd_una = ack;
                if (seqBefore(c.snd_nxt, ack)) c.snd_nxt = ack;
                const rem = c.tx_len - 1;
                if (rem > 0) std.mem.copyForwards(u8, c.tx_buf[0..rem], c.tx_buf[1..c.tx_len]);
                c.tx_len = rem;
                c.dup_acks = 0;
            } else if (seqAfter(ack, c.snd_una) and !seqAfter(ack, c.snd_nxt)) {
                const acked: usize = ack -% c.snd_una;
                c.snd_una = ack;
                c.dup_acks = 0;

                // RFC 6298 RTT sample (Karn's algorithm: only when no retransmit occurred)
                if (c.rtt_timing and !seqBefore(ack, c.rtt_seq)) {
                    if (c.retrans_tries == 0 and now_us >= c.rtt_start_us) {
                        updateRtt(c, now_us - c.rtt_start_us);
                    }
                    c.rtt_timing = false;
                }

                if (c.state == .syn_rcvd) {
                    if (c.snd_una == c.snd_nxt) {
                        c.state = .established;
                        c.state_enter_us = now_us;
                        c.retrans_active = false;
                        c.retrans_tries = 0;
                    }
                } else {
                    const data_acked = @min(acked, c.tx_sent);
                    if (data_acked > 0) {
                        const rem = c.tx_len - data_acked;
                        if (rem > 0) {
                            std.mem.copyForwards(u8, c.tx_buf[0..rem], c.tx_buf[data_acked..c.tx_len]);
                        }
                        c.tx_len = rem;
                        c.tx_sent -= data_acked;
                    }
                    if (acked > data_acked and c.fin_sent) {
                        c.fin_acked = true;
                    }
                    if (!c.hasUnacked()) {
                        c.retrans_active = false;
                        c.retrans_tries = 0;
                    } else {
                        c.retrans_at_us = now_us + c.rto_us;
                        c.retrans_tries = 0;
                    }
                    // State transitions driven by FIN ACK
                    if (c.fin_acked) {
                        switch (c.state) {
                            .last_ack => {
                                c.reset();
                                return;
                            },
                            .fin_wait_1 => {
                                c.state = if (c.peer_fin) .time_wait else .fin_wait_2;
                                c.state_enter_us = now_us;
                            },
                            .closing => {
                                c.state = .time_wait;
                                c.state_enter_us = now_us;
                            },
                            else => {},
                        }
                    }
                }
            } else if (ack == c.snd_una and payload.len == 0 and (flags & TCP_FIN) == 0 and c.tx_sent > 0 and wnd == prev_peer_wnd) {
                // Duplicate ACK detection -> fast retransmit on 3rd dup ACK
                c.dup_acks +|= 1;
                if (c.dup_acks == 3) {
                    c.rtt_timing = false;
                    self.retransmitEarliest(c);
                    c.retrans_at_us = now_us + c.rto_us;
                }
            }

            // If peer opened window from 0 -> >0, clear ZWP and resume TX immediately.
            if (wnd > 0 and c.zwp_active) {
                c.zwp_active = false;
                c.zwp_probe_sent = false;
                c.zwp_tries = 0;
                c.zwp_interval_us = ZWP_INIT_US;
            }
            if (c.tx_len > c.tx_sent or (c.fin_queued and !c.fin_sent)) {
                self.tcpPumpTx(slot, now_us);
            }
        }

        if (c.state != .established and c.state != .fin_wait_1 and c.state != .fin_wait_2 and c.state != .close_wait) return;

        // Payload delivery with unsigned wrap-safe distance + 4-slot OOO reassembly.
        var need_ack = false;
        if (payload.len > 0) {
            const behind = c.rcv_nxt -% seq;
            if (behind == 0) {
                const space = TCP_RX_CAP - c.rx_len;
                const take = @min(payload.len, space);
                if (take > 0) {
                    @memcpy(c.rx_buf[c.rx_len .. c.rx_len + take], payload[0..take]);
                    c.rx_len += take;
                    c.rcv_nxt +%= @intCast(take);
                    drainOoo(c);
                }
                need_ack = true;
            } else if (behind < 0x8000_0000) {
                // Retransmit or partial overlap
                const overlap: usize = behind;
                if (overlap < payload.len) {
                    const fresh = payload[overlap..];
                    const space = TCP_RX_CAP - c.rx_len;
                    const take = @min(fresh.len, space);
                    if (take > 0) {
                        @memcpy(c.rx_buf[c.rx_len .. c.rx_len + take], fresh[0..take]);
                        c.rx_len += take;
                        c.rcv_nxt +%= @intCast(take);
                        drainOoo(c);
                    }
                }
                need_ack = true;
            } else {
                // Out-of-order (ahead): buffer up to 4 MSS-sized segments within receive window.
                const ahead = seq -% c.rcv_nxt;
                if (ahead > 0 and ahead < TCP_RX_CAP and payload.len <= TCP_MSS) {
                    var stored = false;
                    for (&c.ooo) |*meta| {
                        if (meta.valid and meta.seq == seq) {
                            stored = true; // duplicate OOO segment
                            break;
                        }
                    }
                    if (!stored) {
                        for (&c.ooo, 0..) |*meta, i| {
                            if (!meta.valid) {
                                @memcpy(c.oooSlice(i)[0..payload.len], payload);
                                meta.valid = true;
                                meta.seq = seq;
                                meta.len = @intCast(payload.len);
                                self.tcp_ooo_buffered += 1;
                                break;
                            }
                        }
                    }
                }
                need_ack = true;
            }
        }

        // FIN handling (supports both in-order FIN and deferred OOO FIN once gap closes).
        const seg_end_seq = seq +% @as(u32, @intCast(payload.len));
        if ((flags & TCP_FIN) != 0 and !c.peer_fin) {
            if (seg_end_seq == c.rcv_nxt) {
                if (self.applyPeerFin(c, now_us)) return;
                need_ack = true;
            } else {
                const ahead_fin = seg_end_seq -% c.rcv_nxt;
                if (ahead_fin > 0 and ahead_fin < TCP_RX_CAP) {
                    if (!c.ooo_fin_seen or seqAfter(seg_end_seq, c.ooo_fin_seq)) {
                        c.ooo_fin_seen = true;
                        c.ooo_fin_seq = seg_end_seq;
                    }
                }
            }
        }
        if (c.ooo_fin_seen and !c.peer_fin and c.rcv_nxt == c.ooo_fin_seq) {
            if (self.applyPeerFin(c, now_us)) return;
            need_ack = true;
        }

        if (need_ack) self.tcpAckConn(c);
    }

    // --- Main RX frame entry & timer tick ---

    /// Process one incoming Ethernet frame. Never panics on malformed or hostile input.
    pub fn onFrame(self: *Stack, frame: []const u8, now_us: u64) void {
        if (frame.len < ETH_HDR) return;
        const dst_mac = frame[0..6];
        const src_mac = frame[6..12].*;
        const eth_type = rd16be(frame[12..14]);

        const is_bcast = std.mem.eql(u8, dst_mac, &BROADCAST_MAC);
        const is_mine = std.mem.eql(u8, dst_mac, &self.mac);
        if (!is_bcast and !is_mine) return;

        const body = frame[ETH_HDR..];
        if (eth_type == ETH_TYPE_ARP) {
            if (body.len < 28) return;
            if (rd16be(body[0..2]) != 1 or rd16be(body[2..4]) != ETH_TYPE_IPV4 or body[4] != 6 or body[5] != 4) return;
            const op = rd16be(body[6..8]);
            const sha = body[8..14].*;
            const spa = body[14..18].*;
            const tpa = body[24..28].*;
            self.arpLearn(spa, sha);
            if (op == 1 and self.hasIp() and ipEq(tpa, self.ip)) {
                self.sendArpPacket(2, sha, spa, sha);
            }
            return;
        }

        if (eth_type != ETH_TYPE_IPV4 or body.len < IPV4_HDR) return;
        const ver = body[0] >> 4;
        const ihl: usize = @as(usize, body[0] & 0x0F) * 4;
        if (ver != 4 or ihl < IPV4_HDR or ihl > body.len) return;
        const total_len: usize = rd16be(body[2..4]);
        if (total_len < ihl or total_len > body.len) return;
        const frag = rd16be(body[6..8]);
        if ((frag & 0x3FFF) != 0) return;
        if (ipv4Checksum(body[0..ihl]) != 0) return;

        const proto = body[9];
        const src_ip = body[12..16].*;
        const dst_ip = body[16..20].*;
        const ip_payload = body[ihl..total_len];

        // Learn ARP only from unicast packets on our local subnet.
        if (self.hasIp() and !isZeroIp(src_ip) and src_ip[0] < 224) {
            var on_subnet = true;
            for (0..4) |i| {
                if ((src_ip[i] & self.mask[i]) != (self.ip[i] & self.mask[i])) {
                    on_subnet = false;
                    break;
                }
            }
            if (on_subnet) self.arpLearn(src_ip, src_mac);
        }

        if (proto == IP_PROTO_UDP) {
            if (ip_payload.len < UDP_HDR) return;
            const dst_port = rd16be(ip_payload[2..4]);
            const ulen: usize = rd16be(ip_payload[4..6]);
            if (ulen < UDP_HDR or ulen > ip_payload.len) return;
            if (rd16be(ip_payload[6..8]) != 0) {
                if (transportChecksum(src_ip, dst_ip, IP_PROTO_UDP, ip_payload[0..ulen]) != 0) return;
            }
            if (dst_port == 68) {
                self.handleDhcp(ip_payload[UDP_HDR..ulen], now_us);
            }
            return;
        }

        if (!self.hasIp() or !ipEq(dst_ip, self.ip)) return;

        if (proto == IP_PROTO_ICMP) {
            if (ip_payload.len < 8) return;
            if (ipv4Checksum(ip_payload) != 0) return;
            if (ip_payload[0] == 8 and ip_payload[1] == 0) {
                const off = ETH_HDR + IPV4_HDR;
                if (off + ip_payload.len > self.tx_frame.len) return;
                @memcpy(self.tx_frame[off .. off + ip_payload.len], ip_payload);
                self.tx_frame[off] = 0;
                self.tx_frame[off + 2] = 0;
                self.tx_frame[off + 3] = 0;
                wr16be(self.tx_frame[off + 2 .. off + 4], ipv4Checksum(self.tx_frame[off .. off + ip_payload.len]));
                _ = self.sendIpv4InPlace(src_mac, self.ip, src_ip, IP_PROTO_ICMP, ip_payload.len);
            }
            return;
        }

        if (proto == IP_PROTO_TCP) {
            self.handleTcp(src_mac, src_ip, ip_payload, now_us);
        }
    }

    fn minDeadline(cur: ?u64, cand: u64) u64 {
        return if (cur) |v| @min(v, cand) else cand;
    }

    /// Drive DHCP retries/renewals and all 16 TCP connection timers (RFC 6298 RTO,
    /// zero-window probing, keep-alive idle timeouts, FIN_WAIT_2 & TIME_WAIT cleanup).
    /// Returns microseconds until next timer deadline (or null when completely idle -> HLT forever).
    pub fn onTick(self: *Stack, now_us: u64) ?u64 {
        var next_us: ?u64 = null;

        // DHCP timers
        switch (self.dhcp_state) {
            .disabled => {},
            .idle => {
                self.dhcpStart(now_us);
                next_us = minDeadline(next_us, 1_000_000);
            },
            .discover_sent, .request_sent => {
                if (now_us >= self.dhcp_retry_at_us) {
                    self.dhcp_attempts += 1;
                    const backoff_s: u64 = @min(@as(u64, 1) << @intCast(@min(self.dhcp_attempts, 4)), 15);
                    self.dhcp_retry_at_us = now_us + backoff_s * 1_000_000;
                    self.dhcp_state = .discover_sent;
                    self.sendDhcp(1, null, null);
                    next_us = minDeadline(next_us, backoff_s * 1_000_000);
                } else {
                    next_us = minDeadline(next_us, self.dhcp_retry_at_us - now_us);
                }
            },
            .bound => {
                if (now_us >= self.dhcp_renew_at_us) {
                    self.dhcp_state = .request_sent;
                    self.dhcp_retry_at_us = now_us + 2_000_000;
                    self.sendDhcp(3, self.ip, if (!isZeroIp(self.dhcp_server_ip)) self.dhcp_server_ip else null);
                    next_us = minDeadline(next_us, 2_000_000);
                } else {
                    next_us = minDeadline(next_us, self.dhcp_renew_at_us - now_us);
                }
            },
        }

        // Per-connection TCP timers
        for (&self.conns, 0..) |*c, slot| {
            if (c.state == .closed) continue;

            if (c.state == .time_wait) {
                if (now_us -| c.state_enter_us >= TIME_WAIT_US) {
                    c.reset();
                } else {
                    next_us = minDeadline(next_us, TIME_WAIT_US - (now_us -| c.state_enter_us));
                }
                continue;
            }

            if (c.state == .fin_wait_2) {
                if (now_us -| c.state_enter_us >= FIN_WAIT_2_US) {
                    c.reset();
                } else {
                    next_us = minDeadline(next_us, FIN_WAIT_2_US - (now_us -| c.state_enter_us));
                }
                continue;
            }

            // Retransmit timer (RFC 6298 exponential backoff)
            if (c.retrans_active and c.hasUnacked()) {
                if (now_us >= c.retrans_at_us) {
                    if (c.retrans_tries >= MAX_RETRIES) {
                        self.tcpAbort(slot);
                        continue;
                    }
                    c.retrans_tries += 1;
                    c.rto_us = @min(c.rto_us * 2, RTO_MAX_US);
                    c.retrans_at_us = now_us + c.rto_us;
                    c.rtt_timing = false; // Karn's algorithm
                    self.retransmitEarliest(c);
                    next_us = minDeadline(next_us, c.rto_us);
                } else {
                    next_us = minDeadline(next_us, c.retrans_at_us - now_us);
                }
            }

            // Zero-window persist probing
            if (c.zwp_active and c.peer_wnd == 0 and c.tx_len > 0 and c.tx_sent == 0) {
                if (now_us >= c.zwp_at_us) {
                    if (c.zwp_tries >= ZWP_MAX_TRIES) {
                        self.tcpAbort(slot);
                        continue;
                    }
                    c.zwp_tries += 1;
                    c.zwp_probe_sent = true;
                    const mac = self.resolveMac(c.peer_ip, c.peer_mac) orelse c.peer_mac;
                    const wnd = c.advertisedWnd();
                    c.last_adv_wnd = wnd;
                    _ = self.sendTcpRaw(mac, c.peer_ip, c.peer_port, c.snd_una, c.rcv_nxt, TCP_ACK, wnd, c.tx_buf[0..1], false);
                    self.tcp_zwp_sent += 1;
                    c.zwp_interval_us = @min(c.zwp_interval_us * 2, ZWP_MAX_US);
                    c.zwp_at_us = now_us + c.zwp_interval_us;
                    next_us = minDeadline(next_us, c.zwp_interval_us);
                } else {
                    next_us = minDeadline(next_us, c.zwp_at_us - now_us);
                }
            }

            // Retry queued FIN if initial TX ring send failed (prevents fin_wait_1 / last_ack leak).
            if (c.fin_queued and !c.fin_sent and !c.retrans_active and !c.zwp_active) {
                self.tcpPumpTx(slot, now_us);
                if (!c.fin_sent) {
                    if (now_us -| c.state_enter_us >= IDLE_TIMEOUT_US) {
                        self.tcpAbort(slot);
                        continue;
                    }
                    next_us = minDeadline(next_us, c.rto_us);
                    continue;
                }
            }

            // Keep-alive / idle connection timeout (30 s)
            if (!c.retrans_active and !c.zwp_active) {
                if (now_us -| c.last_activity_us >= IDLE_TIMEOUT_US) {
                    if (c.state == .fin_wait_1 or c.state == .last_ack) {
                        self.tcpAbort(slot);
                        continue;
                    }
                    self.tcpClose(slot, now_us);
                    next_us = minDeadline(next_us, c.rto_us);
                } else {
                    next_us = minDeadline(next_us, IDLE_TIMEOUT_US - (now_us -| c.last_activity_us));
                }
            }
        }

        return next_us;
    }
};
