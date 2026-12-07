//! Minimal zero-heap RFC network stack (PRD section 8, M4a):
//! Ethernet II, ARP (RFC 826), IPv4 (RFC 791), ICMP Echo (RFC 792),
//! UDP + DHCP client (RFC 2131), and single-connection TCP server (RFC 9293).
//! Transport-agnostic via `TxFn` so all parsers and state transitions run in host `zig build test`.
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
pub const TCP_MSS: usize = 1460;
pub const TCP_RX_CAP: usize = 65536;
pub const RTO_US: u64 = 1_000_000; // 1 s fixed retransmit timeout (PRD 8 M4a)
pub const MAX_RETRIES: u8 = 5;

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

pub const TcpState = enum { listen, syn_rcvd, established, fin_wait_1, close_wait, last_ack };

pub const TcpConn = struct {
    state: TcpState = .listen,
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

    // In-order received payload buffer (M4a: single active connection, 64 KiB cap)
    rx_buf: [TCP_RX_CAP]u8 = undefined,
    rx_len: usize = 0,

    // Unacknowledged outgoing segment for 1 s fixed RTO retransmit (PRD 8 M4a)
    unacked_active: bool = false,
    unacked_seq: u32 = 0,
    unacked_flags: u8 = 0,
    unacked_len: usize = 0,
    unacked_buf: [TCP_MSS]u8 = undefined,
    retrans_at_us: u64 = 0,
    retrans_tries: u8 = 0,
    last_activity_us: u64 = 0,

    pub fn reset(self: *TcpConn) void {
        self.state = .listen;
        self.peer_ip = ZERO_IP;
        self.peer_port = 0;
        self.rx_len = 0;
        self.peer_fin = false;
        self.reset_seen = false;
        self.unacked_active = false;
        self.unacked_len = 0;
        self.retrans_tries = 0;
    }

    pub fn rxData(self: *const TcpConn) []const u8 {
        return self.rx_buf[0..self.rx_len];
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

    tcp: TcpConn = .{},

    pub fn init(mac: [6]u8, tx_fn: TxFn, tx_ctx: usize, static_cfg: ?StaticCfg) Stack {
        var s: Stack = .{
            .mac = mac,
            .tx_fn = tx_fn,
            .tx_ctx = tx_ctx,
            .dhcp_xid = 0x4E49_0000 | (@as(u32, mac[4]) << 8) | mac[5],
            .isn_seed = 0x5A17_0000 | (@as(u32, mac[3]) << 16) | (@as(u32, mac[4]) << 8) | mac[5],
        };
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
        // Magic cookie
        d[236] = 99;
        d[237] = 130;
        d[238] = 83;
        d[239] = 99;
        var o: usize = 240;
        // Option 53: DHCP Message Type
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
        // Option 55: Parameter Request List (subnet mask, router)
        d[o] = 55;
        d[o + 1] = 2;
        d[o + 2] = 1;
        d[o + 3] = 3;
        o += 4;
        // Option 255: End
        d[o] = 255;
        o += 1;

        const dhcp_len = @max(o, 272);
        const udp_len = UDP_HDR + dhcp_len;
        var udp = self.tx_frame[udp_off .. udp_off + UDP_HDR];
        wr16be(udp[0..2], 68); // client port
        wr16be(udp[2..4], 67); // server port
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
        self.sendDhcp(1, null, null); // DHCPDISCOVER
    }

    fn handleDhcp(self: *Stack, payload: []const u8, now_us: u64) void {
        if (self.dhcp_state == .disabled or payload.len < 244) return;
        if (payload[0] != 2) return; // BOOTREPLY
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
            if (code == 0) continue; // pad
            if (code == 255) break; // end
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
            // DHCPOFFER -> send DHCPREQUEST
            self.dhcp_offered_ip = yiaddr;
            self.dhcp_server_ip = if (!isZeroIp(server_id)) server_id else gw;
            self.dhcp_state = .request_sent;
            self.dhcp_retry_at_us = now_us + 1_000_000;
            self.sendDhcp(3, yiaddr, if (!isZeroIp(self.dhcp_server_ip)) self.dhcp_server_ip else null);
        } else if (msg_type == 5 and (self.dhcp_state == .request_sent or self.dhcp_state == .bound) and !isZeroIp(yiaddr)) {
            // DHCPACK -> bound
            self.ip = yiaddr;
            self.mask = mask;
            self.gw = gw;
            self.dhcp_lease_s = @max(lease_s, 60);
            self.dhcp_state = .bound;
            self.dhcp_renew_at_us = now_us + @as(u64, self.dhcp_lease_s / 2) * 1_000_000;
            if (!isZeroIp(gw)) self.sendArpRequest(gw);
        }
    }

    // --- TCP helpers (M4a, RFC 9293) ---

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

    fn tcpAdvertisedWnd(self: *const Stack) u16 {
        const avail = TCP_RX_CAP - self.tcp.rx_len;
        return @intCast(@min(avail, 65535));
    }

    fn tcpAckNow(self: *Stack) void {
        const mac = self.resolveMac(self.tcp.peer_ip, self.tcp.peer_mac) orelse self.tcp.peer_mac;
        _ = self.sendTcpRaw(mac, self.tcp.peer_ip, self.tcp.peer_port, self.tcp.snd_nxt, self.tcp.rcv_nxt, TCP_ACK, self.tcpAdvertisedWnd(), &.{}, false);
    }

    /// Queue & transmit one TCP segment (up to MSS bytes) with 1 s RTO tracking.
    /// Caller must ensure `self.tcp.unacked_active == false`.
    pub fn tcpSendSegment(self: *Stack, data: []const u8, flags: u8, now_us: u64) bool {
        if (self.tcp.unacked_active) return false;
    if (self.tcp.state != .established and self.tcp.state != .close_wait and self.tcp.state != .syn_rcvd and self.tcp.state != .fin_wait_1 and self.tcp.state != .last_ack) return false;
        if (data.len > TCP_MSS) return false;
        const seq = self.tcp.snd_nxt;
        const seq_inc: u32 = @intCast(data.len + @as(usize, if ((flags & (TCP_SYN | TCP_FIN)) != 0) 1 else 0));
        self.tcp.snd_nxt +%= seq_inc;

        if (seq_inc > 0) {
            self.tcp.unacked_active = true;
            self.tcp.unacked_seq = seq;
            self.tcp.unacked_flags = flags;
            self.tcp.unacked_len = data.len;
            if (data.len > 0) @memcpy(self.tcp.unacked_buf[0..data.len], data);
            self.tcp.retrans_at_us = now_us + RTO_US;
            self.tcp.retrans_tries = 0;
        }
        self.tcp.last_activity_us = now_us;
        const mac = self.resolveMac(self.tcp.peer_ip, self.tcp.peer_mac) orelse self.tcp.peer_mac;
        return self.sendTcpRaw(mac, self.tcp.peer_ip, self.tcp.peer_port, seq, self.tcp.rcv_nxt, flags, self.tcpAdvertisedWnd(), data, (flags & TCP_SYN) != 0);
    }

    /// Initiate graceful close (FIN+ACK) once all payload segments have been ACKed.
    pub fn tcpClose(self: *Stack, now_us: u64) void {
        if (self.tcp.state == .established) {
            self.tcp.state = .fin_wait_1;
            _ = self.tcpSendSegment(&.{}, TCP_FIN | TCP_ACK, now_us);
        } else if (self.tcp.state == .close_wait) {
            self.tcp.state = .last_ack;
            _ = self.tcpSendSegment(&.{}, TCP_FIN | TCP_ACK, now_us);
        }
    }

    fn seqAfter(a: u32, b: u32) bool {
        return @as(i32, @bitCast(a -% b)) > 0;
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

        // Wrong port -> RST (unless incoming packet is already RST).
        if (dst_port != self.listen_port) {
            if ((flags & TCP_RST) == 0) {
                const rst_seq = if ((flags & TCP_ACK) != 0) ack else 0;
                const rst_ack = seq +% @as(u32, @intCast(payload.len)) +% @as(u32, if ((flags & (TCP_SYN | TCP_FIN)) != 0) 1 else 0);
                _ = self.sendTcpRaw(src_mac, src_ip, src_port, rst_seq, rst_ack, if ((flags & TCP_ACK) != 0) TCP_RST else (TCP_RST | TCP_ACK), 0, &.{}, false);
            }
            return;
        }

        // Check if segment belongs to active connection.
        const matches_active = self.tcp.state != .listen and ipEq(self.tcp.peer_ip, src_ip) and self.tcp.peer_port == src_port;

        if (!matches_active) {
            if (self.tcp.state == .listen and (flags & TCP_SYN) != 0 and (flags & (TCP_ACK | TCP_RST)) == 0) {
                self.tcp.reset();
                self.tcp.peer_ip = src_ip;
                self.tcp.peer_mac = src_mac;
                self.tcp.peer_port = src_port;
                self.tcp.rcv_nxt = seq +% 1;
                self.isn_seed +%= 0x0101_0001 ^ @as(u32, @truncate(now_us));
                self.tcp.snd_una = self.isn_seed;
                self.tcp.snd_nxt = self.isn_seed;
                self.tcp.peer_wnd = wnd;
                self.tcp.peer_mss = TCP_MSS;
                // Parse optional MSS option.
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
                        if (m >= 536) self.tcp.peer_mss = @min(m, TCP_MSS);
                    }
                    opt += olen;
                }
                self.tcp.state = .syn_rcvd;
                _ = self.tcpSendSegment(&.{}, TCP_SYN | TCP_ACK, now_us);
            } else if ((flags & TCP_RST) == 0) {
                // Busy or stray segment -> polite RST.
                const rst_seq = if ((flags & TCP_ACK) != 0) ack else 0;
                const rst_ack = seq +% @as(u32, @intCast(payload.len)) +% @as(u32, if ((flags & (TCP_SYN | TCP_FIN)) != 0) 1 else 0);
                _ = self.sendTcpRaw(src_mac, src_ip, src_port, rst_seq, rst_ack, if ((flags & TCP_ACK) != 0) TCP_RST else (TCP_RST | TCP_ACK), 0, &.{}, false);
            }
            return;
        }

        // Active connection event.
        self.tcp.peer_mac = src_mac;
        self.tcp.peer_wnd = wnd;
        self.tcp.last_activity_us = now_us;

        if ((flags & TCP_RST) != 0) {
            self.tcp.reset_seen = true;
            self.tcp.reset();
            return;
        }

        // Process ACK advancement.
        if ((flags & TCP_ACK) != 0 and seqAfter(ack, self.tcp.snd_una) and !seqAfter(ack, self.tcp.snd_nxt)) {
            self.tcp.snd_una = ack;
            if (self.tcp.unacked_active and self.tcp.snd_una == self.tcp.snd_nxt) {
                self.tcp.unacked_active = false;
                self.tcp.unacked_len = 0;
                self.tcp.retrans_tries = 0;
            }
            if (self.tcp.state == .syn_rcvd and self.tcp.snd_una == self.tcp.snd_nxt) {
                self.tcp.state = .established;
            } else if (self.tcp.state == .last_ack and self.tcp.snd_una == self.tcp.snd_nxt) {
                self.tcp.reset();
                return;
            } else if (self.tcp.state == .fin_wait_1 and self.tcp.snd_una == self.tcp.snd_nxt) {
                // Our FIN was ACKed; if peer also sent FIN we're done.
                if (self.tcp.peer_fin) {
                    self.tcp.reset();
                    return;
                }
            }
        }

        // Duplicate SYN during syn_rcvd: resend SYN+ACK.
        if (self.tcp.state == .syn_rcvd and (flags & TCP_SYN) != 0) {
            const mac = self.resolveMac(self.tcp.peer_ip, self.tcp.peer_mac) orelse self.tcp.peer_mac;
            _ = self.sendTcpRaw(mac, self.tcp.peer_ip, self.tcp.peer_port, self.tcp.unacked_seq, self.tcp.rcv_nxt, TCP_SYN | TCP_ACK, self.tcpAdvertisedWnd(), &.{}, true);
            return;
        }

        if (self.tcp.state != .established and self.tcp.state != .fin_wait_1 and self.tcp.state != .close_wait) return;

        // In-order payload delivery (PRD 8 M4a: drop out-of-order segments; peer retransmits).
        // Use unsigned wrap distance so seq == rcv_nxt + 2^31 never overflows signed negation.
        var need_ack = false;
        if (payload.len > 0) {
            const behind = self.tcp.rcv_nxt -% seq;
            if (behind == 0) {
                const space = TCP_RX_CAP - self.tcp.rx_len;
                const take = @min(payload.len, space);
                if (take > 0) {
                    @memcpy(self.tcp.rx_buf[self.tcp.rx_len .. self.tcp.rx_len + take], payload[0..take]);
                    self.tcp.rx_len += take;
                    self.tcp.rcv_nxt +%= @intCast(take);
                }
                need_ack = true;
            } else if (behind < 0x8000_0000) {
                // Partial overlap from a retransmit: accept the fresh tail if any.
                const overlap: usize = behind;
                if (overlap < payload.len) {
                    const fresh = payload[overlap..];
                    const space = TCP_RX_CAP - self.tcp.rx_len;
                    const take = @min(fresh.len, space);
                    if (take > 0) {
                        @memcpy(self.tcp.rx_buf[self.tcp.rx_len .. self.tcp.rx_len + take], fresh[0..take]);
                        self.tcp.rx_len += take;
                        self.tcp.rcv_nxt +%= @intCast(take);
                    }
                }
                need_ack = true;
            } else {
                // Out-of-order (ahead): drop and send dup-ACK for rcv_nxt.
                need_ack = true;
            }
        }

        // Handle FIN only when in sequence.
        const seg_end_seq = seq +% @as(u32, @intCast(payload.len));
        if ((flags & TCP_FIN) != 0 and seg_end_seq == self.tcp.rcv_nxt) {
            self.tcp.rcv_nxt +%= 1;
            self.tcp.peer_fin = true;
            need_ack = true;
            if (self.tcp.state == .established) {
                self.tcp.state = .close_wait;
            } else if (self.tcp.state == .fin_wait_1) {
                self.tcpAckNow();
                if (!self.tcp.unacked_active) self.tcp.reset();
                return;
            }
        }

        if (need_ack) self.tcpAckNow();
    }

    // --- Main RX frame entry & periodic timer tick ---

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
        // Drop IP fragments (PRD section 8: MF bit or non-zero fragment offset).
        const frag = rd16be(body[6..8]);
        if ((frag & 0x3FFF) != 0) return;
        if (ipv4Checksum(body[0..ihl]) != 0) return;

        const proto = body[9];
        const src_ip = body[12..16].*;
        const dst_ip = body[16..20].*;
        const ip_payload = body[ihl..total_len];

        // Learn ARP only from unicast packets on our local subnet (prevents off-subnet spoofing).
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
                // ICMP Echo Request -> Echo Reply
                const off = ETH_HDR + IPV4_HDR;
                if (off + ip_payload.len > self.tx_frame.len) return;
                @memcpy(self.tx_frame[off .. off + ip_payload.len], ip_payload);
                self.tx_frame[off] = 0; // Echo Reply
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

    /// Drive DHCP retries/renewals and TCP 1 s retransmits/timeouts.
    /// Returns microseconds until next timer deadline (or null when completely idle -> HLT forever until RX IRQ).
    pub fn onTick(self: *Stack, now_us: u64) ?u64 {
        var next_us: ?u64 = null;

        // DHCP timers
        switch (self.dhcp_state) {
            .disabled => {},
            .idle => {
                self.dhcpStart(now_us);
                next_us = 1_000_000;
            },
            .discover_sent, .request_sent => {
                if (now_us >= self.dhcp_retry_at_us) {
                    self.dhcp_attempts += 1;
                    const backoff_s: u64 = @min(@as(u64, 1) << @intCast(@min(self.dhcp_attempts, 4)), 15);
                    self.dhcp_retry_at_us = now_us + backoff_s * 1_000_000;
                    if (self.dhcp_state == .discover_sent) {
                        self.sendDhcp(1, null, null);
                    } else {
                        self.dhcp_state = .discover_sent;
                        self.sendDhcp(1, null, null);
                    }
                    next_us = backoff_s * 1_000_000;
                } else {
                    next_us = self.dhcp_retry_at_us - now_us;
                }
            },
            .bound => {
                if (now_us >= self.dhcp_renew_at_us) {
                    self.dhcp_state = .request_sent;
                    self.dhcp_retry_at_us = now_us + 2_000_000;
                    self.sendDhcp(3, self.ip, if (!isZeroIp(self.dhcp_server_ip)) self.dhcp_server_ip else null);
                    next_us = 2_000_000;
                }
                // Note: while bound and far from T1 renew, leave next_us null if no TCP activity
                // so the BSP stays in deep HLT with ~0% idle CPU (PRD 0b).
            },
        }

        // TCP retransmit & stale-connection guard
        if (self.tcp.state != .listen) {
            if (self.tcp.unacked_active) {
                if (now_us >= self.tcp.retrans_at_us) {
                    if (self.tcp.retrans_tries >= MAX_RETRIES) {
                        self.tcp.reset();
                    } else {
                        self.tcp.retrans_tries += 1;
                        self.tcp.retrans_at_us = now_us + RTO_US;
                        const mac = self.resolveMac(self.tcp.peer_ip, self.tcp.peer_mac) orelse self.tcp.peer_mac;
                        _ = self.sendTcpRaw(
                            mac,
                            self.tcp.peer_ip,
                            self.tcp.peer_port,
                            self.tcp.unacked_seq,
                            self.tcp.rcv_nxt,
                            self.tcp.unacked_flags,
                            self.tcpAdvertisedWnd(),
                            self.tcp.unacked_buf[0..self.tcp.unacked_len],
                            (self.tcp.unacked_flags & TCP_SYN) != 0,
                        );
                        const rem = RTO_US;
                        next_us = if (next_us) |cur| @min(cur, rem) else rem;
                    }
                } else {
                    const rem = self.tcp.retrans_at_us - now_us;
                    next_us = if (next_us) |cur| @min(cur, rem) else rem;
                }
            } else if (now_us > self.tcp.last_activity_us + 30_000_000) {
                // 30 s idle connection timeout -> clean close so one wedged peer cannot hold the M4a slot.
                self.tcpClose(now_us);
                next_us = RTO_US;
            } else {
                const rem = (self.tcp.last_activity_us + 30_000_000) - now_us;
                next_us = if (next_us) |cur| @min(cur, rem) else rem;
            }
        }

        return next_us;
    }
};
