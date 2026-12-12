//! Host-side unit tests for M4a + M4b network stack (ARP, IPv4, ICMP, DHCP,
//! 16-connection TCP, RFC 6298 RTT/RTO, OOO reassembly, zero-window probing,
//! FIN/RST edge cases) and HTTP/1.1 + JSON + ChatML + SSE + auth/keep-alive (PRD 14.2).
const std = @import("std");
const net = @import("net.zig");
const http = @import("http.zig");

const Capture = struct {
    frames: [64][1600]u8 = undefined,
    lens: [64]usize = [_]usize{0} ** 64,
    count: usize = 0,

    fn tx(ctx: usize, frame: []const u8) bool {
        const c: *Capture = @ptrFromInt(ctx);
        if (frame.len > 1600) return false;
        const idx = c.count % c.frames.len;
        @memcpy(c.frames[idx][0..frame.len], frame);
        c.lens[idx] = frame.len;
        c.count += 1;
        return true;
    }

    fn last(self: *const Capture) []const u8 {
        const idx = (self.count - 1) % self.frames.len;
        return self.frames[idx][0..self.lens[idx]];
    }
};

fn buildIpv4Frame(
    out: []u8,
    src_mac: [6]u8,
    dst_mac: [6]u8,
    src_ip: [4]u8,
    dst_ip: [4]u8,
    proto: u8,
    payload: []const u8,
) []const u8 {
    @memcpy(out[0..6], &dst_mac);
    @memcpy(out[6..12], &src_mac);
    net.wr16be(out[12..14], net.ETH_TYPE_IPV4);
    const ip_len = net.IPV4_HDR + payload.len;
    var ip = out[14 .. 14 + net.IPV4_HDR];
    @memset(ip, 0);
    ip[0] = 0x45;
    net.wr16be(ip[2..4], @intCast(ip_len));
    ip[8] = 64;
    ip[9] = proto;
    @memcpy(ip[12..16], &src_ip);
    @memcpy(ip[16..20], &dst_ip);
    net.wr16be(ip[10..12], net.ipv4Checksum(ip));
    @memcpy(out[34 .. 34 + payload.len], payload);
    return out[0 .. 14 + ip_len];
}

fn buildTcpSegWnd(
    out: []u8,
    src_ip: [4]u8,
    dst_ip: [4]u8,
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    wnd: u16,
    payload: []const u8,
) []const u8 {
    const total = net.TCP_HDR + payload.len;
    @memset(out[0..net.TCP_HDR], 0);
    net.wr16be(out[0..2], src_port);
    net.wr16be(out[2..4], dst_port);
    net.wr32be(out[4..8], seq);
    net.wr32be(out[8..12], ack);
    out[12] = 0x50;
    out[13] = flags;
    net.wr16be(out[14..16], wnd);
    if (payload.len > 0) @memcpy(out[net.TCP_HDR..total], payload);
    net.wr16be(out[16..18], net.transportChecksum(src_ip, dst_ip, net.IP_PROTO_TCP, out[0..total]));
    return out[0..total];
}

fn buildTcpSeg(
    out: []u8,
    src_ip: [4]u8,
    dst_ip: [4]u8,
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    payload: []const u8,
) []const u8 {
    return buildTcpSegWnd(out, src_ip, dst_ip, src_port, dst_port, seq, ack, flags, 32768, payload);
}

test "ARP reply and ICMP echo reply work with valid RFC 1071 checksums" {
    const arena = try std.testing.allocator.alloc(u8, net.ARENA_BYTES);
    defer std.testing.allocator.free(arena);

    var cap: Capture = .{};
    const my_mac = [6]u8{ 0x52, 0x54, 0x00, 0x11, 0x22, 0x33 };
    const peer_mac = [6]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF };
    const my_ip = [4]u8{ 10, 70, 70, 201 };
    const peer_ip = [4]u8{ 10, 70, 70, 1 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), .{ .ip = my_ip, .gw = peer_ip }, arena);

    var arp_req: [60]u8 = [_]u8{0} ** 60;
    @memcpy(arp_req[0..6], &net.BROADCAST_MAC);
    @memcpy(arp_req[6..12], &peer_mac);
    net.wr16be(arp_req[12..14], net.ETH_TYPE_ARP);
    net.wr16be(arp_req[14..16], 1);
    net.wr16be(arp_req[16..18], net.ETH_TYPE_IPV4);
    arp_req[18] = 6;
    arp_req[19] = 4;
    net.wr16be(arp_req[20..22], 1);
    @memcpy(arp_req[22..28], &peer_mac);
    @memcpy(arp_req[28..32], &peer_ip);
    @memcpy(arp_req[38..42], &my_ip);

    st.onFrame(&arp_req, 1000);
    try std.testing.expectEqual(@as(usize, 1), cap.count);
    const rep = cap.last();
    try std.testing.expectEqualSlices(u8, &peer_mac, rep[0..6]);
    try std.testing.expectEqual(@as(u16, 2), net.rd16be(rep[20..22]));
    try std.testing.expectEqualSlices(u8, &my_ip, rep[28..32]);

    var icmp = [_]u8{ 8, 0, 0, 0, 0x12, 0x34, 0x00, 0x01, 'p', 'i', 'n', 'g' };
    net.wr16be(icmp[2..4], net.ipv4Checksum(&icmp));
    var frame_buf: [256]u8 = undefined;
    const ping_frame = buildIpv4Frame(&frame_buf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_ICMP, &icmp);
    st.onFrame(ping_frame, 2000);
    try std.testing.expectEqual(@as(usize, 2), cap.count);
    const pong = cap.last();
    try std.testing.expectEqual(@as(u8, 0), pong[34]);
    try std.testing.expectEqual(@as(u16, 0), net.ipv4Checksum(pong[14..34]));
    try std.testing.expectEqual(@as(u16, 0), net.ipv4Checksum(pong[34 .. 34 + icmp.len]));
    try std.testing.expectEqualSlices(u8, "ping", pong[42..46]);
}

test "DHCP client completes Discover -> Offer -> Request -> Ack and binds IP" {
    const arena = try std.testing.allocator.alloc(u8, net.ARENA_BYTES);
    defer std.testing.allocator.free(arena);

    var cap: Capture = .{};
    const my_mac = [6]u8{ 0xBC, 0x24, 0x11, 0xD9, 0x19, 0xF0 };
    const srv_mac = [6]u8{ 0x02, 0x00, 0x00, 0x00, 0x00, 0x01 };
    const srv_ip = [4]u8{ 10, 70, 70, 1 };
    const offered_ip = [4]u8{ 10, 70, 70, 205 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), null, arena);
    st.dhcpStart(100);
    try std.testing.expectEqual(net.DhcpState.discover_sent, st.dhcp_state);
    try std.testing.expectEqual(@as(usize, 1), cap.count);

    var udp_buf: [320]u8 = undefined;
    var fbuf: [400]u8 = undefined;
    for ([_]u8{ 2, 5 }) |mtype| {
        @memset(&udp_buf, 0);
        var d = udp_buf[8..];
        d[0] = 2;
        d[1] = 1;
        d[2] = 6;
        net.wr32be(d[4..8], st.dhcp_xid);
        @memcpy(d[16..20], &offered_ip);
        @memcpy(d[28..34], &my_mac);
        d[236] = 99;
        d[237] = 130;
        d[238] = 83;
        d[239] = 99;
        d[240] = 53;
        d[241] = 1;
        d[242] = mtype;
        d[243] = 54;
        d[244] = 4;
        @memcpy(d[245..249], &srv_ip);
        d[249] = 1;
        d[250] = 4;
        @memcpy(d[251..255], &[_]u8{ 255, 255, 255, 0 });
        d[255] = 3;
        d[256] = 4;
        @memcpy(d[257..261], &srv_ip);
        d[261] = 51;
        d[262] = 4;
        net.wr32be(d[263..267], 3600);
        d[267] = 255;

        const ulen: usize = 8 + 272;
        net.wr16be(udp_buf[0..2], 67);
        net.wr16be(udp_buf[2..4], 68);
        net.wr16be(udp_buf[4..6], @intCast(ulen));
        const fr = buildIpv4Frame(&fbuf, srv_mac, net.BROADCAST_MAC, srv_ip, net.BROADCAST_IP, net.IP_PROTO_UDP, udp_buf[0..ulen]);
        st.onFrame(fr, 200);
    }

    try std.testing.expectEqual(net.DhcpState.bound, st.dhcp_state);
    try std.testing.expectEqualSlices(u8, &offered_ip, &st.ip);
    try std.testing.expectEqualSlices(u8, &srv_ip, &st.gw);
}

test "TCP 16 concurrent connections, 17th RST, TIME_WAIT eviction, and FIN/RST transitions" {
    const arena = try std.testing.allocator.alloc(u8, net.ARENA_BYTES);
    defer std.testing.allocator.free(arena);

    var cap: Capture = .{};
    const my_mac = [6]u8{ 0x52, 0x54, 0x00, 0x01, 0x02, 0x03 };
    const peer_mac = [6]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60 };
    const my_ip = [4]u8{ 10, 0, 2, 15 };
    const peer_ip = [4]u8{ 10, 0, 2, 2 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), .{ .ip = my_ip, .gw = peer_ip }, arena);
    var seg: [256]u8 = undefined;
    var fbuf: [320]u8 = undefined;
    var srv_isns: [net.MAX_CONNS]u32 = undefined;

    // Open all 16 concurrent connections
    for (0..net.MAX_CONNS) |i| {
        const port: u16 = @intCast(50000 + i);
        const s1 = buildTcpSeg(&seg, peer_ip, my_ip, port, 8080, 1000, 0, net.TCP_SYN, &.{});
        st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s1), 1000 + i * 100);
        try std.testing.expectEqual(net.TcpState.syn_rcvd, st.conns[i].state);
        const synack = cap.last();
        srv_isns[i] = net.rd32be(synack[34 + 4 .. 34 + 8]);

        const s2 = buildTcpSeg(&seg, peer_ip, my_ip, port, 8080, 1001, srv_isns[i] +% 1, net.TCP_ACK, &.{});
        st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s2), 5000 + i * 100);
        try std.testing.expectEqual(net.TcpState.established, st.conns[i].state);
    }
    try std.testing.expectEqual(@as(usize, 16), st.activeConnCount());

    // 17th concurrent SYN gets polite RST without disturbing any active slot
    const s17 = buildTcpSeg(&seg, peer_ip, my_ip, 50099, 8080, 7777, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s17), 9000);
    try std.testing.expect((cap.last()[34 + 13] & net.TCP_RST) != 0);
    try std.testing.expectEqual(@as(usize, 16), st.activeConnCount());

    // Active close on slot 0 -> fin_wait_1 -> fin_wait_2 -> time_wait
    st.tcpClose(0, 10_000);
    try std.testing.expectEqual(net.TcpState.fin_wait_1, st.conns[0].state);
    const ack_fin = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1001, srv_isns[0] +% 2, net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, ack_fin), 11_000);
    try std.testing.expectEqual(net.TcpState.fin_wait_2, st.conns[0].state);
    const peer_fin = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1001, srv_isns[0] +% 2, net.TCP_FIN | net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, peer_fin), 12_000);
    try std.testing.expectEqual(net.TcpState.time_wait, st.conns[0].state);

    // Now 17th SYN succeeds by evicting TIME_WAIT slot 0!
    const s17_retry = buildTcpSeg(&seg, peer_ip, my_ip, 50099, 8080, 7777, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s17_retry), 13_000);
    try std.testing.expectEqual(net.TcpState.syn_rcvd, st.conns[0].state);
    try std.testing.expectEqual(@as(u16, 50099), st.conns[0].peer_port);

    // Valid RST closes slot 1 cleanly
    const rst1 = buildTcpSeg(&seg, peer_ip, my_ip, 50001, 8080, 1001, srv_isns[1] +% 1, net.TCP_RST, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, rst1), 14_000);
    try std.testing.expectEqual(net.TcpState.closed, st.conns[1].state);
}

test "TCP OOO reassembly, hostile seq+2^31 wrap, RFC 6298 RTT/RTO backoff, and zero-window probing" {
    const arena = try std.testing.allocator.alloc(u8, net.ARENA_BYTES);
    defer std.testing.allocator.free(arena);

    var cap: Capture = .{};
    const my_mac = [6]u8{ 0x52, 0x54, 0x00, 0x01, 0x02, 0x03 };
    const peer_mac = [6]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60 };
    const my_ip = [4]u8{ 10, 0, 2, 15 };
    const peer_ip = [4]u8{ 10, 0, 2, 2 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), .{ .ip = my_ip, .gw = peer_ip }, arena);
    var seg: [256]u8 = undefined;
    var fbuf: [320]u8 = undefined;

    // Handshake with 40 ms RTT sample (10_000 -> 50_000 us)
    const s1 = buildTcpSeg(&seg, peer_ip, my_ip, 51000, 8080, 1000, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s1), 10_000);
    const srv_isn = net.rd32be(cap.last()[34 + 4 .. 34 + 8]);
    const s2 = buildTcpSeg(&seg, peer_ip, my_ip, 51000, 8080, 1001, srv_isn +% 1, net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s2), 50_000);
    try std.testing.expectEqual(net.TcpState.established, st.conns[0].state);
    try std.testing.expect(st.conns[0].rtt_have);
    try std.testing.expectEqual(@as(u64, 40_000), st.conns[0].srtt_us);
    try std.testing.expect(st.conns[0].rto_us == net.RTO_MIN_US); // clamped to 200ms

    // Hostile seq == rcv_nxt + 2^31 must never panic
    const s_wrap = buildTcpSeg(&seg, peer_ip, my_ip, 51000, 8080, 1001 +% 0x8000_0000, srv_isn +% 1, net.TCP_ACK, "WRAP");
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_wrap), 51_000);
    try std.testing.expectEqual(@as(usize, 0), st.conns[0].rx_len);

    // Out-of-order segments arrive backwards ("WORLD" at +5, then "HELLO" at +0) -> reassembled!
    const s_hi = buildTcpSeg(&seg, peer_ip, my_ip, 51000, 8080, 1006, srv_isn +% 1, net.TCP_ACK, "WORLD");
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_hi), 52_000);
    try std.testing.expectEqual(@as(usize, 0), st.conns[0].rx_len);
    const s_lo = buildTcpSeg(&seg, peer_ip, my_ip, 51000, 8080, 1001, srv_isn +% 1, net.TCP_ACK, "HELLO");
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_lo), 53_000);
    try std.testing.expectEqualStrings("HELLOWORLD", st.conns[0].rxData());

    // RTO exponential backoff when server payload goes unacked
    const rto0 = st.conns[0].rto_us;
    try std.testing.expect(st.tcpEnqueue(0, "PING-DATA", 60_000));
    const tx_before = cap.count;
    _ = st.onTick(60_000 + rto0);
    try std.testing.expectEqual(tx_before + 1, cap.count);
    try std.testing.expectEqual(@as(u8, 1), st.conns[0].retrans_tries);
    try std.testing.expectEqual(rto0 * 2, st.conns[0].rto_us);

    // Peer ACKs payload AND drops window to 0 -> triggers zero-window probing on next send!
    const ack_zw = buildTcpSegWnd(&seg, peer_ip, my_ip, 51000, 8080, 1011, srv_isn +% 1 +% 9, net.TCP_ACK, 0, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, ack_zw), 300_000);
    try std.testing.expectEqual(@as(usize, 0), st.conns[0].tx_len);

    try std.testing.expect(st.tcpEnqueue(0, "ZWP-PAYLOAD", 310_000));
    try std.testing.expect(st.conns[0].zwp_active);
    try std.testing.expectEqual(@as(usize, 0), st.conns[0].tx_sent);

    const zwp_before = st.tcp_zwp_sent;
    _ = st.onTick(310_000 + net.ZWP_INIT_US);
    try std.testing.expectEqual(zwp_before + 1, st.tcp_zwp_sent);
    try std.testing.expect(st.conns[0].zwp_probe_sent);

    // Peer opens window and ACKs the 1 probe byte -> remaining 10 bytes immediately transmit!
    const ack_open = buildTcpSegWnd(&seg, peer_ip, my_ip, 51000, 8080, 1011, srv_isn +% 1 +% 10, net.TCP_ACK, 8192, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, ack_open), 600_000);
    try std.testing.expect(!st.conns[0].zwp_active);
    try std.testing.expectEqual(@as(usize, 10), st.conns[0].tx_sent);
    try std.testing.expectEqual(@as(usize, 10), st.conns[0].tx_len);
}

test "HTTP/1.1 parser handles keep-alive, Bearer auth, 411 chunked, 413 oversize, and malformed fuzz" {
    // HTTP/1.1 defaults to keep-alive; Bearer token parsed
    switch (http.parseRequest("GET /health?x=1 HTTP/1.1\r\nHost: 10.0.2.15\r\nAuthorization: Bearer topsecret\r\n\r\n")) {
        .ready => |r| {
            try std.testing.expectEqual(http.Method.get, r.method);
            try std.testing.expectEqualStrings("/health", r.path);
            try std.testing.expectEqualStrings("topsecret", r.auth_token);
            try std.testing.expect(!r.close);
        },
        else => return error.TestUnexpectedResult,
    }

    // Connection: close honored
    switch (http.parseRequest("GET /health HTTP/1.1\r\nConnection: close\r\n\r\n")) {
        .ready => |r| try std.testing.expect(r.close),
        else => return error.TestUnexpectedResult,
    }

    // Chunked request body -> 411
    switch (http.parseRequest("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")) {
        .err => |c| try std.testing.expectEqual(@as(u16, 411), c),
        else => return error.TestUnexpectedResult,
    }

    // POST without Content-Length -> 411
    switch (http.parseRequest("POST /v1/completions HTTP/1.1\r\nHost: x\r\n\r\n")) {
        .err => |c| try std.testing.expectEqual(@as(u16, 411), c),
        else => return error.TestUnexpectedResult,
    }

    // Oversize Content-Length -> 413
    switch (http.parseRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 99999\r\n\r\n{}")) {
        .err => |c| try std.testing.expectEqual(@as(u16, 413), c),
        else => return error.TestUnexpectedResult,
    }

    // Malformed garbage never panics
    for ([_][]const u8{ "", "\r\n\r\n", "BAD\r\n\r\n", "GET no-version\r\n\r\n", "POST / HTTP/1.1\r\nContent-Length: -5\r\n\r\n" }) |bad| {
        _ = http.parseRequest(bad);
    }
}

test "JSON completions, ChatML, min_p/rep_penalty/logprobs_top, fixed4, and SSE formatting" {
    var pbuf: [2048]u8 = undefined;
    var params: http.ApiParams = .{};

    const comp_json = "{\"prompt\":\"Hello\\n\\u0057orld\",\"max_tokens\":32,\"temperature\":0.75,\"top_p\":0.9,\"top_k\":40,\"min_p\":0.05,\"repetition_penalty\":1.15,\"logprobs_top\":5,\"seed\":42,\"stop\":[\"END\",\"###\"],\"return_token_ids\":true}";
    try std.testing.expect(http.parseCompletionsBody(comp_json, &pbuf, &params));
    try std.testing.expectEqualStrings("Hello\nWorld", pbuf[0..params.prompt_len]);
    try std.testing.expectEqual(@as(u32, 32), params.max_tokens);
    try std.testing.expectEqual(@as(u32, 750), params.temp_x1000);
    try std.testing.expectEqual(@as(u32, 900), params.top_p_x1000);
    try std.testing.expectEqual(@as(u32, 40), params.top_k);
    try std.testing.expectEqual(@as(u32, 50), params.min_p_x1000);
    try std.testing.expectEqual(@as(u32, 1150), params.rep_penalty_x1000);
    try std.testing.expectEqual(@as(u32, 5), params.logprobs_top);
    try std.testing.expectEqual(@as(u64, 42), params.seed);
    try std.testing.expectEqual(@as(usize, 2), params.stop_count);
    try std.testing.expectEqualStrings("END", params.stopSlice(0));
    try std.testing.expect(params.return_token_ids);

    var fbuf: [32]u8 = undefined;
    var fw = http.BufWriter.init(&fbuf);
    fw.fixed4(-1234);
    try std.testing.expectEqualStrings("-0.1234", fw.written());

    const chat_json = "{\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi!\"}],\"stream\":true,\"temperature\":0}";
    try std.testing.expect(http.parseChatBody(chat_json, &pbuf, &params));
    try std.testing.expect(params.stream);
    try std.testing.expectEqual(@as(u32, 0), params.temp_x1000);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        pbuf[0..params.prompt_len],
    );

    var chunk_buf: [128]u8 = undefined;
    const chunk = http.formatChunk(&chunk_buf, "data: [DONE]\n\n");
    try std.testing.expectEqualStrings("e\r\ndata: [DONE]\n\n\r\n", chunk);
}

test "DHCP bound schedules T1 renewal in onTick, TIME_WAIT hardens RST/SYN, OOO FIN is monotonic, and failed FIN retries" {
    const arena = try std.testing.allocator.alloc(u8, net.ARENA_BYTES);
    defer std.testing.allocator.free(arena);

    const FlakyTx = struct {
        fail: bool = false,
        count: usize = 0,
        last_buf: [1600]u8 = undefined,
        last_len: usize = 0,

        fn tx(ctx: usize, frame: []const u8) bool {
            const self: *@This() = @ptrFromInt(ctx);
            if (self.fail or frame.len > self.last_buf.len) return false;
            @memcpy(self.last_buf[0..frame.len], frame);
            self.last_len = frame.len;
            self.count += 1;
            return true;
        }
    };

    var cap: FlakyTx = .{};
    const my_mac = [6]u8{ 0x52, 0x54, 0x00, 0x22, 0x33, 0x44 };
    const peer_mac = [6]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60 };
    const my_ip = [4]u8{ 10, 0, 2, 15 };
    const peer_ip = [4]u8{ 10, 0, 2, 2 };

    // 1. DHCP .bound must return a non-null T1 renew deadline from onTick and trigger renewal at T1.
    var st = net.Stack.init(my_mac, FlakyTx.tx, @intFromPtr(&cap), null, arena);
    st.dhcp_state = .bound;
    st.ip = my_ip;
    st.mask = .{ 255, 255, 255, 0 };
    st.gw = peer_ip;
    st.dhcp_server_ip = peer_ip;
    st.dhcp_renew_at_us = 1_800_000_000;
    const wait1 = st.onTick(100_000);
    try std.testing.expect(wait1 != null);
    try std.testing.expectEqual(@as(u64, 1_800_000_000 - 100_000), wait1.?);
    const tx_before_renew = cap.count;
    _ = st.onTick(1_800_000_000);
    try std.testing.expectEqual(net.DhcpState.request_sent, st.dhcp_state);
    try std.testing.expectEqual(tx_before_renew + 1, cap.count);

    // 2. OOO FIN monotonicity: earlier FIN does not clobber a higher-seq OOO FIN.
    var seg: [256]u8 = undefined;
    var fbuf: [320]u8 = undefined;
    const s1 = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, 1000, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s1), 10_000);
    const srv_isn = net.rd32be(cap.last_buf[34 + 4 .. 34 + 8]);
    const s2 = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, 1001, srv_isn +% 1, net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s2), 20_000);
    try std.testing.expectEqual(net.TcpState.established, st.conns[0].state);

    const ooo_fin_hi = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, 1011, srv_isn +% 1, net.TCP_FIN | net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, ooo_fin_hi), 21_000);
    try std.testing.expect(st.conns[0].ooo_fin_seen);
    try std.testing.expectEqual(@as(u32, 1011), st.conns[0].ooo_fin_seq);

    const ooo_fin_lo = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, 1006, srv_isn +% 1, net.TCP_FIN | net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, ooo_fin_lo), 22_000);
    try std.testing.expectEqual(@as(u32, 1011), st.conns[0].ooo_fin_seq);

    // 3. TIME_WAIT ignores RST (RFC 1337), rejects stale SYN, and recycles on fresh SYN.
    const gap = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, 1001, srv_isn +% 1, net.TCP_ACK, "0123456789");
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, gap), 23_000);
    try std.testing.expectEqual(net.TcpState.close_wait, st.conns[0].state);
    // Force into TIME_WAIT directly to verify RFC 1337 + SYN recycling rules.
    st.conns[0].state = .time_wait;
    st.conns[0].state_enter_us = 24_000;
    const tw_rcv = st.conns[0].rcv_nxt;
    const tw_rst = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, tw_rcv, srv_isn +% 1, net.TCP_RST, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, tw_rst), 25_000);
    try std.testing.expectEqual(net.TcpState.time_wait, st.conns[0].state);

    const stale_syn = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, tw_rcv -% 5, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, stale_syn), 26_000);
    try std.testing.expectEqual(net.TcpState.time_wait, st.conns[0].state);

    const fresh_syn = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, tw_rcv +% 100, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, fresh_syn), 27_000);
    try std.testing.expectEqual(net.TcpState.syn_rcvd, st.conns[0].state);

    // 4. Failed initial FIN send retries on onTick and aborts slot if TX remains blocked past IDLE_TIMEOUT_US.
    const srv_isn2 = net.rd32be(cap.last_buf[34 + 4 .. 34 + 8]);
    const ack2 = buildTcpSeg(&seg, peer_ip, my_ip, 52000, 8080, tw_rcv +% 101, srv_isn2 +% 1, net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, ack2), 28_000);
    try std.testing.expectEqual(net.TcpState.established, st.conns[0].state);
    cap.fail = true;
    st.tcpClose(0, 30_000);
    try std.testing.expectEqual(net.TcpState.fin_wait_1, st.conns[0].state);
    try std.testing.expect(!st.conns[0].fin_sent);
    _ = st.onTick(30_000 + net.IDLE_TIMEOUT_US);
    try std.testing.expectEqual(net.TcpState.closed, st.conns[0].state);
}

test "JSON RFC 8259 surrogate pairs, invalid surrogates, control chars, and strict stop validation" {
    var pbuf: [512]u8 = undefined;
    var params: http.ApiParams = .{};

    // Valid UTF-16 surrogate pair -> 4-byte UTF-8 U+1F600 (grinning face)
    try std.testing.expect(http.parseCompletionsBody("{\"prompt\":\"Hi \\uD83D\\uDE00!\"}", &pbuf, &params));
    try std.testing.expectEqualStrings("Hi \xf0\x9f\x98\x80!", pbuf[0..params.prompt_len]);

    // Lone high surrogate, lone low surrogate, and mismatched high+non-low must fail
    try std.testing.expect(!http.parseCompletionsBody("{\"prompt\":\"\\uD83D\"}", &pbuf, &params));
    try std.testing.expect(!http.parseCompletionsBody("{\"prompt\":\"\\uDE00\"}", &pbuf, &params));
    try std.testing.expect(!http.parseCompletionsBody("{\"prompt\":\"\\uD83D\\u0041\"}", &pbuf, &params));

    // Unescaped ASCII control character (< 0x20) inside JSON string must fail
    try std.testing.expect(!http.parseCompletionsBody("{\"prompt\":\"bad\x01ctrl\"}", &pbuf, &params));

    // Overlong stop string (> MAX_STOP_LEN=64 bytes) and excess stop entries (> 4) must fail
    try std.testing.expect(!http.parseCompletionsBody("{\"prompt\":\"ok\",\"stop\":[\"" ++ ("a" ** (http.MAX_STOP_LEN + 1)) ++ "\"]}", &pbuf, &params));
    try std.testing.expect(!http.parseCompletionsBody("{\"prompt\":\"ok\",\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}", &pbuf, &params));
}
