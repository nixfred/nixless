//! Host-side unit tests for M4a network stack (ARP, IPv4, ICMP, DHCP, TCP) and
//! HTTP/1.1 + JSON + ChatML + SSE parsers/formatters (PRD section 14.2).
const std = @import("std");
const net = @import("net.zig");
const http = @import("http.zig");

const Capture = struct {
    frames: [16][1600]u8 = undefined,
    lens: [16]usize = [_]usize{0} ** 16,
    count: usize = 0,

    fn tx(ctx: usize, frame: []const u8) bool {
        const c: *Capture = @ptrFromInt(ctx);
        if (c.count >= c.frames.len or frame.len > 1600) return false;
        @memcpy(c.frames[c.count][0..frame.len], frame);
        c.lens[c.count] = frame.len;
        c.count += 1;
        return true;
    }

    fn last(self: *const Capture) []const u8 {
        return self.frames[self.count - 1][0..self.lens[self.count - 1]];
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
    const total = net.TCP_HDR + payload.len;
    @memset(out[0..net.TCP_HDR], 0);
    net.wr16be(out[0..2], src_port);
    net.wr16be(out[2..4], dst_port);
    net.wr32be(out[4..8], seq);
    net.wr32be(out[8..12], ack);
    out[12] = 0x50; // 20 bytes
    out[13] = flags;
    net.wr16be(out[14..16], 32768);
    if (payload.len > 0) @memcpy(out[net.TCP_HDR..total], payload);
    net.wr16be(out[16..18], net.transportChecksum(src_ip, dst_ip, net.IP_PROTO_TCP, out[0..total]));
    return out[0..total];
}

test "ARP reply and ICMP echo reply work with valid RFC 1071 checksums" {
    var cap: Capture = .{};
    const my_mac = [6]u8{ 0x52, 0x54, 0x00, 0x11, 0x22, 0x33 };
    const peer_mac = [6]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF };
    const my_ip = [4]u8{ 10, 70, 70, 201 };
    const peer_ip = [4]u8{ 10, 70, 70, 1 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), .{ .ip = my_ip, .gw = peer_ip });

    // 1. ARP Request for my_ip
    var arp_req: [60]u8 = [_]u8{0} ** 60;
    @memcpy(arp_req[0..6], &net.BROADCAST_MAC);
    @memcpy(arp_req[6..12], &peer_mac);
    net.wr16be(arp_req[12..14], net.ETH_TYPE_ARP);
    net.wr16be(arp_req[14..16], 1);
    net.wr16be(arp_req[16..18], net.ETH_TYPE_IPV4);
    arp_req[18] = 6;
    arp_req[19] = 4;
    net.wr16be(arp_req[20..22], 1); // request
    @memcpy(arp_req[22..28], &peer_mac);
    @memcpy(arp_req[28..32], &peer_ip);
    @memcpy(arp_req[38..42], &my_ip);

    st.onFrame(&arp_req, 1000);
    try std.testing.expectEqual(@as(usize, 1), cap.count);
    const rep = cap.last();
    try std.testing.expectEqualSlices(u8, &peer_mac, rep[0..6]);
    try std.testing.expectEqual(@as(u16, 2), net.rd16be(rep[20..22])); // reply
    try std.testing.expectEqualSlices(u8, &my_ip, rep[28..32]);

    // 2. ICMP Echo Request
    var icmp = [_]u8{ 8, 0, 0, 0, 0x12, 0x34, 0x00, 0x01, 'p', 'i', 'n', 'g' };
    net.wr16be(icmp[2..4], net.ipv4Checksum(&icmp));
    var frame_buf: [256]u8 = undefined;
    const ping_frame = buildIpv4Frame(&frame_buf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_ICMP, &icmp);
    st.onFrame(ping_frame, 2000);
    try std.testing.expectEqual(@as(usize, 2), cap.count);
    const pong = cap.last();
    try std.testing.expectEqual(@as(u8, 0), pong[34]); // Echo Reply
    try std.testing.expectEqual(@as(u16, 0), net.ipv4Checksum(pong[14..34]));
    try std.testing.expectEqual(@as(u16, 0), net.ipv4Checksum(pong[34 .. 34 + icmp.len]));
    try std.testing.expectEqualSlices(u8, "ping", pong[42..46]);
}

test "DHCP client completes Discover -> Offer -> Request -> Ack and binds IP" {
    var cap: Capture = .{};
    const my_mac = [6]u8{ 0xBC, 0x24, 0x11, 0xD9, 0x19, 0xF0 };
    const srv_mac = [6]u8{ 0x02, 0x00, 0x00, 0x00, 0x00, 0x01 };
    const srv_ip = [4]u8{ 10, 70, 70, 1 };
    const offered_ip = [4]u8{ 10, 70, 70, 205 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), null);
    st.dhcpStart(100);
    try std.testing.expectEqual(net.DhcpState.discover_sent, st.dhcp_state);
    try std.testing.expectEqual(@as(usize, 1), cap.count);

    // Helper to synthesize DHCP OFFER (2) or ACK (5)
    var udp_buf: [320]u8 = undefined;
    var fbuf: [400]u8 = undefined;
    for ([_]u8{ 2, 5 }) |mtype| {
        @memset(&udp_buf, 0);
        var d = udp_buf[8..];
        d[0] = 2; // BOOTREPLY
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

test "TCP handshake, in-order delivery, out-of-order drop, 1s retransmit, and RST on busy" {
    var cap: Capture = .{};
    const my_mac = [6]u8{ 0x52, 0x54, 0x00, 0x01, 0x02, 0x03 };
    const peer_mac = [6]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60 };
    const my_ip = [4]u8{ 10, 0, 2, 15 };
    const peer_ip = [4]u8{ 10, 0, 2, 2 };

    var st = net.Stack.init(my_mac, Capture.tx, @intFromPtr(&cap), .{ .ip = my_ip, .gw = peer_ip });

    var seg: [256]u8 = undefined;
    var fbuf: [320]u8 = undefined;

    // 1. Peer SYN -> server sends SYN+ACK
    const s1 = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1000, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s1), 1000);
    try std.testing.expectEqual(net.TcpState.syn_rcvd, st.tcp.state);
    const synack = cap.last();
    try std.testing.expectEqual(net.TCP_SYN | net.TCP_ACK, synack[34 + 13]);
    const srv_isn = net.rd32be(synack[34 + 4 .. 34 + 8]);

    // 2. Peer ACK -> established
    const s2 = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1001, srv_isn +% 1, net.TCP_ACK, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s2), 2000);
    try std.testing.expectEqual(net.TcpState.established, st.tcp.state);

    // 3. Second concurrent peer SYN -> gets RST, active conn untouched
    const s_busy = buildTcpSeg(&seg, peer_ip, my_ip, 50001, 8080, 7777, 0, net.TCP_SYN, &.{});
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_busy), 2500);
    try std.testing.expect((cap.last()[34 + 13] & net.TCP_RST) != 0);
    try std.testing.expectEqual(net.TcpState.established, st.tcp.state);

    // 4. Out-of-order data segment (seq=1010 != 1001) and hostile seq=rcv_nxt+2^31 -> dropped, never panics
    const s_ooo = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1010, srv_isn +% 1, net.TCP_ACK, "FUTURE");
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_ooo), 3000);
    const s_wrap = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1001 +% 0x8000_0000, srv_isn +% 1, net.TCP_ACK, "WRAP");
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_wrap), 3100);
    try std.testing.expectEqual(@as(usize, 0), st.tcp.rx_len);
    try std.testing.expectEqual(@as(u32, 1001), net.rd32be(cap.last()[34 + 8 .. 34 + 12]));

    // 5. In-order data segment -> accepted
    const req = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
    const s_in = buildTcpSeg(&seg, peer_ip, my_ip, 50000, 8080, 1001, srv_isn +% 1, net.TCP_ACK | net.TCP_PSH, req);
    st.onFrame(buildIpv4Frame(&fbuf, peer_mac, my_mac, peer_ip, my_ip, net.IP_PROTO_TCP, s_in), 4000);
    try std.testing.expectEqualStrings(req, st.tcp.rxData());

    // 6. Server sends data + 1s RTO triggers retransmit
    const before = cap.count;
    try std.testing.expect(st.tcpSendSegment("HTTP/1.1 200 OK\r\n\r\n", net.TCP_ACK | net.TCP_PSH, 5000));
    try std.testing.expectEqual(before + 1, cap.count);
    _ = st.onTick(5000 + net.RTO_US);
    try std.testing.expectEqual(before + 2, cap.count);
    try std.testing.expectEqual(@as(u8, 1), st.tcp.retrans_tries);
}

test "HTTP/1.1 parser handles GET, POST, 411 chunked, 413 oversize, and malformed fuzz without panic" {
    // Valid GET
    switch (http.parseRequest("GET /health?x=1 HTTP/1.1\r\nHost: 10.0.2.15\r\n\r\n")) {
        .ready => |r| {
            try std.testing.expectEqual(http.Method.get, r.method);
            try std.testing.expectEqualStrings("/health", r.path);
            try std.testing.expectEqual(@as(usize, 0), r.body.len);
        },
        else => return error.TestUnexpectedResult,
    }

    // Chunked request body -> 411 (PRD 8 M4a)
    switch (http.parseRequest("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")) {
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

test "JSON completions, ChatML rendering, escaping, and SSE chunk formatting" {
    var pbuf: [2048]u8 = undefined;
    var params: http.ApiParams = .{};

    const comp_json = "{\"prompt\":\"Hello\\n\\u0057orld\",\"max_tokens\":32,\"temperature\":0.75,\"top_p\":0.9,\"top_k\":40,\"seed\":42,\"stop\":[\"END\",\"###\"],\"return_token_ids\":true}";
    try std.testing.expect(http.parseCompletionsBody(comp_json, &pbuf, &params));
    try std.testing.expectEqualStrings("Hello\nWorld", pbuf[0..params.prompt_len]);
    try std.testing.expectEqual(@as(u32, 32), params.max_tokens);
    try std.testing.expectEqual(@as(u32, 750), params.temp_x1000);
    try std.testing.expectEqual(@as(u32, 900), params.top_p_x1000);
    try std.testing.expectEqual(@as(u32, 40), params.top_k);
    try std.testing.expectEqual(@as(u64, 42), params.seed);
    try std.testing.expectEqual(@as(usize, 2), params.stop_count);
    try std.testing.expectEqualStrings("END", params.stopSlice(0));
    try std.testing.expect(params.return_token_ids);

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
