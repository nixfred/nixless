//! Kernel M4a network & OpenAI HTTP/1.1 + SSE inference server (PRD sections 8 & 12).
//! Runs completely interrupt-driven (MSI-X RX wakes BSP out of HLT; zero timer ticks when idle).
const std = @import("std");
const clock = @import("clock.zig");
const cpu = @import("cpu.zig");
const http = @import("http.zig");
const infer = @import("infer.zig");
const lapic = @import("lapic.zig");
const net = @import("net.zig");
const pmm = @import("pmm.zig");
const serial = @import("serial.zig");
const smp = @import("smp.zig");
const virtio_net = @import("virtio_net.zig");

var stack: net.Stack = undefined;
var rx_frame: [1600]u8 = undefined;
var prompt_buf: [65536]u8 = undefined;
var gen_text_buf: [32768]u8 = undefined;
var gen_ids_buf: [2048]u32 = undefined;
var resp_body_buf: [49152]u8 = undefined;
var resp_wire_buf: [51200]u8 = undefined;
var sse_data_buf: [1024]u8 = undefined;
var sse_chunk_buf: [1200]u8 = undefined;

var req_seq: u64 = 0;

fn txBridge(_: usize, frame: []const u8) bool {
    return virtio_net.sendTx(frame);
}

fn drainRx() void {
    virtio_net.ackIsrIfLegacy();
    var count: usize = 0;
    while (count < 64) : (count += 1) {
        const n = virtio_net.pollRx(&rx_frame) orelse break;
        stack.onFrame(rx_frame[0..n], clock.uptimeUs());
    }
}

/// Park BSP in `sti; hlt` until a VirtIO RX interrupt, pending RX descriptor, or deadline arrives.
fn sleepForNet(timeout_us: ?u64) void {
    const irq_snap = lapic.net_irq_count.load(.acquire);
    const tmr_snap = lapic.timer_fired.load(.acquire);
    if (virtio_net.msix_enabled) {
        if (timeout_us) |us| {
            lapic.armOneShotUs(@max(us, 1_000));
        } else {
            lapic.cancelTimer();
        }
    } else {
        lapic.armOneShotUs(@min(timeout_us orelse 10_000, 10_000));
    }

    asm volatile ("cli" ::: .{ .memory = true });
    if (virtio_net.hasRx() or
        lapic.net_irq_count.load(.acquire) != irq_snap or
        lapic.timer_fired.load(.acquire) != tmr_snap)
    {
        asm volatile ("sti" ::: .{ .memory = true });
        return;
    }
    asm volatile ("sti; hlt" ::: .{ .memory = true });
}

/// Wait until the current in-flight TCP segment is ACKed (pumping RX and 1 s retransmits).
fn waitUnacked(max_wait_us: u64) bool {
    const deadline = clock.uptimeUs() + max_wait_us;
    while (stack.tcp.unacked_active and stack.tcp.state != .listen) {
        drainRx();
        if (!stack.tcp.unacked_active or stack.tcp.state == .listen) break;
        const now = clock.uptimeUs();
        if (now >= deadline) return false;
        const next_us = stack.onTick(now);
        if (!stack.tcp.unacked_active or stack.tcp.state == .listen) break;
        const cap = @min(next_us orelse 50_000, deadline - now);
        sleepForNet(cap);
    }
    return !stack.tcp.unacked_active and stack.tcp.state != .listen and !stack.tcp.reset_seen;
}

/// Reliably transmit `data` over the active TCP connection (stop-and-wait per MSS segment).
fn tcpWriteAll(data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        if (stack.tcp.state != .established and stack.tcp.state != .close_wait) return false;
        const mss: usize = @max(@as(usize, @min(stack.tcp.peer_mss, net.TCP_MSS)), 536);
        const take = @min(data.len - off, mss);
        const is_last = (off + take == data.len);
        const flags: u8 = net.TCP_ACK | (if (is_last) net.TCP_PSH else 0);
        if (!stack.tcpSendSegment(data[off .. off + take], flags, clock.uptimeUs())) return false;
        if (!waitUnacked(6_000_000)) return false;
        off += take;
    }
    return true;
}

fn sendSimple(code: u16, content_type: []const u8, body: []const u8) void {
    const wire = http.formatHttpResponse(&resp_wire_buf, code, content_type, body);
    _ = tcpWriteAll(wire);
}

fn sendError(code: u16, msg: []const u8, err_type: []const u8) void {
    const body = http.formatErrorBody(&resp_body_buf, msg, err_type);
    sendSimple(code, "application/json", body);
}

fn handleHealth() void {
    var w = http.BufWriter.init(&resp_body_buf);
    w.str("{\"status\":\"ok\",\"model\":");
    w.jsonStr(infer.modelName());
    w.str(",\"arch\":\"qwen3\",\"quant\":\"Q8_0\",\"ctx\":");
    w.dec(infer.active_ctx);
    w.str(",\"model_bytes\":");
    w.dec(infer.model_bytes);
    w.str(",\"boot_path\":");
    w.jsonStr(infer.boot_path);
    w.str(",\"simd\":");
    w.jsonStr(infer.simdName(infer.active_simd));
    w.str(",\"cores\":");
    w.dec(smp.coreCount());
    w.str(",\"boot_ms\":");
    w.dec(infer.ready_ms);
    w.str(",\"uptime_ms\":");
    w.dec(clock.uptimeUs() / 1000);
    w.str("}\n");
    sendSimple(200, "application/json", w.written());
}

fn handleMetrics() void {
    var w = http.BufWriter.init(&resp_body_buf);
    w.str("nixless_requests_total ");
    w.dec(infer.requests_total);
    w.str("\nnixless_prompt_tokens_total ");
    w.dec(infer.prompt_tokens_total);
    w.str("\nnixless_generated_tokens_total ");
    w.dec(infer.generated_tokens_total);
    w.str("\nnixless_last_prefill_tok_s ");
    w.tenths(infer.last_prefill_x10);
    w.str("\nnixless_last_decode_tok_s ");
    w.tenths(infer.last_decode_x10);
    w.str("\nnixless_cores ");
    w.dec(smp.coreCount());
    w.str("\nnixless_kv_tokens_used ");
    w.dec(infer.kvTokensUsed());
    w.str("\nnixless_memory_free_bytes ");
    w.dec(pmm.freeBytes());
    w.str("\nnixless_net_rx_bytes ");
    w.dec(virtio_net.rx_bytes);
    w.str("\nnixless_net_tx_bytes ");
    w.dec(virtio_net.tx_bytes);
    w.str("\nnixless_boot_ms ");
    w.dec(infer.ready_ms);
    w.str("\nnixless_uptime_ms ");
    w.dec(clock.uptimeUs() / 1000);
    w.str("\n");
    sendSimple(200, "text/plain; version=0.0.4", w.written());
}

const StreamCtx = struct {
    is_chat: bool,
    req_id: u64,
    created: u64,
};

fn sseTokenCallback(ctx_ptr: usize, _: u32, piece: []const u8) bool {
    const sc: *const StreamCtx = @ptrFromInt(ctx_ptr);
    var dw = http.BufWriter.init(&sse_data_buf);
    if (sc.is_chat) {
        dw.str("data: {\"id\":\"chatcmpl-");
        dw.dec(sc.req_id);
        dw.str("\",\"object\":\"chat.completion.chunk\",\"created\":");
        dw.dec(sc.created);
        dw.str(",\"model\":");
        dw.jsonStr(infer.modelName());
        dw.str(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        dw.jsonStr(piece);
        dw.str("},\"finish_reason\":null}]}\n\n");
    } else {
        dw.str("data: {\"id\":\"cmpl-");
        dw.dec(sc.req_id);
        dw.str("\",\"object\":\"text_completion\",\"created\":");
        dw.dec(sc.created);
        dw.str(",\"model\":");
        dw.jsonStr(infer.modelName());
        dw.str(",\"choices\":[{\"index\":0,\"text\":");
        dw.jsonStr(piece);
        dw.str(",\"finish_reason\":null}]}\n\n");
    }
    const chunk = http.formatChunk(&sse_chunk_buf, dw.written());
    return tcpWriteAll(chunk);
}

fn handleInferRequest(body: []const u8, is_chat: bool) void {
    if (!infer.engine_ready or !infer.have_tok) {
        sendError(503, "model or tokenizer not loaded", "service_unavailable");
        return;
    }

    var params: http.ApiParams = .{};
    const ok = if (is_chat)
        http.parseChatBody(body, &prompt_buf, &params)
    else
        http.parseCompletionsBody(body, &prompt_buf, &params);
    if (!ok) {
        sendError(400, "invalid JSON request body", "invalid_request_error");
        return;
    }

    req_seq += 1;
    const req_id = req_seq;
    const created = clock.unixNow();
    const prompt = prompt_buf[0..params.prompt_len];

    if (params.stream) {
        if (!tcpWriteAll(http.SSE_HEADERS)) return;
        var sctx: StreamCtx = .{ .is_chat = is_chat, .req_id = req_id, .created = created };
        const res = infer.generate(prompt, &params, &gen_text_buf, &gen_ids_buf, sseTokenCallback, @intFromPtr(&sctx)) catch |e| {
            var ew = http.BufWriter.init(&sse_data_buf);
            ew.str("data: {\"error\":{\"message\":");
            ew.jsonStr(if (e == error.PromptTooLong) "prompt exceeds context window" else "generation error");
            ew.str("}}\n\ndata: [DONE]\n\n");
            _ = tcpWriteAll(http.formatChunk(&sse_chunk_buf, ew.written()));
            _ = tcpWriteAll("0\r\n\r\n");
            return;
        };
        if (res.aborted) return;

        // Emit final chunk with finish_reason, then `data: [DONE]\n\n`, then zero-length HTTP chunk.
        var dw = http.BufWriter.init(&sse_data_buf);
        if (is_chat) {
            dw.str("data: {\"id\":\"chatcmpl-");
            dw.dec(req_id);
            dw.str("\",\"object\":\"chat.completion.chunk\",\"created\":");
            dw.dec(created);
            dw.str(",\"model\":");
            dw.jsonStr(infer.modelName());
            dw.str(",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":");
            dw.jsonStr(res.finish_reason);
            dw.str("}]}\n\ndata: [DONE]\n\n");
        } else {
            dw.str("data: {\"id\":\"cmpl-");
            dw.dec(req_id);
            dw.str("\",\"object\":\"text_completion\",\"created\":");
            dw.dec(created);
            dw.str(",\"model\":");
            dw.jsonStr(infer.modelName());
            dw.str(",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":");
            dw.jsonStr(res.finish_reason);
            dw.str("}]}\n\ndata: [DONE]\n\n");
        }
        if (tcpWriteAll(http.formatChunk(&sse_chunk_buf, dw.written()))) {
            _ = tcpWriteAll("0\r\n\r\n");
        }
        return;
    }

    const res = infer.generate(prompt, &params, &gen_text_buf, &gen_ids_buf, null, 0) catch |e| switch (e) {
        error.PromptTooLong => {
            sendError(413, "prompt longer than context window", "invalid_request_error");
            return;
        },
        error.NotReady => {
            sendError(503, "engine not ready", "service_unavailable");
            return;
        },
        error.BadPrompt => {
            sendError(400, "empty or invalid prompt", "invalid_request_error");
            return;
        },
    };

    const text = gen_text_buf[0..res.text_len];
    var w = http.BufWriter.init(&resp_body_buf);
    if (is_chat) {
        w.str("{\"id\":\"chatcmpl-");
        w.dec(req_id);
        w.str("\",\"object\":\"chat.completion\",\"created\":");
        w.dec(created);
        w.str(",\"model\":");
        w.jsonStr(infer.modelName());
        w.str(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        w.jsonStr(text);
        w.str("},\"finish_reason\":");
        w.jsonStr(res.finish_reason);
        w.str("}]");
    } else {
        w.str("{\"id\":\"cmpl-");
        w.dec(req_id);
        w.str("\",\"object\":\"text_completion\",\"created\":");
        w.dec(created);
        w.str(",\"model\":");
        w.jsonStr(infer.modelName());
        w.str(",\"choices\":[{\"index\":0,\"text\":");
        w.jsonStr(text);
        w.str(",\"finish_reason\":");
        w.jsonStr(res.finish_reason);
        w.str("}]");
    }
    w.str(",\"usage\":{\"prompt_tokens\":");
    w.dec(res.prompt_tokens);
    w.str(",\"completion_tokens\":");
    w.dec(res.completion_tokens);
    w.str(",\"total_tokens\":");
    w.dec(res.prompt_tokens + res.completion_tokens);
    w.str("}");
    if (params.return_token_ids) {
        w.str(",\"token_ids\":[");
        for (gen_ids_buf[0..res.completion_tokens], 0..) |tid, i| {
            if (i > 0) w.byte(',');
            w.dec(tid);
        }
        w.byte(']');
    }
    w.str("}\n");
    sendSimple(200, "application/json", w.written());
}

fn dispatchRequest(req: http.Request) void {
    if (std.mem.eql(u8, req.path, "/health")) {
        if (req.method != .get) {
            sendError(405, "GET required", "invalid_request_error");
        } else {
            handleHealth();
        }
    } else if (std.mem.eql(u8, req.path, "/metrics")) {
        if (req.method != .get) {
            sendError(405, "GET required", "invalid_request_error");
        } else {
            handleMetrics();
        }
    } else if (std.mem.eql(u8, req.path, "/v1/completions")) {
        if (req.method != .post) {
            sendError(405, "POST required", "invalid_request_error");
        } else {
            handleInferRequest(req.body, false);
        }
    } else if (std.mem.eql(u8, req.path, "/v1/chat/completions")) {
        if (req.method != .post) {
            sendError(405, "POST required", "invalid_request_error");
        } else {
            handleInferRequest(req.body, true);
        }
    } else {
        sendError(404, "not found", "invalid_request_error");
    }
}

fn finishConnection() void {
    stack.tcp.consumeRx(stack.tcp.rx_len);
    stack.tcpClose(clock.uptimeUs());
    _ = waitUnacked(2_000_000);
    // Give peer up to 200 ms to send FIN+ACK, else return cleanly to LISTEN for next client.
    const t_end = clock.uptimeUs() + 200_000;
    while (stack.tcp.state != .listen and clock.uptimeUs() < t_end) {
        drainRx();
        if (stack.tcp.state == .listen) break;
        sleepForNet(20_000);
    }
    if (stack.tcp.state != .listen) stack.tcp.reset();
}

fn announceReady() void {
    var ip_s: [16]u8 = undefined;
    var mask_s: [16]u8 = undefined;
    var gw_s: [16]u8 = undefined;
    const ip_txt = net.formatIp(stack.ip, &ip_s);
    serial.write("net: ip ");
    serial.write(ip_txt);
    serial.write(" mask ");
    serial.write(net.formatIp(stack.mask, &mask_s));
    serial.write(" gw ");
    serial.write(net.formatIp(stack.gw, &gw_s));
    serial.write("\n");

    serial.write("nixless ready model=");
    serial.write(infer.modelName());
    serial.write(" arch=qwen3 quant=Q8_0 ip=");
    serial.write(ip_txt);
    serial.write(" port=");
    serial.dec(net.LISTEN_PORT);
    serial.write("\n");
}

/// Start VirtIO network + DHCP + HTTP/1.1 API server. Returns false if no NIC is present.
pub fn runIfNicPresent(cmdline: []const u8) bool {
    if (!virtio_net.init()) return false;

    const static_cfg = net.parseCmdlineStatic(cmdline);
    stack = net.Stack.init(virtio_net.mac_addr, txBridge, 0, static_cfg);
    var announced = false;
    if (stack.hasIp()) {
        announceReady();
        announced = true;
    } else {
        stack.dhcpStart(clock.uptimeUs());
    }

    while (true) {
        drainRx();

        if (!announced and stack.hasIp()) {
            announceReady();
            announced = true;
        }

        if (stack.tcp.state == .established or stack.tcp.state == .close_wait) {
            if (stack.tcp.rx_len > 0) {
                switch (http.parseRequest(stack.tcp.rxData())) {
                    .ready => |req| {
                        dispatchRequest(req);
                        finishConnection();
                    },
                    .err => |code| {
                        const msg = switch (code) {
                            411 => "Content-Length required (chunked requests unsupported)",
                            413 => "request exceeds 64 KiB limit",
                            else => "malformed HTTP request",
                        };
                        sendError(code, msg, "invalid_request_error");
                        finishConnection();
                    },
                    .incomplete => {
                        if (stack.tcp.peer_fin) {
                            sendError(400, "incomplete HTTP request", "invalid_request_error");
                            finishConnection();
                        }
                    },
                }
            } else if (stack.tcp.state == .close_wait) {
                finishConnection();
            }
        }

        const next_us = stack.onTick(clock.uptimeUs());
        if (virtio_net.hasRx()) continue;
        sleepForNet(next_us);
    }
}
