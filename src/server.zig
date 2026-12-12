//! Kernel M4a + M4b multi-connection network & OpenAI HTTP/1.1 + SSE server (PRD sections 8 & 12).
//! Supports up to 16 concurrent TCP connections, HTTP/1.1 keep-alive, RFC 6298 RTT/RTO,
//! zero-window probing, immediate /health & /metrics during active inference, FIFO inference
//! queueing, mid-stream disconnect abort, optional static Bearer auth, and zero-tick HLT idle.
const std = @import("std");
const clock = @import("clock.zig");
const http = @import("http.zig");
const infer = @import("infer.zig");
const lapic = @import("lapic.zig");
const model = @import("model.zig");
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
var logprobs_buf: [infer.MAX_LP_STEPS]infer.LogprobStep = undefined;
var resp_body_buf: [49152]u8 = undefined;
var resp_wire_buf: [51200]u8 = undefined;
// Dedicated buffers for reentrant pumpNetwork() (/health, /metrics, immediate errors)
// so enqueueReliable() never aliases resp_body_buf/resp_wire_buf under TX backpressure.
var imm_body_buf: [4096]u8 = undefined;
var imm_wire_buf: [4608]u8 = undefined;
var sse_data_buf: [1024]u8 = undefined;
var sse_chunk_buf: [1200]u8 = undefined;

var req_seq: u64 = 0;
pub var request_errors_total: u64 = 0;
var bearer_token_buf: [128]u8 = undefined;
var bearer_token_len: usize = 0;

const QueueItem = struct {
    slot: usize,
    gen: u64,
    is_chat: bool,
    close: bool,
    req_total_len: usize,
    body_off: usize,
    body_len: usize,
};

var infer_queue: [net.MAX_CONNS]QueueItem = undefined;
var q_head: usize = 0;
var q_tail: usize = 0;
var q_count: usize = 0;
var slot_queued_gen: [net.MAX_CONNS]u64 = [_]u64{0} ** net.MAX_CONNS;
var active_infer_slot: ?usize = null;
var active_infer_gen: u64 = 0;

fn txBridge(_: usize, frame: []const u8) bool {
    return virtio_net.sendTx(frame);
}

fn slotBusy(slot: usize) bool {
    const g = stack.conns[slot].generation;
    if (g != 0 and slot_queued_gen[slot] == g) return true;
    if (active_infer_slot) |a| {
        if (a == slot and active_infer_gen == g) return true;
    }
    return false;
}

fn connMatches(slot: usize, gen: u64) bool {
    const c = &stack.conns[slot];
    return c.generation == gen and c.isAliveForApp();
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

fn parseBearerToken(cmdline: []const u8) void {
    var it = std.mem.tokenizeScalar(u8, cmdline, ' ');
    while (it.next()) |tok| {
        if (std.mem.startsWith(u8, tok, "token=")) {
            const v = tok[6..];
            const n = @min(v.len, bearer_token_buf.len);
            @memcpy(bearer_token_buf[0..n], v[0..n]);
            bearer_token_len = n;
            return;
        }
    }
}

fn authOk(provided: []const u8) bool {
    if (bearer_token_len == 0) return true;
    const expected = bearer_token_buf[0..bearer_token_len];
    var diff: u8 = if (provided.len == expected.len) 0 else 1;
    for (expected, 0..) |eb, i| {
        const pb: u8 = if (i < provided.len) provided[i] else 0;
        diff |= pb ^ eb;
    }
    return diff == 0;
}

/// Drop queued items whose TCP connections have closed so dead jobs never 503 new requests.
fn compactInferQueue() void {
    var kept: usize = 0;
    var tmp: [net.MAX_CONNS]QueueItem = undefined;
    for (0..q_count) |i| {
        const item = infer_queue[(q_head + i) % net.MAX_CONNS];
        if (connMatches(item.slot, item.gen)) {
            tmp[kept] = item;
            kept += 1;
        } else if (slot_queued_gen[item.slot] == item.gen) {
            slot_queued_gen[item.slot] = 0;
        }
    }
    for (0..kept) |i| infer_queue[i] = tmp[i];
    q_head = 0;
    q_tail = kept % net.MAX_CONNS;
    q_count = kept;
}

/// Enqueue `data` on `(slot, gen)`, pumping RX/timers if TX buffer is temporarily full.
fn enqueueReliable(slot: usize, gen: u64, data: []const u8) bool {
    var off: usize = 0;
    const deadline = clock.uptimeUs() + 15_000_000;
    while (off < data.len) {
        if (!connMatches(slot, gen)) return false;
        const c = &stack.conns[slot];
        const avail = c.txAvail();
        if (avail > 0) {
            const take = @min(data.len - off, avail);
            if (!stack.tcpEnqueue(slot, data[off .. off + take], clock.uptimeUs())) return false;
            off += take;
            continue;
        }
        pumpNetwork();
        if (!connMatches(slot, gen)) return false;
        const now = clock.uptimeUs();
        if (now >= deadline) return false;
        if (stack.conns[slot].txAvail() == 0) {
            sleepForNet(@min(20_000, deadline - now));
        }
    }
    return true;
}

fn sendSimple(slot: usize, gen: u64, code: u16, content_type: []const u8, body: []const u8, keep_alive: bool) bool {
    const wire = http.formatHttpResponse(&resp_wire_buf, code, content_type, body, keep_alive);
    if (!enqueueReliable(slot, gen, wire)) {
        if (connMatches(slot, gen)) stack.tcpAbort(slot);
        return false;
    }
    return true;
}

fn sendError(slot: usize, gen: u64, code: u16, msg: []const u8, err_type: []const u8, keep_alive: bool) void {
    request_errors_total += 1;
    const body = http.formatErrorBody(&resp_body_buf, msg, err_type);
    _ = sendSimple(slot, gen, code, "application/json", body, keep_alive);
}

fn sendErrorImmediate(slot: usize, code: u16, msg: []const u8, err_type: []const u8, keep_alive: bool) void {
    request_errors_total += 1;
    const body = http.formatErrorBody(&imm_body_buf, msg, err_type);
    const wire = http.formatHttpResponse(&imm_wire_buf, code, "application/json", body, keep_alive);
    _ = stack.tcpEnqueue(slot, wire, clock.uptimeUs());
}

fn buildHealthBody() []const u8 {
    var w = http.BufWriter.init(&imm_body_buf);
    w.str("{\"status\":\"ok\",\"model\":");
    w.jsonStr(infer.modelName());
    w.str(",\"arch\":");
    w.jsonStr(infer.archName());
    w.str(",\"quant\":");
    w.jsonStr(infer.quantName());
    w.str(",\"model_source\":");
    w.jsonStr(model.source_name);
    w.str(",\"ctx\":");
    w.dec(infer.active_ctx);
    w.str(",\"model_bytes\":");
    w.dec(infer.model_bytes);
    w.str(",\"boot_path\":");
    w.jsonStr(infer.boot_path);
    w.str(",\"simd\":");
    w.jsonStr(infer.simdName(infer.active_simd));
    w.str(",\"cores\":");
    w.dec(smp.activeCores());
    w.str(",\"online_cores\":");
    w.dec(smp.coreCount());
    w.str(",\"boot_ms\":");
    w.dec(infer.ready_ms);
    w.str(",\"mem_bw_mb_s\":");
    w.dec(smp.mem_bw_mb_s);
    w.str(",\"wake_us\":");
    w.dec(smp.last_wake_us);
    w.str(",\"uptime_ms\":");
    w.dec(clock.uptimeUs() / 1000);
    w.str("}\n");
    return w.written();
}

fn buildMetricsBody() []const u8 {
    const mem_used = pmm.totalBytes() -| pmm.freeBytes();
    var w = http.BufWriter.init(&imm_body_buf);
    w.str("# HELP nixless_info Static build and SIMD configuration\n");
    w.str("nixless_info{simd=\"");
    w.str(infer.simdName(infer.active_simd));
    w.str("\",boot_path=\"");
    w.str(infer.boot_path);
    w.str("\"} 1\nnixless_requests_total ");
    w.dec(infer.requests_total);
    w.str("\nnixless_request_errors_total ");
    w.dec(request_errors_total);
    w.str("\nnixless_prompt_tokens_total ");
    w.dec(infer.prompt_tokens_total);
    w.str("\nnixless_generated_tokens_total ");
    w.dec(infer.generated_tokens_total);
    w.str("\nnixless_last_prefill_tok_s ");
    w.tenths(infer.last_prefill_x10);
    w.str("\nnixless_last_decode_tok_s ");
    w.tenths(infer.last_decode_x10);
    w.str("\nnixless_last_prefill_us ");
    w.dec(infer.last_prefill_us);
    w.str("\nnixless_last_decode_us ");
    w.dec(infer.last_decode_us);
    w.str("\nnixless_cores ");
    w.dec(smp.activeCores());
    w.str("\nnixless_online_cores ");
    w.dec(smp.coreCount());
    w.str("\nnixless_kv_tokens_used ");
    w.dec(infer.kvTokensUsed());
    w.str("\nnixless_memory_used_bytes ");
    w.dec(mem_used);
    w.str("\nnixless_memory_free_bytes ");
    w.dec(pmm.freeBytes());
    w.str("\nnixless_net_rx_bytes ");
    w.dec(virtio_net.rx_bytes);
    w.str("\nnixless_net_tx_bytes ");
    w.dec(virtio_net.tx_bytes);
    w.str("\nnixless_active_connections ");
    w.dec(stack.activeConnCount());
    w.str("\nnixless_queued_requests ");
    w.dec(q_count);
    w.str("\nnixless_tcp_accepts_total ");
    w.dec(stack.tcp_accepts);
    w.str("\nnixless_tcp_retransmits_total ");
    w.dec(stack.tcp_retransmits);
    w.str("\nnixless_tcp_rst_sent_total ");
    w.dec(stack.tcp_rst_sent);
    w.str("\nnixless_tcp_zwp_sent_total ");
    w.dec(stack.tcp_zwp_sent);
    w.str("\nnixless_tcp_ooo_buffered_total ");
    w.dec(stack.tcp_ooo_buffered);
    w.str("\nnixless_boot_ms ");
    w.dec(infer.ready_ms);
    w.str("\nnixless_model_load_ms ");
    w.dec(infer.model_load_ms);
    w.str("\nnixless_mem_bw_mb_s ");
    w.dec(smp.mem_bw_mb_s);
    w.str("\nnixless_wake_latency_us ");
    w.dec(smp.last_wake_us);
    w.str("\nnixless_uptime_ms ");
    w.dec(clock.uptimeUs() / 1000);
    w.str("\n");
    return w.written();
}

/// Service all non-inference HTTP endpoints & queue incoming inference calls across all 16 sockets.
/// Safe to invoke both from the main idle loop and between every token inside `infer.generate()`.
fn pumpNetwork() void {
    drainRx();
    const now = clock.uptimeUs();
    if (q_count > 0) compactInferQueue();

    for (0..net.MAX_CONNS) |slot| {
        const c = &stack.conns[slot];
        if (!c.isAliveForApp()) {
            if (slot_queued_gen[slot] == c.generation) slot_queued_gen[slot] = 0;
            continue;
        }
        if (slotBusy(slot)) continue;

        if (c.rx_len > 0) {
            switch (http.parseRequest(c.rxData())) {
                .ready => |req| {
                    const keep_alive = !req.close;
                    if (std.mem.eql(u8, req.path, "/health")) {
                        const body = buildHealthBody();
                        const wire = if (req.method == .get)
                            http.formatHttpResponse(&imm_wire_buf, 200, "application/json", body, keep_alive)
                        else blk: {
                            request_errors_total += 1;
                            const eb = http.formatErrorBody(&imm_body_buf, "GET required", "invalid_request_error");
                            break :blk http.formatHttpResponse(&imm_wire_buf, 405, "application/json", eb, keep_alive);
                        };
                        if (c.txAvail() >= wire.len) {
                            _ = stack.tcpEnqueue(slot, wire, now);
                            stack.tcpConsumeRx(slot, req.total_len);
                            if (!keep_alive) stack.tcpClose(slot, now);
                        }
                    } else if (std.mem.eql(u8, req.path, "/metrics")) {
                        const body = buildMetricsBody();
                        const wire = if (req.method == .get)
                            http.formatHttpResponse(&imm_wire_buf, 200, "text/plain; version=0.0.4", body, keep_alive)
                        else blk: {
                            request_errors_total += 1;
                            const eb = http.formatErrorBody(&imm_body_buf, "GET required", "invalid_request_error");
                            break :blk http.formatHttpResponse(&imm_wire_buf, 405, "application/json", eb, keep_alive);
                        };
                        if (c.txAvail() >= wire.len) {
                            _ = stack.tcpEnqueue(slot, wire, now);
                            stack.tcpConsumeRx(slot, req.total_len);
                            if (!keep_alive) stack.tcpClose(slot, now);
                        }
                    } else if (std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/v1/chat/completions")) {
                        if (req.method != .post) {
                            if (c.txAvail() >= 512) {
                                sendErrorImmediate(slot, 405, "POST required", "invalid_request_error", keep_alive);
                                stack.tcpConsumeRx(slot, req.total_len);
                                if (!keep_alive) stack.tcpClose(slot, now);
                            }
                        } else if (!authOk(req.auth_token)) {
                            if (c.txAvail() >= 512) {
                                sendErrorImmediate(slot, 401, "invalid or missing bearer token", "authentication_error", false);
                                stack.tcpConsumeRx(slot, req.total_len);
                                stack.tcpClose(slot, now);
                            }
                        } else if (q_count >= net.MAX_CONNS) {
                            if (c.txAvail() >= 512) {
                                sendErrorImmediate(slot, 503, "inference queue full", "service_unavailable", false);
                                stack.tcpConsumeRx(slot, req.total_len);
                                stack.tcpClose(slot, now);
                            }
                        } else {
                            const base_addr = @intFromPtr(c.rxData().ptr);
                            const body_addr = @intFromPtr(req.body.ptr);
                            if (body_addr < base_addr or body_addr - base_addr > c.rx_len) {
                                sendErrorImmediate(slot, 400, "malformed request", "invalid_request_error", false);
                                stack.tcpConsumeRx(slot, c.rx_len);
                                stack.tcpClose(slot, now);
                                continue;
                            }
                            infer_queue[q_tail] = .{
                                .slot = slot,
                                .gen = c.generation,
                                .is_chat = std.mem.eql(u8, req.path, "/v1/chat/completions"),
                                .close = req.close,
                                .req_total_len = req.total_len,
                                .body_off = body_addr - base_addr,
                                .body_len = req.body.len,
                            };
                            q_tail = (q_tail + 1) % net.MAX_CONNS;
                            q_count += 1;
                            slot_queued_gen[slot] = c.generation;
                        }
                    } else {
                        if (c.txAvail() >= 512) {
                            sendErrorImmediate(slot, 404, "not found", "invalid_request_error", keep_alive);
                            stack.tcpConsumeRx(slot, req.total_len);
                            if (!keep_alive) stack.tcpClose(slot, now);
                        }
                    }
                },
                .err => |code| {
                    if (c.txAvail() >= 512) {
                        const msg = switch (code) {
                            411 => "Content-Length required (chunked requests unsupported)",
                            413 => "request exceeds 64 KiB limit",
                            else => "malformed HTTP request",
                        };
                        sendErrorImmediate(slot, code, msg, "invalid_request_error", false);
                        stack.tcpConsumeRx(slot, c.rx_len);
                        stack.tcpClose(slot, now);
                    }
                },
                .incomplete => {
                    if (c.peer_fin and c.txAvail() >= 512) {
                        sendErrorImmediate(slot, 400, "incomplete HTTP request", "invalid_request_error", false);
                        stack.tcpConsumeRx(slot, c.rx_len);
                        stack.tcpClose(slot, now);
                    }
                },
            }
        } else if (c.state == .close_wait) {
            stack.tcpClose(slot, now);
        }
    }

    _ = stack.onTick(clock.uptimeUs());
}

const InferCbCtx = struct {
    slot: usize,
    gen: u64,
    is_chat: bool,
    is_stream: bool,
    req_id: u64,
    created: u64,
};

fn inferPollCallback(ctx_ptr: usize) bool {
    const ic: *const InferCbCtx = @ptrFromInt(ctx_ptr);
    pumpNetwork();
    if (!connMatches(ic.slot, ic.gen)) return false;
    // For streaming requests, peer FIN means client closed mid-stream -> abort immediately.
    if (ic.is_stream and stack.conns[ic.slot].peer_fin) return false;
    return true;
}

fn sseTokenCallback(ctx_ptr: usize, _: u32, piece: []const u8) bool {
    const ic: *const InferCbCtx = @ptrFromInt(ctx_ptr);
    if (!connMatches(ic.slot, ic.gen) or stack.conns[ic.slot].peer_fin) return false;

    var dw = http.BufWriter.init(&sse_data_buf);
    if (ic.is_chat) {
        dw.str("data: {\"id\":\"chatcmpl-");
        dw.dec(ic.req_id);
        dw.str("\",\"object\":\"chat.completion.chunk\",\"created\":");
        dw.dec(ic.created);
        dw.str(",\"model\":");
        dw.jsonStr(infer.modelName());
        dw.str(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
        dw.jsonStr(piece);
        dw.str("},\"finish_reason\":null}]}\n\n");
    } else {
        dw.str("data: {\"id\":\"cmpl-");
        dw.dec(ic.req_id);
        dw.str("\",\"object\":\"text_completion\",\"created\":");
        dw.dec(ic.created);
        dw.str(",\"model\":");
        dw.jsonStr(infer.modelName());
        dw.str(",\"choices\":[{\"index\":0,\"text\":");
        dw.jsonStr(piece);
        dw.str(",\"finish_reason\":null}]}\n\n");
    }
    if (dw.overflow) return false;
    const chunk = http.formatChunk(&sse_chunk_buf, dw.written());
    return enqueueReliable(ic.slot, ic.gen, chunk);
}

fn handleQueuedInfer(item: QueueItem) void {
    if (slot_queued_gen[item.slot] == item.gen) slot_queued_gen[item.slot] = 0;
    if (!connMatches(item.slot, item.gen)) return;

    const c = &stack.conns[item.slot];
    if (item.body_off > c.rx_len or item.body_len > c.rx_len - item.body_off or item.req_total_len > c.rx_len) {
        sendError(item.slot, item.gen, 400, "malformed request", "invalid_request_error", false);
        stack.tcpConsumeRx(item.slot, c.rx_len);
        stack.tcpClose(item.slot, clock.uptimeUs());
        return;
    }

    var params: http.ApiParams = .{};
    const body = c.rxData()[item.body_off .. item.body_off + item.body_len];
    const parsed_ok = if (item.is_chat)
        http.parseChatBodyEx(body, &prompt_buf, &params, infer.chatFormat())
    else
        http.parseCompletionsBody(body, &prompt_buf, &params);
    // Consume the HTTP request bytes right after copying/parsing prompt so rx_buf is clean for keep-alive.
    stack.tcpConsumeRx(item.slot, item.req_total_len);

    const keep_alive = !item.close;
    if (!infer.engine_ready or !infer.have_tok) {
        sendError(item.slot, item.gen, 503, "model or tokenizer not loaded", "service_unavailable", keep_alive);
        if (!keep_alive and connMatches(item.slot, item.gen)) stack.tcpClose(item.slot, clock.uptimeUs());
        return;
    }
    if (!parsed_ok) {
        sendError(item.slot, item.gen, 400, "invalid JSON request body", "invalid_request_error", keep_alive);
        if (!keep_alive and connMatches(item.slot, item.gen)) stack.tcpClose(item.slot, clock.uptimeUs());
        return;
    }

    active_infer_slot = item.slot;
    active_infer_gen = item.gen;
    defer active_infer_slot = null;

    req_seq += 1;
    const req_id = req_seq;
    const created = clock.unixNow();
    const prompt = prompt_buf[0..params.prompt_len];
    var cb_ctx: InferCbCtx = .{
        .slot = item.slot,
        .gen = item.gen,
        .is_chat = item.is_chat,
        .is_stream = params.stream,
        .req_id = req_id,
        .created = created,
    };

    if (params.stream) {
        const hdrs = if (keep_alive) http.SSE_HEADERS_KEEPALIVE else http.SSE_HEADERS_CLOSE;
        if (!enqueueReliable(item.slot, item.gen, hdrs)) {
            if (connMatches(item.slot, item.gen)) stack.tcpAbort(item.slot);
            return;
        }
        const res = infer.generate(prompt, &params, &gen_text_buf, &gen_ids_buf, null, sseTokenCallback, inferPollCallback, @intFromPtr(&cb_ctx)) catch |e| {
            request_errors_total += 1;
            var ew = http.BufWriter.init(&sse_data_buf);
            ew.str("data: {\"error\":{\"message\":");
            ew.jsonStr(if (e == error.PromptTooLong) "prompt exceeds context window" else "generation error");
            ew.str("}}\n\ndata: [DONE]\n\n");
            const ok1 = !ew.overflow and enqueueReliable(item.slot, item.gen, http.formatChunk(&sse_chunk_buf, ew.written()));
            const ok2 = ok1 and enqueueReliable(item.slot, item.gen, "0\r\n\r\n");
            if (connMatches(item.slot, item.gen)) {
                if (!ok2) stack.tcpAbort(item.slot) else if (!keep_alive) stack.tcpClose(item.slot, clock.uptimeUs());
            }
            return;
        };
        if (res.aborted) {
            if (connMatches(item.slot, item.gen)) stack.tcpAbort(item.slot);
            return;
        }

        var dw = http.BufWriter.init(&sse_data_buf);
        if (item.is_chat) {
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
        const ok_end = !dw.overflow and
            enqueueReliable(item.slot, item.gen, http.formatChunk(&sse_chunk_buf, dw.written())) and
            enqueueReliable(item.slot, item.gen, "0\r\n\r\n");
        if (connMatches(item.slot, item.gen)) {
            if (!ok_end) stack.tcpAbort(item.slot) else if (!keep_alive) stack.tcpClose(item.slot, clock.uptimeUs());
        }
        return;
    }

    const lp_slice: ?[]infer.LogprobStep = if (params.logprobs_top > 0) &logprobs_buf else null;
    const res = infer.generate(prompt, &params, &gen_text_buf, &gen_ids_buf, lp_slice, null, inferPollCallback, @intFromPtr(&cb_ctx)) catch |e| switch (e) {
        error.PromptTooLong => {
            sendError(item.slot, item.gen, 413, "prompt longer than context window", "invalid_request_error", keep_alive);
            if (!keep_alive and connMatches(item.slot, item.gen)) stack.tcpClose(item.slot, clock.uptimeUs());
            return;
        },
        error.NotReady => {
            sendError(item.slot, item.gen, 503, "engine not ready", "service_unavailable", keep_alive);
            if (!keep_alive and connMatches(item.slot, item.gen)) stack.tcpClose(item.slot, clock.uptimeUs());
            return;
        },
        error.BadPrompt => {
            sendError(item.slot, item.gen, 400, "empty or invalid prompt", "invalid_request_error", keep_alive);
            if (!keep_alive and connMatches(item.slot, item.gen)) stack.tcpClose(item.slot, clock.uptimeUs());
            return;
        },
    };
    if (res.aborted) return;

    const text = gen_text_buf[0..res.text_len];
    var w = http.BufWriter.init(&resp_body_buf);
    if (item.is_chat) {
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
    if (params.logprobs_top > 0 and res.logprobs_steps > 0) {
        w.str(",\"logprobs_top\":[");
        for (logprobs_buf[0..res.logprobs_steps], 0..) |step_lp, si| {
            if (si > 0) w.byte(',');
            w.byte('[');
            for (0..step_lp.count) |ki| {
                if (ki > 0) w.byte(',');
                w.str("{\"id\":");
                w.dec(step_lp.ids[ki]);
                w.str(",\"logprob\":");
                w.fixed4(step_lp.lp_x10000[ki]);
                w.byte('}');
            }
            w.byte(']');
        }
        w.byte(']');
    }
    w.str("}\n");

    if (w.overflow) {
        sendError(item.slot, item.gen, 500, "response exceeds buffer size", "server_error", false);
        if (connMatches(item.slot, item.gen)) stack.tcpClose(item.slot, clock.uptimeUs());
        return;
    }
    if (sendSimple(item.slot, item.gen, 200, "application/json", w.written(), keep_alive)) {
        if (!keep_alive and connMatches(item.slot, item.gen)) {
            stack.tcpClose(item.slot, clock.uptimeUs());
        }
    }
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
    serial.write(" (16 conns, RFC 6298 RTO, keep-alive)\n");

    serial.write("nixless ready model=");
    serial.write(infer.modelName());
    serial.write(" arch=");
    serial.write(infer.archName());
    serial.write(" quant=");
    serial.write(infer.quantName());
    serial.write(" ip=");
    serial.write(ip_txt);
    serial.write(" port=");
    serial.dec(net.LISTEN_PORT);
    serial.write("\n");
}

/// Start VirtIO network + DHCP + 16-connection HTTP/1.1 API server. Returns false if no NIC is present.
pub fn runIfNicPresent(cmdline: []const u8) bool {
    if (!virtio_net.init()) return false;

    const frames = (net.ARENA_BYTES + pmm.FRAME - 1) / pmm.FRAME;
    const arena_pa = pmm.allocContigAny(frames) orelse model.fatal("E_OOM", "cannot allocate 2 MiB network buffer arena");
    const arena = @as([*]u8, @ptrFromInt(arena_pa))[0 .. frames * pmm.FRAME];

    parseBearerToken(cmdline);
    const static_cfg = net.parseCmdlineStatic(cmdline);
    stack = net.Stack.init(virtio_net.mac_addr, txBridge, 0, static_cfg, arena);
    var announced = false;
    if (stack.hasIp()) {
        announceReady();
        announced = true;
    } else {
        stack.dhcpStart(clock.uptimeUs());
    }

    while (true) {
        pumpNetwork();

        if (!announced and stack.hasIp()) {
            announceReady();
            announced = true;
        }

        if (q_count > 0) {
            const item = infer_queue[q_head];
            q_head = (q_head + 1) % net.MAX_CONNS;
            q_count -= 1;
            handleQueuedInfer(item);
            continue;
        }

        const next_us = stack.onTick(clock.uptimeUs());
        if (virtio_net.hasRx() or q_count > 0) continue;
        sleepForNet(next_us);
    }
}
