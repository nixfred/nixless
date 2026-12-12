//! Multi-architecture model hyperparameters and tensor inventory (PRD sections 9 & M7).
//! Validates `qwen3`, `qwen2`, and `llama` (Llama 3.x / SmolLM2) GGUF files with F32 norms/biases
//! and mixed F16 / Q8_0 / Q4_K / Q6_K weight matrices before the engine touches a single pointer.
//! Every mismatch returns a `Problem` with a stable FATAL code naming the exact key or tensor.
const std = @import("std");
const abi = @import("engine_abi.zig");
const gguf = @import("gguf.zig");
const serial = @import("serial.zig");

pub const MAX_LAYERS = abi.MAX_LAYERS;
const F32 = 0;

pub const Config = struct {
    arch: abi.ArchKind,
    n_layer: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_ctx_train: u32,
    vocab: u32,
    rope_base: f32,
    eps: f32,
    /// Output head shares token_embd (no output.weight in the file).
    tied: bool,
    /// NeoX half-split RoPE (qwen2/qwen3) vs interleaved pairs (llama).
    rope_neox: bool,
    /// Per-head Q/K RMSNorm (qwen3).
    has_qk_norm: bool,
    /// Q/K/V projection biases (qwen2; optional on llama).
    has_qkv_bias: bool,
    /// Primary weight matrix quant type (for ready line / /health reporting).
    primary_quant: u32,

    pub fn attnWidth(c: Config) u32 {
        return c.n_head * c.head_dim;
    }
    pub fn kvWidth(c: Config) u32 {
        return c.n_kv * c.head_dim;
    }
    pub fn archName(c: Config) []const u8 {
        return switch (c.arch) {
            .qwen3 => "qwen3",
            .qwen2 => "qwen2",
            .llama => "llama",
        };
    }
};

pub const Layer = struct {
    attn_norm: *const gguf.Tensor,
    wq: *const gguf.Tensor,
    wk: *const gguf.Tensor,
    wv: *const gguf.Tensor,
    bq: ?*const gguf.Tensor = null,
    bk: ?*const gguf.Tensor = null,
    bv: ?*const gguf.Tensor = null,
    q_norm: ?*const gguf.Tensor = null,
    k_norm: ?*const gguf.Tensor = null,
    wo: *const gguf.Tensor,
    ffn_norm: *const gguf.Tensor,
    w_gate: *const gguf.Tensor,
    w_up: *const gguf.Tensor,
    w_down: *const gguf.Tensor,
};

pub const Weights = struct {
    cfg: Config,
    tok_embd: *const gguf.Tensor,
    out_norm: *const gguf.Tensor,
    /// Output projection: output.weight, or token_embd when tied.
    out: *const gguf.Tensor,
    /// Optional Llama 3.1/3.2 per-pair RoPE frequency scaling tensor (`rope_freqs.weight`).
    rope_freqs: ?*const gguf.Tensor = null,
    layers: [MAX_LAYERS]Layer,
    /// Total bytes of every tensor in the file.
    weight_bytes: u64,
};

/// Why a model was refused. `code` is the stable FATAL code; `subject` is the
/// key or tensor name; `what` says what is wrong.
pub const Problem = struct {
    code: []const u8 = "",
    subject: []const u8 = "",
    what: []const u8 = "",
    buf: [160]u8 = undefined,
    name: [64]u8 = undefined,

    fn set(p: *Problem, code: []const u8, subject: []const u8, what: []const u8) error{Invalid} {
        p.code = code;
        const n = @min(subject.len, p.name.len);
        @memcpy(p.name[0..n], subject[0..n]);
        p.subject = p.name[0..n];
        p.what = what;
        return error.Invalid;
    }
    fn setFmt(p: *Problem, code: []const u8, subject: []const u8, comptime fmt: []const u8, args: anytype) error{Invalid} {
        const text = std.fmt.bufPrint(&p.buf, fmt, args) catch "(detail too long)";
        return p.set(code, subject, text);
    }
};

const MAX_EMBD = 8192;
const MAX_FF = 32768;
const MAX_HEAD = 128;
const MAX_HEAD_DIM = 256;
const MAX_VOCAB = 1 << 20;

fn keyName(buf: []u8, prefix: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}.{s}", .{ prefix, suffix }) catch unreachable;
}

fn keyReq(m: *const gguf.Model, p: *Problem, prefix: []const u8, suffix: []const u8) error{Invalid}!u32 {
    var kb: [64]u8 = undefined;
    const full = keyName(&kb, prefix, suffix);
    const v = m.findUint(full) orelse return p.set("E_MODEL_KEY", full, "missing or not an unsigned integer");
    if (v == 0 or v > std.math.maxInt(u32)) return p.set("E_MODEL_KEY", full, "out of range");
    return @intCast(v);
}

fn keyOpt(m: *const gguf.Model, p: *Problem, prefix: []const u8, suffix: []const u8, default_val: u32) error{Invalid}!u32 {
    var kb: [64]u8 = undefined;
    const full = keyName(&kb, prefix, suffix);
    if (m.find(full) == null) return default_val;
    const v = m.findUint(full) orelse return p.set("E_MODEL_KEY", full, "not an unsigned integer");
    if (v == 0 or v > std.math.maxInt(u32)) return p.set("E_MODEL_KEY", full, "out of range");
    return @intCast(v);
}

fn keyFloatOpt(m: *const gguf.Model, p: *Problem, prefix: []const u8, suffix: []const u8, default_opt: ?f32) error{Invalid}!f32 {
    var kb: [64]u8 = undefined;
    const full = keyName(&kb, prefix, suffix);
    const v = m.find(full) orelse {
        if (default_opt) |dv| return dv;
        return p.set("E_MODEL_KEY", full, "missing");
    };
    const f: f64 = switch (v) {
        .float => |x| x,
        else => return p.set("E_MODEL_KEY", full, "not a float"),
    };
    if (!(f > 0) or f > 1e12) return p.set("E_MODEL_KEY", full, "out of range");
    return @floatCast(f);
}

fn isWeightKind(kind: u32) bool {
    return kind == 1 or kind == 8 or kind == 12 or kind == 14; // F16, Q8_0, Q4_K, Q6_K
}

fn checkDims(t: *const gguf.Tensor, p: *Problem, name: []const u8, dims: []const u64) error{Invalid}!void {
    var ok = t.n_dims == dims.len;
    if (ok) {
        for (dims, 0..) |d, i| {
            if (t.ne[i] != d) ok = false;
        }
    }
    if (!ok) {
        if (dims.len == 1) {
            return p.setFmt("E_MODEL_SHAPE", name, "{d} dims, ne0 {d}; expected 1 dim of {d}", .{ t.n_dims, t.ne[0], dims[0] });
        }
        return p.setFmt("E_MODEL_SHAPE", name, "{d} dims, ne {d} x {d}; expected {d} x {d}", .{ t.n_dims, t.ne[0], t.ne[1], dims[0], dims[1] });
    }
}

/// Find `name` and check it is an F32 vector with exact `dims`.
fn wantF32(m: *const gguf.Model, p: *Problem, name: []const u8, dims: []const u64) error{Invalid}!*const gguf.Tensor {
    const t = m.tensor(name) orelse return p.set("E_MODEL_MISSING", name, "tensor not found");
    if (t.kind != F32) {
        return p.setFmt("E_MODEL_SHAPE", name, "type {s}, expected F32", .{gguf.typeName(t.kind)});
    }
    try checkDims(t, p, name, dims);
    return t;
}

/// Find `name` and check it is a supported weight matrix (F16, Q8_0, Q4_K, Q6_K) with exact `dims`
/// and block-aligned `ne[0]`.
fn wantWeight(m: *const gguf.Model, p: *Problem, name: []const u8, dims: []const u64) error{Invalid}!*const gguf.Tensor {
    const t = m.tensor(name) orelse return p.set("E_MODEL_MISSING", name, "tensor not found");
    if (!isWeightKind(t.kind)) {
        return p.setFmt("E_MODEL_SHAPE", name, "type {s}, expected F16/Q8_0/Q4_K/Q6_K", .{gguf.typeName(t.kind)});
    }
    try checkDims(t, p, name, dims);
    const blk_align: u64 = switch (t.kind) {
        1 => 16,
        8 => 32,
        12, 14 => 256,
        else => 1,
    };
    if (t.ne[0] % blk_align != 0) {
        return p.setFmt("E_MODEL_SHAPE", name, "ne0 {d} not a multiple of {s} block size {d}", .{ t.ne[0], gguf.typeName(t.kind), blk_align });
    }
    return t;
}

fn layerName(buf: []u8, i: usize, comptime suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "blk.{d}." ++ suffix, .{i}) catch unreachable;
}

/// Read hyperparameters and tensor inventory for `qwen3`, `qwen2`, or `llama`. On failure `p` says why.
pub fn fromModel(m: *const gguf.Model, w: *Weights, p: *Problem) error{Invalid}!void {
    const arch_str = m.findString("general.architecture") orelse return p.set("E_ARCH_UNSUPPORTED", "general.architecture", "missing");
    const arch: abi.ArchKind = if (std.mem.eql(u8, arch_str, "qwen3"))
        .qwen3
    else if (std.mem.eql(u8, arch_str, "qwen2"))
        .qwen2
    else if (std.mem.eql(u8, arch_str, "llama"))
        .llama
    else
        return p.set("E_ARCH_UNSUPPORTED", arch_str, "supported architectures: qwen3, qwen2, llama");

    var c: Config = undefined;
    c.arch = arch;
    c.rope_neox = (arch == .qwen3 or arch == .qwen2);
    c.has_qk_norm = (arch == .qwen3);

    c.n_layer = try keyReq(m, p, arch_str, "block_count");
    c.n_embd = try keyReq(m, p, arch_str, "embedding_length");
    c.n_ff = try keyReq(m, p, arch_str, "feed_forward_length");
    c.n_head = try keyReq(m, p, arch_str, "attention.head_count");
    c.n_kv = try keyOpt(m, p, arch_str, "attention.head_count_kv", c.n_head);
    const default_hd = c.n_embd / c.n_head;
    if (arch == .qwen3) {
        c.head_dim = try keyReq(m, p, arch_str, "attention.key_length");
        if ((try keyReq(m, p, arch_str, "attention.value_length")) != c.head_dim)
            return p.set("E_MODEL_KEY", "qwen3.attention.value_length", "must equal key_length");
    } else {
        c.head_dim = try keyOpt(m, p, arch_str, "attention.key_length", default_hd);
        const v_len = try keyOpt(m, p, arch_str, "attention.value_length", c.head_dim);
        if (v_len != c.head_dim) return p.set("E_MODEL_KEY", arch_str, "value_length must equal key_length");
    }
    c.n_ctx_train = try keyReq(m, p, arch_str, "context_length");
    c.rope_base = try keyFloatOpt(m, p, arch_str, "rope.freq_base", if (arch == .llama) @as(f32, 10000.0) else null);
    c.eps = try keyFloatOpt(m, p, arch_str, "attention.layer_norm_rms_epsilon", null);

    // Reject partial RoPE cleanly if rope.dimension_count != head_dim
    const rope_dim = try keyOpt(m, p, arch_str, "rope.dimension_count", c.head_dim);
    if (rope_dim != c.head_dim) return p.set("E_MODEL_KEY", arch_str, "partial RoPE (dimension_count != head_dim) unsupported");

    if (c.n_layer > MAX_LAYERS) return p.set("E_MODEL_KEY", arch_str, "too many layers for this build");
    if (c.n_embd > MAX_EMBD or c.n_ff > MAX_FF or c.n_head > MAX_HEAD or c.head_dim > MAX_HEAD_DIM)
        return p.set("E_MODEL_KEY", arch_str, "a dimension is beyond this build's limits");
    if (c.n_head % c.n_kv != 0) return p.set("E_MODEL_KEY", arch_str, "head_count must be a multiple of head_count_kv");
    if (c.head_dim == 0 or c.head_dim % 2 != 0) return p.set("E_MODEL_KEY", arch_str, "head_dim must be even (rotary pairs)");
    const widths = [_]u32{ c.n_embd, c.n_ff, c.attnWidth() };
    for (widths) |x| {
        if (x % 32 != 0) return p.set("E_MODEL_KEY", arch_str, "a matrix width is not a multiple of 32");
    }

    const te = m.tensor("token_embd.weight") orelse return p.set("E_MODEL_MISSING", "token_embd.weight", "tensor not found");
    if (te.n_dims != 2 or te.ne[1] == 0 or te.ne[1] > MAX_VOCAB) return p.set("E_MODEL_SHAPE", "token_embd.weight", "not a 2-D table of sane size");
    c.vocab = @intCast(te.ne[1]);
    const tok_embd = try wantWeight(m, p, "token_embd.weight", &.{ c.n_embd, c.vocab });
    const out_norm = try wantF32(m, p, "output_norm.weight", &.{c.n_embd});

    c.tied = m.tensor("output.weight") == null;
    const out = if (c.tied) tok_embd else try wantWeight(m, p, "output.weight", &.{ c.n_embd, c.vocab });

    // Optional Llama 3.1/3.2 rope_freqs.weight
    var rope_freqs: ?*const gguf.Tensor = null;
    if (m.tensor("rope_freqs.weight") != null) {
        rope_freqs = try wantF32(m, p, "rope_freqs.weight", &.{c.head_dim / 2});
    }

    // Qwen2 has QKV biases; Llama may optionally omit them.
    c.has_qkv_bias = (arch == .qwen2) or (m.tensor("blk.0.attn_q.bias") != null);

    const aw: u64 = c.attnWidth();
    const kw: u64 = c.kvWidth();
    var nb: [48]u8 = undefined;
    var expected: usize = 2 + @as(usize, @intFromBool(!c.tied)) + @as(usize, @intFromBool(rope_freqs != null));

    for (0..c.n_layer) |i| {
        const q_norm = if (c.has_qk_norm) try wantF32(m, p, layerName(&nb, i, "attn_q_norm.weight"), &.{c.head_dim}) else null;
        const k_norm = if (c.has_qk_norm) try wantF32(m, p, layerName(&nb, i, "attn_k_norm.weight"), &.{c.head_dim}) else null;
        const bq = if (c.has_qkv_bias) try wantF32(m, p, layerName(&nb, i, "attn_q.bias"), &.{aw}) else null;
        const bk = if (c.has_qkv_bias) try wantF32(m, p, layerName(&nb, i, "attn_k.bias"), &.{kw}) else null;
        const bv = if (c.has_qkv_bias) try wantF32(m, p, layerName(&nb, i, "attn_v.bias"), &.{kw}) else null;

        w.layers[i] = .{
            .attn_norm = try wantF32(m, p, layerName(&nb, i, "attn_norm.weight"), &.{c.n_embd}),
            .wq = try wantWeight(m, p, layerName(&nb, i, "attn_q.weight"), &.{ c.n_embd, aw }),
            .wk = try wantWeight(m, p, layerName(&nb, i, "attn_k.weight"), &.{ c.n_embd, kw }),
            .wv = try wantWeight(m, p, layerName(&nb, i, "attn_v.weight"), &.{ c.n_embd, kw }),
            .bq = bq,
            .bk = bk,
            .bv = bv,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .wo = try wantWeight(m, p, layerName(&nb, i, "attn_output.weight"), &.{ aw, c.n_embd }),
            .ffn_norm = try wantF32(m, p, layerName(&nb, i, "ffn_norm.weight"), &.{c.n_embd}),
            .w_gate = try wantWeight(m, p, layerName(&nb, i, "ffn_gate.weight"), &.{ c.n_embd, c.n_ff }),
            .w_up = try wantWeight(m, p, layerName(&nb, i, "ffn_up.weight"), &.{ c.n_embd, c.n_ff }),
            .w_down = try wantWeight(m, p, layerName(&nb, i, "ffn_down.weight"), &.{ c.n_ff, c.n_embd }),
        };
        expected += 9 + (if (c.has_qk_norm) @as(usize, 2) else 0) + (if (c.has_qkv_bias) @as(usize, 3) else 0);
    }

    if (m.tensor_count != expected) {
        return p.setFmt("E_MODEL_SHAPE", "tensors", "file has {d}, expected {d} for {s} ({d} layers)", .{ m.tensor_count, expected, arch_str, c.n_layer });
    }

    c.primary_quant = w.layers[0].wq.kind;
    var total: u64 = 0;
    for (m.tensors[0..m.tensor_count]) |t| total +|= t.nbytes;
    w.cfg = c;
    w.tok_embd = tok_embd;
    w.out_norm = out_norm;
    w.out = out;
    w.rope_freqs = rope_freqs;
    w.weight_bytes = total;
}

/// One-line summary and key sizes.
pub fn print(w: *const Weights) void {
    const c = w.cfg;
    const nm = c.archName();
    serial.write(nm);
    serial.write(": ");
    serial.dec(c.n_layer);
    serial.write(" layers, d ");
    serial.dec(c.n_embd);
    serial.write(", ff ");
    serial.dec(c.n_ff);
    serial.write(", heads ");
    serial.dec(c.n_head);
    serial.write("/");
    serial.dec(c.n_kv);
    serial.write(" kv x ");
    serial.dec(c.head_dim);
    serial.write(", vocab ");
    serial.dec(c.vocab);
    serial.write(", ctx ");
    serial.dec(c.n_ctx_train);
    serial.write(", rope base ");
    serial.dec(@intFromFloat(c.rope_base));
    serial.write(", ");
    serial.write(gguf.typeName(c.primary_quant));
    serial.write(if (c.tied) ", tied head" else ", own head");
    if (c.has_qkv_bias) serial.write(", qkv-bias");
    if (c.has_qk_norm) serial.write(", qk-norm");
    if (w.rope_freqs != null) serial.write(", rope-freqs");
    serial.write("\n");
    serial.write(nm);
    serial.write(": weights ");
    serial.dec(w.weight_bytes >> 20);
    serial.write(" MiB, KV cache (f16) ");
    serial.dec(2 * 2 * @as(u64, c.n_layer) * c.kvWidth() >> 10);
    serial.write(" KiB per token\n");
}
