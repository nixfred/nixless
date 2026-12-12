//! C-ABI contract between the soft-float kernel and the SIMD inference engine object.
//! Only integers and pointers cross this boundary; floats pass as IEEE u32 bits or
//! through memory buffers so soft-float and AVX2 objects never disagree on registers.

pub const MAX_LAYERS = 64;
pub const MAX_KV_SLOTS = 4;

pub const KvQuant = enum(u8) {
    f16 = 0,
    q8_0 = 1,
};

pub const WorkFn = *const fn (worker_idx: usize, worker_count: usize, ctx: usize) callconv(.c) void;
pub const ParallelFn = *const fn (func: WorkFn, ctx: usize) callconv(.c) void;

pub const SimdKind = enum(u32) {
    scalar = 0,
    avx2 = 1,
    avx512_vnni = 2,
};

pub const ArchKind = enum(u32) {
    qwen3 = 0,
    qwen2 = 1,
    llama = 2,
};

/// Weight matrix quantization types (numeric values match GGUF ggml_type directly).
pub const QuantKind = enum(u8) {
    f16 = 1,
    q8_0 = 8,
    q4_k = 12,
    q6_k = 14,
};

pub const LayerPtrs = extern struct {
    attn_norm: [*]align(1) const f32,
    wq: [*]const u8,
    wk: [*]const u8,
    wv: [*]const u8,
    bq: ?[*]align(1) const f32 = null,
    bk: ?[*]align(1) const f32 = null,
    bv: ?[*]align(1) const f32 = null,
    q_norm: ?[*]align(1) const f32 = null,
    k_norm: ?[*]align(1) const f32 = null,
    wo: [*]const u8,
    ffn_norm: [*]align(1) const f32,
    w_gate: [*]const u8,
    w_up: [*]const u8,
    w_down: [*]const u8,
    t_wq: u8 = @intFromEnum(QuantKind.q8_0),
    t_wk: u8 = @intFromEnum(QuantKind.q8_0),
    t_wv: u8 = @intFromEnum(QuantKind.q8_0),
    t_wo: u8 = @intFromEnum(QuantKind.q8_0),
    t_gate: u8 = @intFromEnum(QuantKind.q8_0),
    t_up: u8 = @intFromEnum(QuantKind.q8_0),
    t_down: u8 = @intFromEnum(QuantKind.q8_0),
    _pad: u8 = 0,
};

pub const Spec = extern struct {
    n_layer: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    vocab: u32,
    max_ctx: u32,
    rope_base_bits: u32,
    eps_bits: u32,
    simd_kind: u32,
    arch_kind: u32 = @intFromEnum(ArchKind.qwen3),
    /// 1 = NeoX half-split RoPE (qwen2/qwen3), 0 = interleaved pairs (llama).
    rope_neox: u32 = 1,
    t_tok_embd: u8 = @intFromEnum(QuantKind.q8_0),
    t_out: u8 = @intFromEnum(QuantKind.q8_0),
    /// KV cache storage quantization: 0 = F16 (default, 64/64 exact), 1 = Q8_0 (~0.53x RAM).
    kv_quant: u8 = @intFromEnum(KvQuant.f16),
    /// Number of independent KV cache slots (1..MAX_KV_SLOTS) for continuous decode batching.
    kv_slots: u8 = 1,
    tok_embd: [*]const u8,
    out_norm: [*]align(1) const f32,
    out: [*]const u8,
    rope_freqs: ?[*]align(1) const f32 = null,
    layers: [*]const LayerPtrs,
    parallel: ?ParallelFn,
};

/// Opaque storage size for EngineState (checked with comptime assert in engine.zig).
pub const STATE_BYTES = 1024;
