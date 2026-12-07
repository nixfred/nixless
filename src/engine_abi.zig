//! C-ABI contract between the soft-float kernel and the SIMD inference engine object.
//! Only integers and pointers cross this boundary; floats pass as IEEE u32 bits or
//! through memory buffers so soft-float and AVX2 objects never disagree on registers.

pub const MAX_LAYERS = 64;

pub const WorkFn = *const fn (worker_idx: usize, worker_count: usize, ctx: usize) callconv(.c) void;
pub const ParallelFn = *const fn (func: WorkFn, ctx: usize) callconv(.c) void;

pub const SimdKind = enum(u32) {
    scalar = 0,
    avx2 = 1,
    avx512_vnni = 2,
};

pub const LayerPtrs = extern struct {
    attn_norm: [*]align(1) const f32,
    wq: [*]const u8,
    wk: [*]const u8,
    wv: [*]const u8,
    q_norm: [*]align(1) const f32,
    k_norm: [*]align(1) const f32,
    wo: [*]const u8,
    ffn_norm: [*]align(1) const f32,
    w_gate: [*]const u8,
    w_up: [*]const u8,
    w_down: [*]const u8,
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
    _pad: u32 = 0,
    tok_embd: [*]const u8,
    out_norm: [*]align(1) const f32,
    out: [*]const u8,
    layers: [*]const LayerPtrs,
    parallel: ?ParallelFn,
};

/// Opaque storage size for EngineState (checked with comptime assert in engine.zig).
pub const STATE_BYTES = 1024;
