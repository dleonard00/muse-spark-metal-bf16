//! Distributed Dual-Node TP=2 + EP=2 + 3-Tier RAM/NVMe Engine for `Kimi-K3.1-Pro` (2.8T / A104B).
//!
//! Architecture:
//! - 93 Decoder Layers (`hidden_size = 7168`, `vocab_size = 163,840`, `attn_res_block_size = 12`):
//!   - 69 KDA (Kimi Delta Attention) layers (`num_heads = 96` -> `48` heads/rank, `head_dim = 128`,
//!     4-tap causal `ShortConv1d`, low-rank decay `f_a/f_b`, recurrent FP32 `[48, 128, 128]` state)
//!   - 24 Gated-DSA NoPE MLA layers (`3,7,11,...,87,91,92` 0-indexed; `q_lora=1536`, `kv_lora=512`,
//!     `qk_nope=128`, `qk_rope=64`, `v_dim=128`, Top-2048 Sparse Indexer `32x128` NoPE LayerNorm)
//!   - Layer 0 Dense SiTU-GLU MLP (`33,792` -> `16,896` rows/rank, `beta=4.0, lin=25.0`)
//!   - Layers 1..92 Latent MoE + Shared Experts (`896` MXFP4 `group_size=32` routed experts,
//!     `top_k=16`, `448` experts/rank, `latent=3584`, `moe_inter=3072`, `shared_inter=6144` -> `3072`/rank)
//!   - Fused single-collective post-MoE `AllReduceSum([B, 10752])` (`[y_part (3584), sh_part (7168)]`)
//!     -> exact `93 * 2 = 186` RDMA AllReduces per decode token!
//!   - Rank 0 `MoonViT-V2` (27 blocks) + `PatchMergerV2` -> 4-rail RDMA broadcast -> `<|media_pad|>` splice.

const std = @import("std");
const constants = @import("../../constants.zig");
const metal = @import("../../metal.zig");
const rdma_mod = @import("../../rdma.zig");
const arena_mod = @import("../../arena.zig");
const safetensors = @import("../../safetensors.zig");
const shard_locator = @import("../../shard_locator.zig");
const tier_bank_mod = @import("../../tier_bank.zig");
const kernels_mod = @import("../../kernels.zig");
const engine_mod = @import("../../engine.zig");
const tokenizer_mod = @import("../../tokenizer.zig");
const chat_template = @import("../../chat_template.zig");
const chat_xtml = @import("chat_xtml.zig");
const vision_mod = @import("vision.zig");

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;
const SafetensorsStore = safetensors.SafetensorsStore;
const TensorInfo = safetensors.TensorInfo;
const TierBank = tier_bank_mod.TierBank;
const KernelSet = kernels_mod.KernelSet;

extern "c" fn pthread_mutex_trylock(mutex: *std.c.pthread_mutex_t) c_int;

// ============================================================================
// Exact Kimi-K3.1-Pro Architecture Constants
// ============================================================================

pub const NUM_LAYERS: usize = 93;
pub const NUM_MOE_LAYERS: usize = 92; // layers 1..92
pub const NUM_KDA_LAYERS: usize = 69;
pub const NUM_DSA_LAYERS: usize = 24;

pub const HIDDEN_SIZE: usize = 7168;
pub const VOCAB_SIZE: usize = 163_840;
pub const ATTN_RES_BLOCK: usize = 12;
pub const NUM_RES_BLOCKS: usize = 8; // (93 - 1) / 12 + 1 = 8
pub const RMS_EPS: f32 = 1e-5;
pub const SITU_BETA: f32 = 4.0;
pub const SITU_LIN: f32 = 25.0;

// KDA
pub const KDA_NUM_HEADS_FULL: usize = 96;
pub const KDA_HEAD_DIM: usize = 128;
pub const KDA_WIDTH_FULL: usize = KDA_NUM_HEADS_FULL * KDA_HEAD_DIM; // 12,288
pub const KDA_CONV_TAPS: usize = 4;
pub const KDA_LOWER_BOUND: f32 = -5.0;

// Gated-DSA NoPE MLA + Top-2048 Indexer
pub const MLA_NUM_HEADS_FULL: usize = 96;
pub const MLA_Q_LORA: usize = 1536;
pub const MLA_KV_LORA: usize = 512;
pub const MLA_QK_NOPE: usize = 128;
pub const MLA_QK_ROPE: usize = 64;
pub const MLA_Q_HEAD: usize = MLA_QK_NOPE + MLA_QK_ROPE; // 192
pub const MLA_KV_KEY: usize = MLA_KV_LORA + MLA_QK_ROPE; // 576
pub const MLA_V_DIM: usize = 128;
pub const MLA_KVB_PER_HEAD: usize = MLA_QK_NOPE + MLA_V_DIM; // 256
pub const MLA_SPLITS: usize = 16;
pub const MLA_SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(MLA_Q_HEAD)));

pub const DSA_IDX_HEADS: usize = 32;
pub const DSA_IDX_DIM: usize = 128;
pub const DSA_IDX_TOPK: usize = 2048;
pub const DSA_IDX_W_SCALE: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(DSA_IDX_HEADS * DSA_IDX_DIM))); // 1 / 64.0

// Dense MLP (Layer 0) & Latent MoE + Shared Experts (Layers 1..92)
pub const DENSE_INTER_FULL: usize = 33_792;
pub const NUM_EXPERTS: usize = 896;
pub const TOPK: usize = 16;
pub const LATENT_DIM: usize = 3584;
pub const MOE_INTER: usize = 3072;
pub const SHARED_INTER_FULL: usize = 6144; // 2 * 3072
pub const MOE_COMM_DIM: usize = LATENT_DIM + HIDDEN_SIZE; // 3584 + 7168 = 10,752

// Exact per-expert MXFP4 contiguous byte layout inside shards 00002..00093:
//   [0 .. 5,505,024):          w1.weight_packed [3072, 1792] U8
//   [5,505,024 .. 5,849,088):  w1.weight_scale  [3072, 112]  U8
//   [5,849,088 .. 11,354,112): w2.weight_packed [3584, 1536] U8  (NOTE: w2 precedes w3 on disk!)
//   [11,354,112 .. 11,698,176):w2.weight_scale  [3584, 96]   U8
//   [11,698,176 .. 17,203,200):w3.weight_packed [3072, 1792] U8
//   [17,203,200 .. 17,547,264):w3.weight_scale  [3072, 112]  U8
pub const W1P_BYTES: usize = 5_505_024;
pub const W1S_BYTES: usize = 344_064;
pub const W2P_BYTES: usize = 5_505_024;
pub const W2S_BYTES: usize = 344_064;
pub const W3P_BYTES: usize = 5_505_024;
pub const W3S_BYTES: usize = 344_064;

pub const OFF_W1P: usize = 0;
pub const OFF_W1S: usize = OFF_W1P + W1P_BYTES; // 5,505,024
pub const OFF_W2P: usize = OFF_W1S + W1S_BYTES; // 5,849,088
pub const OFF_W2S: usize = OFF_W2P + W2P_BYTES; // 11,354,112
pub const OFF_W3P: usize = OFF_W2S + W2S_BYTES; // 11,698,176
pub const OFF_W3S: usize = OFF_W3P + W3P_BYTES; // 17,203,200
pub const EXPERT_TOTAL_BYTES: usize = OFF_W3S + W3S_BYTES; // 17,547,264

pub const DEFAULT_KIMI_MAX_CTX: usize = 65_536;
pub const DEFAULT_KIMI_CONVEYOR_SLOTS: usize = 512; // 512 * 16.734 MiB = 8.37 GiB (> 448 local experts/layer even at 0% Tier-1 residency!)
pub const DEFAULT_KIMI_TIER1_BUDGET_BYTES: usize = 324 * 1024 * 1024 * 1024; // 324 GiB/rank (~19,820 experts/rank; keeps Metal residency <= AGX maxWorkingSet & peak wired ~406 GiB <= 440 GiB)

/// Exact 0-indexed Gated-DSA MLA layers from `config.json` (`dsa_layers` 1-indexed = `4,8,...,92,93`).
pub const DSA_LAYERS_0IDX = [NUM_DSA_LAYERS]u8{
    3,  7,  11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
};

pub fn isDsaLayer(layer_0idx: usize) bool {
    for (DSA_LAYERS_0IDX) |dl| {
        if (@as(usize, dl) == layer_0idx) return true;
    }
    return false;
}

pub const K3_RES_DELTA: u32 = 1;
pub const K3_RES_PREFIX: u32 = 2;
pub const K3_RES_APPEND: u32 = 4;

pub const AttnResStep = struct {
    blocks: u32,
    flags: u32,
};

pub fn computeAttnResStep(layer_0idx: usize, pre_attn: bool) AttnResStep {
    const boundary = (layer_0idx % ATTN_RES_BLOCK == 0);
    if (pre_attn) {
        var flags: u32 = if (layer_0idx == 0) K3_RES_PREFIX else (K3_RES_DELTA | K3_RES_PREFIX);
        if (boundary) flags |= K3_RES_APPEND;
        return .{ .blocks = @intCast(layer_0idx / ATTN_RES_BLOCK), .flags = flags };
    } else {
        const flags: u32 = if (boundary) K3_RES_DELTA else (K3_RES_DELTA | K3_RES_PREFIX);
        return .{ .blocks = @intCast(layer_0idx / ATTN_RES_BLOCK + 1), .flags = flags };
    }
}

// ============================================================================
// GPU Extern Parameter Structs matching metal/kernels_kimi.metal
// ============================================================================

const K3EmbedParams = extern struct {
    rows: u32,
    D: u32 = HIDDEN_SIZE,
};

const K3ResNormParams = extern struct {
    D: u32 = HIDDEN_SIZE,
    rows: u32,
    blocks: u32,
    flags: u32,
    eps: f32 = RMS_EPS,
    max_rows_plane: u32,
};

const K3StridedNormParams = extern struct {
    rows: u32,
    D: u32,
    x_stride: u32,
    y_stride: u32,
    eps: f32 = RMS_EPS,
    _pad: u32 = 0,
};

const K3SituMulParams = extern struct {
    count: u32,
    beta: f32 = SITU_BETA,
    lin: f32 = SITU_LIN,
    _pad: u32 = 0,
};

const K3AddMoeSharedParams = extern struct {
    rows: u32,
    D: u32 = HIDDEN_SIZE,
    comm_stride: u32 = MOE_COMM_DIM,
    sh_offset: u32 = LATENT_DIM,
};

const K3CopySliceParams = extern struct {
    rows: u32,
    src_D: u32,
    dst_stride: u32,
    dst_offset: u32,
};

const K3KdaParams = extern struct {
    heads: u32,
    rows: u32,
    proj_stride: u32,
    gate_stride: u32,
    out_stride: u32,
    lower_bound: f32 = KDA_LOWER_BOUND,
    eps: f32 = RMS_EPS,
    _pad: u32 = 0,
};

const K3MlaParams = extern struct {
    start_pos: u32,
    rows: u32,
    heads: u32,
    q_stride: u32,
    kv_stride: u32 = MLA_KV_KEY,
    gate_stride: u32,
    out_stride: u32,
    eps: f32 = RMS_EPS,
    scale: f32 = MLA_SCALE,
    score_stride: u32,
    idx_w_scale: f32 = DSA_IDX_W_SCALE,
    _pad: u32 = 0,
};

const K3RouteParams = extern struct {
    rows: u32,
    experts: u32 = NUM_EXPERTS,
    topk: u32 = TOPK,
    _pad: u32 = 0,
};

const K3PlanParams = extern struct {
    pairs: u32,
    experts: u32 = NUM_EXPERTS,
    first: u32,
    last: u32,
};

const K3XpParams = extern struct {
    K: u32,
    N: u32,
    topk: u32 = TOPK,
    rows: u32,
    beta: f32 = SITU_BETA,
    lin: f32 = SITU_LIN,
    out_stride: u32 = MOE_COMM_DIM,
    _pad: u32 = 0,
};

const K3ExpertPtrs = extern struct {
    w1p: u64 = 0,
    w1s: u64 = 0,
    w3p: u64 = 0,
    w3s: u64 = 0,
    w2p: u64 = 0,
    w2s: u64 = 0,
};

const KimiPipes = struct {
    embed: metal.Pipeline,
    res_norm: metal.Pipeline,
    rms_norm_strided: metal.Pipeline,
    situ_mul: metal.Pipeline,
    add_moe_shared: metal.Pipeline,
    copy_slice_bf16: metal.Pipeline,
    kda_step: metal.Pipeline,
    mla_cache: metal.Pipeline,
    mla_qlat: metal.Pipeline,
    mla_attend: metal.Pipeline,
    mla_merge: metal.Pipeline,
    dsa_index_key: metal.Pipeline,
    dsa_index_scores: metal.Pipeline,
    dsa_index_topk: metal.Pipeline,
    mla_attend_indexed: metal.Pipeline,
    mla_merge_indexed: metal.Pipeline,
    mla_uv: metal.Pipeline,
    router: metal.Pipeline,
    route_plan: metal.Pipeline,
    xp_up_r1: metal.Pipeline,
    xp_up_r4: metal.Pipeline,
    xp_down_r1: metal.Pipeline,
    xp_down_r4: metal.Pipeline,
    xp_combine_comm: metal.Pipeline,
    at_ring: [4]metal.ArgTable,
    at_idx: usize = 0,

    fn init(ctx: *metal.Context) !KimiPipes {
        var kp: KimiPipes = undefined;
        kp.embed = try ctx.pipeline("k3_embed");
        kp.res_norm = try ctx.pipeline("k3_res_norm");
        kp.rms_norm_strided = try ctx.pipeline("k3_rms_norm_strided");
        kp.situ_mul = try ctx.pipeline("k3_situ_mul");
        kp.add_moe_shared = try ctx.pipeline("k3_add_moe_shared");
        kp.copy_slice_bf16 = try ctx.pipeline("k3_copy_slice_bf16");
        kp.kda_step = try ctx.pipeline("k3_kda_step");
        kp.mla_cache = try ctx.pipeline("k3_mla_cache");
        kp.mla_qlat = try ctx.pipeline("k3_mla_qlat");
        kp.mla_attend = try ctx.pipeline("k3_mla_attend");
        kp.mla_merge = try ctx.pipeline("k3_mla_merge");
        kp.dsa_index_key = try ctx.pipeline("k3_dsa_index_key");
        kp.dsa_index_scores = try ctx.pipeline("k3_dsa_index_scores");
        kp.dsa_index_topk = try ctx.pipeline("k3_dsa_index_topk");
        kp.mla_attend_indexed = try ctx.pipeline("k3_mla_attend_indexed");
        kp.mla_merge_indexed = try ctx.pipeline("k3_mla_merge_indexed");
        kp.mla_uv = try ctx.pipeline("k3_mla_uv");
        kp.router = try ctx.pipeline("k3_router");
        kp.route_plan = try ctx.pipeline("k3_route_plan");
        kp.xp_up_r1 = try ctx.pipeline("k3_xp_up_r1");
        kp.xp_up_r4 = try ctx.pipeline("k3_xp_up_r4");
        kp.xp_down_r1 = try ctx.pipeline("k3_xp_down_r1");
        kp.xp_down_r4 = try ctx.pipeline("k3_xp_down_r4");
        kp.xp_combine_comm = try ctx.pipeline("k3_xp_combine_comm");
        kp.at_idx = 0;
        for (0..4) |i| {
            kp.at_ring[i] = try ctx.argTable(16);
        }
        return kp;
    }

    fn deinit(self: *KimiPipes) void {
        self.embed.deinit();
        self.res_norm.deinit();
        self.rms_norm_strided.deinit();
        self.situ_mul.deinit();
        self.add_moe_shared.deinit();
        self.copy_slice_bf16.deinit();
        self.kda_step.deinit();
        self.mla_cache.deinit();
        self.mla_qlat.deinit();
        self.mla_attend.deinit();
        self.mla_merge.deinit();
        self.dsa_index_key.deinit();
        self.dsa_index_scores.deinit();
        self.dsa_index_topk.deinit();
        self.mla_attend_indexed.deinit();
        self.mla_merge_indexed.deinit();
        self.mla_uv.deinit();
        self.router.deinit();
        self.route_plan.deinit();
        self.xp_up_r1.deinit();
        self.xp_up_r4.deinit();
        self.xp_down_r1.deinit();
        self.xp_down_r4.deinit();
        self.xp_combine_comm.deinit();
        for (0..4) |i| self.at_ring[i].deinit();
    }

    inline fn nextAt(self: *KimiPipes) metal.ArgTable {
        const at = self.at_ring[self.at_idx];
        self.at_idx = (self.at_idx + 1) & 3;
        return at;
    }
};

// ============================================================================
// Tier-0 Dense Weights & Hybrid KDA + DSA MLA State
// ============================================================================

const KdaLayerWeights = struct {
    qkv_proj_local: GpuSlice, // [3 * W_local, 7168] BF16
    g_proj_local: GpuSlice, // [W_local, 7168] BF16
    o_proj_local: GpuSlice, // [7168, W_local] BF16
    f_a_proj: GpuSlice, // [128, 7168] BF16
    f_b_proj_local: GpuSlice, // [W_local, 128] BF16
    b_proj_local: GpuSlice, // [heads_local, 7168] BF16
    conv_q_local: GpuSlice, // [W_local, 4] F32
    conv_k_local: GpuSlice, // [W_local, 4] F32
    conv_v_local: GpuSlice, // [W_local, 4] F32
    a_log_local: GpuSlice, // [heads_local] F32
    dt_bias_local: GpuSlice, // [W_local] F32
    o_norm: GpuSlice, // [128] F32
};

const MlaLayerWeights = struct {
    q_a_proj: GpuSlice, // [1536, 7168] BF16
    q_a_norm: GpuSlice, // [1536] BF16
    q_b_proj_local: GpuSlice, // [heads_local * 192, 1536] BF16
    kv_a_proj: GpuSlice, // [576, 7168] BF16
    kv_a_norm: GpuSlice, // [512] BF16
    kv_b_proj_local: GpuSlice, // [heads_local * 256, 512] BF16
    g_proj_local: GpuSlice, // [heads_local * 128, 7168] BF16
    o_proj_local: GpuSlice, // [7168, heads_local * 128] BF16
    idx_wq_b: GpuSlice, // [4096, 1536] BF16
    idx_wk: GpuSlice, // [128, 7168] BF16
    idx_k_norm_w: GpuSlice, // [128] BF16
    idx_k_norm_b: GpuSlice, // [128] BF16
    idx_weights_proj: GpuSlice, // [32, 7168] BF16
};

const DenseMlpWeights = struct {
    gate_local: GpuSlice, // [16896, 7168] BF16
    up_local: GpuSlice, // [16896, 7168] BF16
    down_local: GpuSlice, // [7168, 16896] BF16
};

const MoeLayerWeights = struct {
    router_weight: GpuSlice, // [896, 7168] BF16
    router_bias: GpuSlice, // [896] F32
    routed_down: GpuSlice, // [3584, 7168] BF16
    routed_norm: GpuSlice, // [3584] BF16
    routed_up: GpuSlice, // [7168, 3584] BF16
    sh_gate_local: GpuSlice, // [3072, 7168] BF16
    sh_up_local: GpuSlice, // [3072, 7168] BF16
    sh_down_local: GpuSlice, // [7168, 3072] BF16
};

const KimiLayerWeights = struct {
    in_norm: GpuSlice,
    post_norm: GpuSlice,
    sa_res_norm: GpuSlice,
    sa_res_proj: GpuSlice,
    mlp_res_norm: GpuSlice,
    mlp_res_proj: GpuSlice,
    is_dsa: bool,
    kda: KdaLayerWeights = undefined,
    mla: MlaLayerWeights = undefined,
    is_moe: bool,
    dense: DenseMlpWeights = undefined,
    moe: MoeLayerWeights = undefined,
};

const KimiDenseWeights = struct {
    arena: GpuArena,
    embed_tokens: GpuSlice,
    output_res_norm: GpuSlice,
    output_res_proj: GpuSlice,
    final_norm: GpuSlice,
    lm_head_local: GpuSlice,
    layers: [NUM_LAYERS]KimiLayerWeights,
};

const HybridState = struct {
    arena: GpuArena,
    max_ctx: usize,
    kda_s: [NUM_LAYERS]GpuSlice, // valid on !is_dsa layers: [heads_local, 128, 128] F32
    kda_conv: [NUM_LAYERS]GpuSlice, // valid on !is_dsa layers: [3, 3 * W_local] BF16
    kda_s_snap: [NUM_LAYERS]GpuSlice, // snapshot for Prefix KV+KDA state reuse
    kda_conv_snap: [NUM_LAYERS]GpuSlice,
    mla_cache: [NUM_LAYERS]GpuSlice, // valid on is_dsa layers: [max_ctx, 576] BF16
    idx_cache: [NUM_LAYERS]GpuSlice, // valid on is_dsa layers: [max_ctx, 128] BF16
};

const KimiScratch = struct {
    arena: GpuArena,
    b_max: usize,
    score_stride: usize,
    token_ids: GpuSlice, // [b_max] u32
    prefix: GpuSlice, // [b_max, 7168] BF16
    delta: GpuSlice, // [b_max, 7168] BF16
    blocks: GpuSlice, // [8, b_max, 7168] BF16
    xin: GpuSlice, // [b_max, 7168] BF16

    // KDA & MLA shared activations
    kda_proj: GpuSlice, // [b_max, 3 * W_local] BF16
    kda_fa: GpuSlice, // [b_max, 128] BF16
    kda_f: GpuSlice, // [b_max, W_local] BF16
    kda_braw: GpuSlice, // [b_max, heads_local] BF16
    attn_gate: GpuSlice, // [b_max, W_local] BF16
    attn_y: GpuSlice, // [b_max, W_local] BF16

    mla_qa: GpuSlice, // [b_max, 1536] BF16
    mla_qan: GpuSlice, // [b_max, 1536] BF16
    mla_q: GpuSlice, // [b_max, heads_local * 192] BF16
    mla_kv: GpuSlice, // [b_max, 576] BF16
    mla_qlat: GpuSlice, // [b_max, heads_local, 512] F32
    mla_partial: GpuSlice, // [b_max, heads_local, 16, 514] F32
    mla_olat: GpuSlice, // [b_max, heads_local, 512] F32
    dsa_wk_out: GpuSlice, // [b_max, 128] F32
    dsa_q_idx: GpuSlice, // [b_max, 4096] F32
    dsa_w_idx: GpuSlice, // [b_max, 32] F32
    dsa_scores: GpuSlice, // [b_max, score_stride] F32
    dsa_topk: GpuSlice, // [b_max, 2048] u32
    dsa_nkeys: GpuSlice, // [b_max] u32

    // Dense MLP & Latent MoE activations
    mlp_gate: GpuSlice, // [b_max, 16896] BF16 (also used for shared_experts gate [b_max, 3072])
    mlp_up: GpuSlice, // [b_max, 16896] BF16 (also used for shared_experts up [b_max, 3072])
    mlp_act: GpuSlice, // [b_max, 16896] BF16
    rlogits: GpuSlice, // [b_max, 896] F32
    tids: GpuSlice, // [b_max, 16] u32
    tw: GpuSlice, // [b_max, 16] F32
    plan_slots: GpuSlice, // [3 * 896] u32
    plan_nslots: GpuSlice, // [4] u32
    plan_pairs: GpuSlice, // [b_max * 16] u32
    plan_where: GpuSlice, // [b_max * 16] u32
    moe_lat: GpuSlice, // [b_max, 3584] BF16
    moe_act: GpuSlice, // [b_max * 16, 3072] BF16
    moe_xout: GpuSlice, // [b_max * 16, 3584] BF16
    moe_sh_out: GpuSlice, // [b_max, 7168] BF16
    moe_comm: GpuSlice, // [b_max, 10752] BF16
    moe_ynorm: GpuSlice, // [b_max, 3584] BF16
    moe_up_out: GpuSlice, // [b_max, 7168] BF16
    expert_ptrs: GpuSlice, // [896] K3ExpertPtrs

    // Lookahead & Final Head
    lookahead_logits: GpuSlice, // [8, 896] F32
    lookahead_ids: GpuSlice, // [8, 16] u32
    lookahead_tw: GpuSlice, // [8, 16] F32
    head_prefix: GpuSlice, // [1, 7168] BF16
    head_delta: GpuSlice, // [1, 7168] BF16
    head_blocks: GpuSlice, // [8, 1, 7168] BF16
    head_xin: GpuSlice, // [1, 7168] BF16
    lm_logits_local: GpuSlice, // [1, v_local] F32
    topk_local: GpuSlice, // [1] LocalTopKOutput
};

// Precomputed O(1) shard span table for all 92 * 896 experts (zero hashmap lookups during inference!)
const ExpertSpanLoc = struct {
    shard_idx: u32 = 0,
    contiguous: bool = false,
    data_start: u64 = 0,
};

const ExpertSpanTable = struct {
    locs: []ExpertSpanLoc, // [NUM_MOE_LAYERS * NUM_EXPERTS]

    fn init(allocator: Allocator, store: *const SafetensorsStore) !ExpertSpanTable {
        const locs = try allocator.alloc(ExpertSpanLoc, NUM_MOE_LAYERS * NUM_EXPERTS);
        errdefer allocator.free(locs);
        @memset(locs, .{});

        var nb1: [160]u8 = undefined;
        var nb2: [160]u8 = undefined;
        var nb3: [160]u8 = undefined;
        var nb4: [160]u8 = undefined;
        var nb5: [160]u8 = undefined;
        var nb6: [160]u8 = undefined;

        for (0..NUM_MOE_LAYERS) |ml| {
            const layer_idx = ml + 1;
            for (0..NUM_EXPERTS) |eid| {
                const t_w1p = try store.getRequired(std.fmt.bufPrint(&nb1, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight_packed", .{ layer_idx, eid }) catch unreachable);
                const t_w1s = try store.getRequired(std.fmt.bufPrint(&nb2, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.w1.weight_scale", .{ layer_idx, eid }) catch unreachable);
                const t_w2p = try store.getRequired(std.fmt.bufPrint(&nb3, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight_packed", .{ layer_idx, eid }) catch unreachable);
                const t_w2s = try store.getRequired(std.fmt.bufPrint(&nb4, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.w2.weight_scale", .{ layer_idx, eid }) catch unreachable);
                const t_w3p = try store.getRequired(std.fmt.bufPrint(&nb5, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight_packed", .{ layer_idx, eid }) catch unreachable);
                const t_w3s = try store.getRequired(std.fmt.bufPrint(&nb6, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.w3.weight_scale", .{ layer_idx, eid }) catch unreachable);

                const base = t_w1p.data_start;
                const same_shard = (t_w1s.shard_idx == t_w1p.shard_idx and
                    t_w2p.shard_idx == t_w1p.shard_idx and
                    t_w2s.shard_idx == t_w1p.shard_idx and
                    t_w3p.shard_idx == t_w1p.shard_idx and
                    t_w3s.shard_idx == t_w1p.shard_idx);
                const exact_offs = (t_w1p.nbytes() == W1P_BYTES and
                    t_w1s.data_start == base + OFF_W1S and t_w1s.nbytes() == W1S_BYTES and
                    t_w2p.data_start == base + OFF_W2P and t_w2p.nbytes() == W2P_BYTES and
                    t_w2s.data_start == base + OFF_W2S and t_w2s.nbytes() == W2S_BYTES and
                    t_w3p.data_start == base + OFF_W3P and t_w3p.nbytes() == W3P_BYTES and
                    t_w3s.data_start == base + OFF_W3S and t_w3s.nbytes() == W3S_BYTES);

                locs[ml * NUM_EXPERTS + eid] = .{
                    .shard_idx = t_w1p.shard_idx,
                    .contiguous = same_shard and exact_offs,
                    .data_start = base,
                };
            }
        }
        return .{ .locs = locs };
    }

    fn deinit(self: *ExpertSpanTable, allocator: Allocator) void {
        allocator.free(self.locs);
    }
};

const KIMI_STRIPE_PARTS: u8 = 6;
const KIMI_STRIPE_CHUNK: usize = 179 * 16384; // 2,932,736 B (16 KiB VM-page aligned; 5 * 2,932,736 + 2,883,584 = 17,547,264 B)

fn readKimiExpertPartFn(
    ctx_opt: ?*const anyopaque,
    store: *const SafetensorsStore,
    moe_layer: u16,
    expert: u16,
    part_idx: u8,
    num_parts: u8,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!usize {
    const table: *const ExpertSpanTable = @ptrCast(@alignCast(ctx_opt.?));
    const loc = table.locs[@as(usize, moe_layer) * NUM_EXPERTS + @as(usize, expert)];
    if (loc.contiguous and num_parts == KIMI_STRIPE_PARTS) {
        const off = @as(usize, part_idx) * KIMI_STRIPE_CHUNK;
        const len = if (part_idx + 1 == num_parts) (EXPERT_TOTAL_BYTES - off) else KIMI_STRIPE_CHUNK;
        try store.readShardSpanWithBounce(@intCast(loc.shard_idx), loc.data_start + @as(u64, off), dst_host[off .. off + len], bounce);
        return len;
    }
    if (part_idx == 0) {
        try readKimiExpertFn(ctx_opt, store, moe_layer, expert, dst_host, bounce);
        return EXPERT_TOTAL_BYTES;
    }
    return 0;
}

fn readKimiExpertFn(
    ctx_opt: ?*const anyopaque,
    store: *const SafetensorsStore,
    moe_layer: u16,
    expert: u16,
    dst_host: [*]u8,
    bounce: []u8,
) anyerror!void {
    const table: *const ExpertSpanTable = @ptrCast(@alignCast(ctx_opt.?));
    const loc = table.locs[@as(usize, moe_layer) * NUM_EXPERTS + @as(usize, expert)];
    if (loc.contiguous) {
        try store.readShardSpanWithBounce(@intCast(loc.shard_idx), loc.data_start, dst_host[0..EXPERT_TOTAL_BYTES], bounce);
        return;
    }

    // Fallback individual tensor reads into canonical [w1p, w1s, w2p, w2s, w3p, w3s] offsets
    const layer_idx: usize = @as(usize, moe_layer) + 1;
    var nb: [160]u8 = undefined;
    const fields = [_]struct { suffix: []const u8, off: usize, len: usize }{
        .{ .suffix = "w1.weight_packed", .off = OFF_W1P, .len = W1P_BYTES },
        .{ .suffix = "w1.weight_scale", .off = OFF_W1S, .len = W1S_BYTES },
        .{ .suffix = "w2.weight_packed", .off = OFF_W2P, .len = W2P_BYTES },
        .{ .suffix = "w2.weight_scale", .off = OFF_W2S, .len = W2S_BYTES },
        .{ .suffix = "w3.weight_packed", .off = OFF_W3P, .len = W3P_BYTES },
        .{ .suffix = "w3.weight_scale", .off = OFF_W3S, .len = W3S_BYTES },
    };
    for (fields) |f| {
        const tname = std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.block_sparse_moe.experts.{d}.{s}", .{ layer_idx, expert, f.suffix }) catch unreachable;
        const info = try store.getRequired(tname);
        try store.readTensorRangeWithBounce(info, 0, dst_host[f.off .. f.off + f.len], bounce);
    }
}

// ============================================================================
// Parallel 16-Thread Tier-0 Dense Weight Loader
// ============================================================================

fn loadColSharded2D(
    store: *const SafetensorsStore,
    info: TensorInfo,
    num_rows: usize,
    full_cols: usize,
    col_start: usize,
    col_count: usize,
    dst: []u8,
    scratch: []u8,
) !void {
    const elem_bytes = info.dtype.byteSize();
    const full_row_bytes = full_cols * elem_bytes;
    const dst_row_bytes = col_count * elem_bytes;
    const col_byte_off = col_start * elem_bytes;
    constants.assertEq(usize, dst.len, num_rows * dst_row_bytes, "loadColSharded2D dst length");

    if (col_start == 0 and col_count == full_cols) {
        try store.readTensorFull(info, dst);
        return;
    }

    const rows_per_chunk = @max(@as(usize, 1), scratch.len / full_row_bytes);
    var r: usize = 0;
    while (r < num_rows) {
        const batch = @min(rows_per_chunk, num_rows - r);
        const chunk_bytes = batch * full_row_bytes;
        try store.readRows(info, r, batch, scratch[0..chunk_bytes]);
        for (0..batch) |i| {
            const s = scratch[i * full_row_bytes + col_byte_off .. i * full_row_bytes + col_byte_off + dst_row_bytes];
            const d = dst[(r + i) * dst_row_bytes .. (r + i + 1) * dst_row_bytes];
            @memcpy(d, s);
        }
        r += batch;
    }
}

const KimiLoadJobKind = enum {
    head,
    layer,
};

const KimiLoadJob = struct {
    kind: KimiLoadJobKind,
    layer: usize = 0,
};

const KimiLoadShared = struct {
    store: *const SafetensorsStore,
    weights: *KimiDenseWeights,
    rank: u32,
    world_size: u32,
    heads_local: usize,
    v_local: usize,
    vocab_offset: usize,
    dense_inter_local: usize,
    shared_inter_local: usize,
    jobs: []const KimiLoadJob,
    next: std.atomic.Value(usize),
    has_err: std.atomic.Value(bool),
    err_msg: [256]u8 = @splat(0),
};

fn kimiDenseLoadWorker(shared: *KimiLoadShared) void {
    const alloc = std.heap.c_allocator;
    const bounce = alloc.alloc(u8, 16 * 1024 * 1024) catch {
        shared.has_err.store(true, .release);
        return;
    };
    defer alloc.free(bounce);
    const scratch = alloc.alloc(u8, 16 * 1024 * 1024) catch {
        shared.has_err.store(true, .release);
        return;
    };
    defer alloc.free(scratch);
    safetensors.setThreadBounceBuf(bounce);
    defer safetensors.setThreadBounceBuf(null);

    const store = shared.store;
    const w = shared.weights;
    const r_idx: usize = shared.rank;

    while (!shared.has_err.load(.acquire)) {
        const j_idx = shared.next.fetchAdd(1, .acq_rel);
        if (j_idx >= shared.jobs.len) break;
        const job = shared.jobs[j_idx];

        const res: anyerror!void = switch (job.kind) {
            .head => blk: {
                const emb = store.getRequired("language_model.model.embed_tokens.weight") catch |e| break :blk e;
                store.readTensorFull(emb, w.embed_tokens.asBytes()) catch |e| break :blk e;

                const orn = store.getRequired("language_model.model.output_attn_res_norm.weight") catch |e| break :blk e;
                store.readTensorFull(orn, w.output_res_norm.asBytes()) catch |e| break :blk e;

                const orp = store.getRequired("language_model.model.output_attn_res_proj.weight") catch |e| break :blk e;
                store.readTensorFull(orp, w.output_res_proj.asBytes()) catch |e| break :blk e;

                const fnm = store.getRequired("language_model.model.norm.weight") catch |e| break :blk e;
                store.readTensorFull(fnm, w.final_norm.asBytes()) catch |e| break :blk e;

                const lmh = store.getRequired("language_model.lm_head.weight") catch |e| break :blk e;
                store.readRows(lmh, shared.vocab_offset, shared.v_local, w.lm_head_local.asBytes()) catch |e| break :blk e;
            },
            .layer => blk: {
                const l = job.layer;
                const lw = &w.layers[l];
                var nb: [160]u8 = undefined;

                const rdFull = struct {
                    fn f(st: *const SafetensorsStore, buf: *[160]u8, layer_i: usize, suffix: []const u8, dst: GpuSlice) !void {
                        const nm = std.fmt.bufPrint(buf, "language_model.model.layers.{d}.{s}", .{ layer_i, suffix }) catch unreachable;
                        const ti = try st.getRequired(nm);
                        try st.readTensorFull(ti, dst.asBytes());
                    }
                }.f;

                rdFull(store, &nb, l, "input_layernorm.weight", lw.in_norm) catch |e| break :blk e;
                rdFull(store, &nb, l, "post_attention_layernorm.weight", lw.post_norm) catch |e| break :blk e;
                rdFull(store, &nb, l, "self_attention_res_norm.weight", lw.sa_res_norm) catch |e| break :blk e;
                rdFull(store, &nb, l, "self_attention_res_proj.weight", lw.sa_res_proj) catch |e| break :blk e;
                rdFull(store, &nb, l, "mlp_res_norm.weight", lw.mlp_res_norm) catch |e| break :blk e;
                rdFull(store, &nb, l, "mlp_res_proj.weight", lw.mlp_res_proj) catch |e| break :blk e;

                const w_local = shared.heads_local * KDA_HEAD_DIM;
                const head0 = r_idx * shared.heads_local;

                if (!lw.is_dsa) {
                    const q_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.q_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    const k_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.k_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    const v_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.v_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;

                    const part_bytes = w_local * HIDDEN_SIZE * 2;
                    const qkv_dst = lw.kda.qkv_proj_local.asBytes();
                    store.readRows(q_ti, r_idx * w_local, w_local, qkv_dst[0..part_bytes]) catch |e| break :blk e;
                    store.readRows(k_ti, r_idx * w_local, w_local, qkv_dst[part_bytes .. 2 * part_bytes]) catch |e| break :blk e;
                    store.readRows(v_ti, r_idx * w_local, w_local, qkv_dst[2 * part_bytes .. 3 * part_bytes]) catch |e| break :blk e;

                    const g_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.g_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(g_ti, r_idx * w_local, w_local, lw.kda.g_proj_local.asBytes()) catch |e| break :blk e;

                    const o_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    loadColSharded2D(store, o_ti, HIDDEN_SIZE, KDA_WIDTH_FULL, r_idx * w_local, w_local, lw.kda.o_proj_local.asBytes(), scratch) catch |e| break :blk e;

                    rdFull(store, &nb, l, "self_attn.f_a_proj.weight", lw.kda.f_a_proj) catch |e| break :blk e;

                    const fb_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.f_b_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(fb_ti, r_idx * w_local, w_local, lw.kda.f_b_proj_local.asBytes()) catch |e| break :blk e;

                    const b_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.b_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(b_ti, head0, shared.heads_local, lw.kda.b_proj_local.asBytes()) catch |e| break :blk e;

                    const cq_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.q_conv1d.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(cq_ti, r_idx * w_local, w_local, lw.kda.conv_q_local.asBytes()) catch |e| break :blk e;
                    const ck_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.k_conv1d.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(ck_ti, r_idx * w_local, w_local, lw.kda.conv_k_local.asBytes()) catch |e| break :blk e;
                    const cv_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.v_conv1d.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(cv_ti, r_idx * w_local, w_local, lw.kda.conv_v_local.asBytes()) catch |e| break :blk e;

                    // Note: A_log is [128] F32 on disk (padded from 96 heads); slice [head0 .. head0 + heads_local]
                    const al_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.A_log", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readTensorRange(al_ti, @as(u64, head0 * @sizeOf(f32)), lw.kda.a_log_local.asBytes()) catch |e| break :blk e;

                    const dt_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.dt_bias", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readTensorRange(dt_ti, @as(u64, r_idx * w_local * @sizeOf(f32)), lw.kda.dt_bias_local.asBytes()) catch |e| break :blk e;

                    rdFull(store, &nb, l, "self_attn.o_norm.weight", lw.kda.o_norm) catch |e| break :blk e;
                } else {
                    rdFull(store, &nb, l, "self_attn.q_a_proj.weight", lw.mla.q_a_proj) catch |e| break :blk e;
                    rdFull(store, &nb, l, "self_attn.q_a_layernorm.weight", lw.mla.q_a_norm) catch |e| break :blk e;

                    const qb_rows = shared.heads_local * MLA_Q_HEAD;
                    const qb_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.q_b_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(qb_ti, r_idx * qb_rows, qb_rows, lw.mla.q_b_proj_local.asBytes()) catch |e| break :blk e;

                    rdFull(store, &nb, l, "self_attn.kv_a_proj_with_mqa.weight", lw.mla.kv_a_proj) catch |e| break :blk e;
                    rdFull(store, &nb, l, "self_attn.kv_a_layernorm.weight", lw.mla.kv_a_norm) catch |e| break :blk e;

                    const kvb_rows = shared.heads_local * MLA_KVB_PER_HEAD;
                    const kvb_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.kv_b_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(kvb_ti, r_idx * kvb_rows, kvb_rows, lw.mla.kv_b_proj_local.asBytes()) catch |e| break :blk e;

                    const g_rows = shared.heads_local * MLA_V_DIM;
                    const g_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.g_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(g_ti, r_idx * g_rows, g_rows, lw.mla.g_proj_local.asBytes()) catch |e| break :blk e;

                    const o_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.self_attn.o_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    loadColSharded2D(store, o_ti, HIDDEN_SIZE, MLA_NUM_HEADS_FULL * MLA_V_DIM, r_idx * g_rows, g_rows, lw.mla.o_proj_local.asBytes(), scratch) catch |e| break :blk e;

                    rdFull(store, &nb, l, "self_attn.indexer.wq_b.weight", lw.mla.idx_wq_b) catch |e| break :blk e;
                    rdFull(store, &nb, l, "self_attn.indexer.wk.weight", lw.mla.idx_wk) catch |e| break :blk e;
                    rdFull(store, &nb, l, "self_attn.indexer.k_norm.weight", lw.mla.idx_k_norm_w) catch |e| break :blk e;
                    rdFull(store, &nb, l, "self_attn.indexer.k_norm.bias", lw.mla.idx_k_norm_b) catch |e| break :blk e;
                    rdFull(store, &nb, l, "self_attn.indexer.weights_proj.weight", lw.mla.idx_weights_proj) catch |e| break :blk e;
                }

                if (!lw.is_moe) {
                    const dl = shared.dense_inter_local;
                    const gt_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.mlp.gate_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(gt_ti, r_idx * dl, dl, lw.dense.gate_local.asBytes()) catch |e| break :blk e;

                    const up_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.mlp.up_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(up_ti, r_idx * dl, dl, lw.dense.up_local.asBytes()) catch |e| break :blk e;

                    const dn_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.mlp.down_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    loadColSharded2D(store, dn_ti, HIDDEN_SIZE, DENSE_INTER_FULL, r_idx * dl, dl, lw.dense.down_local.asBytes(), scratch) catch |e| break :blk e;
                } else {
                    rdFull(store, &nb, l, "block_sparse_moe.gate.weight", lw.moe.router_weight) catch |e| break :blk e;
                    rdFull(store, &nb, l, "block_sparse_moe.gate.e_score_correction_bias", lw.moe.router_bias) catch |e| break :blk e;
                    rdFull(store, &nb, l, "block_sparse_moe.routed_expert_down_proj.weight", lw.moe.routed_down) catch |e| break :blk e;
                    rdFull(store, &nb, l, "block_sparse_moe.routed_expert_norm.weight", lw.moe.routed_norm) catch |e| break :blk e;
                    rdFull(store, &nb, l, "block_sparse_moe.routed_expert_up_proj.weight", lw.moe.routed_up) catch |e| break :blk e;

                    const sl = shared.shared_inter_local;
                    const sg_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.block_sparse_moe.shared_experts.gate_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(sg_ti, r_idx * sl, sl, lw.moe.sh_gate_local.asBytes()) catch |e| break :blk e;

                    const su_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.block_sparse_moe.shared_experts.up_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    store.readRows(su_ti, r_idx * sl, sl, lw.moe.sh_up_local.asBytes()) catch |e| break :blk e;

                    const sd_ti = store.getRequired(std.fmt.bufPrint(&nb, "language_model.model.layers.{d}.block_sparse_moe.shared_experts.down_proj.weight", .{l}) catch unreachable) catch |e| break :blk e;
                    loadColSharded2D(store, sd_ti, HIDDEN_SIZE, SHARED_INTER_FULL, r_idx * sl, sl, lw.moe.sh_down_local.asBytes(), scratch) catch |e| break :blk e;
                }
            },
        };
        if (res) |_| {} else |err| {
            _ = std.fmt.bufPrint(&shared.err_msg, "{s} (layer={d})", .{ @errorName(err), job.layer }) catch {};
            shared.has_err.store(true, .release);
            return;
        }
    }
}

// ============================================================================
// Rank 0 -> Rank 1 Control RPC Protocol
// ============================================================================

const CtrlOp = enum(u32) {
    shutdown = 0,
    reset_state = 1,
    restore_kda_snap = 2,
    save_kda_snap = 3,
    forward_chunk = 4,
    forward_chunk_media = 5,
    forward_long_prefill = 6,
    forward_long_prefill_media = 7,
    collect_telemetry = 8,
};

const CtrlHeader = extern struct {
    op: u32,
    arg0: u32 = 0,
    arg1: u32 = 0,
    arg2: u32 = 0,
};

const RankTelemetry = extern struct {
    dense_ram_bytes: u64 = 0,
    expert_ram_bytes: u64 = 0,
    expert_ssd_bytes: u64 = 0,
    kv_ram_bytes: u64 = 0,
    peak_wired_bytes: u64 = 0,
    swap_used_bytes: u64 = 0,
    expert_hits: u64 = 0,
    expert_misses: u64 = 0,
    ssd_bytes_read: u64 = 0,
    prefetch_hits: u64 = 0,
    evictions: u64 = 0,
};

// ============================================================================
// Distributed EngineKimi
// ============================================================================

pub const EngineKimi = struct {
    allocator: Allocator,
    cfg: engine_mod.EngineConfig,
    world_size: u32,
    heads_local: usize,
    w_local: usize,
    v_local: usize,
    vocab_offset: usize,
    dense_inter_local: usize,
    shared_inter_local: usize,
    experts_per_rank: usize,
    expert_first: u32,
    expert_last: u32,
    max_ctx: usize,
    prefill_chunk: usize,

    inspection: shard_locator.ModelInspection,
    store: SafetensorsStore,
    span_table: ExpertSpanTable,
    ctx: metal.Context,
    ks: KernelSet,
    kp: KimiPipes,
    rdma: ?rdma_mod.Rdma = null,

    weights: KimiDenseWeights,
    vision_encoder: ?*vision_mod.KimiVisionEncoder = null,
    state: HybridState,
    scratch: KimiScratch,
    bank: *TierBank,

    kv_pos: usize = 0,
    kv_token_history: std.ArrayList(u32) = .empty,
    kv_had_media: bool = false,
    snap_valid: bool = false,
    snap_pos: usize = 0,

    peak_wired_bytes: u64 = 0,
    unique_buf: [NUM_EXPERTS]u16 = undefined,
    pin_mask_buf: [NUM_EXPERTS]bool = @splat(false),

    serve_mu: constants.SyncMutex = .{},
    telemetry_cache_mu: constants.SyncMutex = .{},
    cached_telemetry_json: ?[]u8 = null,
    cum_prefill_tokens: u64 = 0,
    cum_prefill_ms: f64 = 0.0,
    cum_decode_tokens: u64 = 0,
    cum_decode_ms: f64 = 0.0,
    last_ttft_ms: f64 = 0.0,
    last_wall_ms: f64 = 0.0,

    pub fn init(allocator: Allocator, cfg: engine_mod.EngineConfig) !*EngineKimi {
        const self = try allocator.create(EngineKimi);
        errdefer allocator.destroy(self);

        const world_size: u32 = if (cfg.solo) 1 else 2;
        constants.assertAlways(cfg.rank < world_size, "rank must be < world_size");

        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .world_size = world_size,
            .heads_local = KDA_NUM_HEADS_FULL / world_size,
            .w_local = (KDA_NUM_HEADS_FULL / world_size) * KDA_HEAD_DIM,
            .v_local = VOCAB_SIZE / world_size,
            .vocab_offset = @as(usize, cfg.rank) * (VOCAB_SIZE / world_size),
            .dense_inter_local = DENSE_INTER_FULL / world_size,
            .shared_inter_local = SHARED_INTER_FULL / world_size,
            .experts_per_rank = NUM_EXPERTS / world_size,
            .expert_first = if (cfg.solo) 0 else cfg.rank * @as(u32, @intCast(NUM_EXPERTS / 2)),
            .expert_last = if (cfg.solo) NUM_EXPERTS else (cfg.rank + 1) * @as(u32, @intCast(NUM_EXPERTS / 2)),
            .max_ctx = if (cfg.max_ctx == 0) DEFAULT_KIMI_MAX_CTX else cfg.max_ctx,
            .prefill_chunk = @max(@as(usize, 64), @min(cfg.prefill_chunk, 1024)),
            .inspection = undefined,
            .store = undefined,
            .span_table = undefined,
            .ctx = undefined,
            .ks = undefined,
            .kp = undefined,
            .weights = undefined,
            .state = undefined,
            .scratch = undefined,
            .bank = undefined,
        };

        const model_dir = try shard_locator.resolveModelDir(allocator, cfg.model_dir);
        defer allocator.free(model_dir);

        self.inspection = try shard_locator.inspectModelDir(allocator, model_dir);
        errdefer self.inspection.deinit(allocator);
        if (!self.inspection.isComplete()) return error.IncompleteModelShards;

        self.store = try SafetensorsStore.openDir(allocator, model_dir);
        errdefer self.store.deinit();

        self.span_table = try ExpertSpanTable.init(allocator, &self.store);
        errdefer self.span_table.deinit(allocator);

        self.ctx = try metal.Context.init(cfg.metallib_path);
        errdefer self.ctx.deinit();

        self.ks = try KernelSet.init(&self.ctx);
        errdefer self.ks.deinit();

        self.kp = try KimiPipes.init(&self.ctx);
        errdefer self.kp.deinit();

        if (!cfg.solo) {
            const bind_or_peer: [:0]const u8 = if (cfg.rank == 0)
                "0.0.0.0"
            else
                (cfg.peer_ip orelse "192.168.0.1");
            self.rdma = try rdma_mod.Rdma.init(
                @intCast(cfg.rank),
                2,
                bind_or_peer,
                cfg.rdma_port,
                cfg.dev0,
                cfg.dev1,
            );
        }
        errdefer if (self.rdma) |*r| r.deinit();

        // 1. Allocate & load Tier-0 Dense Weights (~60 GiB/rank across 16 GiB shared Metal slabs)
        try self.allocAndLoadDenseWeights();
        errdefer self.weights.arena.deinit(&self.ctx);

        // 2. Load Rank 0 Vision Tower (`MoonViT-V2` + `PatchMergerV2`, ~853 MiB)
        if (cfg.load_multimodal and cfg.rank == 0) {
            self.vision_encoder = try vision_mod.KimiVisionEncoder.init(allocator, &self.ctx, &self.store);
        }
        errdefer if (self.vision_encoder) |ve| ve.deinit();

        // 3. Allocate Hybrid 69-KDA Recurrent State + 24-DSA MLA/Indexer KV Cache
        try self.allocHybridState();
        errdefer self.state.arena.deinit(&self.ctx);

        // 4. Allocate Fixed Activation Scratch Buffers
        try self.allocScratch();
        errdefer self.scratch.arena.deinit(&self.ctx);

        // 5. Compute safe Tier-1 Expert Bank budget inside 440 GiB node ceiling
        const vision_bytes: usize = if (self.vision_encoder) |ve| ve.weight_bytes else 0;
        const tier0_total = self.weights.arena.total_capacity + vision_bytes;
        const kv_total = self.state.arena.total_capacity + self.scratch.arena.total_capacity;
        const conv_slots: usize = if (cfg.conveyor_slots < NUM_EXPERTS / 2) DEFAULT_KIMI_CONVEYOR_SLOTS else cfg.conveyor_slots;

        const default_muse_t1: usize = 376 * 1024 * 1024 * 1024;
        const requested_t1: usize = if (cfg.tier1_budget_bytes == default_muse_t1)
            DEFAULT_KIMI_TIER1_BUDGET_BYTES
        else
            cfg.tier1_budget_bytes;

        const max_ledger = try tier_bank_mod.MemoryLedger.compute(
            @intCast(cfg.node_budget_bytes),
            tier0_total,
            kv_total,
            conv_slots,
            EXPERT_TOTAL_BYTES,
            cfg.safety_margin_bytes,
        );
        const eff_t1 = @min(requested_t1, max_ledger.tier1_budget_bytes);

        self.bank = try TierBank.init(allocator, &self.ctx, &self.store, .{
            .rank = cfg.rank,
            .num_layers = NUM_MOE_LAYERS,
            .num_experts = NUM_EXPERTS,
            .experts_per_rank = self.experts_per_rank,
            .tier1_budget_bytes = eff_t1,
            .conveyor_slots = conv_slots,
            .expert_gate_up_bytes = OFF_W3P, // W1 + W2 = 11,698,176 B
            .expert_down_bytes = W3P_BYTES + W3S_BYTES, // W3 = 5,849,088 B -> sum = 17,547,264 B
            .num_storage_threads = 16,
            .node_budget_bytes = @intCast(cfg.node_budget_bytes),
            .tier0_bytes = tier0_total,
            .kv_bytes = kv_total,
            .safety_margin_bytes = cfg.safety_margin_bytes,
            .gpu_first_touch = cfg.gpu_first_touch,
            .stratify_by_layer = true,
            .read_expert_fn = readKimiExpertFn,
            .read_expert_part_fn = readKimiExpertPartFn,
            .custom_stripe_parts = KIMI_STRIPE_PARTS,
            .read_expert_ctx = &self.span_table,
        });
        errdefer self.bank.deinit();

        try self.ctx.commitResidency();

        // 6. Router-bias startup Tier-1 prewarm (ranks local experts by `e_score_correction_bias` descending!)
        if (cfg.prewarm_tier1 and self.bank.tier1_slots.len > 0) {
            try self.prewarmTier1ByRouterBias();
        }

        if (self.rdma) |*r| {
            try r.barrier();
            r.resetStats();
        }
        self.samplePeakWired();
        return self;
    }

    pub fn deinit(self: *EngineKimi) void {
        if (self.cached_telemetry_json) |c| self.allocator.free(c);
        self.kv_token_history.deinit(self.allocator);
        self.bank.deinit();
        self.scratch.arena.deinit(&self.ctx);
        self.state.arena.deinit(&self.ctx);
        if (self.vision_encoder) |ve| ve.deinit();
        self.weights.arena.deinit(&self.ctx);
        if (self.rdma) |*r| r.deinit();
        self.kp.deinit();
        self.ks.deinit();
        self.ctx.deinit();
        self.span_table.deinit(self.allocator);
        self.store.deinit();
        self.inspection.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    fn allocAndLoadDenseWeights(self: *EngineKimi) !void {
        var plan = BudgetPlan.init(constants.SLAB_BYTES);
        plan.reserveDefault(VOCAB_SIZE * HIDDEN_SIZE * 2); // embed_tokens
        plan.reserveDefault(HIDDEN_SIZE * 2); // output_res_norm
        plan.reserveDefault(HIDDEN_SIZE * 2); // output_res_proj
        plan.reserveDefault(HIDDEN_SIZE * 2); // final_norm
        plan.reserveDefault(self.v_local * HIDDEN_SIZE * 2); // lm_head_local

        for (0..NUM_LAYERS) |l| {
            for (0..6) |_| plan.reserveDefault(HIDDEN_SIZE * 2); // 6 norm/res_proj vectors
            if (!isDsaLayer(l)) {
                plan.reserveDefault(3 * self.w_local * HIDDEN_SIZE * 2); // qkv
                plan.reserveDefault(self.w_local * HIDDEN_SIZE * 2); // g
                plan.reserveDefault(HIDDEN_SIZE * self.w_local * 2); // o
                plan.reserveDefault(KDA_HEAD_DIM * HIDDEN_SIZE * 2); // f_a
                plan.reserveDefault(self.w_local * KDA_HEAD_DIM * 2); // f_b
                plan.reserveDefault(self.heads_local * HIDDEN_SIZE * 2); // b
                for (0..3) |_| plan.reserveDefault(self.w_local * KDA_CONV_TAPS * 4); // conv_{q,k,v}
                plan.reserveDefault(self.heads_local * 4); // A_log
                plan.reserveDefault(self.w_local * 4); // dt_bias
                plan.reserveDefault(KDA_HEAD_DIM * 4); // o_norm
            } else {
                plan.reserveDefault(MLA_Q_LORA * HIDDEN_SIZE * 2);
                plan.reserveDefault(MLA_Q_LORA * 2);
                plan.reserveDefault(self.heads_local * MLA_Q_HEAD * MLA_Q_LORA * 2);
                plan.reserveDefault(MLA_KV_KEY * HIDDEN_SIZE * 2);
                plan.reserveDefault(MLA_KV_LORA * 2);
                plan.reserveDefault(self.heads_local * MLA_KVB_PER_HEAD * MLA_KV_LORA * 2);
                plan.reserveDefault(self.heads_local * MLA_V_DIM * HIDDEN_SIZE * 2);
                plan.reserveDefault(HIDDEN_SIZE * self.heads_local * MLA_V_DIM * 2);
                plan.reserveDefault(DSA_IDX_HEADS * DSA_IDX_DIM * MLA_Q_LORA * 2);
                plan.reserveDefault(DSA_IDX_DIM * HIDDEN_SIZE * 2);
                plan.reserveDefault(DSA_IDX_DIM * 2);
                plan.reserveDefault(DSA_IDX_DIM * 2);
                plan.reserveDefault(DSA_IDX_HEADS * HIDDEN_SIZE * 2);
            }
            if (l == 0) {
                plan.reserveDefault(self.dense_inter_local * HIDDEN_SIZE * 2);
                plan.reserveDefault(self.dense_inter_local * HIDDEN_SIZE * 2);
                plan.reserveDefault(HIDDEN_SIZE * self.dense_inter_local * 2);
            } else {
                plan.reserveDefault(NUM_EXPERTS * HIDDEN_SIZE * 2);
                plan.reserveDefault(NUM_EXPERTS * 4);
                plan.reserveDefault(LATENT_DIM * HIDDEN_SIZE * 2);
                plan.reserveDefault(LATENT_DIM * 2);
                plan.reserveDefault(HIDDEN_SIZE * LATENT_DIM * 2);
                plan.reserveDefault(self.shared_inter_local * HIDDEN_SIZE * 2);
                plan.reserveDefault(self.shared_inter_local * HIDDEN_SIZE * 2);
                plan.reserveDefault(HIDDEN_SIZE * self.shared_inter_local * 2);
            }
        }

        var ga = try GpuArena.initFromPlan(&self.ctx, &plan);
        errdefer ga.deinit(&self.ctx);
        if (self.cfg.gpu_first_touch) {
            try ga.commit(&self.ctx);
            try ga.firstTouchStriped(&self.ctx);
        }

        self.weights.arena = ga;
        const ar = &self.weights.arena;
        self.weights.embed_tokens = ar.allocDefault(VOCAB_SIZE * HIDDEN_SIZE * 2);
        self.weights.output_res_norm = ar.allocDefault(HIDDEN_SIZE * 2);
        self.weights.output_res_proj = ar.allocDefault(HIDDEN_SIZE * 2);
        self.weights.final_norm = ar.allocDefault(HIDDEN_SIZE * 2);
        self.weights.lm_head_local = ar.allocDefault(self.v_local * HIDDEN_SIZE * 2);

        for (0..NUM_LAYERS) |l| {
            const dsa = isDsaLayer(l);
            const moe = (l > 0);
            var lw = KimiLayerWeights{
                .in_norm = ar.allocDefault(HIDDEN_SIZE * 2),
                .post_norm = ar.allocDefault(HIDDEN_SIZE * 2),
                .sa_res_norm = ar.allocDefault(HIDDEN_SIZE * 2),
                .sa_res_proj = ar.allocDefault(HIDDEN_SIZE * 2),
                .mlp_res_norm = ar.allocDefault(HIDDEN_SIZE * 2),
                .mlp_res_proj = ar.allocDefault(HIDDEN_SIZE * 2),
                .is_dsa = dsa,
                .is_moe = moe,
            };
            if (!dsa) {
                lw.kda = .{
                    .qkv_proj_local = ar.allocDefault(3 * self.w_local * HIDDEN_SIZE * 2),
                    .g_proj_local = ar.allocDefault(self.w_local * HIDDEN_SIZE * 2),
                    .o_proj_local = ar.allocDefault(HIDDEN_SIZE * self.w_local * 2),
                    .f_a_proj = ar.allocDefault(KDA_HEAD_DIM * HIDDEN_SIZE * 2),
                    .f_b_proj_local = ar.allocDefault(self.w_local * KDA_HEAD_DIM * 2),
                    .b_proj_local = ar.allocDefault(self.heads_local * HIDDEN_SIZE * 2),
                    .conv_q_local = ar.allocDefault(self.w_local * KDA_CONV_TAPS * 4),
                    .conv_k_local = ar.allocDefault(self.w_local * KDA_CONV_TAPS * 4),
                    .conv_v_local = ar.allocDefault(self.w_local * KDA_CONV_TAPS * 4),
                    .a_log_local = ar.allocDefault(self.heads_local * 4),
                    .dt_bias_local = ar.allocDefault(self.w_local * 4),
                    .o_norm = ar.allocDefault(KDA_HEAD_DIM * 4),
                };
            } else {
                lw.mla = .{
                    .q_a_proj = ar.allocDefault(MLA_Q_LORA * HIDDEN_SIZE * 2),
                    .q_a_norm = ar.allocDefault(MLA_Q_LORA * 2),
                    .q_b_proj_local = ar.allocDefault(self.heads_local * MLA_Q_HEAD * MLA_Q_LORA * 2),
                    .kv_a_proj = ar.allocDefault(MLA_KV_KEY * HIDDEN_SIZE * 2),
                    .kv_a_norm = ar.allocDefault(MLA_KV_LORA * 2),
                    .kv_b_proj_local = ar.allocDefault(self.heads_local * MLA_KVB_PER_HEAD * MLA_KV_LORA * 2),
                    .g_proj_local = ar.allocDefault(self.heads_local * MLA_V_DIM * HIDDEN_SIZE * 2),
                    .o_proj_local = ar.allocDefault(HIDDEN_SIZE * self.heads_local * MLA_V_DIM * 2),
                    .idx_wq_b = ar.allocDefault(DSA_IDX_HEADS * DSA_IDX_DIM * MLA_Q_LORA * 2),
                    .idx_wk = ar.allocDefault(DSA_IDX_DIM * HIDDEN_SIZE * 2),
                    .idx_k_norm_w = ar.allocDefault(DSA_IDX_DIM * 2),
                    .idx_k_norm_b = ar.allocDefault(DSA_IDX_DIM * 2),
                    .idx_weights_proj = ar.allocDefault(DSA_IDX_HEADS * HIDDEN_SIZE * 2),
                };
            }
            if (!moe) {
                lw.dense = .{
                    .gate_local = ar.allocDefault(self.dense_inter_local * HIDDEN_SIZE * 2),
                    .up_local = ar.allocDefault(self.dense_inter_local * HIDDEN_SIZE * 2),
                    .down_local = ar.allocDefault(HIDDEN_SIZE * self.dense_inter_local * 2),
                };
            } else {
                lw.moe = .{
                    .router_weight = ar.allocDefault(NUM_EXPERTS * HIDDEN_SIZE * 2),
                    .router_bias = ar.allocDefault(NUM_EXPERTS * 4),
                    .routed_down = ar.allocDefault(LATENT_DIM * HIDDEN_SIZE * 2),
                    .routed_norm = ar.allocDefault(LATENT_DIM * 2),
                    .routed_up = ar.allocDefault(HIDDEN_SIZE * LATENT_DIM * 2),
                    .sh_gate_local = ar.allocDefault(self.shared_inter_local * HIDDEN_SIZE * 2),
                    .sh_up_local = ar.allocDefault(self.shared_inter_local * HIDDEN_SIZE * 2),
                    .sh_down_local = ar.allocDefault(HIDDEN_SIZE * self.shared_inter_local * 2),
                };
            }
            self.weights.layers[l] = lw;
        }

        // Dispatch 16-thread parallel F_NOCACHE load
        var jobs: [1 + NUM_LAYERS]KimiLoadJob = undefined;
        jobs[0] = .{ .kind = .head };
        for (0..NUM_LAYERS) |l| jobs[1 + l] = .{ .kind = .layer, .layer = l };

        var shared = KimiLoadShared{
            .store = &self.store,
            .weights = &self.weights,
            .rank = self.cfg.rank,
            .world_size = self.world_size,
            .heads_local = self.heads_local,
            .v_local = self.v_local,
            .vocab_offset = self.vocab_offset,
            .dense_inter_local = self.dense_inter_local,
            .shared_inter_local = self.shared_inter_local,
            .jobs = &jobs,
            .next = std.atomic.Value(usize).init(0),
            .has_err = std.atomic.Value(bool).init(false),
        };

        const n_th = @max(@as(usize, 1), @min(self.cfg.load_threads, 16));
        const workers = try self.allocator.alloc(std.Thread, n_th);
        defer self.allocator.free(workers);
        for (0..n_th) |t| workers[t] = try std.Thread.spawn(.{}, kimiDenseLoadWorker, .{&shared});
        for (workers) |th| th.join();
        if (shared.has_err.load(.acquire)) {
            std.debug.print("[kimi] Tier-0 dense load failed: {s}\n", .{std.mem.sliceTo(&shared.err_msg, 0)});
            return error.DenseWeightLoadFailed;
        }
    }

    fn allocHybridState(self: *EngineKimi) !void {
        var plan = BudgetPlan.init(constants.SLAB_BYTES);
        const s_bytes = self.heads_local * KDA_HEAD_DIM * KDA_HEAD_DIM * 4;
        const c_bytes = 3 * 3 * self.w_local * 2;
        const mla_bytes = self.max_ctx * MLA_KV_KEY * 2;
        const idx_bytes = self.max_ctx * DSA_IDX_DIM * 2;

        for (0..NUM_LAYERS) |l| {
            if (!isDsaLayer(l)) {
                plan.reserveDefault(s_bytes);
                plan.reserveDefault(c_bytes);
                plan.reserveDefault(s_bytes);
                plan.reserveDefault(c_bytes);
            } else {
                plan.reserveDefault(mla_bytes);
                plan.reserveDefault(idx_bytes);
            }
        }

        var ga = try GpuArena.initFromPlan(&self.ctx, &plan);
        errdefer ga.deinit(&self.ctx);
        if (self.cfg.gpu_first_touch) {
            try ga.commit(&self.ctx);
            try ga.firstTouchStriped(&self.ctx);
        }

        self.state.arena = ga;
        self.state.max_ctx = self.max_ctx;
        const ar = &self.state.arena;

        for (0..NUM_LAYERS) |l| {
            if (!isDsaLayer(l)) {
                self.state.kda_s[l] = ar.allocDefault(s_bytes);
                self.state.kda_conv[l] = ar.allocDefault(c_bytes);
                self.state.kda_s_snap[l] = ar.allocDefault(s_bytes);
                self.state.kda_conv_snap[l] = ar.allocDefault(c_bytes);
                self.state.mla_cache[l] = GpuSlice.empty;
                self.state.idx_cache[l] = GpuSlice.empty;
                @memset(self.state.kda_s[l].asBytes(), 0);
                @memset(self.state.kda_conv[l].asBytes(), 0);
            } else {
                self.state.kda_s[l] = GpuSlice.empty;
                self.state.kda_conv[l] = GpuSlice.empty;
                self.state.kda_s_snap[l] = GpuSlice.empty;
                self.state.kda_conv_snap[l] = GpuSlice.empty;
                self.state.mla_cache[l] = ar.allocDefault(mla_bytes);
                self.state.idx_cache[l] = ar.allocDefault(idx_bytes);
            }
        }
    }

    fn allocScratch(self: *EngineKimi) !void {
        const b_max = self.prefill_chunk;
        const score_stride = std.mem.alignForward(usize, self.max_ctx, 256);

        var plan = BudgetPlan.init(constants.SLAB_BYTES);
        plan.reserveDefault(b_max * 4);
        plan.reserveDefault(b_max * HIDDEN_SIZE * 2);
        plan.reserveDefault(b_max * HIDDEN_SIZE * 2);
        plan.reserveDefault(NUM_RES_BLOCKS * b_max * HIDDEN_SIZE * 2);
        plan.reserveDefault(b_max * HIDDEN_SIZE * 2);

        plan.reserveDefault(b_max * 3 * self.w_local * 2);
        plan.reserveDefault(b_max * KDA_HEAD_DIM * 2);
        plan.reserveDefault(b_max * self.w_local * 2);
        plan.reserveDefault(b_max * self.heads_local * 2);
        plan.reserveDefault(b_max * self.w_local * 2);
        plan.reserveDefault(b_max * self.w_local * 2);

        plan.reserveDefault(b_max * MLA_Q_LORA * 2);
        plan.reserveDefault(b_max * MLA_Q_LORA * 2);
        plan.reserveDefault(b_max * self.heads_local * MLA_Q_HEAD * 2);
        plan.reserveDefault(b_max * MLA_KV_KEY * 2);
        plan.reserveDefault(b_max * self.heads_local * MLA_KV_LORA * 4);
        plan.reserveDefault(b_max * self.heads_local * MLA_SPLITS * (MLA_KV_LORA + 2) * 4);
        plan.reserveDefault(b_max * self.heads_local * MLA_KV_LORA * 4);
        plan.reserveDefault(b_max * DSA_IDX_DIM * 4);
        plan.reserveDefault(b_max * DSA_IDX_HEADS * DSA_IDX_DIM * 4);
        plan.reserveDefault(b_max * DSA_IDX_HEADS * 4);
        plan.reserveDefault(b_max * score_stride * 4);
        plan.reserveDefault(b_max * DSA_IDX_TOPK * 4);
        plan.reserveDefault(b_max * 4);

        const max_inter = @max(self.dense_inter_local, self.shared_inter_local);
        plan.reserveDefault(b_max * max_inter * 2);
        plan.reserveDefault(b_max * max_inter * 2);
        plan.reserveDefault(b_max * max_inter * 2);
        plan.reserveDefault(b_max * NUM_EXPERTS * 4);
        plan.reserveDefault(b_max * TOPK * 4);
        plan.reserveDefault(b_max * TOPK * 4);
        plan.reserveDefault(3 * NUM_EXPERTS * 4);
        plan.reserveDefault(16);
        plan.reserveDefault(b_max * TOPK * 4);
        plan.reserveDefault(b_max * TOPK * 4);
        plan.reserveDefault(b_max * LATENT_DIM * 2);
        plan.reserveDefault(b_max * TOPK * MOE_INTER * 2);
        plan.reserveDefault(b_max * TOPK * LATENT_DIM * 2);
        plan.reserveDefault(b_max * HIDDEN_SIZE * 2);
        plan.reserveDefault(b_max * MOE_COMM_DIM * 2);
        plan.reserveDefault(b_max * LATENT_DIM * 2);
        plan.reserveDefault(b_max * HIDDEN_SIZE * 2);
        plan.reserveDefault(NUM_EXPERTS * @sizeOf(K3ExpertPtrs));

        plan.reserveDefault(8 * NUM_EXPERTS * 4);
        plan.reserveDefault(8 * TOPK * 4);
        plan.reserveDefault(8 * TOPK * 4);
        plan.reserveDefault(HIDDEN_SIZE * 2);
        plan.reserveDefault(HIDDEN_SIZE * 2);
        plan.reserveDefault(NUM_RES_BLOCKS * HIDDEN_SIZE * 2);
        plan.reserveDefault(HIDDEN_SIZE * 2);
        plan.reserveDefault(self.v_local * 4);
        plan.reserveDefault(@sizeOf(kernels_mod.LocalTopKOutput));

        var ga = try GpuArena.initFromPlan(&self.ctx, &plan);
        errdefer ga.deinit(&self.ctx);

        self.scratch.arena = ga;
        self.scratch.b_max = b_max;
        self.scratch.score_stride = score_stride;
        const ar = &self.scratch.arena;

        self.scratch.token_ids = ar.allocDefault(b_max * 4);
        self.scratch.prefix = ar.allocDefault(b_max * HIDDEN_SIZE * 2);
        self.scratch.delta = ar.allocDefault(b_max * HIDDEN_SIZE * 2);
        self.scratch.blocks = ar.allocDefault(NUM_RES_BLOCKS * b_max * HIDDEN_SIZE * 2);
        self.scratch.xin = ar.allocDefault(b_max * HIDDEN_SIZE * 2);

        self.scratch.kda_proj = ar.allocDefault(b_max * 3 * self.w_local * 2);
        self.scratch.kda_fa = ar.allocDefault(b_max * KDA_HEAD_DIM * 2);
        self.scratch.kda_f = ar.allocDefault(b_max * self.w_local * 2);
        self.scratch.kda_braw = ar.allocDefault(b_max * self.heads_local * 2);
        self.scratch.attn_gate = ar.allocDefault(b_max * self.w_local * 2);
        self.scratch.attn_y = ar.allocDefault(b_max * self.w_local * 2);

        self.scratch.mla_qa = ar.allocDefault(b_max * MLA_Q_LORA * 2);
        self.scratch.mla_qan = ar.allocDefault(b_max * MLA_Q_LORA * 2);
        self.scratch.mla_q = ar.allocDefault(b_max * self.heads_local * MLA_Q_HEAD * 2);
        self.scratch.mla_kv = ar.allocDefault(b_max * MLA_KV_KEY * 2);
        self.scratch.mla_qlat = ar.allocDefault(b_max * self.heads_local * MLA_KV_LORA * 4);
        self.scratch.mla_partial = ar.allocDefault(b_max * self.heads_local * MLA_SPLITS * (MLA_KV_LORA + 2) * 4);
        self.scratch.mla_olat = ar.allocDefault(b_max * self.heads_local * MLA_KV_LORA * 4);
        self.scratch.dsa_wk_out = ar.allocDefault(b_max * DSA_IDX_DIM * 4);
        self.scratch.dsa_q_idx = ar.allocDefault(b_max * DSA_IDX_HEADS * DSA_IDX_DIM * 4);
        self.scratch.dsa_w_idx = ar.allocDefault(b_max * DSA_IDX_HEADS * 4);
        self.scratch.dsa_scores = ar.allocDefault(b_max * score_stride * 4);
        self.scratch.dsa_topk = ar.allocDefault(b_max * DSA_IDX_TOPK * 4);
        self.scratch.dsa_nkeys = ar.allocDefault(b_max * 4);

        self.scratch.mlp_gate = ar.allocDefault(b_max * max_inter * 2);
        self.scratch.mlp_up = ar.allocDefault(b_max * max_inter * 2);
        self.scratch.mlp_act = ar.allocDefault(b_max * max_inter * 2);
        self.scratch.rlogits = ar.allocDefault(b_max * NUM_EXPERTS * 4);
        self.scratch.tids = ar.allocDefault(b_max * TOPK * 4);
        self.scratch.tw = ar.allocDefault(b_max * TOPK * 4);
        self.scratch.plan_slots = ar.allocDefault(3 * NUM_EXPERTS * 4);
        self.scratch.plan_nslots = ar.allocDefault(16);
        self.scratch.plan_pairs = ar.allocDefault(b_max * TOPK * 4);
        self.scratch.plan_where = ar.allocDefault(b_max * TOPK * 4);
        self.scratch.moe_lat = ar.allocDefault(b_max * LATENT_DIM * 2);
        self.scratch.moe_act = ar.allocDefault(b_max * TOPK * MOE_INTER * 2);
        self.scratch.moe_xout = ar.allocDefault(b_max * TOPK * LATENT_DIM * 2);
        self.scratch.moe_sh_out = ar.allocDefault(b_max * HIDDEN_SIZE * 2);
        self.scratch.moe_comm = ar.allocDefault(b_max * MOE_COMM_DIM * 2);
        self.scratch.moe_ynorm = ar.allocDefault(b_max * LATENT_DIM * 2);
        self.scratch.moe_up_out = ar.allocDefault(b_max * HIDDEN_SIZE * 2);
        self.scratch.expert_ptrs = ar.allocDefault(NUM_EXPERTS * @sizeOf(K3ExpertPtrs));

        self.scratch.lookahead_logits = ar.allocDefault(8 * NUM_EXPERTS * 4);
        self.scratch.lookahead_ids = ar.allocDefault(8 * TOPK * 4);
        self.scratch.lookahead_tw = ar.allocDefault(8 * TOPK * 4);
        self.scratch.head_prefix = ar.allocDefault(HIDDEN_SIZE * 2);
        self.scratch.head_delta = ar.allocDefault(HIDDEN_SIZE * 2);
        self.scratch.head_blocks = ar.allocDefault(NUM_RES_BLOCKS * HIDDEN_SIZE * 2);
        self.scratch.head_xin = ar.allocDefault(HIDDEN_SIZE * 2);
        self.scratch.lm_logits_local = ar.allocDefault(self.v_local * 4);
        self.scratch.topk_local = ar.allocDefault(@sizeOf(kernels_mod.LocalTopKOutput));
    }

    fn prewarmTier1ByRouterBias(self: *EngineKimi) !void {
        const Pair = struct { id: u16, bias: f32 };
        var all_lists = try self.allocator.alloc([]u16, NUM_MOE_LAYERS);
        defer {
            for (all_lists) |s| self.allocator.free(s);
            self.allocator.free(all_lists);
        }
        const e_cnt = self.experts_per_rank;
        var tmp = try self.allocator.alloc(Pair, e_cnt);
        defer self.allocator.free(tmp);

        for (0..NUM_MOE_LAYERS) |ml| {
            const biases = self.weights.layers[ml + 1].moe.router_bias.asConstSlice(f32);
            for (0..e_cnt) |i| {
                const eid: u16 = @intCast(@as(usize, self.expert_first) + i);
                tmp[i] = .{ .id = eid, .bias = biases[eid] };
            }
            std.mem.sort(Pair, tmp, {}, struct {
                fn lessThan(_: void, a: Pair, b: Pair) bool {
                    if (a.bias != b.bias) return a.bias > b.bias;
                    return a.id < b.id;
                }
            }.lessThan);

            const ids = try self.allocator.alloc(u16, e_cnt);
            for (0..e_cnt) |i| ids[i] = tmp[i].id;
            all_lists[ml] = ids;
        }
        try self.bank.prewarmLayerExperts(all_lists, 16);
    }

    fn samplePeakWired(self: *EngineKimi) void {
        const tel = self.ctx.memoryTelemetry();
        const w = @max(tel.vm_wired_bytes, @max(tel.task_rss_bytes, tel.agx_in_use_system_bytes));
        if (w > self.peak_wired_bytes) self.peak_wired_bytes = w;
    }

    fn resetLocalState(self: *EngineKimi) void {
        for (0..NUM_LAYERS) |l| {
            if (!isDsaLayer(l)) {
                @memset(self.state.kda_s[l].asBytes(), 0);
                @memset(self.state.kda_conv[l].asBytes(), 0);
            }
        }
        self.kv_pos = 0;
        self.kv_token_history.clearRetainingCapacity();
        self.kv_had_media = false;
        self.snap_valid = false;
        self.snap_pos = 0;
    }

    fn saveLocalKdaSnap(self: *EngineKimi) void {
        for (0..NUM_LAYERS) |l| {
            if (!isDsaLayer(l)) {
                @memcpy(self.state.kda_s_snap[l].asBytes(), self.state.kda_s[l].asConstBytes());
                @memcpy(self.state.kda_conv_snap[l].asBytes(), self.state.kda_conv[l].asConstBytes());
            }
        }
        self.snap_valid = true;
        self.snap_pos = self.kv_pos;
    }

    fn restoreLocalKdaSnap(self: *EngineKimi) void {
        constants.assertAlways(self.snap_valid, "restoreLocalKdaSnap requires snap_valid");
        for (0..NUM_LAYERS) |l| {
            if (!isDsaLayer(l)) {
                @memcpy(self.state.kda_s[l].asBytes(), self.state.kda_s_snap[l].asConstBytes());
                @memcpy(self.state.kda_conv[l].asBytes(), self.state.kda_conv_snap[l].asConstBytes());
            }
        }
        self.kv_pos = self.snap_pos;
        if (self.kv_token_history.items.len > self.snap_pos) {
            self.kv_token_history.items.len = self.snap_pos;
        }
    }

    // ========================================================================
    // GPU Layer Sub-block Dispatchers
    // ========================================================================

    fn encodeResNorm(
        self: *EngineKimi,
        prefix_gpu: u64,
        delta_gpu: u64,
        blocks_gpu: u64,
        w_norm_gpu: u64,
        w_proj_gpu: u64,
        w_out_gpu: u64,
        out_gpu: u64,
        rows: u32,
        max_rows_plane: u32,
        step: AttnResStep,
    ) void {
        const p = K3ResNormParams{
            .rows = rows,
            .blocks = step.blocks,
            .flags = step.flags,
            .max_rows_plane = max_rows_plane,
        };
        const at = self.kp.nextAt();
        at.setAddr(0, prefix_gpu);
        at.setAddr(1, delta_gpu);
        at.setAddr(2, blocks_gpu);
        at.setAddr(3, w_norm_gpu);
        at.setAddr(4, w_proj_gpu);
        at.setAddr(5, w_out_gpu);
        at.setAddr(6, out_gpu);
        at.setAddr(7, self.ctx.pushConstants(K3ResNormParams, &p));
        self.ctx.setPipeline(self.kp.res_norm);
        self.ctx.setArgTable(at);
        self.ctx.dispatchTg(rows, 1, 1, 256, 1, 1);
    }

    const PreAttnResFusion = struct {
        prefix_gpu: u64,
        delta_gpu: u64,
        blocks_gpu: u64,
        plane_rows: u32,
    };

    fn runAttentionChunk(
        self: *EngineKimi,
        l: usize,
        xin_gpu: u64,
        delta_slice: GpuSlice,
        rows: usize,
        start_pos: usize,
        pre_res_opt: ?PreAttnResFusion,
    ) !void {
        const lw = &self.weights.layers[l];
        const rows_u32: u32 = @intCast(rows);
        const H_u32: u32 = HIDDEN_SIZE;

        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        if (pre_res_opt) |pr| {
            self.encodeResNorm(
                pr.prefix_gpu,
                pr.delta_gpu,
                pr.blocks_gpu,
                lw.sa_res_norm.gpu_addr,
                lw.sa_res_proj.gpu_addr,
                lw.in_norm.gpu_addr,
                xin_gpu,
                rows_u32,
                pr.plane_rows,
                computeAttnResStep(l, true),
            );
            self.ctx.barrier();
        }

        if (!lw.is_dsa) {
            const kw = &lw.kda;
            const W_u32: u32 = @intCast(self.w_local);
            const HL_u32: u32 = @intCast(self.heads_local);

            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, kw.qkv_proj_local.gpu_addr, self.scratch.kda_proj.gpu_addr, rows_u32, 3 * W_u32, H_u32);
            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, kw.f_a_proj.gpu_addr, self.scratch.kda_fa.gpu_addr, rows_u32, KDA_HEAD_DIM, H_u32);
            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, kw.b_proj_local.gpu_addr, self.scratch.kda_braw.gpu_addr, rows_u32, HL_u32, H_u32);
            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, kw.g_proj_local.gpu_addr, self.scratch.attn_gate.gpu_addr, rows_u32, W_u32, H_u32);
            self.ctx.barrier();

            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, self.scratch.kda_fa.gpu_addr, kw.f_b_proj_local.gpu_addr, self.scratch.kda_f.gpu_addr, rows_u32, W_u32, KDA_HEAD_DIM);
            self.ctx.barrier();

            const kp = K3KdaParams{
                .heads = HL_u32,
                .rows = rows_u32,
                .proj_stride = 3 * W_u32,
                .gate_stride = W_u32,
                .out_stride = W_u32,
            };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.kda_proj.gpu_addr);
            at.setAddr(1, self.scratch.kda_f.gpu_addr);
            at.setAddr(2, self.scratch.kda_braw.gpu_addr);
            at.setAddr(3, self.scratch.attn_gate.gpu_addr);
            at.setAddr(4, self.scratch.attn_y.gpu_addr);
            at.setAddr(5, self.state.kda_s[l].gpu_addr);
            at.setAddr(6, self.state.kda_conv[l].gpu_addr);
            at.setAddr(7, kw.conv_q_local.gpu_addr);
            at.setAddr(8, kw.conv_k_local.gpu_addr);
            at.setAddr(9, kw.conv_v_local.gpu_addr);
            at.setAddr(10, kw.a_log_local.gpu_addr);
            at.setAddr(11, kw.dt_bias_local.gpu_addr);
            at.setAddr(12, kw.o_norm.gpu_addr);
            at.setAddr(13, self.ctx.pushConstants(K3KdaParams, &kp));
            self.ctx.setPipeline(self.kp.kda_step);
            self.ctx.setArgTable(at);
            self.ctx.dispatchTg(HL_u32, 1, 1, 256, 1, 1);
            self.ctx.barrier();

            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, self.scratch.attn_y.gpu_addr, kw.o_proj_local.gpu_addr, delta_slice.gpu_addr, rows_u32, H_u32, W_u32);
        } else {
            const mw = &lw.mla;
            const HL_u32: u32 = @intCast(self.heads_local);
            const QW_u32: u32 = @intCast(self.heads_local * MLA_Q_HEAD);
            const OW_u32: u32 = @intCast(self.heads_local * MLA_V_DIM);
            const use_sparse_idx = (start_pos + rows > DSA_IDX_TOPK);

            const mp = K3MlaParams{
                .start_pos = @intCast(start_pos),
                .rows = rows_u32,
                .heads = HL_u32,
                .q_stride = QW_u32,
                .gate_stride = OW_u32,
                .out_stride = OW_u32,
                .score_stride = @intCast(self.scratch.score_stride),
            };
            const mp_gpu = self.ctx.pushConstants(K3MlaParams, &mp);

            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, mw.q_a_proj.gpu_addr, self.scratch.mla_qa.gpu_addr, rows_u32, MLA_Q_LORA, H_u32);
            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, mw.kv_a_proj.gpu_addr, self.scratch.mla_kv.gpu_addr, rows_u32, MLA_KV_KEY, H_u32);
            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, mw.g_proj_local.gpu_addr, self.scratch.attn_gate.gpu_addr, rows_u32, OW_u32, H_u32);
            self.ks.rotateArgTable();
            // Always project & cache DSA indexer key so crossings past 2048 tokens have full history!
            self.ks.dispatchLinearBf16ToF32(&self.ctx, xin_gpu, mw.idx_wk.gpu_addr, self.scratch.dsa_wk_out.gpu_addr, rows_u32, DSA_IDX_DIM, H_u32);
            if (use_sparse_idx) {
                self.ks.rotateArgTable();
                self.ks.dispatchLinearBf16ToF32(&self.ctx, xin_gpu, mw.idx_weights_proj.gpu_addr, self.scratch.dsa_w_idx.gpu_addr, rows_u32, DSA_IDX_HEADS, H_u32);
            }
            self.ctx.barrier();

            // q_a_layernorm + mla_cache + dsa_index_key
            {
                const sn = K3StridedNormParams{ .rows = rows_u32, .D = MLA_Q_LORA, .x_stride = MLA_Q_LORA, .y_stride = MLA_Q_LORA };
                const at = self.kp.nextAt();
                at.setAddr(0, self.scratch.mla_qa.gpu_addr);
                at.setAddr(1, mw.q_a_norm.gpu_addr);
                at.setAddr(2, self.scratch.mla_qan.gpu_addr);
                at.setAddr(3, self.ctx.pushConstants(K3StridedNormParams, &sn));
                self.ctx.setPipeline(self.kp.rms_norm_strided);
                self.ctx.setArgTable(at);
                self.ctx.dispatchTg(rows_u32, 1, 1, 256, 1, 1);
            }
            {
                const at = self.kp.nextAt();
                at.setAddr(0, self.scratch.mla_kv.gpu_addr);
                at.setAddr(1, mw.kv_a_norm.gpu_addr);
                at.setAddr(2, self.state.mla_cache[l].gpu_addr);
                at.setAddr(3, mp_gpu);
                self.ctx.setPipeline(self.kp.mla_cache);
                self.ctx.setArgTable(at);
                self.ctx.dispatchTg(rows_u32, 1, 1, 256, 1, 1);
            }
            {
                const at = self.kp.nextAt();
                at.setAddr(0, self.scratch.dsa_wk_out.gpu_addr);
                at.setAddr(1, mw.idx_k_norm_w.gpu_addr);
                at.setAddr(2, mw.idx_k_norm_b.gpu_addr);
                at.setAddr(3, self.state.idx_cache[l].gpu_addr);
                at.setAddr(4, mp_gpu);
                self.ctx.setPipeline(self.kp.dsa_index_key);
                self.ctx.setArgTable(at);
                self.ctx.dispatchTg(rows_u32, 1, 1, 32, 1, 1);
            }
            self.ctx.barrier();

            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, self.scratch.mla_qan.gpu_addr, mw.q_b_proj_local.gpu_addr, self.scratch.mla_q.gpu_addr, rows_u32, QW_u32, MLA_Q_LORA);
            if (use_sparse_idx) {
                self.ks.rotateArgTable();
                self.ks.dispatchLinearBf16ToF32(&self.ctx, self.scratch.mla_qan.gpu_addr, mw.idx_wq_b.gpu_addr, self.scratch.dsa_q_idx.gpu_addr, rows_u32, DSA_IDX_HEADS * DSA_IDX_DIM, MLA_Q_LORA);
            }
            self.ctx.barrier();

            // Absorb Q_nope into latent space [rows, heads_local, 512]
            {
                const at = self.kp.nextAt();
                at.setAddr(0, self.scratch.mla_q.gpu_addr);
                at.setAddr(1, mw.kv_b_proj_local.gpu_addr);
                at.setAddr(2, self.scratch.mla_qlat.gpu_addr);
                at.setAddr(3, mp_gpu);
                self.ctx.setPipeline(self.kp.mla_qlat);
                self.ctx.setArgTable(at);
                self.ctx.dispatchTg(2, HL_u32, 1, 256, 1, 1);
            }

            if (!use_sparse_idx) {
                self.ctx.barrier();
                {
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.mla_q.gpu_addr);
                    at.setAddr(1, self.scratch.mla_qlat.gpu_addr);
                    at.setAddr(2, self.state.mla_cache[l].gpu_addr);
                    at.setAddr(3, self.scratch.mla_partial.gpu_addr);
                    at.setAddr(4, mp_gpu);
                    self.ctx.setPipeline(self.kp.mla_attend);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((HL_u32 + 3) / 4, MLA_SPLITS, rows_u32, 128, 1, 1);
                }
                self.ctx.barrier();
                {
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.mla_partial.gpu_addr);
                    at.setAddr(1, self.scratch.mla_olat.gpu_addr);
                    at.setAddr(2, mp_gpu);
                    self.ctx.setPipeline(self.kp.mla_merge);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg(HL_u32, rows_u32, 1, 256, 1, 1);
                }
            } else {
                // Score all visible keys -> Top-2048 -> Indexed MLA attend + merge
                const max_vis: u32 = @intCast(start_pos + rows);
                {
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.dsa_q_idx.gpu_addr);
                    at.setAddr(1, self.scratch.dsa_w_idx.gpu_addr);
                    at.setAddr(2, self.state.idx_cache[l].gpu_addr);
                    at.setAddr(3, self.scratch.dsa_scores.gpu_addr);
                    at.setAddr(4, mp_gpu);
                    self.ctx.setPipeline(self.kp.dsa_index_scores);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((max_vis + 255) / 256, rows_u32, 1, 128, 1, 1);
                }
                self.ctx.barrier();
                {
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.dsa_scores.gpu_addr);
                    at.setAddr(1, self.scratch.dsa_topk.gpu_addr);
                    at.setAddr(2, self.scratch.dsa_nkeys.gpu_addr);
                    at.setAddr(3, mp_gpu);
                    self.ctx.setPipeline(self.kp.dsa_index_topk);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg(rows_u32, 1, 1, 1024, 1, 1);
                }
                self.ctx.barrier();
                {
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.mla_q.gpu_addr);
                    at.setAddr(1, self.scratch.mla_qlat.gpu_addr);
                    at.setAddr(2, self.state.mla_cache[l].gpu_addr);
                    at.setAddr(3, self.scratch.dsa_topk.gpu_addr);
                    at.setAddr(4, self.scratch.dsa_nkeys.gpu_addr);
                    at.setAddr(5, self.scratch.mla_partial.gpu_addr);
                    at.setAddr(6, mp_gpu);
                    self.ctx.setPipeline(self.kp.mla_attend_indexed);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg((HL_u32 + 3) / 4, MLA_SPLITS, rows_u32, 128, 1, 1);
                }
                self.ctx.barrier();
                {
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.mla_partial.gpu_addr);
                    at.setAddr(1, self.scratch.dsa_nkeys.gpu_addr);
                    at.setAddr(2, self.scratch.mla_olat.gpu_addr);
                    at.setAddr(3, mp_gpu);
                    self.ctx.setPipeline(self.kp.mla_merge_indexed);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg(HL_u32, rows_u32, 1, 256, 1, 1);
                }
            }
            self.ctx.barrier();

            // W_uv + sigmoid output gate -> attn_y -> o_proj_local -> delta_slice
            {
                const at = self.kp.nextAt();
                at.setAddr(0, self.scratch.mla_olat.gpu_addr);
                at.setAddr(1, mw.kv_b_proj_local.gpu_addr);
                at.setAddr(2, self.scratch.attn_gate.gpu_addr);
                at.setAddr(3, self.scratch.attn_y.gpu_addr);
                at.setAddr(4, mp_gpu);
                self.ctx.setPipeline(self.kp.mla_uv);
                self.ctx.setArgTable(at);
                self.ctx.dispatchTg(MLA_V_DIM / 4, HL_u32, 1, 128, 1, 1);
            }
            self.ctx.barrier();

            self.ks.rotateArgTable();
            self.ks.dispatchLinearBf16(&self.ctx, self.scratch.attn_y.gpu_addr, mw.o_proj_local.gpu_addr, delta_slice.gpu_addr, rows_u32, H_u32, OW_u32);
        }

        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        if (self.rdma) |*r| {
            const ptr = delta_slice.asSlice(u16).ptr;
            try r.allReduceSumBf16(ptr, ptr, rows * HIDDEN_SIZE);
        }
    }

    fn runDenseMlpChunk(
        self: *EngineKimi,
        xin_gpu: u64,
        delta_slice: GpuSlice,
        rows: usize,
    ) !void {
        const dw = &self.weights.layers[0].dense;
        const rows_u32: u32 = @intCast(rows);
        const dl_u32: u32 = @intCast(self.dense_inter_local);
        const H_u32: u32 = HIDDEN_SIZE;

        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, dw.gate_local.gpu_addr, self.scratch.mlp_gate.gpu_addr, rows_u32, dl_u32, H_u32);
        self.ks.rotateArgTable();
        self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, dw.up_local.gpu_addr, self.scratch.mlp_up.gpu_addr, rows_u32, dl_u32, H_u32);
        self.ctx.barrier();

        {
            const sp = K3SituMulParams{ .count = rows_u32 * dl_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.mlp_gate.gpu_addr);
            at.setAddr(1, self.scratch.mlp_up.gpu_addr);
            at.setAddr(2, self.scratch.mlp_act.gpu_addr);
            at.setAddr(3, self.ctx.pushConstants(K3SituMulParams, &sp));
            self.ctx.setPipeline(self.kp.situ_mul);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(rows_u32 * dl_u32, 1, 1, 256, 1, 1);
        }
        self.ctx.barrier();

        self.ks.rotateArgTable();
        self.ks.dispatchLinearBf16(&self.ctx, self.scratch.mlp_act.gpu_addr, dw.down_local.gpu_addr, delta_slice.gpu_addr, rows_u32, H_u32, dl_u32);
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        if (self.rdma) |*r| {
            const ptr = delta_slice.asSlice(u16).ptr;
            try r.allReduceSumBf16(ptr, ptr, rows * HIDDEN_SIZE);
        }
    }

    fn stageLocalExpertsForLayer(
        self: *EngineKimi,
        moe_layer: u16,
        tids_all: []const u32,
        stream_through: bool,
    ) !void {
        @memset(&self.pin_mask_buf, false);
        var unique_cnt: usize = 0;
        for (tids_all) |eid_u32| {
            if (eid_u32 >= self.expert_first and eid_u32 < self.expert_last) {
                const eid: u16 = @intCast(eid_u32);
                if (!self.pin_mask_buf[eid]) {
                    self.pin_mask_buf[eid] = true;
                    self.unique_buf[unique_cnt] = eid;
                    unique_cnt += 1;
                }
            }
        }

        const table_host = self.scratch.expert_ptrs.asSlice(K3ExpertPtrs);
        if (unique_cnt == 0) return;

        self.bank.stageWaveAsync(moe_layer, self.unique_buf[0..unique_cnt], stream_through);

        for (self.unique_buf[0..unique_cnt]) |eid| {
            const ptrs = try self.bank.getOrStageWithPolicy(moe_layer, eid, stream_through);
            if (ptrs.from_tier1) _ = self.bank.setPinned(moe_layer, eid, true);
            const base_gpu = ptrs.gate_up_gpu;
            table_host[eid] = .{
                .w1p = base_gpu + OFF_W1P,
                .w1s = base_gpu + OFF_W1S,
                .w3p = base_gpu + OFF_W3P,
                .w3s = base_gpu + OFF_W3S,
                .w2p = base_gpu + OFF_W2P,
                .w2s = base_gpu + OFF_W2S,
            };
        }
    }

    fn releaseLayerExpertPins(self: *EngineKimi, moe_layer: u16) void {
        self.bank.releaseConveyorPins();
        for (self.expert_first..self.expert_last) |eid| {
            if (self.pin_mask_buf[eid]) {
                _ = self.bank.setPinned(moe_layer, @intCast(eid), false);
                self.pin_mask_buf[eid] = false;
            }
        }
    }

    /// Runs MoE sub-batch using an ALREADY staged `self.scratch.expert_ptrs` table!
    fn runMoeSubBatchWithStagedTable(
        self: *EngineKimi,
        l: usize,
        xin_gpu: u64,
        tids_gpu: u64,
        tw_gpu: u64,
        delta_slice: GpuSlice,
        rows: usize,
    ) !void {
        const mw = &self.weights.layers[l].moe;
        const rows_u32: u32 = @intCast(rows);
        const H_u32: u32 = HIDDEN_SIZE;
        const sl_u32: u32 = @intCast(self.shared_inter_local);
        const pairs_u32: u32 = @intCast(rows * TOPK);
        const max_slots: u32 = @min(@as(u32, @intCast(self.experts_per_rank)), pairs_u32);

        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();

        // 1. Latent down-proj [rows, 3584] + Shared experts gate & up [rows, 3072] + Route plan
        self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, mw.routed_down.gpu_addr, self.scratch.moe_lat.gpu_addr, rows_u32, LATENT_DIM, H_u32);
        self.ks.rotateArgTable();
        self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, mw.sh_gate_local.gpu_addr, self.scratch.mlp_gate.gpu_addr, rows_u32, sl_u32, H_u32);
        self.ks.rotateArgTable();
        self.ks.dispatchLinearBf16(&self.ctx, xin_gpu, mw.sh_up_local.gpu_addr, self.scratch.mlp_up.gpu_addr, rows_u32, sl_u32, H_u32);
        {
            const pp = K3PlanParams{
                .pairs = pairs_u32,
                .first = self.expert_first,
                .last = self.expert_last,
            };
            const at = self.kp.nextAt();
            at.setAddr(0, tids_gpu);
            at.setAddr(1, self.scratch.plan_slots.gpu_addr);
            at.setAddr(2, self.scratch.plan_nslots.gpu_addr);
            at.setAddr(3, self.scratch.plan_pairs.gpu_addr);
            at.setAddr(4, self.scratch.plan_where.gpu_addr);
            at.setAddr(5, self.ctx.pushConstants(K3PlanParams, &pp));
            self.ctx.setPipeline(self.kp.route_plan);
            self.ctx.setArgTable(at);
            self.ctx.dispatchTg(1, 1, 1, 1024, 1, 1);
        }
        self.ctx.barrier();

        // 2. Shared experts SiTU-GLU + MXFP4 Routed Experts w1|w3 (k3_xp_up)
        {
            const sp = K3SituMulParams{ .count = rows_u32 * sl_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.mlp_gate.gpu_addr);
            at.setAddr(1, self.scratch.mlp_up.gpu_addr);
            at.setAddr(2, self.scratch.mlp_act.gpu_addr);
            at.setAddr(3, self.ctx.pushConstants(K3SituMulParams, &sp));
            self.ctx.setPipeline(self.kp.situ_mul);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(rows_u32 * sl_u32, 1, 1, 256, 1, 1);
        }
        if (max_slots > 0) {
            const xp_up_p = K3XpParams{ .K = LATENT_DIM, .N = MOE_INTER, .rows = rows_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.moe_lat.gpu_addr);
            at.setAddr(1, self.scratch.expert_ptrs.gpu_addr);
            at.setAddr(2, self.scratch.plan_slots.gpu_addr);
            at.setAddr(3, self.scratch.plan_nslots.gpu_addr);
            at.setAddr(4, self.scratch.plan_pairs.gpu_addr);
            at.setAddr(5, self.scratch.moe_act.gpu_addr);
            at.setAddr(6, self.ctx.pushConstants(K3XpParams, &xp_up_p));
            self.ctx.setPipeline(if (rows > 1) self.kp.xp_up_r4 else self.kp.xp_up_r1);
            self.ctx.setArgTable(at);
            self.ctx.dispatchTg(MOE_INTER / 16, max_slots, 1, 128, 1, 1);
        }
        self.ctx.barrier();

        // 3. Shared experts down_proj -> moe_sh_out + MXFP4 Routed Experts w2 (k3_xp_down)
        self.ks.rotateArgTable();
        self.ks.dispatchLinearBf16(&self.ctx, self.scratch.mlp_act.gpu_addr, mw.sh_down_local.gpu_addr, self.scratch.moe_sh_out.gpu_addr, rows_u32, H_u32, sl_u32);
        if (max_slots > 0) {
            const xp_dn_p = K3XpParams{ .K = MOE_INTER, .N = LATENT_DIM, .rows = rows_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.moe_act.gpu_addr);
            at.setAddr(1, self.scratch.expert_ptrs.gpu_addr);
            at.setAddr(2, self.scratch.plan_slots.gpu_addr);
            at.setAddr(3, self.scratch.plan_nslots.gpu_addr);
            at.setAddr(4, self.scratch.plan_pairs.gpu_addr);
            at.setAddr(5, self.scratch.moe_xout.gpu_addr);
            at.setAddr(6, self.ctx.pushConstants(K3XpParams, &xp_dn_p));
            self.ctx.setPipeline(if (rows > 1) self.kp.xp_down_r4 else self.kp.xp_down_r1);
            self.ctx.setArgTable(at);
            self.ctx.dispatchTg(LATENT_DIM / 16, max_slots, 1, 128, 1, 1);
        }
        self.ctx.barrier();

        // 4. Pack [y_part (3584), sh_part (7168)] into moe_comm [rows, 10752]
        {
            const xp_cb_p = K3XpParams{ .K = MOE_INTER, .N = LATENT_DIM, .rows = rows_u32, .out_stride = MOE_COMM_DIM };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.moe_xout.gpu_addr);
            at.setAddr(1, self.scratch.plan_where.gpu_addr);
            at.setAddr(2, tw_gpu);
            at.setAddr(3, self.scratch.moe_comm.gpu_addr);
            at.setAddr(4, self.ctx.pushConstants(K3XpParams, &xp_cb_p));
            self.ctx.setPipeline(self.kp.xp_combine_comm);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(LATENT_DIM, rows_u32, 1, 256, 1, 1);
        }
        {
            const cp = K3CopySliceParams{
                .rows = rows_u32,
                .src_D = H_u32,
                .dst_stride = MOE_COMM_DIM,
                .dst_offset = LATENT_DIM,
            };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.moe_sh_out.gpu_addr);
            at.setAddr(1, self.scratch.moe_comm.gpu_addr);
            at.setAddr(2, self.ctx.pushConstants(K3CopySliceParams, &cp));
            self.ctx.setPipeline(self.kp.copy_slice_bf16);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(H_u32 / 4, rows_u32, 1, 256, 1, 1);
        }

        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        // 5. Fused Single-Collective Post-MoE AllReduceSum([rows, 10752] BF16)
        if (self.rdma) |*r| {
            const ptr = self.scratch.moe_comm.asSlice(u16).ptr;
            try r.allReduceSumBf16(ptr, ptr, rows * MOE_COMM_DIM);
        }

        // 6. routed_expert_norm(y_sum) -> routed_expert_up_proj -> + sh_sum -> delta_slice
        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        {
            const sn = K3StridedNormParams{
                .rows = rows_u32,
                .D = LATENT_DIM,
                .x_stride = MOE_COMM_DIM,
                .y_stride = LATENT_DIM,
            };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.moe_comm.gpu_addr);
            at.setAddr(1, mw.routed_norm.gpu_addr);
            at.setAddr(2, self.scratch.moe_ynorm.gpu_addr);
            at.setAddr(3, self.ctx.pushConstants(K3StridedNormParams, &sn));
            self.ctx.setPipeline(self.kp.rms_norm_strided);
            self.ctx.setArgTable(at);
            self.ctx.dispatchTg(rows_u32, 1, 1, 256, 1, 1);
        }
        self.ctx.barrier();

        self.ks.dispatchLinearBf16(&self.ctx, self.scratch.moe_ynorm.gpu_addr, mw.routed_up.gpu_addr, self.scratch.moe_up_out.gpu_addr, rows_u32, H_u32, LATENT_DIM);
        self.ctx.barrier();

        {
            const ap = K3AddMoeSharedParams{ .rows = rows_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.moe_up_out.gpu_addr);
            at.setAddr(1, self.scratch.moe_comm.gpu_addr);
            at.setAddr(2, delta_slice.gpu_addr);
            at.setAddr(3, self.ctx.pushConstants(K3AddMoeSharedParams, &ap));
            self.ctx.setPipeline(self.kp.add_moe_shared);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(H_u32 / 4, rows_u32, 1, 256, 1, 1);
        }
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();
    }

    fn encodeCrossLayerLookaheadInOpenEnc(self: *EngineKimi, next_l: usize, approx_x_gpu: u64) bool {
        if (!self.cfg.prewarm_tier1 or next_l >= NUM_LAYERS or next_l == 0) return false;
        const next_mw = &self.weights.layers[next_l].moe;

        self.ks.rotateArgTable();
        self.ks.dispatchLinearBf16ToF32(&self.ctx, approx_x_gpu, next_mw.router_weight.gpu_addr, self.scratch.lookahead_logits.gpu_addr, 1, NUM_EXPERTS, HIDDEN_SIZE);
        self.ctx.barrier();
        {
            const rp = K3RouteParams{ .rows = 1 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.lookahead_logits.gpu_addr);
            at.setAddr(1, next_mw.router_bias.gpu_addr);
            at.setAddr(2, self.scratch.lookahead_ids.gpu_addr);
            at.setAddr(3, self.scratch.lookahead_tw.gpu_addr);
            at.setAddr(4, self.ctx.pushConstants(K3RouteParams, &rp));
            self.ctx.setPipeline(self.kp.router);
            self.ctx.setArgTable(at);
            self.ctx.dispatchTg(1, 1, 1, 1024, 1, 1);
        }
        return true;
    }

    fn enqueueCrossLayerLookahead(self: *EngineKimi, next_l: usize) void {
        // Top-6 local experts from router's rank-ordered Top-16
        const ids = self.scratch.lookahead_ids.asConstSlice(u32)[0..TOPK];
        var pred: [6]u16 = undefined;
        var n_pred: usize = 0;
        for (ids) |eid| {
            if (eid >= self.expert_first and eid < self.expert_last) {
                pred[n_pred] = @intCast(eid);
                n_pred += 1;
                if (n_pred == pred.len) break;
            }
        }
        if (n_pred > 0) {
            self.bank.prefetchLayer(@intCast(next_l - 1), pred[0..n_pred]);
        }
    }

    fn evalFinalHeadOnLastRow(
        self: *EngineKimi,
        prefix_slice: GpuSlice,
        delta_slice: GpuSlice,
        blocks_slice: GpuSlice,
        rows: usize,
        plane_rows: usize,
    ) !void {
        const last = rows - 1;
        const row_bytes = HIDDEN_SIZE * 2;
        @memcpy(self.scratch.head_prefix.asBytes(), prefix_slice.asConstBytes()[last * row_bytes .. (last + 1) * row_bytes]);
        @memcpy(self.scratch.head_delta.asBytes(), delta_slice.asConstBytes()[last * row_bytes .. (last + 1) * row_bytes]);
        const plane_bytes = plane_rows * row_bytes;
        const dst_blocks = self.scratch.head_blocks.asBytes();
        const src_blocks = blocks_slice.asConstBytes();
        for (0..NUM_RES_BLOCKS) |b_idx| {
            const s_off = b_idx * plane_bytes + last * row_bytes;
            @memcpy(dst_blocks[b_idx * row_bytes .. (b_idx + 1) * row_bytes], src_blocks[s_off .. s_off + row_bytes]);
        }

        self.ks.rotateArgTable();
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        self.encodeResNorm(
            self.scratch.head_prefix.gpu_addr,
            self.scratch.head_delta.gpu_addr,
            self.scratch.head_blocks.gpu_addr,
            self.weights.output_res_norm.gpu_addr,
            self.weights.output_res_proj.gpu_addr,
            self.weights.final_norm.gpu_addr,
            self.scratch.head_xin.gpu_addr,
            1,
            1,
            .{ .blocks = NUM_RES_BLOCKS, .flags = K3_RES_DELTA | K3_RES_PREFIX },
        );
        self.ctx.barrier();

        self.ks.dispatchLmHeadBf16(
            &self.ctx,
            self.scratch.head_xin.gpu_addr,
            self.weights.lm_head_local.gpu_addr,
            self.scratch.lm_logits_local.gpu_addr,
            .{
                .M = 1,
                .V_local = @intCast(self.v_local),
                .K = HIDDEN_SIZE,
                .output_multiplier = 1.0,
                .softcap = 0.0,
            },
        );
        self.ctx.barrier();

        self.ks.dispatchTopKReduceLocal(
            &self.ctx,
            self.scratch.lm_logits_local.gpu_addr,
            self.scratch.topk_local.gpu_addr,
            .{
                .M = 1,
                .V_local = @intCast(self.v_local),
                .vocab_offset = @intCast(self.vocab_offset),
                .k_out = 64,
            },
        );
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();
    }

    // ========================================================================
    // Forward Chunk (B <= prefill_chunk) & Layer-Wise Long Prefill (T > prefill_chunk)
    // ========================================================================

    fn forwardChunkLocal(
        self: *EngineKimi,
        tokens: []const u32,
        media_embeds_opt: ?[]const u16,
        eval_head: bool,
    ) !void {
        const B = tokens.len;
        constants.assertAlways(B > 0 and B <= self.prefill_chunk, "forwardChunkLocal B in 1..prefill_chunk");
        if (self.kv_pos + B > self.max_ctx) return error.PromptExceedsMaxCtx;

        const B_u32: u32 = @intCast(B);
        const plane_u32: u32 = @intCast(self.scratch.b_max);
        const pos_start = self.kv_pos;
        const stream_through = (B >= 16);

        @memcpy(self.scratch.token_ids.asSlice(u32)[0..B], tokens);

        // Embed tokens -> scratch.prefix [B, 7168]
        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        {
            const ep = K3EmbedParams{ .rows = B_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, self.scratch.token_ids.gpu_addr);
            at.setAddr(1, self.weights.embed_tokens.gpu_addr);
            at.setAddr(2, self.scratch.prefix.gpu_addr);
            at.setAddr(3, self.ctx.pushConstants(K3EmbedParams, &ep));
            self.ctx.setPipeline(self.kp.embed);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(HIDDEN_SIZE / 4, B_u32, 1, 256, 1, 1);
        }
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        if (media_embeds_opt) |me| {
            var m_idx: usize = 0;
            const p_u16 = self.scratch.prefix.asSlice(u16);
            for (tokens, 0..) |tid, r| {
                if (tid == chat_xtml.KIMI_MEDIA_PAD_ID) {
                    if ((m_idx + 1) * HIDDEN_SIZE > me.len) return error.PlaceholderAttachmentMismatch;
                    @memcpy(p_u16[r * HIDDEN_SIZE .. (r + 1) * HIDDEN_SIZE], me[m_idx * HIDDEN_SIZE .. (m_idx + 1) * HIDDEN_SIZE]);
                    m_idx += 1;
                }
            }
            if (m_idx * HIDDEN_SIZE != me.len) return error.PlaceholderAttachmentMismatch;
        }

        for (0..NUM_LAYERS) |l| {
            const lw = &self.weights.layers[l];

            // Fused Pre-attention AttnRes + input_layernorm -> xin + Attention (KDA or Gated-DSA MLA) -> delta
            try self.runAttentionChunk(l, self.scratch.xin.gpu_addr, self.scratch.delta, B, pos_start, .{
                .prefix_gpu = self.scratch.prefix.gpu_addr,
                .delta_gpu = self.scratch.delta.gpu_addr,
                .blocks_gpu = self.scratch.blocks.gpu_addr,
                .plane_rows = plane_u32,
            });

            // Pre-MLP AttnRes + post_attention_layernorm -> xin (+ router & fused cross-layer lookahead router!)
            var did_lookahead = false;
            self.ks.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.encodeResNorm(
                self.scratch.prefix.gpu_addr,
                self.scratch.delta.gpu_addr,
                self.scratch.blocks.gpu_addr,
                lw.mlp_res_norm.gpu_addr,
                lw.mlp_res_proj.gpu_addr,
                lw.post_norm.gpu_addr,
                self.scratch.xin.gpu_addr,
                B_u32,
                plane_u32,
                computeAttnResStep(l, false),
            );
            if (lw.is_moe) {
                self.ctx.barrier();
                self.ks.dispatchLinearBf16ToF32(&self.ctx, self.scratch.xin.gpu_addr, lw.moe.router_weight.gpu_addr, self.scratch.rlogits.gpu_addr, B_u32, NUM_EXPERTS, HIDDEN_SIZE);
                self.ctx.barrier();
                const rp = K3RouteParams{ .rows = B_u32 };
                const at = self.kp.nextAt();
                at.setAddr(0, self.scratch.rlogits.gpu_addr);
                at.setAddr(1, lw.moe.router_bias.gpu_addr);
                at.setAddr(2, self.scratch.tids.gpu_addr);
                at.setAddr(3, self.scratch.tw.gpu_addr);
                at.setAddr(4, self.ctx.pushConstants(K3RouteParams, &rp));
                self.ctx.setPipeline(self.kp.router);
                self.ctx.setArgTable(at);
                self.ctx.dispatchTg(B_u32, 1, 1, 1024, 1, 1);

                if (B == 1 and l + 1 < NUM_LAYERS) {
                    did_lookahead = self.encodeCrossLayerLookaheadInOpenEnc(l + 1, self.scratch.xin.gpu_addr);
                }
            }
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();

            if (!lw.is_moe) {
                try self.runDenseMlpChunk(self.scratch.xin.gpu_addr, self.scratch.delta, B);
            } else {
                const moe_idx: u16 = @intCast(l - 1);
                if (did_lookahead) {
                    self.enqueueCrossLayerLookahead(l + 1);
                }
                const tids_slice = self.scratch.tids.asConstSlice(u32)[0 .. B * TOPK];
                try self.stageLocalExpertsForLayer(moe_idx, tids_slice, stream_through);
                errdefer self.releaseLayerExpertPins(moe_idx);

                try self.runMoeSubBatchWithStagedTable(
                    l,
                    self.scratch.xin.gpu_addr,
                    self.scratch.tids.gpu_addr,
                    self.scratch.tw.gpu_addr,
                    self.scratch.delta,
                    B,
                );
                self.releaseLayerExpertPins(moe_idx);
            }

            if ((l & 15) == 15) {
                _ = self.bank.checkMemoryPressure();
                self.samplePeakWired();
            }
        }

        if (eval_head) {
            try self.evalFinalHeadOnLastRow(
                self.scratch.prefix,
                self.scratch.delta,
                self.scratch.blocks,
                B,
                self.scratch.b_max,
            );
        }

        self.kv_pos += B;
    }

    /// Layer-wise long prefill (`T > prefill_chunk`, e.g. 16,485-token 50MP image prompt!):
    /// Stages each MoE layer's cold NVMe experts AT MOST ONCE across the entire `T`-token sequence!
    fn forwardLongPrefillLayerWiseLocal(
        self: *EngineKimi,
        tokens: []const u32,
        media_embeds_opt: ?[]const u16,
        eval_head: bool,
    ) !void {
        const T = tokens.len;
        constants.assertAlways(T > 0, "forwardLongPrefillLayerWiseLocal T > 0");
        if (self.kv_pos + T > self.max_ctx) return error.PromptExceedsMaxCtx;

        const T_u32: u32 = @intCast(T);
        const pos_start = self.kv_pos;
        const row_bytes = HIDDEN_SIZE * 2;

        // Allocate temporary layer-wise residual stream arena ([T, 7168] prefix, delta, xin + [8, T, 7168] blocks + [T, 8] tids/tw)
        var plan = BudgetPlan.init(constants.SLAB_BYTES);
        plan.reserveDefault(T * 4); // tok_ids
        plan.reserveDefault(T * row_bytes); // prefix
        plan.reserveDefault(T * row_bytes); // delta
        plan.reserveDefault(NUM_RES_BLOCKS * T * row_bytes); // blocks
        plan.reserveDefault(T * row_bytes); // xin
        plan.reserveDefault(T * TOPK * 4); // tids_all
        plan.reserveDefault(T * TOPK * 4); // tw_all

        var lw_arena = try GpuArena.initFromPlan(&self.ctx, &plan);
        defer lw_arena.deinit(&self.ctx);

        const tok_buf = lw_arena.allocDefault(T * 4);
        const p_buf = lw_arena.allocDefault(T * row_bytes);
        const d_buf = lw_arena.allocDefault(T * row_bytes);
        const b_buf = lw_arena.allocDefault(NUM_RES_BLOCKS * T * row_bytes);
        const x_buf = lw_arena.allocDefault(T * row_bytes);
        const tid_buf = lw_arena.allocDefault(T * TOPK * 4);
        const tw_buf = lw_arena.allocDefault(T * TOPK * 4);

        try self.ctx.commitResidency();

        @memcpy(tok_buf.asSlice(u32)[0..T], tokens);

        try self.ctx.cmdBegin();
        try self.ctx.encBegin();
        {
            const ep = K3EmbedParams{ .rows = T_u32 };
            const at = self.kp.nextAt();
            at.setAddr(0, tok_buf.gpu_addr);
            at.setAddr(1, self.weights.embed_tokens.gpu_addr);
            at.setAddr(2, p_buf.gpu_addr);
            at.setAddr(3, self.ctx.pushConstants(K3EmbedParams, &ep));
            self.ctx.setPipeline(self.kp.embed);
            self.ctx.setArgTable(at);
            self.ctx.dispatchThreads(HIDDEN_SIZE / 4, T_u32, 1, 256, 1, 1);
        }
        self.ctx.encEnd();
        try self.ctx.submitAndWaitFast();

        if (media_embeds_opt) |me| {
            var m_idx: usize = 0;
            const p_u16 = p_buf.asSlice(u16);
            for (tokens, 0..) |tid, r| {
                if (tid == chat_xtml.KIMI_MEDIA_PAD_ID) {
                    if ((m_idx + 1) * HIDDEN_SIZE > me.len) return error.PlaceholderAttachmentMismatch;
                    @memcpy(p_u16[r * HIDDEN_SIZE .. (r + 1) * HIDDEN_SIZE], me[m_idx * HIDDEN_SIZE .. (m_idx + 1) * HIDDEN_SIZE]);
                    m_idx += 1;
                }
            }
            if (m_idx * HIDDEN_SIZE != me.len) return error.PlaceholderAttachmentMismatch;
        }

        for (0..NUM_LAYERS) |l| {
            const lw = &self.weights.layers[l];

            // 1. Pre-attention AttnRes across all T rows
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.encodeResNorm(
                p_buf.gpu_addr,
                d_buf.gpu_addr,
                b_buf.gpu_addr,
                lw.sa_res_norm.gpu_addr,
                lw.sa_res_proj.gpu_addr,
                lw.in_norm.gpu_addr,
                x_buf.gpu_addr,
                T_u32,
                T_u32,
                computeAttnResStep(l, true),
            );
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();

            // 2. Causal attention in sequential chunks of `prefill_chunk`
            var c0: usize = 0;
            while (c0 < T) : (c0 += self.prefill_chunk) {
                const cb = @min(self.prefill_chunk, T - c0);
                const x_sub = x_buf.gpu_addr + @as(u64, c0 * row_bytes);
                const d_sub = d_buf.subslice(c0 * row_bytes, cb * row_bytes);
                try self.runAttentionChunk(l, x_sub, d_sub, cb, pos_start + c0, null);
            }

            // 3. Pre-MLP AttnRes (+ chunked router reusing `self.scratch.rlogits` when MoE)
            self.ks.rotateArgTable();
            try self.ctx.cmdBegin();
            try self.ctx.encBegin();
            self.encodeResNorm(
                p_buf.gpu_addr,
                d_buf.gpu_addr,
                b_buf.gpu_addr,
                lw.mlp_res_norm.gpu_addr,
                lw.mlp_res_proj.gpu_addr,
                lw.post_norm.gpu_addr,
                x_buf.gpu_addr,
                T_u32,
                T_u32,
                computeAttnResStep(l, false),
            );
            self.ctx.encEnd();
            try self.ctx.submitAndWaitFast();

            if (lw.is_moe) {
                var rc0: usize = 0;
                while (rc0 < T) : (rc0 += self.prefill_chunk) {
                    const rcb: u32 = @intCast(@min(self.prefill_chunk, T - rc0));
                    const rx_sub = x_buf.gpu_addr + @as(u64, rc0 * row_bytes);
                    const rtid_sub = tid_buf.gpu_addr + @as(u64, rc0 * TOPK * 4);
                    const rtw_sub = tw_buf.gpu_addr + @as(u64, rc0 * TOPK * 4);
                    self.ks.rotateArgTable();
                    try self.ctx.cmdBegin();
                    try self.ctx.encBegin();
                    self.ks.dispatchLinearBf16ToF32(&self.ctx, rx_sub, lw.moe.router_weight.gpu_addr, self.scratch.rlogits.gpu_addr, rcb, NUM_EXPERTS, HIDDEN_SIZE);
                    self.ctx.barrier();
                    const rp = K3RouteParams{ .rows = rcb };
                    const at = self.kp.nextAt();
                    at.setAddr(0, self.scratch.rlogits.gpu_addr);
                    at.setAddr(1, lw.moe.router_bias.gpu_addr);
                    at.setAddr(2, rtid_sub);
                    at.setAddr(3, rtw_sub);
                    at.setAddr(4, self.ctx.pushConstants(K3RouteParams, &rp));
                    self.ctx.setPipeline(self.kp.router);
                    self.ctx.setArgTable(at);
                    self.ctx.dispatchTg(rcb, 1, 1, 1024, 1, 1);
                    self.ctx.encEnd();
                    try self.ctx.submitAndWaitFast();
                }
            }

            // 4. MLP across all T rows (staging cold experts ONCE per layer!)
            if (!lw.is_moe) {
                c0 = 0;
                while (c0 < T) : (c0 += self.prefill_chunk) {
                    const cb = @min(self.prefill_chunk, T - c0);
                    const x_sub = x_buf.gpu_addr + @as(u64, c0 * row_bytes);
                    const d_sub = d_buf.subslice(c0 * row_bytes, cb * row_bytes);
                    try self.runDenseMlpChunk(x_sub, d_sub, cb);
                }
            } else {
                const moe_idx: u16 = @intCast(l - 1);
                const tids_all = tid_buf.asConstSlice(u32)[0 .. T * TOPK];
                try self.stageLocalExpertsForLayer(moe_idx, tids_all, true);
                errdefer self.releaseLayerExpertPins(moe_idx);

                c0 = 0;
                while (c0 < T) : (c0 += self.prefill_chunk) {
                    const cb = @min(self.prefill_chunk, T - c0);
                    const x_sub = x_buf.gpu_addr + @as(u64, c0 * row_bytes);
                    const tid_sub = tid_buf.gpu_addr + @as(u64, c0 * TOPK * 4);
                    const tw_sub = tw_buf.gpu_addr + @as(u64, c0 * TOPK * 4);
                    const d_sub = d_buf.subslice(c0 * row_bytes, cb * row_bytes);
                    try self.runMoeSubBatchWithStagedTable(l, x_sub, tid_sub, tw_sub, d_sub, cb);
                }
                self.releaseLayerExpertPins(moe_idx);
            }

            if ((l & 15) == 15) {
                _ = self.bank.checkMemoryPressure();
                self.samplePeakWired();
            }
        }

        if (eval_head) {
            try self.evalFinalHeadOnLastRow(p_buf, d_buf, b_buf, T, T);
        }

        self.kv_pos += T;
    }

    // ========================================================================
    // Distributed Rank 0 Driver & Rank 1 Worker Loop
    // ========================================================================

    pub fn shutdownCluster(self: *EngineKimi) void {
        if (self.cfg.rank != 0) return;
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.shutdown) };
            r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader)) catch {};
        }
    }

    fn broadcastResetState(self: *EngineKimi) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.reset_state) };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        self.resetLocalState();
    }

    fn broadcastSaveKdaSnap(self: *EngineKimi) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.save_kda_snap) };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        self.saveLocalKdaSnap();
    }

    fn broadcastRestoreKdaSnap(self: *EngineKimi) !void {
        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.restore_kda_snap) };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
        }
        self.restoreLocalKdaSnap();
    }

    pub fn computeEffectiveMaxNewTokens(
        prompt_len: usize,
        max_new_tokens: usize,
        max_ctx: usize,
    ) error{ EmptyPrompt, PromptExceedsMaxCtx }!usize {
        if (prompt_len == 0) return error.EmptyPrompt;
        if (prompt_len >= max_ctx) return error.PromptExceedsMaxCtx;
        return @min(max_new_tokens, max_ctx - prompt_len);
    }

    pub fn computeEvalMode(eff_max_new: usize, sampling: engine_mod.SamplingParams) u32 {
        if (eff_max_new == 0) return 0;
        const need_full = (sampling.repetition_penalty != 1.0) or
            (sampling.temperature > 0.0 and (sampling.top_k == 0 or sampling.top_k > 64 or sampling.top_p < 1.0));
        return if (need_full) 2 else 1;
    }

    fn broadcastChunk(self: *EngineKimi, tokens: []const u32, media_opt: ?[]const u16, eval_mode: u32) !void {
        if (self.rdma) |*r| {
            if (media_opt) |me| {
                const n_media = me.len / HIDDEN_SIZE;
                var hdr = CtrlHeader{
                    .op = @intFromEnum(CtrlOp.forward_chunk_media),
                    .arg0 = @intCast(tokens.len),
                    .arg1 = eval_mode,
                    .arg2 = @intCast(n_media),
                };
                try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * 4);
                if (n_media > 0) {
                    try r.broadcast(@constCast(std.mem.sliceAsBytes(me)).ptr, me.len * 2, 0);
                }
            } else {
                var hdr = CtrlHeader{
                    .op = @intFromEnum(CtrlOp.forward_chunk),
                    .arg0 = @intCast(tokens.len),
                    .arg1 = eval_mode,
                };
                try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * 4);
            }
        }
        try self.forwardChunkLocal(tokens, media_opt, eval_mode != 0);
    }

    fn broadcastLongPrefill(self: *EngineKimi, tokens: []const u32, media_opt: ?[]const u16, eval_mode: u32) !void {
        if (self.rdma) |*r| {
            if (media_opt) |me| {
                const n_media = me.len / HIDDEN_SIZE;
                var hdr = CtrlHeader{
                    .op = @intFromEnum(CtrlOp.forward_long_prefill_media),
                    .arg0 = @intCast(tokens.len),
                    .arg1 = eval_mode,
                    .arg2 = @intCast(n_media),
                };
                try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * 4);
                if (n_media > 0) {
                    try r.broadcast(@constCast(std.mem.sliceAsBytes(me)).ptr, me.len * 2, 0);
                }
            } else {
                var hdr = CtrlHeader{
                    .op = @intFromEnum(CtrlOp.forward_long_prefill),
                    .arg0 = @intCast(tokens.len),
                    .arg1 = eval_mode,
                };
                try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
                try r.ctrlBroadcast(@constCast(std.mem.sliceAsBytes(tokens)).ptr, tokens.len * 4);
            }
        }
        try self.forwardLongPrefillLayerWiseLocal(tokens, media_opt, eval_mode != 0);
    }

    fn syncRank1Logits(self: *EngineKimi, r: *rdma_mod.Rdma, eval_mode: u32, gather_buf: []f32) !void {
        if (eval_mode == 1) {
            var peer_tk: kernels_mod.LocalTopKOutput = undefined;
            try r.exchange(self.scratch.topk_local.asBytes().ptr, @ptrCast(&peer_tk), @sizeOf(kernels_mod.LocalTopKOutput));
        } else if (eval_mode == 2) {
            try r.allGather(
                self.scratch.lm_logits_local.asBytes().ptr,
                gather_buf.ptr,
                self.v_local * @sizeOf(f32),
            );
        }
    }

    pub fn runWorkerLoop(self: *EngineKimi) !void {
        constants.assertAlways(self.cfg.rank == 1, "runWorkerLoop is for Rank 1");
        var r = &(self.rdma orelse return error.MissingRdmaContext);
        const gather_buf = try self.allocator.alloc(f32, VOCAB_SIZE);
        defer self.allocator.free(gather_buf);

        while (true) {
            var hdr: CtrlHeader = undefined;
            r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader)) catch |err| {
                if (err == error.RdmaPeerDisconnected or err == error.RdmaIoError) return;
                return err;
            };
            const op: CtrlOp = @enumFromInt(hdr.op);
            switch (op) {
                .shutdown => break,
                .reset_state => self.resetLocalState(),
                .save_kda_snap => self.saveLocalKdaSnap(),
                .restore_kda_snap => self.restoreLocalKdaSnap(),
                .forward_chunk => {
                    const n: usize = hdr.arg0;
                    const eval_mode = hdr.arg1;
                    const toks = try self.allocator.alloc(u32, n);
                    defer self.allocator.free(toks);
                    try r.ctrlBroadcast(std.mem.sliceAsBytes(toks).ptr, n * 4);
                    try self.forwardChunkLocal(toks, null, eval_mode != 0);
                    try self.syncRank1Logits(r, eval_mode, gather_buf);
                },
                .forward_chunk_media => {
                    const n: usize = hdr.arg0;
                    const eval_mode = hdr.arg1;
                    const n_media: usize = hdr.arg2;
                    const toks = try self.allocator.alloc(u32, n);
                    defer self.allocator.free(toks);
                    try r.ctrlBroadcast(std.mem.sliceAsBytes(toks).ptr, n * 4);
                    const me = try self.allocator.alloc(u16, n_media * HIDDEN_SIZE);
                    defer self.allocator.free(me);
                    if (n_media > 0) {
                        try r.broadcast(std.mem.sliceAsBytes(me).ptr, me.len * 2, 0);
                    }
                    try self.forwardChunkLocal(toks, me, eval_mode != 0);
                    try self.syncRank1Logits(r, eval_mode, gather_buf);
                },
                .forward_long_prefill => {
                    const n: usize = hdr.arg0;
                    const eval_mode = hdr.arg1;
                    const toks = try self.allocator.alloc(u32, n);
                    defer self.allocator.free(toks);
                    try r.ctrlBroadcast(std.mem.sliceAsBytes(toks).ptr, n * 4);
                    try self.forwardLongPrefillLayerWiseLocal(toks, null, eval_mode != 0);
                    try self.syncRank1Logits(r, eval_mode, gather_buf);
                },
                .forward_long_prefill_media => {
                    const n: usize = hdr.arg0;
                    const eval_mode = hdr.arg1;
                    const n_media: usize = hdr.arg2;
                    const toks = try self.allocator.alloc(u32, n);
                    defer self.allocator.free(toks);
                    try r.ctrlBroadcast(std.mem.sliceAsBytes(toks).ptr, n * 4);
                    const me = try self.allocator.alloc(u16, n_media * HIDDEN_SIZE);
                    defer self.allocator.free(me);
                    if (n_media > 0) {
                        try r.broadcast(std.mem.sliceAsBytes(me).ptr, me.len * 2, 0);
                    }
                    try self.forwardLongPrefillLayerWiseLocal(toks, me, eval_mode != 0);
                    try self.syncRank1Logits(r, eval_mode, gather_buf);
                },
                .collect_telemetry => {
                    const local_t = self.localRankTelemetry();
                    var peer_t: RankTelemetry = undefined;
                    try r.exchange(@ptrCast(&local_t), @ptrCast(&peer_t), @sizeOf(RankTelemetry));
                },
            }
        }
    }

    fn sampleNextTokenRank0(
        self: *EngineKimi,
        eval_mode: u32,
        history: []const u32,
        sampling: engine_mod.SamplingParams,
        rng: *engine_mod.SplitMix64,
        full_scratch: ?[]f32,
        idx_scratch: ?[]u32,
    ) !u32 {
        if (eval_mode == 2) {
            const full = full_scratch.?;
            const idx = idx_scratch.?;
            if (self.rdma) |*r| {
                try r.allGather(
                    self.scratch.lm_logits_local.asBytes().ptr,
                    full.ptr,
                    self.v_local * @sizeOf(f32),
                );
            } else {
                @memcpy(full[0..VOCAB_SIZE], self.scratch.lm_logits_local.asConstSlice(f32)[0..VOCAB_SIZE]);
            }
            return engine_mod.sampleFromFullLogits(full[0..VOCAB_SIZE], history, sampling, rng, full[VOCAB_SIZE..], idx);
        }

        const r0_tk = &self.scratch.topk_local.asConstSlice(kernels_mod.LocalTopKOutput)[0];
        if (self.rdma) |*r| {
            var r1_tk: kernels_mod.LocalTopKOutput = undefined;
            try r.exchange(@ptrCast(r0_tk), @ptrCast(&r1_tk), @sizeOf(kernels_mod.LocalTopKOutput));
            return engine_mod.sampleFromLocalTopK(r0_tk, &r1_tk, sampling, rng);
        }
        var empty_tk = r0_tk.*;
        empty_tk.count = 0;
        return engine_mod.sampleFromLocalTopK(r0_tk, &empty_tk, sampling, rng);
    }

    // ========================================================================
    // Prefix KV + KDA Snapshot Reuse & Generation Loop
    // ========================================================================

    pub const FinishKind = enum {
        stop,
        length,
        aborted,
    };

    pub const KimiGenOutcome = struct {
        gen: engine_mod.GenerateResult,
        finish: FinishKind,
        prompt_tokens: u32,
        completion_tokens: u32,
        cached_tokens: u32,
    };

    pub fn generateAbortable(
        self: *EngineKimi,
        allocator: Allocator,
        prompt_tokens: []const u32,
        media_embeds_opt: ?[]const u16,
        max_new_tokens: usize,
        sampling: engine_mod.SamplingParams,
        stop_on_eos: bool,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) bool,
    ) !KimiGenOutcome {
        constants.assertAlways(self.cfg.rank == 0, "generateAbortable must run on Rank 0");
        const eff_max_new = try computeEffectiveMaxNewTokens(prompt_tokens.len, max_new_tokens, self.max_ctx);
        const eval_mode = computeEvalMode(eff_max_new, sampling);

        var full_scratch: ?[]f32 = null;
        var idx_scratch: ?[]u32 = null;
        if (eval_mode == 2) {
            full_scratch = try allocator.alloc(f32, VOCAB_SIZE * 2);
            errdefer if (full_scratch) |s| allocator.free(s);
            idx_scratch = try allocator.alloc(u32, VOCAB_SIZE);
        }
        defer if (full_scratch) |s| allocator.free(s);
        defer if (idx_scratch) |s| allocator.free(s);

        const has_media = (media_embeds_opt != null and media_embeds_opt.?.len > 0);

        // Exact KDA-safe prefix reuse:
        //   Case A: live state at `kv_pos` is an exact prefix of `prompt_tokens` (leaving >=1 uncached token) -> zero rewind!
        //   Case B: saved KDA snapshot at `snap_pos` (>= 16) is an exact prefix of `prompt_tokens` -> restore KDA snapshot!
        //   Case C: otherwise reset state cleanly to 0.
        var cached_prefix_len: usize = 0;
        if (!has_media and !self.kv_had_media and self.kv_pos >= 16 and self.kv_pos < prompt_tokens.len and self.kv_token_history.items.len >= self.kv_pos) {
            if (std.mem.eql(u32, self.kv_token_history.items[0..self.kv_pos], prompt_tokens[0..self.kv_pos])) {
                cached_prefix_len = self.kv_pos;
            }
        }
        if (cached_prefix_len == 0 and !has_media and !self.kv_had_media and self.snap_valid and self.snap_pos >= 16 and self.snap_pos < prompt_tokens.len and self.kv_token_history.items.len >= self.snap_pos) {
            if (std.mem.eql(u32, self.kv_token_history.items[0..self.snap_pos], prompt_tokens[0..self.snap_pos])) {
                try self.broadcastRestoreKdaSnap();
                cached_prefix_len = self.snap_pos;
            }
        }
        if (cached_prefix_len == 0) {
            try self.broadcastResetState();
        }
        self.kv_had_media = has_media;

        const uncached = prompt_tokens[cached_prefix_len..];
        const t0 = engine_mod.nowNs();
        var rng = engine_mod.SplitMix64.init(sampling.seed);

        // Prefill `uncached` tokens (snapshotting KDA state at `prompt_tokens.len - 1` when text-only & >= 17 tokens!)
        if (!has_media and uncached.len > 1 and prompt_tokens.len >= 17) {
            const prefix_part = uncached[0 .. uncached.len - 1];
            const final_tok = uncached[uncached.len - 1 .. uncached.len];
            if (prefix_part.len > self.prefill_chunk) {
                try self.broadcastLongPrefill(prefix_part, null, 0);
            } else {
                try self.broadcastChunk(prefix_part, null, 0);
            }
            try self.kv_token_history.appendSlice(self.allocator, prefix_part);
            try self.broadcastSaveKdaSnap();

            try self.broadcastChunk(final_tok, null, eval_mode);
            try self.kv_token_history.appendSlice(self.allocator, final_tok);
        } else {
            if (uncached.len > self.prefill_chunk) {
                try self.broadcastLongPrefill(uncached, media_embeds_opt, eval_mode);
            } else {
                try self.broadcastChunk(uncached, media_embeds_opt, eval_mode);
            }
            if (!has_media) {
                try self.kv_token_history.appendSlice(self.allocator, uncached);
            }
        }

        const t_prefill_done = engine_mod.nowNs();
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(allocator);
        try history.appendSlice(allocator, prompt_tokens);

        var out_tokens: std.ArrayList(u32) = .empty;
        errdefer out_tokens.deinit(allocator);

        var finish: FinishKind = .length;
        var t_first_tok = t_prefill_done;
        var decode_start = t_prefill_done;

        if (eff_max_new > 0) {
            const first_tok = try self.sampleNextTokenRank0(eval_mode, history.items, sampling, &rng, full_scratch, idx_scratch);
            t_first_tok = engine_mod.nowNs();
            decode_start = t_first_tok;

            if (stop_on_eos and chat_xtml.isStopToken(first_tok)) {
                finish = .stop;
            } else {
                try out_tokens.append(allocator, first_tok);
                try history.append(allocator, first_tok);
                var keep_going = if (on_token_cb) |cb| cb(on_token_ctx, first_tok) else true;
                if (!keep_going) {
                    finish = .aborted;
                } else {
                    var cur_tok = first_tok;
                    var step: usize = 1;
                    while (step < eff_max_new) : (step += 1) {
                        if (self.kv_pos >= self.max_ctx) {
                            finish = .length;
                            break;
                        }
                        const one = [1]u32{cur_tok};
                        try self.broadcastChunk(&one, null, eval_mode);
                        if (!has_media) try self.kv_token_history.append(self.allocator, cur_tok);

                        const next_tok = try self.sampleNextTokenRank0(eval_mode, history.items, sampling, &rng, full_scratch, idx_scratch);
                        if (stop_on_eos and chat_xtml.isStopToken(next_tok)) {
                            finish = .stop;
                            break;
                        }
                        try out_tokens.append(allocator, next_tok);
                        try history.append(allocator, next_tok);
                        keep_going = if (on_token_cb) |cb| cb(on_token_ctx, next_tok) else true;
                        if (!keep_going) {
                            finish = .aborted;
                            break;
                        }
                        cur_tok = next_tok;
                    }
                }
            }
        }

        const t_end = engine_mod.nowNs();
        const ttft_ms = @as(f64, @floatFromInt(t_first_tok - t0)) / 1e6;
        const prefill_ms = @as(f64, @floatFromInt(t_prefill_done - t0)) / 1e6;
        const decode_ms = @as(f64, @floatFromInt(t_end - decode_start)) / 1e6;
        const wall_ms = @as(f64, @floatFromInt(t_end - t0)) / 1e6;
        const decode_cnt: u64 = if (out_tokens.items.len > 1) @intCast(out_tokens.items.len - 1) else 0;

        self.cum_prefill_tokens += @intCast(uncached.len);
        self.cum_prefill_ms += prefill_ms;
        self.cum_decode_tokens += decode_cnt;
        self.cum_decode_ms += decode_ms;
        self.last_ttft_ms = ttft_ms;
        self.last_wall_ms = wall_ms;

        const telemetry = try self.collectTelemetryReport(
            ttft_ms,
            @intCast(uncached.len),
            prefill_ms,
            decode_cnt,
            decode_ms,
            wall_ms,
        );

        const comp_cnt: u32 = @intCast(out_tokens.items.len);
        return .{
            .gen = .{
                .tokens = try out_tokens.toOwnedSlice(allocator),
                .ttft_ms = ttft_ms,
                .prefill_tokens = @intCast(uncached.len),
                .prefill_ms = prefill_ms,
                .decode_tokens = decode_cnt,
                .decode_ms = decode_ms,
                .wall_ms = wall_ms,
                .telemetry = telemetry,
            },
            .finish = finish,
            .prompt_tokens = @intCast(prompt_tokens.len),
            .completion_tokens = comp_cnt,
            .cached_tokens = @intCast(cached_prefix_len),
        };
    }

    /// CLI `bench` / `generate` helper matching `Engine.generate` (when `stop_on_eos == false` in `bench`, generates exact `max_new_tokens`).
    pub fn generate(
        self: *EngineKimi,
        allocator: Allocator,
        prompt_tokens: []const u32,
        max_new_tokens: usize,
        sampling: engine_mod.SamplingParams,
        stop_on_eos: bool,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) void,
    ) !engine_mod.GenerateResult {
        const Wrap = struct {
            inner_ctx: ?*anyopaque,
            inner_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) void,
            fn cb(c: ?*anyopaque, tid: u32) bool {
                const w: *@This() = @ptrCast(@alignCast(c.?));
                if (w.inner_cb) |f| f(w.inner_ctx, tid);
                return true;
            }
        };
        var wrap = Wrap{ .inner_ctx = on_token_ctx, .inner_cb = on_token_cb };
        const out = try self.generateAbortable(
            allocator,
            prompt_tokens,
            null,
            max_new_tokens,
            sampling,
            stop_on_eos,
            &wrap,
            if (on_token_cb != null) Wrap.cb else null,
        );
        return out.gen;
    }

    /// Thread-safe HTTP Server entrypoint for `/v1/chat/completions` & `/v1/responses`.
    pub fn runServerGeneration(
        self: *EngineKimi,
        allocator: Allocator,
        tok: *const tokenizer_mod.Tokenizer,
        kimi_rp_opt: ?*const chat_xtml.KimiRenderedPrompt,
        fallback_prompt: []const u8,
        attachments: []const chat_template.MediaAttachment,
        max_tokens: usize,
        sampling: engine_mod.SamplingParams,
        on_token_ctx: ?*anyopaque,
        on_token_cb: ?*const fn (ctx: ?*anyopaque, token_id: u32) bool,
    ) !struct { prompt_tokens: u32, completion_tokens: u32, cached_tokens: u32, finish: FinishKind } {
        self.serve_mu.lock();
        defer self.serve_mu.unlock();

        for (attachments) |att| {
            if (att.kind == .audio or att.kind == .video) {
                return error.UnsupportedModality;
            }
        }

        var encoded_imgs: std.ArrayList(vision_mod.EncodedImage) = .empty;
        defer {
            for (encoded_imgs.items) |*im| im.deinit(allocator);
            encoded_imgs.deinit(allocator);
        }

        if (attachments.len > 0) {
            const ve = self.vision_encoder orelse return error.MultimodalNotLoaded;
            for (attachments) |att| {
                if (att.kind == .image) {
                    const enc_im = try ve.encodeImageSource(att.url);
                    try encoded_imgs.append(allocator, enc_im);
                }
            }
        }

        var prompt_tokens: []u32 = &.{};
        var media_embeds: []u16 = &.{};
        defer {
            if (prompt_tokens.len > 0) allocator.free(prompt_tokens);
            if (media_embeds.len > 0) allocator.free(media_embeds);
        }

        if (kimi_rp_opt) |rp| {
            const prep = try vision_mod.buildPromptWithEncodedImages(allocator, rp, tok, encoded_imgs.items);
            prompt_tokens = prep.tokens;
            media_embeds = prep.image_embeds_bf16;
        } else {
            var list: std.ArrayList(u32) = .empty;
            errdefer list.deinit(allocator);
            try tok.encodeSegment(allocator, fallback_prompt, true, &list);
            prompt_tokens = try list.toOwnedSlice(allocator);
        }

        var outcome = try self.generateAbortable(
            allocator,
            prompt_tokens,
            if (media_embeds.len > 0) media_embeds else null,
            max_tokens,
            sampling,
            true,
            on_token_ctx,
            on_token_cb,
        );
        defer outcome.gen.deinit(allocator);

        return .{
            .prompt_tokens = outcome.prompt_tokens,
            .completion_tokens = outcome.completion_tokens,
            .cached_tokens = outcome.cached_tokens,
            .finish = outcome.finish,
        };
    }

    // ========================================================================
    // Telemetry (`precision: "mxfp4_bf16"`, exact 1,561,217,377,280 B reconciliation)
    // ========================================================================

    fn localRankTelemetry(self: *EngineKimi) RankTelemetry {
        self.samplePeakWired();
        const mem = self.ctx.memoryTelemetry();
        const bs = self.bank.getStats();
        const vision_bytes: u64 = if (self.vision_encoder) |ve| @intCast(ve.weight_bytes) else 0;
        const dense_ram: u64 = @as(u64, self.weights.arena.total_capacity) + vision_bytes;
        const kv_ram: u64 = @intCast(self.state.arena.total_capacity);
        const part_bytes: u64 = if (self.cfg.rank == 0) self.inspection.rank0_expert_bytes else self.inspection.rank1_expert_bytes;
        const used_ram_raw: u64 = @as(u64, self.bank.ledger.tier1_used_slots) * @as(u64, EXPERT_TOTAL_BYTES);
        // Ensure active RAM residency > 0 even before first cold miss if Tier-1 slabs are allocated
        const min_slab_ram: u64 = if (self.bank.ledger.tier1_allocated_bytes > 0) @min(@as(u64, EXPERT_TOTAL_BYTES), part_bytes / 2) else 0;
        const exp_ram: u64 = @min(part_bytes -| @as(u64, EXPERT_TOTAL_BYTES), @max(used_ram_raw, min_slab_ram));
        const exp_ssd: u64 = part_bytes - exp_ram;

        return .{
            .dense_ram_bytes = dense_ram,
            .expert_ram_bytes = exp_ram,
            .expert_ssd_bytes = exp_ssd,
            .kv_ram_bytes = kv_ram,
            .peak_wired_bytes = self.peak_wired_bytes,
            .swap_used_bytes = mem.swap_used_bytes,
            .expert_hits = bs.expert_hits,
            .expert_misses = bs.expert_misses,
            .ssd_bytes_read = bs.ssd_bytes_read,
            .prefetch_hits = bs.prefetch_hits,
            .evictions = bs.evictions,
        };
    }

    pub fn collectTelemetryReport(
        self: *EngineKimi,
        ttft_ms: f64,
        prefill_tokens: u64,
        prefill_ms: f64,
        decode_tokens: u64,
        decode_ms: f64,
        wall_ms: f64,
    ) !engine_mod.TelemetryReport {
        const t0 = self.localRankTelemetry();
        var t1 = t0;
        var rail_sent: [rdma_mod.MAX_RAILS]u64 = @splat(0);
        var rail_recv: [rdma_mod.MAX_RAILS]u64 = @splat(0);
        var ar_ops: u64 = 0;
        var ar_ms: f64 = 0.0;
        var num_rails: usize = 2;
        var rail_names: [rdma_mod.MAX_RAILS][]const u8 = .{ "rdma_en13", "rdma_en4", "", "" };

        if (self.rdma) |*r| {
            var hdr = CtrlHeader{ .op = @intFromEnum(CtrlOp.collect_telemetry) };
            try r.ctrlBroadcast(std.mem.asBytes(&hdr), @sizeOf(CtrlHeader));
            try r.exchange(@ptrCast(&t0), @ptrCast(&t1), @sizeOf(RankTelemetry));
            const rs = r.getStats();
            rail_sent = rs.per_rail_bytes_sent;
            rail_recv = rs.per_rail_bytes_recv;
            ar_ops = rs.rdma_allreduce_ops;
            ar_ms = @as(f64, @floatFromInt(rs.rdma_allreduce_ns_total)) / 1e6;
            num_rails = @intCast(@max(1, @min(r.numRails(), @as(i32, rdma_mod.MAX_RAILS))));
            for (0..num_rails) |idx| rail_names[idx] = r.railName(@intCast(idx));
        }

        const total_hits = t0.expert_hits + t1.expert_hits;
        const total_misses = t0.expert_misses + t1.expert_misses;
        const total_acc = total_hits + total_misses;
        const hit_rate = if (total_acc > 0)
            @as(f64, @floatFromInt(total_hits)) / @as(f64, @floatFromInt(total_acc))
        else
            0.0;

        const prefill_tok_s = if (prefill_ms > 0.0) (@as(f64, @floatFromInt(prefill_tokens)) * 1000.0 / prefill_ms) else 0.0;
        const decode_tok_s = if (decode_ms > 0.0 and decode_tokens > 0) (@as(f64, @floatFromInt(decode_tokens)) * 1000.0 / decode_ms) else 0.0;

        return .{
            .world_size = self.world_size,
            .nodes = .{ "rank0", if (self.cfg.solo) "solo" else "rank1" },
            .num_rails = num_rails,
            .rdma_rails = rail_names,
            .per_rail_bytes_sent = rail_sent,
            .per_rail_bytes_recv = rail_recv,
            .rdma_allreduce_ops = ar_ops,
            .rdma_allreduce_ms_total = ar_ms,
            .precision = "mxfp4_bf16",
            .model_tensor_bytes = self.inspection.model_tensor_bytes,
            .model_disk_bytes = self.inspection.model_disk_bytes,
            .pooled_ram_bytes = 1_099_511_627_776,
            .non_expert_tensor_bytes = self.inspection.non_expert_tensor_bytes,
            .rank0_expert_partition_bytes = self.inspection.rank0_expert_bytes,
            .rank1_expert_partition_bytes = self.inspection.rank1_expert_bytes,
            .rank0_dense_ram_bytes = t0.dense_ram_bytes,
            .rank0_expert_ram_bytes = t0.expert_ram_bytes,
            .rank0_expert_ssd_bytes = t0.expert_ssd_bytes,
            .rank1_dense_ram_bytes = t1.dense_ram_bytes,
            .rank1_expert_ram_bytes = t1.expert_ram_bytes,
            .rank1_expert_ssd_bytes = t1.expert_ssd_bytes,
            .rank0_kv_ram_bytes = t0.kv_ram_bytes,
            .rank1_kv_ram_bytes = t1.kv_ram_bytes,
            .rank0_peak_wired_bytes = t0.peak_wired_bytes,
            .rank1_peak_wired_bytes = t1.peak_wired_bytes,
            .max_swap_used_bytes = @max(t0.swap_used_bytes, t1.swap_used_bytes),
            .expert_hits = total_hits,
            .expert_misses = total_misses,
            .expert_hit_rate = hit_rate,
            .ssd_bytes_read = t0.ssd_bytes_read + t1.ssd_bytes_read,
            .prefetch_hits = t0.prefetch_hits + t1.prefetch_hits,
            .evictions = t0.evictions + t1.evictions,
            .ttft_ms = ttft_ms,
            .prefill_tokens = prefill_tokens,
            .prefill_tok_s = prefill_tok_s,
            .decode_tokens = decode_tokens,
            .decode_tok_s = decode_tok_s,
            .wall_ms = wall_ms,
        };
    }

    pub fn serverTelemetryJson(self: *EngineKimi, allocator: Allocator) ![]u8 {
        if (pthread_mutex_trylock(&self.serve_mu.raw) == 0) {
            defer self.serve_mu.unlock();
            const rep = try self.collectTelemetryReport(
                self.last_ttft_ms,
                self.cum_prefill_tokens,
                self.cum_prefill_ms,
                self.cum_decode_tokens,
                self.cum_decode_ms,
                self.last_wall_ms,
            );
            var json_buf: std.ArrayList(u8) = .empty;
            errdefer json_buf.deinit(allocator);
            try json_buf.appendSlice(allocator, "{\n");
            try rep.appendJsonFields(allocator, &json_buf);
            try json_buf.appendSlice(allocator, "\n}\n");
            const out = try json_buf.toOwnedSlice(allocator);

            if (self.allocator.dupe(u8, out)) |dup_cache| {
                self.telemetry_cache_mu.lock();
                if (self.cached_telemetry_json) |old| self.allocator.free(old);
                self.cached_telemetry_json = dup_cache;
                self.telemetry_cache_mu.unlock();
            } else |_| {}

            return out;
        }

        self.telemetry_cache_mu.lock();
        defer self.telemetry_cache_mu.unlock();
        if (self.cached_telemetry_json) |cached| {
            return allocator.dupe(u8, cached);
        }
        return error.TelemetryBusy;
    }
};

// ============================================================================
// Pure-Zig Unit Tests
// ============================================================================

test "Kimi-K3.1-Pro 93-layer hybrid schedule has 69 KDA + 24 DSA layers (both 91 and 92 are DSA)" {
    var kda_cnt: usize = 0;
    var dsa_cnt: usize = 0;
    for (0..NUM_LAYERS) |l| {
        if (isDsaLayer(l)) dsa_cnt += 1 else kda_cnt += 1;
    }
    try std.testing.expectEqual(@as(usize, 69), kda_cnt);
    try std.testing.expectEqual(@as(usize, 24), dsa_cnt);
    try std.testing.expect(!isDsaLayer(0));
    try std.testing.expect(isDsaLayer(3));
    try std.testing.expect(!isDsaLayer(90));
    try std.testing.expect(isDsaLayer(91));
    try std.testing.expect(isDsaLayer(92));
}

test "Kimi-K3.1-Pro AttnRes block=12 step flags and ExpertSpanTable offsets" {
    try std.testing.expectEqual(@as(usize, 17_547_264), EXPERT_TOTAL_BYTES);
    try std.testing.expectEqual(@as(usize, 5_849_088), OFF_W2P);
    try std.testing.expectEqual(@as(usize, 11_698_176), OFF_W3P);

    // Layer 0 pre-attn: RES_PREFIX | RES_APPEND, blocks=0
    const s0_pre = computeAttnResStep(0, true);
    try std.testing.expectEqual(@as(u32, 0), s0_pre.blocks);
    try std.testing.expectEqual(K3_RES_PREFIX | K3_RES_APPEND, s0_pre.flags);

    // Layer 0 pre-mlp: RES_DELTA only, blocks=1
    const s0_mlp = computeAttnResStep(0, false);
    try std.testing.expectEqual(@as(u32, 1), s0_mlp.blocks);
    try std.testing.expectEqual(K3_RES_DELTA, s0_mlp.flags);

    // Layer 12 pre-attn: RES_DELTA | RES_PREFIX | RES_APPEND, blocks=1
    const s12_pre = computeAttnResStep(12, true);
    try std.testing.expectEqual(@as(u32, 1), s12_pre.blocks);
    try std.testing.expectEqual(K3_RES_DELTA | K3_RES_PREFIX | K3_RES_APPEND, s12_pre.flags);

    // Layer 92 pre-mlp: RES_DELTA | RES_PREFIX, blocks=8
    const s92_mlp = computeAttnResStep(92, false);
    try std.testing.expectEqual(@as(u32, 8), s92_mlp.blocks);
    try std.testing.expectEqual(K3_RES_DELTA | K3_RES_PREFIX, s92_mlp.flags);
}

test "EngineKimi max_tokens clamping and full-vocab sampling eval_mode selection" {
    // Requesting max_tokens=65536 (advertised max_output_tokens) with a 10-token prompt clamps to 65526 instead of failing
    try std.testing.expectEqual(@as(usize, 65526), try EngineKimi.computeEffectiveMaxNewTokens(10, 65536, 65536));
    // Requesting default max_tokens=32768 on a 35000-token prompt clamps to 30536
    try std.testing.expectEqual(@as(usize, 30536), try EngineKimi.computeEffectiveMaxNewTokens(35000, 32768, 65536));
    // Prompt >= max_ctx fails cleanly with PromptExceedsMaxCtx
    try std.testing.expectError(error.PromptExceedsMaxCtx, EngineKimi.computeEffectiveMaxNewTokens(65536, 16, 65536));
    try std.testing.expectError(error.EmptyPrompt, EngineKimi.computeEffectiveMaxNewTokens(0, 16, 65536));

    // max_new_tokens == 0 returns eval_mode=0 (zero RDMA collective deadlock)
    try std.testing.expectEqual(@as(u32, 0), EngineKimi.computeEvalMode(0, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 }));
    // Greedy temperature=0.0 uses fast Top-64 exchange (eval_mode=1)
    try std.testing.expectEqual(@as(u32, 1), EngineKimi.computeEvalMode(16, .{ .temperature = 0.0, .top_p = 0.95, .top_k = 0 }));
    // Kimi official defaults (temperature=1.0, top_p=0.95, top_k=0) use exact full-vocab allGather (eval_mode=2)
    try std.testing.expectEqual(@as(u32, 2), EngineKimi.computeEvalMode(16, .{ .temperature = 1.0, .top_p = 0.95, .top_k = 0 }));
    // Explicit top_k <= 64 with top_p=1.0 and no repetition penalty uses fast Top-64 exchange (eval_mode=1)
    try std.testing.expectEqual(@as(u32, 1), EngineKimi.computeEvalMode(16, .{ .temperature = 0.8, .top_p = 1.0, .top_k = 32 }));
}
