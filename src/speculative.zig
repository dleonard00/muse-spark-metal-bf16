//! Lossless DFlash2 Speculative Decoding Subsystem for `muse-spark-bf16` (`Muse-Spark-Open-816B-A42B` BF16).
//!
//! Architecture:
//!   - 5-layer Qwen3 non-causal block-diffusion drafter (`Muse-Spark-Open-DFlash2`, TP=2 sharded in BF16,
//!     fused `qkv_proj` + `gate_up_proj` + stacked 5-layer `ctx_kv_stacked`, ~4.7–4.9 GiB/rank).
//!   - 2-tap `GroupedDynamicCausalConv` + rank-256 `CandidateSelector` (`block_size = 8` -> up to 7 drafts).
//!   - Shares the target's `embed_tokens` and TP=2 `lm_head_local` (zero extra embedding/head RAM!).
//!   - Verification runs exact BF16 target block forward (`B = 1 + K`):
//!       * Greedy (`T <= 0`): 100% bitwise identical token stream to `spec = off`.
//!       * Stochastic (`T > 0`): exact Leviathan/Chen rejection sampling + residual resampling.

const std = @import("std");
const constants = @import("constants.zig");
const metal = @import("metal.zig");
const rdma_mod = @import("rdma.zig");
const arena_mod = @import("arena.zig");
const st_mod = @import("safetensors.zig");
const kernels_mod = @import("kernels.zig");
const bf16_zip12 = @import("bf16_zip12.zig");

const Allocator = std.mem.Allocator;
const GpuArena = arena_mod.GpuArena;
const GpuSlice = arena_mod.GpuSlice;
const BudgetPlan = arena_mod.BudgetPlan;

pub const MAX_DRAFT_TOKENS: usize = 7;
pub const MAX_TREE_NODES: usize = 16;
pub const MAX_VERIFY_B: usize = 64; // Move 37 R6-3: supports c=16 continuous batching (16 x 4 = 64!)
pub const MAX_LINEAR_PLD_B: usize = 128; // Move 37 R6: escalating K=15->31->63->127 edit-boundary >=10-gram PLD!
pub const NUM_TAP_LAYERS: usize = 5;
pub const DRAFT_NUM_LAYERS: usize = 5;
pub const DRAFT_SWA_WINDOW: usize = 2048;
pub const DRAFT_KV_CAPACITY: usize = 2560; // 2048 + 512 slack
pub const MAX_DRAFT_SLOTS: usize = 16; // Move 37 R6-3: 16 concurrent DFlash2 KV slots (+300 MiB total!)
pub const MAX_MS_DRAFT_LOGITS: usize = 64; // Supports 16x3=48, 8x3=24, 4x3=12, 2x6=12, 1x7=7
pub const MAX_TAP_ROWS: usize = 2048; // DFlash2 only attends to <= 2048 ctx tokens

// Exact `Muse-Spark-Open-DFlash2/config.json` constants
pub const DFLASH2_DEFAULT_DIR: []const u8 = "models/Muse-Spark-Open-DFlash2";
pub const DFLASH2_TAP_LAYERS: [NUM_TAP_LAYERS]usize = .{ 1, 16, 30, 44, 59 };
pub const DFLASH2_BLOCK_SIZE: usize = 8; // [anchor, MASK x 7] -> predict from slots 1..7
pub const DFLASH2_MASK_TOKEN_ID: u32 = 200002;
pub const DFLASH2_Q_HEADS: u32 = 64; // 32 per rank
pub const DFLASH2_KV_HEADS: u32 = 8; // 4 per rank
pub const DFLASH2_HEAD_DIM: u32 = 128;
pub const DFLASH2_INTERMEDIATE: u32 = 28672; // 14336 per rank
pub const DFLASH2_CONV_GROUP_SIZE: u32 = 16;
pub const DFLASH2_CONV_NUM_GROUPS: u32 = constants.HIDDEN_SIZE / DFLASH2_CONV_GROUP_SIZE; // 512
pub const DFLASH2_CONV_PROJ_DIM: u32 = 2 * 2 * DFLASH2_CONV_NUM_GROUPS; // 2048
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;

pub const SpecStats = struct {
    cycles: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    emitted_tokens: u64 = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    tree_cycles: u64 = 0,
    tree_side_accepts: u64 = 0,
    lookup_cycles: u64 = 0,
    lookup_accepted: u64 = 0,

    pub fn reset(self: *SpecStats) void {
        self.* = .{};
    }

    pub fn accLen(self: *const SpecStats) f64 {
        if (self.cycles == 0) return 1.0;
        return @as(f64, @floatFromInt(self.emitted_tokens)) / @as(f64, @floatFromInt(self.cycles));
    }

    pub fn acceptPct(self: *const SpecStats) f64 {
        if (self.proposed_tokens == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.accepted_tokens)) / @as(f64, @floatFromInt(self.proposed_tokens));
    }
};

/// Online-calibrated SSD-Miss-Aware Unbiased Martingale / Wald's-Identity Bayes-Optimal Depth Pruner!
/// Maps DFlash2 slot_conf in [0,1] -> calibrated target acceptance prob p_hat(q) via 8-bin Beta-EMA,
/// and tracks empirical T_draft + T_verify(B) (which automatically includes SSD miss & RDMA straggler cost!).
pub const BayesDepthPruner = struct {
    pub const NBINS: usize = 8;
    bin_a: [NBINS]f64 = .{ 0.6, 1.4, 2.2, 3.0, 3.8, 4.6, 5.4, 5.8 },
    bin_n: [NBINS]f64 = .{ 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0 },
    t_draft_ms: f64 = 11.2,
    // Empirical M5 Ultra dual-Mac T_verify(B) prior (ms, includes GPU + SSD misses + RDMA straggler; auto-calibrated online!)
    t_ver_ms: [MAX_DRAFT_TOKENS + 2]f64 = .{ 0.0, 175.0, 220.0, 265.0, 308.0, 352.0, 396.0, 440.0, 484.0 },
    scaled: bool = false,

    pub inline fn binOf(q: f64) usize {
        const clamped = @max(0.0, @min(0.9999, q));
        const b: usize = @intFromFloat(clamped * @as(f64, NBINS));
        return @min(NBINS - 1, b);
    }

    pub inline fn pHat(self: *const BayesDepthPruner, q: f64) f64 {
        const b = binOf(q);
        return @max(0.05, @min(0.985, self.bin_a[b] / @max(self.bin_n[b], 1e-6)));
    }

    pub fn observeSlot(self: *BayesDepthPruner, q: f64, accepted: bool) void {
        const b = binOf(q);
        const decay: f64 = 0.985;
        self.bin_a[b] = self.bin_a[b] * decay + (if (accepted) @as(f64, 1.0) else @as(f64, 0.0));
        self.bin_n[b] = self.bin_n[b] * decay + 1.0;
    }

    pub fn observeTiming(self: *BayesDepthPruner, B_ver: usize, ver_ms: f64, draft_ms: f64) void {
        if (draft_ms > 0.2 and draft_ms < 200.0) {
            self.t_draft_ms = 0.85 * self.t_draft_ms + 0.15 * draft_ms;
        }
        if (B_ver >= 2 and B_ver <= MAX_DRAFT_TOKENS + 1 and ver_ms > 10.0 and ver_ms < 3000.0) {
            if (!self.scaled) {
                const ratio = @max(0.30, @min(2.5, ver_ms / @max(self.t_ver_ms[B_ver], 1.0)));
                for (1..MAX_DRAFT_TOKENS + 2) |i| self.t_ver_ms[i] *= ratio;
                self.scaled = true;
            } else if (ver_ms < 2.5 * self.t_ver_ms[B_ver]) {
                self.t_ver_ms[B_ver] = 0.85 * self.t_ver_ms[B_ver] + 0.15 * ver_ms;
                // Preserve gentle monotonicity across adjacent B buckets
                for (2..MAX_DRAFT_TOKENS + 2) |i| {
                    if (self.t_ver_ms[i] < self.t_ver_ms[i - 1] + 5.0) {
                        self.t_ver_ms[i] = self.t_ver_ms[i - 1] + 5.0;
                    }
                }
            }
        }
    }

    /// Exact Wald's-Identity optimal draft depth k* in [1..K_max].
    pub fn chooseDepth(self: *const BayesDepthPruner, slot_confs: []const f64) usize {
        const K_max = slot_confs.len;
        if (K_max <= 1) return K_max;
        var best_k: usize = 1;
        var e_emit: f64 = 1.0 + self.pHat(slot_confs[0]);
        var surv: f64 = self.pHat(slot_confs[0]);
        var best_tps: f64 = e_emit / (self.t_draft_ms + self.t_ver_ms[2]);
        for (2..K_max + 1) |k| {
            surv *= self.pHat(slot_confs[k - 1]);
            e_emit += surv;
            const tps = e_emit / (self.t_draft_ms + self.t_ver_ms[k + 1]);
            if (tps > best_tps) {
                best_tps = tps;
                best_k = k;
            }
        }
        return best_k;
    }
};

/// Adaptive-K early-exit predicate (always keeps slot 0 so K >= 1).
pub fn adaptiveKShouldStop(slot: usize, slot_conf: f64, cum_conf: f64, slot_thresh: f64, cum_thresh: f64) bool {
    if (slot == 0) return false;
    return (slot_conf < slot_thresh) or (cum_conf < cum_thresh);
}

// ============================================================================
// Metal 4.1 Parameter Structs (Exact ABI Match to metal/kernels_draft.metal)
// ============================================================================

pub const TapCopyParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    num_slots: u32 = NUM_TAP_LAYERS,
    slot_idx: u32,
};

pub const TapCompactParams = extern struct {
    D: u32 = constants.HIDDEN_SIZE,
    num_slots: u32 = NUM_TAP_LAYERS,
    n_keep: u32,
    _pad: u32 = 0,
    path: [16]u32 = @splat(0),
};

pub const DraftEmbedParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftConvParams = extern struct {
    B: u32,
    H: u32 = constants.HIDDEN_SIZE,
    block_size: u32 = DFLASH2_BLOCK_SIZE,
    group_size: u32 = DFLASH2_CONV_GROUP_SIZE,
    num_groups: u32 = DFLASH2_CONV_NUM_GROUPS,
    side: u32 = 0,
    has_norm: u32 = 1,
    eps: f32 = constants.RMS_NORM_EPS,
};

pub const DraftRmsAddParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    has_res: u32 = 1,
    eps: f32 = constants.RMS_NORM_EPS,
};

pub const DraftQkRopeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = DFLASH2_HEAD_DIM,
    pos_offset: u32,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    mode: u32 = 1,
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = 1.0,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftAttnParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = DFLASH2_HEAD_DIM,
    ctx_len: u32,
    window_size: u32 = DRAFT_SWA_WINDOW,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    is_causal: u32 = 0,
    attn_scale: f32,
    rms_eps: f32 = constants.RMS_NORM_EPS,
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftFusedSwigluParams = extern struct {
    B: u32,
    N: u32,
    _p0: u32 = 0,
    _p1: u32 = 0,
};

pub const DraftStackedCtxParams = extern struct {
    B: u32,
    HK: u32,
    num_layers: u32 = DRAFT_NUM_LAYERS,
    pos_offset: u32,
    kv_capacity: u32 = DRAFT_KV_CAPACITY,
    eps: f32 = constants.RMS_NORM_EPS,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    layer_idx: u32,
};

pub const DraftQ4Params = extern struct {
    M: u32,
    N: u32,
    K: u32,
    _p0: u32 = 0,
    scale_off: u64,
};

pub const DraftGatherPredParams = extern struct {
    n_slots: u32,
    k_per_slot: u32,
    block_size: u32 = DFLASH2_BLOCK_SIZE,
    H: u32 = constants.HIDDEN_SIZE,
};

pub const Q4Layout = struct {
    q4_bytes: usize,
    scale_off: usize,
    total_bytes: usize,
};

pub inline fn q4MatrixLayout(N: usize, K: usize) Q4Layout {
    constants.assertAlways((K & 31) == 0, "Q4_0 K must be multiple of 32");
    const q4_bytes = N * (K / 2);
    const scale_off = constants.alignUp(q4_bytes, 16);
    const scale_bytes = N * (K / 32) * 2;
    return .{
        .q4_bytes = q4_bytes,
        .scale_off = scale_off,
        .total_bytes = constants.alignUp(scale_off + scale_bytes, 16),
    };
}

/// Quantizes a BF16 [N, K] matrix into 16-byte-aligned Planar Q4_0 (group-32, fp16 scales).
pub fn quantizeBf16ToQ4_0(src_bf16: []const u16, N: usize, K: usize, dst: []u8) void {
    const lay = q4MatrixLayout(N, K);
    constants.assertAlways(dst.len >= lay.total_bytes, "Q4_0 dst buffer size");
    const n_groups = K / 32;
    const q4_out = dst[0..lay.q4_bytes];
    const sc_out: [*]f16 = @ptrCast(@alignCast(dst.ptr + lay.scale_off));

    for (0..N) |row| {
        const src_row = src_bf16[row * K .. (row + 1) * K];
        const q_row = q4_out[row * (K / 2) .. (row + 1) * (K / 2)];
        const s_row = sc_out[row * n_groups .. (row + 1) * n_groups];
        for (0..n_groups) |g| {
            const gbase = g * 32;
            var vals: [32]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..32) |j| {
                const bits: u32 = @as(u32, src_row[gbase + j]) << 16;
                const fv: f32 = @bitCast(bits);
                vals[j] = fv;
                const av = @abs(fv);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
            const sc_h: f16 = @floatCast(sc);
            s_row[g] = sc_h;
            const inv_sc: f32 = if (@as(f32, @floatCast(sc_h)) > 0.0) 1.0 / @as(f32, @floatCast(sc_h)) else 0.0;
            const qoff = g * 16;
            for (0..16) |m| {
                const v0 = @round(vals[2 * m] * inv_sc);
                const v1 = @round(vals[2 * m + 1] * inv_sc);
                const q0: u8 = @intFromFloat(@max(-8.0, @min(7.0, v0)) + 8.0);
                const q1: u8 = @intFromFloat(@max(-8.0, @min(7.0, v1)) + 8.0);
                q_row[qoff + m] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
    }
}

// ============================================================================
// DraftKernelSet
// ============================================================================

pub const DraftKernelSet = struct {
    tap_copy: metal.Pipeline,
    tap_compact: metal.Pipeline,
    embed_raw: metal.Pipeline,
    conv_prepare: metal.Pipeline,
    conv_finish_add_norm: metal.Pipeline,
    rms_norm_add: metal.Pipeline,
    split_qkv_qk_rope: metal.Pipeline,
    qwen3_attn: metal.Pipeline,
    swiglu_fused: metal.Pipeline,
    scatter_ctx_kv: metal.Pipeline,
    gemv_q4_0: metal.Pipeline,
    gather_pred_rows: metal.Pipeline,
    split_qkv_qk_rope_ms: metal.Pipeline,
    qwen3_attn_ms: metal.Pipeline,
    scatter_ctx_kv_ms: metal.Pipeline,
    at: metal.ArgTable,

    pub fn init(ctx: *metal.Context) !DraftKernelSet {
        const tap_copy = try ctx.pipeline("copy_f32_to_bf16_concat_slot");
        errdefer tap_copy.deinit();
        const tap_compact = try ctx.pipeline("tap_compact_tree_path");
        errdefer tap_compact.deinit();
        const embed_raw = try ctx.pipeline("draft_embed_raw_bf16");
        errdefer embed_raw.deinit();
        const conv_prepare = try ctx.pipeline("draft_grouped_conv_prepare");
        errdefer conv_prepare.deinit();
        const conv_finish_add_norm = try ctx.pipeline("draft_grouped_conv_finish_add_norm");
        errdefer conv_finish_add_norm.deinit();
        const rms_norm_add = try ctx.pipeline("draft_rms_norm_add_bf16");
        errdefer rms_norm_add.deinit();
        const split_qkv_qk_rope = try ctx.pipeline("draft_split_qkv_qk_norm_rope_d128");
        errdefer split_qkv_qk_rope.deinit();
        const qwen3_attn = try ctx.pipeline("draft_qwen3_attn_d128");
        errdefer qwen3_attn.deinit();
        const swiglu_fused = try ctx.pipeline("draft_swiglu_fused_bf16");
        errdefer swiglu_fused.deinit();
        const scatter_ctx_kv = try ctx.pipeline("draft_scatter_stacked_ctx_kv_layer_d128");
        errdefer scatter_ctx_kv.deinit();
        const gemv_q4_0 = try ctx.pipeline("draft_gemv_q4_0");
        errdefer gemv_q4_0.deinit();
        const gather_pred_rows = try ctx.pipeline("draft_gather_pred_rows_bf16");
        errdefer gather_pred_rows.deinit();
        const split_qkv_qk_rope_ms = try ctx.pipeline("draft_split_qkv_qk_norm_rope_d128_ms");
        errdefer split_qkv_qk_rope_ms.deinit();
        const qwen3_attn_ms = try ctx.pipeline("draft_qwen3_attn_d128_ms");
        errdefer qwen3_attn_ms.deinit();
        const scatter_ctx_kv_ms = try ctx.pipeline("draft_scatter_stacked_ctx_kv_layer_d128_ms");
        errdefer scatter_ctx_kv_ms.deinit();
        const at = try ctx.argTable(10);
        errdefer at.deinit();

        return .{
            .tap_copy = tap_copy,
            .tap_compact = tap_compact,
            .embed_raw = embed_raw,
            .conv_prepare = conv_prepare,
            .conv_finish_add_norm = conv_finish_add_norm,
            .rms_norm_add = rms_norm_add,
            .split_qkv_qk_rope = split_qkv_qk_rope,
            .qwen3_attn = qwen3_attn,
            .swiglu_fused = swiglu_fused,
            .scatter_ctx_kv = scatter_ctx_kv,
            .gemv_q4_0 = gemv_q4_0,
            .gather_pred_rows = gather_pred_rows,
            .split_qkv_qk_rope_ms = split_qkv_qk_rope_ms,
            .qwen3_attn_ms = qwen3_attn_ms,
            .scatter_ctx_kv_ms = scatter_ctx_kv_ms,
            .at = at,
        };
    }

    pub fn deinit(self: *DraftKernelSet) void {
        self.tap_copy.deinit();
        self.tap_compact.deinit();
        self.embed_raw.deinit();
        self.conv_prepare.deinit();
        self.conv_finish_add_norm.deinit();
        self.rms_norm_add.deinit();
        self.split_qkv_qk_rope.deinit();
        self.qwen3_attn.deinit();
        self.swiglu_fused.deinit();
        self.scatter_ctx_kv.deinit();
        self.gemv_q4_0.deinit();
        self.gather_pred_rows.deinit();
        self.split_qkv_qk_rope_ms.deinit();
        self.qwen3_attn_ms.deinit();
        self.scatter_ctx_kv_ms.deinit();
        self.at.deinit();
    }

    pub fn dispatchGemvQ4_0(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const lay = q4MatrixLayout(N, K);
        const p = DraftQ4Params{ .M = M, .N = N, .K = K, .scale_off = lay.scale_off };
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, ctx.pushConstants(DraftQ4Params, &p));
        ctx.setPipeline(self.gemv_q4_0);
        ctx.setArgTable(self.at);
        ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
    }

    pub fn dispatchTapCopy(self: *const DraftKernelSet, ctx: *metal.Context, h_f32: u64, tap_buf: u64, B: u32, slot_idx: u32) void {
        const p = TapCopyParams{ .B = B, .slot_idx = slot_idx };
        self.at.setAddr(0, h_f32);
        self.at.setAddr(1, tap_buf);
        self.at.setAddr(2, ctx.pushConstants(TapCopyParams, &p));
        ctx.setPipeline(self.tap_copy);
        ctx.setArgTable(self.at);
        const total: u32 = B * @as(u32, constants.HIDDEN_SIZE / 4);
        ctx.dispatchTg((total + 255) / 256, 1, 1, 256, 1, 1);
    }

    pub fn dispatchTapCompactTreePath(self: *const DraftKernelSet, ctx: *metal.Context, tap_buf: u64, n_keep: u32, path: [16]u32) void {
        const p = TapCompactParams{ .n_keep = n_keep, .path = path };
        self.at.setAddr(0, tap_buf);
        self.at.setAddr(1, ctx.pushConstants(TapCompactParams, &p));
        ctx.setPipeline(self.tap_compact);
        ctx.setArgTable(self.at);
        const row_v4: u32 = @as(u32, constants.HIDDEN_SIZE / 4) * @as(u32, NUM_TAP_LAYERS);
        ctx.dispatchTg((row_v4 + 255) / 256, 1, 1, 256, 1, 1);
    }

    pub fn dispatchEmbedRaw(self: *const DraftKernelSet, ctx: *metal.Context, tok_ids: u64, embed_tbl: u64, out: u64, B: u32) void {
        const p = DraftEmbedParams{ .B = B };
        self.at.setAddr(0, tok_ids);
        self.at.setAddr(1, embed_tbl);
        self.at.setAddr(2, out);
        self.at.setAddr(3, ctx.pushConstants(DraftEmbedParams, &p));
        ctx.setPipeline(self.embed_raw);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchConvPrepare(self: *const DraftKernelSet, ctx: *metal.Context, x: u64, proj: u64, base_k: u64, out: u64, B: u32) void {
        const p = DraftConvParams{ .B = B, .side = 0, .has_norm = 0 };
        self.at.setAddr(0, x);
        self.at.setAddr(1, proj);
        self.at.setAddr(2, base_k);
        self.at.setAddr(3, out);
        self.at.setAddr(4, ctx.pushConstants(DraftConvParams, &p));
        ctx.setPipeline(self.conv_prepare);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchConvFinishAddNorm(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        x: u64,
        proj: u64,
        base_k: u64,
        res_in: u64,
        norm_w: u64,
        res_out: u64,
        normed_out: u64,
        B: u32,
        has_norm: bool,
    ) void {
        const p = DraftConvParams{ .B = B, .side = 1, .has_norm = if (has_norm) 1 else 0 };
        self.at.setAddr(0, x);
        self.at.setAddr(1, proj);
        self.at.setAddr(2, base_k);
        self.at.setAddr(3, res_in);
        self.at.setAddr(4, norm_w);
        self.at.setAddr(5, res_out);
        self.at.setAddr(6, normed_out);
        self.at.setAddr(7, ctx.pushConstants(DraftConvParams, &p));
        ctx.setPipeline(self.conv_finish_add_norm);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRmsNormAdd(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        x: u64,
        res_in: u64,
        norm_w: u64,
        res_out: u64,
        normed_out: u64,
        B: u32,
        has_res: bool,
    ) void {
        const p = DraftRmsAddParams{ .B = B, .has_res = if (has_res) 1 else 0 };
        self.at.setAddr(0, x);
        self.at.setAddr(1, res_in);
        self.at.setAddr(2, norm_w);
        self.at.setAddr(3, res_out);
        self.at.setAddr(4, normed_out);
        self.at.setAddr(5, ctx.pushConstants(DraftRmsAddParams, &p));
        ctx.setPipeline(self.rms_norm_add);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchSplitQkvQkRope(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        qkv_packed: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        p: DraftQkRopeParams,
    ) void {
        self.at.setAddr(0, qkv_packed);
        self.at.setAddr(1, q_out);
        self.at.setAddr(2, k_out);
        self.at.setAddr(3, v_out);
        self.at.setAddr(4, q_norm_w);
        self.at.setAddr(5, k_norm_w);
        self.at.setAddr(6, ctx.pushConstants(DraftQkRopeParams, &p));
        ctx.setPipeline(self.split_qkv_qk_rope);
        ctx.setArgTable(self.at);
        const total_h = p.B * (p.HQ + 2 * p.HK);
        ctx.dispatchTg((total_h + 7) / 8, 1, 1, 256, 1, 1);
    }

    pub fn dispatchQwen3Attn(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        k_blk: u64,
        v_blk: u64,
        out: u64,
        p: DraftAttnParams,
    ) void {
        self.at.setAddr(0, q);
        self.at.setAddr(1, k_cache);
        self.at.setAddr(2, v_cache);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, out);
        self.at.setAddr(6, ctx.pushConstants(DraftAttnParams, &p));
        ctx.setPipeline(self.qwen3_attn);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(p.HQ, p.B, 1, 256, 1, 1);
    }

    pub fn dispatchSwigluFused(self: *const DraftKernelSet, ctx: *metal.Context, gate_up: u64, out: u64, B: u32, N: u32) void {
        const p = DraftFusedSwigluParams{ .B = B, .N = N };
        self.at.setAddr(0, gate_up);
        self.at.setAddr(1, out);
        self.at.setAddr(2, ctx.pushConstants(DraftFusedSwigluParams, &p));
        ctx.setPipeline(self.swiglu_fused);
        ctx.setArgTable(self.at);
        const total = B * N;
        ctx.dispatchTg((total + 255) / 256, 1, 1, 256, 1, 1);
    }

    pub fn dispatchScatterStackedCtxKvLayer(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        stacked_kv: u64,
        k_norm_w: u64,
        k_cache: u64,
        v_cache: u64,
        p: DraftStackedCtxParams,
    ) void {
        self.at.setAddr(0, stacked_kv);
        self.at.setAddr(1, k_norm_w);
        self.at.setAddr(2, k_cache);
        self.at.setAddr(3, v_cache);
        self.at.setAddr(4, ctx.pushConstants(DraftStackedCtxParams, &p));
        ctx.setPipeline(self.scatter_ctx_kv);
        ctx.setArgTable(self.at);
        const total_h = p.B * 2 * p.HK;
        ctx.dispatchTg((total_h + 7) / 8, 1, 1, 256, 1, 1);
    }

    pub fn dispatchGatherPredRows(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        src: u64,
        dst: u64,
        n_slots: u32,
        k_per_slot: u32,
    ) void {
        const p = DraftGatherPredParams{ .n_slots = n_slots, .k_per_slot = k_per_slot };
        self.at.setAddr(0, src);
        self.at.setAddr(1, dst);
        self.at.setAddr(2, ctx.pushConstants(DraftGatherPredParams, &p));
        ctx.setPipeline(self.gather_pred_rows);
        ctx.setArgTable(self.at);
        const total: u32 = n_slots * k_per_slot * @as(u32, constants.HIDDEN_SIZE / 4);
        ctx.dispatchTg((total + 255) / 256, 1, 1, 256, 1, 1);
    }

    pub fn dispatchSplitQkvQkRopeMs(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        qkv_packed: u64,
        q_out: u64,
        k_out: u64,
        v_out: u64,
        q_norm_w: u64,
        k_norm_w: u64,
        blk_meta: u64,
        p: DraftQkRopeParams,
    ) void {
        self.at.setAddr(0, qkv_packed);
        self.at.setAddr(1, q_out);
        self.at.setAddr(2, k_out);
        self.at.setAddr(3, v_out);
        self.at.setAddr(4, q_norm_w);
        self.at.setAddr(5, k_norm_w);
        self.at.setAddr(6, blk_meta);
        self.at.setAddr(7, ctx.pushConstants(DraftQkRopeParams, &p));
        ctx.setPipeline(self.split_qkv_qk_rope_ms);
        ctx.setArgTable(self.at);
        const total_h = p.B * (p.HQ + 2 * p.HK);
        ctx.dispatchTg((total_h + 7) / 8, 1, 1, 256, 1, 1);
    }

    pub fn dispatchQwen3AttnMs(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        q: u64,
        k_cache_base: u64,
        v_cache_base: u64,
        k_blk: u64,
        v_blk: u64,
        out: u64,
        blk_meta: u64,
        p: DraftAttnParams,
    ) void {
        self.at.setAddr(0, q);
        self.at.setAddr(1, k_cache_base);
        self.at.setAddr(2, v_cache_base);
        self.at.setAddr(3, k_blk);
        self.at.setAddr(4, v_blk);
        self.at.setAddr(5, out);
        self.at.setAddr(6, blk_meta);
        self.at.setAddr(7, ctx.pushConstants(DraftAttnParams, &p));
        ctx.setPipeline(self.qwen3_attn_ms);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(p.HQ, p.B, 1, 256, 1, 1);
    }

    pub fn dispatchScatterStackedCtxKvLayerMs(
        self: *const DraftKernelSet,
        ctx: *metal.Context,
        stacked_kv: u64,
        k_norm_w: u64,
        k_cache_base: u64,
        v_cache_base: u64,
        row_meta: u64,
        p: DraftStackedCtxParams,
    ) void {
        self.at.setAddr(0, stacked_kv);
        self.at.setAddr(1, k_norm_w);
        self.at.setAddr(2, k_cache_base);
        self.at.setAddr(3, v_cache_base);
        self.at.setAddr(4, row_meta);
        self.at.setAddr(5, ctx.pushConstants(DraftStackedCtxParams, &p));
        ctx.setPipeline(self.scatter_ctx_kv_ms);
        ctx.setArgTable(self.at);
        const total_h = p.B * 2 * p.HK;
        ctx.dispatchTg((total_h + 7) / 8, 1, 1, 256, 1, 1);
    }
};

// ============================================================================
// Draft Proposal & Exact Lossless Verification (Greedy + Leviathan/Chen)
// ============================================================================

pub const CandidateDist = struct {
    count: usize = 0,
    ids: [DFLASH2_SELECTOR_TOP_K]u32 = @splat(0),
    probs: [DFLASH2_SELECTOR_TOP_K]f64 = @splat(0.0),

    pub fn probOf(self: *const CandidateDist, tok: u32) f64 {
        for (0..self.count) |i| {
            if (self.ids[i] == tok) return self.probs[i];
        }
        return 0.0;
    }
};

pub const DraftProposal = struct {
    count: usize = 0,
    tokens: [MAX_DRAFT_TOKENS]u32 = @splat(0),
    q_dists: [MAX_DRAFT_TOKENS]CandidateDist = @splat(.{}),
    slot_confs: [MAX_DRAFT_TOKENS]f64 = @splat(0.0),
    cum_confs: [MAX_DRAFT_TOKENS]f64 = @splat(0.0),
};

pub const VerifyResult = struct {
    accepted: usize,
    bonus_token: u32,
};

pub const TargetDist = struct {
    count: usize,
    ids: [128]u32,
    probs: [128]f64,

    pub fn probOf(self: *const TargetDist, tok: u32) f64 {
        for (0..self.count) |i| {
            if (self.ids[i] == tok) return self.probs[i];
        }
        return 0.0;
    }
};

pub fn buildTargetDistribution(
    local: *const kernels_mod.LocalTopKOutput,
    peer: ?*const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
) TargetDist {
    var merged: [128]kernels_mod.TopKEntry = undefined;
    var n: usize = 0;

    const c0: usize = @min(local.count, 64);
    for (0..c0) |i| {
        merged[n] = local.entries[i];
        n += 1;
    }
    if (peer) |pr| {
        const c1: usize = @min(pr.count, 64);
        for (0..c1) |i| {
            merged[n] = pr.entries[i];
            n += 1;
        }
    }
    constants.assertAlways(n > 0, "buildTargetDistribution requires >= 1 candidate");

    std.mem.sort(kernels_mod.TopKEntry, merged[0..n], {}, struct {
        fn lessThan(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.token_id < b.token_id;
        }
    }.lessThan);

    var out = TargetDist{
        .count = 1,
        .ids = @splat(0),
        .probs = @splat(0.0),
    };

    if (temperature <= 0.0) {
        out.count = 1;
        out.ids[0] = merged[0].token_id;
        out.probs[0] = 1.0;
        return out;
    }

    const limit: usize = if (top_k > 0) @min(@as(usize, top_k), n) else @min(@as(usize, 64), n);
    const inv_temp: f64 = 1.0 / @as(f64, temperature);
    const max_l: f64 = @as(f64, merged[0].logit);

    var sum_p: f64 = 0.0;
    for (0..limit) |i| {
        const p = @exp((@as(f64, merged[i].logit) - max_l) * inv_temp);
        out.ids[i] = merged[i].token_id;
        out.probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
        out.count = 1;
        out.ids[0] = merged[0].token_id;
        out.probs[0] = 1.0;
        return out;
    }

    var cutoff: usize = limit;
    if (top_p < 1.0 and top_p > 0.0) {
        const thresh = @as(f64, top_p) * sum_p;
        var cum: f64 = 0.0;
        cutoff = 1;
        for (0..limit) |i| {
            cum += out.probs[i];
            cutoff = i + 1;
            if (cum >= thresh) break;
        }
        sum_p = cum;
    }

    const inv_sum = 1.0 / sum_p;
    for (0..cutoff) |i| {
        out.probs[i] *= inv_sum;
    }
    out.count = cutoff;
    return out;
}

/// Exact Leviathan/Chen / Greedy block verification across `K = proposal.count` draft tokens.
/// `local_topks` & `peer_topks` have length >= `K + 1`.
pub fn verifyBlock(
    proposal: *const DraftProposal,
    local_topks: []const kernels_mod.LocalTopKOutput,
    peer_topks: ?[]const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    rng: anytype,
) VerifyResult {
    const K = proposal.count;
    constants.assertAlways(local_topks.len >= K + 1, "verifyBlock needs K+1 local target slots");
    if (peer_topks) |pt| {
        constants.assertAlways(pt.len >= K + 1, "verifyBlock needs K+1 peer target slots");
    }

    // 1. Greedy fast path: 100% bitwise identical to non-speculative target argmax!
    if (temperature <= 0.0) {
        for (0..K) |k| {
            const pr: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[k] else null;
            const p = buildTargetDistribution(&local_topks[k], pr, 0.0, 1.0, 0);
            const target_tok = p.ids[0];
            if (target_tok != proposal.tokens[k]) {
                return .{ .accepted = k, .bonus_token = target_tok };
            }
        }
        const pr_b: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[K] else null;
        const p_bonus = buildTargetDistribution(&local_topks[K], pr_b, 0.0, 1.0, 0);
        return .{ .accepted = K, .bonus_token = p_bonus.ids[0] };
    }

    // 2. Stochastic exact Leviathan/Chen rejection sampling:
    for (0..K) |k| {
        const pr: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[k] else null;
        const p = buildTargetDistribution(&local_topks[k], pr, temperature, top_p, top_k);
        const d_tok = proposal.tokens[k];
        const p_d = p.probOf(d_tok);
        const q_d = if (proposal.q_dists[k].count == 0) 1.0 else proposal.q_dists[k].probOf(d_tok);

        const accept_prob: f64 = if (q_d <= 0.0) 0.0 else @min(1.0, p_d / q_d);
        const u: f64 = @as(f64, rng.nextF32());
        if (u < accept_prob) {
            continue;
        }

        // Rejected: sample from residual distribution norm(max(0, p(v) - q(v)))
        var res_probs: [128]f64 = undefined;
        var res_sum: f64 = 0.0;
        for (0..p.count) |i| {
            const q_v = if (proposal.q_dists[k].count == 0)
                (if (p.ids[i] == d_tok) @as(f64, 1.0) else @as(f64, 0.0))
            else
                proposal.q_dists[k].probOf(p.ids[i]);
            const diff = @max(0.0, p.probs[i] - q_v);
            res_probs[i] = diff;
            res_sum += diff;
        }
        if (res_sum > 1e-12) {
            const r = @as(f64, rng.nextF32()) * res_sum;
            var acc: f64 = 0.0;
            for (0..p.count) |i| {
                acc += res_probs[i];
                if (r < acc) return .{ .accepted = k, .bonus_token = p.ids[i] };
            }
            return .{ .accepted = k, .bonus_token = p.ids[p.count - 1] };
        }
        const r = @as(f64, rng.nextF32());
        var acc: f64 = 0.0;
        for (0..p.count) |i| {
            acc += p.probs[i];
            if (r < acc) return .{ .accepted = k, .bonus_token = p.ids[i] };
        }
        return .{ .accepted = k, .bonus_token = p.ids[p.count - 1] };
    }

    const pr_b: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[K] else null;
    const p_bonus = buildTargetDistribution(&local_topks[K], pr_b, temperature, top_p, top_k);
    const r = @as(f64, rng.nextF32());
    var acc: f64 = 0.0;
    for (0..p_bonus.count) |i| {
        acc += p_bonus.probs[i];
        if (r < acc) return .{ .accepted = K, .bonus_token = p_bonus.ids[i] };
    }
    return .{ .accepted = K, .bonus_token = p_bonus.ids[p_bonus.count - 1] };
}

// ============================================================================
// Move 37 Round 3: Zero-Cost Prompt-Lookup N-Gram + Zero-Extra-GPU-Pass
// CandidateSelector Multi-Branch Speculative Verification Tree (B <= 16)
// ============================================================================

pub const DraftTree = struct {
    count: usize = 1, // total nodes including root 0 (1..MAX_TREE_NODES)
    tokens: [MAX_TREE_NODES]u32 = @splat(0),
    parents: [MAX_TREE_NODES]u8 = @splat(0xFF),
    depths: [MAX_TREE_NODES]u32 = @splat(0),
    masks: [MAX_TREE_NODES]u32 = @splat(0),
    // Per-node child distribution q(. | u) over Top-16 candidates at slot = depths[u].
    // count == 0 indicates deterministic delta(tok) (e.g. prompt-lookup).
    child_dists: [MAX_TREE_NODES]CandidateDist = @splat(.{}),
    is_tree: bool = false, // false iff strictly linear chain 0->1->...->count-1
    is_prompt_lookup: bool = false,

    pub fn fromLinear(anchor_tok: u32, prop: *const DraftProposal) DraftTree {
        var t = DraftTree{ .count = 1 + prop.count, .is_tree = false, .is_prompt_lookup = false };
        t.tokens[0] = anchor_tok;
        t.parents[0] = 0xFF;
        t.depths[0] = 0;
        t.masks[0] = 1;
        for (0..prop.count) |k| {
            const idx = 1 + k;
            t.tokens[idx] = prop.tokens[k];
            t.parents[idx] = @intCast(idx - 1);
            t.depths[idx] = @intCast(idx);
            t.masks[idx] = (@as(u32, 1) << @intCast(idx + 1)) - 1;
            t.child_dists[idx - 1] = prop.q_dists[k];
        }
        return t;
    }
};

pub const TreeVerifyResult = struct {
    accepted: usize, // accepted draft tokens (n_keep - 1)
    n_keep: usize, // total verified nodes along accepted path including root (1..tree.count)
    path: [MAX_TREE_NODES]u32 = @splat(0), // path[0]=0, path[1..n_keep]=accepted node indices
    bonus_token: u32,
    used_side_branch: bool = false,
};

/// Move 37 R5 (S4): Longest-Suffix-Match (12 -> 8 -> 6-gram) Escalating Zero-Cost Prompt-Lookup drafter.
///   - Matches longest suffix first so repeated boilerplate jumps to the exact enclosing code block.
///   - `cap_limit` escalates 6 -> 10 -> 14 on consecutive full-accept streaks (backed by 6-KiB BM=32 Zip12 NAX!).
///   - Pointer-out + explicit `usize` arithmetic preserves Zig 0.17.1 LLVM 21 ReleaseFast safety.
pub noinline fn proposePromptLookupIntoEx(
    history: []const u32,
    prompt_len: usize,
    max_k: usize,
    cap_limit: usize,
    out: *DraftTree,
) bool {
    const hard_cap: usize = @min(cap_limit, MAX_TREE_NODES - 1);
    const cap_k: usize = @min(max_k, hard_cap);
    if (cap_k < 4 or history.len < 16) return false;
    const anchor_tok = history[history.len - 1];
    const search_lo: usize = if (history.len > 8192) history.len - 8192 else 0;
    const eff_prompt = @min(prompt_len, history.len);
    const min_c: usize = 4;

    // Pass 1: Longest-suffix match inside prompt (12 -> 8 -> 6-gram)
    const prompt_ngs = [_]usize{ 12, 8, 6 };
    for (prompt_ngs) |ng| {
        if (eff_prompt < ng + min_c or history.len < ng + min_c) continue;
        const tail_start = history.len - ng;
        if (tail_start < ng + min_c) continue;
        const tail = history[tail_start..];
        const prompt_max_pos = eff_prompt - ng - min_c;
        const max_pos = @min(tail_start - ng - min_c, prompt_max_pos);
        if (max_pos < search_lo) continue;

        var pos: usize = max_pos;
        while (true) {
            if (history[pos + ng - 1] == anchor_tok and std.mem.eql(u32, history[pos .. pos + ng], tail)) {
                const match_end = pos + ng;
                const avail = @min(eff_prompt, tail_start) - match_end;
                const cont_avail: usize = @min(cap_k, avail);
                if (cont_avail >= min_c) {
                    const n_nodes: usize = @as(usize, 1) + cont_avail;
                    out.is_tree = false;
                    out.is_prompt_lookup = true;
                    out.tokens[0] = anchor_tok;
                    out.parents[0] = 0xFF;
                    out.depths[0] = 0;
                    out.masks[0] = 1;
                    out.child_dists[0].count = 0;
                    for (0..cont_avail) |k| {
                        const idx: usize = @as(usize, 1) + k;
                        out.tokens[idx] = history[match_end + k];
                        out.parents[idx] = @intCast(idx - 1);
                        out.depths[idx] = @intCast(idx);
                        out.masks[idx] = (@as(u32, 1) << @intCast(idx + 1)) - 1;
                        out.child_dists[idx].count = 0;
                    }
                    out.count = n_nodes;
                    return true;
                }
            }
            if (pos <= search_lo) break;
            pos -= 1;
        }
    }

    // Pass 2: Longest-suffix match anywhere in recent history (12 -> 8-gram)
    const hist_ngs = [_]usize{ 12, 8 };
    for (hist_ngs) |ng| {
        if (history.len < 2 * ng + min_c) continue;
        const tail_start = history.len - ng;
        const tail = history[tail_start..];
        const max_pos = tail_start - ng - min_c;
        if (max_pos < search_lo) continue;

        var pos: usize = max_pos;
        while (true) {
            if (history[pos + ng - 1] == anchor_tok and std.mem.eql(u32, history[pos .. pos + ng], tail)) {
                const match_end = pos + ng;
                const avail = tail_start - match_end;
                const cont_avail: usize = @min(cap_k, avail);
                if (cont_avail >= min_c) {
                    const n_nodes: usize = @as(usize, 1) + cont_avail;
                    out.is_tree = false;
                    out.is_prompt_lookup = true;
                    out.tokens[0] = anchor_tok;
                    out.parents[0] = 0xFF;
                    out.depths[0] = 0;
                    out.masks[0] = 1;
                    out.child_dists[0].count = 0;
                    for (0..cont_avail) |k| {
                        const idx: usize = @as(usize, 1) + k;
                        out.tokens[idx] = history[match_end + k];
                        out.parents[idx] = @intCast(idx - 1);
                        out.depths[idx] = @intCast(idx);
                        out.masks[idx] = (@as(u32, 1) << @intCast(idx + 1)) - 1;
                        out.child_dists[idx].count = 0;
                    }
                    out.count = n_nodes;
                    return true;
                }
            }
            if (pos <= search_lo) break;
            pos -= 1;
        }
    }
    return false;
}

pub const LinearPldProposal = struct {
    count: usize = 1, // 1 + K (1..MAX_LINEAR_PLD_B)
    match_ngram: usize = 0,
    tokens: [MAX_LINEAR_PLD_B]u32 = @splat(0),
};

pub const LinearPldVerifyResult = struct {
    accepted: usize,
    n_keep: usize, // 1 + accepted
    bonus_token: u32,
};

/// Move 37 R6: Escalating Edit-Boundary >=10-Gram Linear Prompt-Lookup Drafter (`K = 15 -> 31 -> 63 -> 127`).
/// - Searches longest suffix first (`16 -> 12 -> 10 -> 8 -> 6` in prompt, `16 -> 12 -> 10 -> 8` in history)
///   over up to 16,384 recent tokens.
/// - `>=10`-gram matches unlock deep verbatim spans (`cap_high`, up to 127 draft tokens in ONE BF16 forward pass!),
///   while shorter 6..9-gram matches stay conservative (`cap_std`) to avoid wasted MoE tokens on prose.
pub noinline fn proposePromptLookupLinear(
    history: []const u32,
    prompt_len: usize,
    max_k: usize,
    cap_high: usize,
    cap_std: usize,
    out: *LinearPldProposal,
) bool {
    const hard_hi: usize = @min(max_k, @min(cap_high, MAX_LINEAR_PLD_B - 1));
    const hard_lo: usize = @min(max_k, @min(cap_std, MAX_LINEAR_PLD_B - 1));
    if (hard_hi < 4 or history.len < 16) return false;
    const anchor_tok = history[history.len - 1];
    const search_lo: usize = if (history.len > 16384) history.len - 16384 else 0;
    const eff_prompt = @min(prompt_len, history.len);
    const min_c: usize = 4;

    // Pass 1: Prompt matches (16 -> 12 -> 10 -> 8 -> 6)
    const prompt_ngs = [_]usize{ 16, 12, 10, 8, 6 };
    for (prompt_ngs) |ng| {
        const cap_k = if (ng >= 10) hard_hi else hard_lo;
        if (cap_k < min_c) continue;
        if (eff_prompt < ng + min_c or history.len < ng + min_c) continue;
        const tail_start = history.len - ng;
        if (tail_start < ng + min_c) continue;
        const tail = history[tail_start..];
        const prompt_max_pos = eff_prompt - ng - min_c;
        const max_pos = @min(tail_start - ng - min_c, prompt_max_pos);
        if (max_pos < search_lo) continue;

        var pos: usize = max_pos;
        while (true) {
            if (history[pos + ng - 1] == anchor_tok and std.mem.eql(u32, history[pos .. pos + ng], tail)) {
                const match_end = pos + ng;
                const avail = @min(eff_prompt, tail_start) - match_end;
                const cont_avail: usize = @min(cap_k, avail);
                if (cont_avail >= min_c) {
                    out.tokens[0] = anchor_tok;
                    for (0..cont_avail) |k| {
                        out.tokens[1 + k] = history[match_end + k];
                    }
                    out.count = 1 + cont_avail;
                    out.match_ngram = ng;
                    return true;
                }
            }
            if (pos <= search_lo) break;
            pos -= 1;
        }
    }

    // Pass 2: Recent history matches (16 -> 12 -> 10 -> 8)
    const hist_ngs = [_]usize{ 16, 12, 10, 8 };
    for (hist_ngs) |ng| {
        const cap_k = if (ng >= 10) hard_hi else hard_lo;
        if (cap_k < min_c) continue;
        if (history.len < 2 * ng + min_c) continue;
        const tail_start = history.len - ng;
        const tail = history[tail_start..];
        const max_pos = tail_start - ng - min_c;
        if (max_pos < search_lo) continue;

        var pos: usize = max_pos;
        while (true) {
            if (history[pos + ng - 1] == anchor_tok and std.mem.eql(u32, history[pos .. pos + ng], tail)) {
                const match_end = pos + ng;
                const avail = tail_start - match_end;
                const cont_avail: usize = @min(cap_k, avail);
                if (cont_avail >= min_c) {
                    out.tokens[0] = anchor_tok;
                    for (0..cont_avail) |k| {
                        out.tokens[1 + k] = history[match_end + k];
                    }
                    out.count = 1 + cont_avail;
                    out.match_ngram = ng;
                    return true;
                }
            }
            if (pos <= search_lo) break;
            pos -= 1;
        }
    }
    return false;
}

/// Exact lossless verification for linear PLD up to B = 128 (`T == 0` exact argmax, `T > 0` exact one-hot residual!).
pub fn verifyLinearPld(
    prop: *const LinearPldProposal,
    local_topks: []const kernels_mod.LocalTopKOutput,
    peer_topks: ?[]const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    rng: anytype,
) LinearPldVerifyResult {
    const B = prop.count;
    constants.assertAlways(B >= 1 and B <= MAX_LINEAR_PLD_B, "verifyLinearPld valid B");
    const K = B - 1;
    var accepted: usize = 0;

    if (temperature <= 0.0) {
        for (0..K) |i| {
            const pr: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[i] else null;
            const target_tok = buildTargetDistribution(&local_topks[i], pr, 0.0, 1.0, 0).ids[0];
            if (target_tok == prop.tokens[1 + i]) {
                accepted += 1;
            } else {
                return .{ .accepted = accepted, .n_keep = 1 + accepted, .bonus_token = target_tok };
            }
        }
        const pr_last: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[K] else null;
        const bonus = buildTargetDistribution(&local_topks[K], pr_last, 0.0, 1.0, 0).ids[0];
        return .{ .accepted = K, .n_keep = B, .bonus_token = bonus };
    }

    // Stochastic exact Leviathan-Chen with one-hot draft q(x_i) = 1.0:
    // Accept with prob min(1, p(x_i) / 1) = p(x_i); on reject sample from residual norm(p - e_{x_i} * p(x_i)) = p(· | != x_i)!
    for (0..K) |i| {
        const pr: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[i] else null;
        const dist = buildTargetDistribution(&local_topks[i], pr, temperature, top_p, top_k);
        const x = prop.tokens[1 + i];
        const px = dist.probOf(x);
        const u: f64 = rng.nextF32();
        if (u < px) {
            accepted += 1;
            continue;
        }
        var res_sum: f64 = 0.0;
        var res_probs: [128]f64 = @splat(0.0);
        for (0..dist.count) |j| {
            if (dist.ids[j] == x) continue;
            res_probs[j] = dist.probs[j];
            res_sum += dist.probs[j];
        }
        var picked = dist.ids[0];
        if (res_sum > 1e-12) {
            const r = @as(f64, rng.nextF32()) * res_sum;
            var acc: f64 = 0.0;
            for (0..dist.count) |j| {
                if (res_probs[j] <= 0.0) continue;
                picked = dist.ids[j];
                acc += res_probs[j];
                if (r < acc) break;
            }
        }
        return .{ .accepted = accepted, .n_keep = 1 + accepted, .bonus_token = picked };
    }
    const pr_last: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[K] else null;
    const last_dist = buildTargetDistribution(&local_topks[K], pr_last, temperature, top_p, top_k);
    const r_last = @as(f64, rng.nextF32());
    var acc_last: f64 = 0.0;
    var bonus = last_dist.ids[last_dist.count - 1];
    for (0..last_dist.count) |j| {
        acc_last += last_dist.probs[j];
        if (r_last < acc_last) {
            bonus = last_dist.ids[j];
            break;
        }
    }
    return .{ .accepted = K, .n_keep = B, .bonus_token = bonus };
}

pub noinline fn proposePromptLookupInto(history: []const u32, prompt_len: usize, max_k: usize, out: *DraftTree) bool {
    return proposePromptLookupIntoEx(history, prompt_len, max_k, 6, out);
}

pub noinline fn proposePromptLookup(history: []const u32, prompt_len: usize, max_k: usize) ?DraftTree {
    var t: DraftTree = .{};
    if (proposePromptLookupInto(history, prompt_len, max_k, &t)) return t;
    return null;
}

/// Exact lossless verification over a DraftTree:
///   - Greedy (`temperature <= 0`): 100% bitwise identical to autoregressive target argmax!
///   - Stochastic (`temperature > 0`): exact SpecInfer / Leviathan-Chen multi-child sequential
///     without-replacement rejection sampling (100% exact marginal target distribution `p`).
pub fn verifyTree(
    tree: *const DraftTree,
    local_topks: []const kernels_mod.LocalTopKOutput,
    peer_topks: ?[]const kernels_mod.LocalTopKOutput,
    temperature: f32,
    top_p: f32,
    top_k: u32,
    rng: anytype,
) TreeVerifyResult {
    const B = tree.count;
    constants.assertAlways(B >= 1 and B <= MAX_TREE_NODES, "verifyTree valid B");
    constants.assertAlways(local_topks.len >= B, "verifyTree local_topks >= B");
    if (peer_topks) |pt| {
        constants.assertAlways(pt.len >= B, "verifyTree peer_topks >= B");
    }

    var res = TreeVerifyResult{
        .accepted = 0,
        .n_keep = 1,
        .bonus_token = 0,
        .used_side_branch = false,
    };
    res.path[0] = 0;

    var cur: usize = 0;

    // 1. Greedy exact tree walk
    if (temperature <= 0.0) {
        while (true) {
            const pr: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[cur] else null;
            const p = buildTargetDistribution(&local_topks[cur], pr, 0.0, 1.0, 0);
            const target_tok = p.ids[0];

            var matched_child: ?usize = null;
            for (cur + 1..B) |v| {
                if (tree.parents[v] == cur and tree.tokens[v] == target_tok) {
                    matched_child = v;
                    break;
                }
            }
            if (matched_child) |v| {
                if (v != res.n_keep) res.used_side_branch = true;
                res.path[res.n_keep] = @intCast(v);
                res.n_keep += 1;
                res.accepted += 1;
                cur = v;
            } else {
                res.bonus_token = target_tok;
                return res;
            }
        }
    }

    // 2. Stochastic exact SpecInfer / Leviathan-Chen multi-child residual tree walk
    while (true) {
        const pr: ?*const kernels_mod.LocalTopKOutput = if (peer_topks) |pt| &pt[cur] else null;
        const p_orig = buildTargetDistribution(&local_topks[cur], pr, temperature, top_p, top_k);
        var p_rem = p_orig;
        const q_base = &tree.child_dists[cur];
        var excl_mask: u32 = 0;

        var accepted_child: ?usize = null;
        for (cur + 1..B) |v| {
            if (tree.parents[v] != cur) continue;
            const d_tok = tree.tokens[v];
            const p_d = p_rem.probOf(d_tok);

            // Compute q_k (normalized q_base excluding already-rejected sibling tokens, or delta(d_tok))
            var q_norm: f64 = 0.0;
            var q_d: f64 = 0.0;
            var d_q_idx: ?usize = null;
            if (q_base.count == 0) {
                q_norm = 1.0;
                q_d = 1.0;
            } else {
                for (0..q_base.count) |ci| {
                    if (((excl_mask >> @intCast(ci)) & 1) != 0) continue;
                    q_norm += q_base.probs[ci];
                    if (q_base.ids[ci] == d_tok) {
                        d_q_idx = ci;
                        q_d = q_base.probs[ci];
                    }
                }
                if (q_norm > 1e-12) {
                    q_d /= q_norm;
                } else {
                    q_d = 0.0;
                }
            }

            const accept_prob: f64 = if (q_d <= 0.0) 0.0 else @min(1.0, p_d / q_d);
            const u: f64 = @as(f64, rng.nextF32());
            if (u < accept_prob) {
                accepted_child = v;
                break;
            }

            // Rejected child v: update residual target distribution p_rem := norm(max(0, p_rem - q_k))
            var res_sum: f64 = 0.0;
            for (0..p_rem.count) |i| {
                const tok_i = p_rem.ids[i];
                var q_v: f64 = 0.0;
                if (q_base.count == 0) {
                    q_v = if (tok_i == d_tok) 1.0 else 0.0;
                } else if (q_norm > 1e-12) {
                    for (0..q_base.count) |ci| {
                        if (((excl_mask >> @intCast(ci)) & 1) != 0) continue;
                        if (q_base.ids[ci] == tok_i) {
                            q_v = q_base.probs[ci] / q_norm;
                            break;
                        }
                    }
                }
                const diff = @max(0.0, p_rem.probs[i] - q_v);
                p_rem.probs[i] = diff;
                res_sum += diff;
            }
            if (res_sum > 1e-12) {
                const inv_s = 1.0 / res_sum;
                for (0..p_rem.count) |i| p_rem.probs[i] *= inv_s;
            } else {
                p_rem = p_orig;
            }
            if (d_q_idx) |ci| {
                excl_mask |= (@as(u32, 1) << @intCast(ci));
            }
        }

        if (accepted_child) |v| {
            if (v != res.n_keep) res.used_side_branch = true;
            res.path[res.n_keep] = @intCast(v);
            res.n_keep += 1;
            res.accepted += 1;
            cur = v;
        } else {
            // Sample bonus token from residual distribution p_rem
            const r = @as(f64, rng.nextF32());
            var acc: f64 = 0.0;
            var chosen = p_rem.ids[p_rem.count - 1];
            for (0..p_rem.count) |i| {
                acc += p_rem.probs[i];
                if (r < acc) {
                    chosen = p_rem.ids[i];
                    break;
                }
            }
            res.bonus_token = chosen;
            return res;
        }
    }
}

// ============================================================================
// BF16 TP=2 DFlash2 Drafter Weights & State
// ============================================================================

pub const DFlash2LayerWeights = struct {
    input_layernorm: GpuSlice = GpuSlice.empty,
    post_attn_layernorm: GpuSlice = GpuSlice.empty,
    attn_conv_base: GpuSlice = GpuSlice.empty,
    attn_conv_proj: GpuSlice = GpuSlice.empty,
    mlp_conv_base: GpuSlice = GpuSlice.empty,
    mlp_conv_proj: GpuSlice = GpuSlice.empty,
    qkv_proj: GpuSlice = GpuSlice.empty, // [q_local + 2*kv_local, H] BF16
    q_norm: GpuSlice = GpuSlice.empty,
    k_norm: GpuSlice = GpuSlice.empty,
    o_proj: GpuSlice = GpuSlice.empty, // [H, q_local] BF16
    gate_up_proj: GpuSlice = GpuSlice.empty, // [2*inter_local, H] BF16
    down_proj: GpuSlice = GpuSlice.empty, // [H, inter_local] BF16
    k_cache: GpuSlice = GpuSlice.empty, // [hk_local, DRAFT_KV_CAPACITY, 128] BF16
    v_cache: GpuSlice = GpuSlice.empty,
};

fn fmtName(buf: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

pub const Speculator = struct {
    allocator: Allocator,
    rank: u32,
    world_size: u32,
    dk: DraftKernelSet,
    arena: GpuArena,
    max_ctx_batch: usize,
    adaptive_k: bool = false,
    bayes_pruner: bool = false,
    bayes: BayesDepthPruner = .{},
    adaptive_slot_thresh: f64 = 0.25,
    adaptive_cum_thresh: f64 = 0.08,
    default_draft_k: usize = MAX_DRAFT_TOKENS,
    spec_tree: bool = false,
    tree_max_nodes: usize = 8,
    tree_cum_thresh: f64 = 0.18,
    prompt_lookup: bool = false,
    zip12_weights: bool = false,
    q4_weights: bool = false,

    // Target tap capture buffer: [max_ctx_batch, 5, 8192] BF16
    tap_buf: GpuSlice = GpuSlice.empty,

    // Shared weights
    fc_w: GpuSlice = GpuSlice.empty, // [H/tp, 5*H] BF16
    hidden_norm: GpuSlice = GpuSlice.empty, // [H] BF16
    final_norm: GpuSlice = GpuSlice.empty, // [H] BF16
    ctx_kv_stacked: GpuSlice = GpuSlice.empty, // [5 * 2 * kv_local, H] BF16
    layers: [DRAFT_NUM_LAYERS]DFlash2LayerWeights = @splat(.{}),

    // Rank 0 CandidateSelector weights
    sel_hidden_proj: GpuSlice = GpuSlice.empty, // [256, H] BF16
    sel_pred_cb: GpuSlice = GpuSlice.empty, // [VOCAB, 256] BF16
    sel_succ_cb: GpuSlice = GpuSlice.empty, // [VOCAB, 256] BF16

    // Scratch buffers
    tok_ids: GpuSlice = GpuSlice.empty, // [8] u32
    ctx_fc_part: GpuSlice = GpuSlice.empty, // [max_ctx_batch, H/tp] BF16
    ctx_fc_full: GpuSlice = GpuSlice.empty, // [max_ctx_batch, H] BF16
    ctx_hidden: GpuSlice = GpuSlice.empty, // [max_ctx_batch, H] BF16
    ctx_kv_tmp: GpuSlice = GpuSlice.empty, // [max_ctx_batch, 5 * 2 * kv_local] BF16
    h_buf: GpuSlice = GpuSlice.empty, // [8, H] BF16
    res_buf: GpuSlice = GpuSlice.empty,
    norm_buf: GpuSlice = GpuSlice.empty,
    conv_proj_buf: GpuSlice = GpuSlice.empty, // [8, 2048] BF16
    conv_out_buf: GpuSlice = GpuSlice.empty, // [8, H] BF16
    qkv_tmp: GpuSlice = GpuSlice.empty, // [8, q_local + 2*kv_local] BF16
    q_buf: GpuSlice = GpuSlice.empty, // [8, q_local] BF16
    k_buf: GpuSlice = GpuSlice.empty, // [8, kv_local] BF16
    v_buf: GpuSlice = GpuSlice.empty, // [8, kv_local] BF16
    attn_out: GpuSlice = GpuSlice.empty, // [8, q_local] BF16
    branch_buf: GpuSlice = GpuSlice.empty, // [8, H] BF16
    gate_up_tmp: GpuSlice = GpuSlice.empty, // [8, 2*inter_local] BF16
    mlp_mid: GpuSlice = GpuSlice.empty, // [8, inter_local] BF16
    sel_hidden_out: GpuSlice = GpuSlice.empty, // [MAX_MS_DRAFT_LOGITS, 256] BF16
    base_logits: GpuSlice = GpuSlice.empty, // [MAX_MS_DRAFT_LOGITS, V_local] F32
    topk_local: GpuSlice = GpuSlice.empty, // [MAX_MS_DRAFT_LOGITS] LocalTopKOutput
    pred_norm_buf: GpuSlice = GpuSlice.empty, // [MAX_MS_DRAFT_LOGITS, H] BF16
    ms_meta_buf: GpuSlice = GpuSlice.empty, // [MAX_TAP_ROWS] u32
    dummy_zero: GpuSlice = GpuSlice.empty,

    ctx_len: usize = 0,
    active_slot: usize = 0,
    kv_slot_bytes: usize = 0,
    slot_ctx_len: [MAX_DRAFT_SLOTS]usize = @splat(0),
    stats: SpecStats = .{},

    pub fn tapSlotForLayer(layer: usize) ?u32 {
        for (DFLASH2_TAP_LAYERS, 0..) |tl, idx| {
            if (tl == layer) return @intCast(idx);
        }
        return null;
    }

    pub fn init(
        allocator: Allocator,
        ctx: *metal.Context,
        draft_dir_opt: ?[]const u8,
        rank: u32,
        world_size: u32,
        gpu_first_touch: bool,
        draft_k: usize,
        adaptive_k: bool,
        zip12_weights: bool,
        q4_weights: bool,
    ) !Speculator {
        const dir = draft_dir_opt orelse DFLASH2_DEFAULT_DIR;
        var dk = try DraftKernelSet.init(ctx);
        errdefer dk.deinit();

        var store = try st_mod.SafetensorsStore.openDir(allocator, dir);
        defer store.deinit();

        const H: usize = constants.HIDDEN_SIZE;
        const tp: usize = @as(usize, world_size);
        const fc_rows: usize = H / tp;
        const v_local: usize = constants.VOCAB_SIZE / tp;
        const q_local: usize = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM; // 4096
        const kv_local: usize = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
        const inter_local: usize = DFLASH2_INTERMEDIATE / tp; // 14336
        const max_ctx_b: usize = 512; // ingest in <= 512-token chunks so scratch stays tiny (~110 MiB!)
        const draft_b: usize = MAX_DRAFT_SLOTS * DFLASH2_BLOCK_SIZE; // 128 (up to 16 concurrent DFlash2 blocks!)

        var plan = BudgetPlan.init(arena_mod.DEFAULT_SLAB_BYTES);
        // Tap buffer for up to MAX_TAP_ROWS (2048) tokens -> 2048 * 5 * 8192 * 2 = 160 MiB
        plan.reserveDefault(MAX_TAP_ROWS * NUM_TAP_LAYERS * H * 2); // tap_buf
        const fc_alloc: usize = if (q4_weights) q4MatrixLayout(fc_rows, NUM_TAP_LAYERS * H).total_bytes else fc_rows * NUM_TAP_LAYERS * H * 2;
        plan.reserveDefault(fc_alloc); // fc_w
        plan.reserveDefault(H * 2); // hidden_norm
        plan.reserveDefault(H * 2); // final_norm
        plan.reserveDefault(DRAFT_NUM_LAYERS * 2 * kv_local * H * 2); // ctx_kv_stacked

        const qkv_rows: usize = q_local + 2 * kv_local;
        const qkv_alloc: usize = if (q4_weights) q4MatrixLayout(qkv_rows, H).total_bytes else if (zip12_weights) bf16_zip12.matrixLayout(qkv_rows, H).total_bytes else qkv_rows * H * 2;
        const o_alloc: usize = if (q4_weights) q4MatrixLayout(H, q_local).total_bytes else if (zip12_weights) bf16_zip12.matrixLayout(H, q_local).total_bytes else H * q_local * 2;
        const gu_alloc: usize = if (q4_weights) q4MatrixLayout(2 * inter_local, H).total_bytes else if (zip12_weights) bf16_zip12.matrixLayout(2 * inter_local, H).total_bytes else 2 * inter_local * H * 2;
        const dn_alloc: usize = if (q4_weights) q4MatrixLayout(H, inter_local).total_bytes else if (zip12_weights) bf16_zip12.matrixLayout(H, inter_local).total_bytes else H * inter_local * 2;

        for (0..DRAFT_NUM_LAYERS) |_| {
            plan.reserveDefault(H * 2); // input_layernorm
            plan.reserveDefault(H * 2); // post_attn_layernorm
            plan.reserveDefault(2 * 2 * H * 2); // attn_conv_base
            plan.reserveDefault(DFLASH2_CONV_PROJ_DIM * H * 2); // attn_conv_proj
            plan.reserveDefault(2 * 2 * H * 2); // mlp_conv_base
            plan.reserveDefault(DFLASH2_CONV_PROJ_DIM * H * 2); // mlp_conv_proj
            plan.reserveDefault(qkv_alloc); // qkv_proj
            plan.reserveDefault(DFLASH2_HEAD_DIM * 2); // q_norm
            plan.reserveDefault(DFLASH2_HEAD_DIM * 2); // k_norm
            plan.reserveDefault(o_alloc); // o_proj
            plan.reserveDefault(gu_alloc); // gate_up_proj
            plan.reserveDefault(dn_alloc); // down_proj
            plan.reserveDefault(MAX_DRAFT_SLOTS * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2); // k_cache (4 slots)
            plan.reserveDefault(MAX_DRAFT_SLOTS * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2); // v_cache (4 slots)
        }
        if (rank == 0) {
            plan.reserveDefault(DFLASH2_SELECTOR_RANK * H * 2); // sel_hidden_proj
            plan.reserveDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2); // sel_pred_cb
            plan.reserveDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2); // sel_succ_cb
        }

        // Scratch
        plan.reserveDefault(draft_b * 4); // tok_ids
        plan.reserveDefault(max_ctx_b * fc_rows * 2); // ctx_fc_part
        plan.reserveDefault(max_ctx_b * H * 2); // ctx_fc_full
        plan.reserveDefault(max_ctx_b * H * 2); // ctx_hidden
        plan.reserveDefault(max_ctx_b * DRAFT_NUM_LAYERS * 2 * kv_local * 2); // ctx_kv_tmp
        plan.reserveDefault(draft_b * H * 2); // h_buf
        plan.reserveDefault(draft_b * H * 2); // res_buf
        plan.reserveDefault(draft_b * H * 2); // norm_buf
        plan.reserveDefault(draft_b * DFLASH2_CONV_PROJ_DIM * 2); // conv_proj_buf
        plan.reserveDefault(draft_b * H * 2); // conv_out_buf
        plan.reserveDefault(draft_b * (q_local + 2 * kv_local) * 2); // qkv_tmp
        plan.reserveDefault(draft_b * q_local * 2); // q_buf
        plan.reserveDefault(draft_b * kv_local * 2); // k_buf
        plan.reserveDefault(draft_b * kv_local * 2); // v_buf
        plan.reserveDefault(draft_b * q_local * 2); // attn_out
        plan.reserveDefault(draft_b * H * 2); // branch_buf
        plan.reserveDefault(draft_b * 2 * inter_local * 2); // gate_up_tmp
        plan.reserveDefault(draft_b * inter_local * 2); // mlp_mid
        plan.reserveDefault(MAX_MS_DRAFT_LOGITS * DFLASH2_SELECTOR_RANK * 2); // sel_hidden_out
        plan.reserveDefault(MAX_MS_DRAFT_LOGITS * v_local * 4); // base_logits
        plan.reserveDefault(MAX_MS_DRAFT_LOGITS * @sizeOf(kernels_mod.LocalTopKOutput)); // topk_local
        plan.reserveDefault(MAX_MS_DRAFT_LOGITS * H * 2); // pred_norm_buf
        plan.reserveDefault(MAX_TAP_ROWS * 4); // ms_meta_buf
        plan.reserveDefault(256); // dummy_zero

        var arena = try GpuArena.initFromPlan(ctx, &plan);
        errdefer arena.deinit(ctx);
        try arena.commit(ctx);
        if (gpu_first_touch) {
            try arena.firstTouchStriped(ctx);
        }

        var sp = Speculator{
            .allocator = allocator,
            .rank = rank,
            .world_size = world_size,
            .dk = dk,
            .arena = arena,
            .max_ctx_batch = max_ctx_b,
            .adaptive_k = adaptive_k,
            .default_draft_k = @min(@max(draft_k, 1), MAX_DRAFT_TOKENS),
            .zip12_weights = zip12_weights and !q4_weights,
            .q4_weights = q4_weights,
            .kv_slot_bytes = (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2,
        };

        const a = &sp.arena;
        sp.tap_buf = a.allocDefault(MAX_TAP_ROWS * NUM_TAP_LAYERS * H * 2);
        sp.fc_w = a.allocDefault(fc_alloc);
        sp.hidden_norm = a.allocDefault(H * 2);
        sp.final_norm = a.allocDefault(H * 2);
        sp.ctx_kv_stacked = a.allocDefault(DRAFT_NUM_LAYERS * 2 * kv_local * H * 2);

        for (0..DRAFT_NUM_LAYERS) |l| {
            var lw = &sp.layers[l];
            lw.input_layernorm = a.allocDefault(H * 2);
            lw.post_attn_layernorm = a.allocDefault(H * 2);
            lw.attn_conv_base = a.allocDefault(2 * 2 * H * 2);
            lw.attn_conv_proj = a.allocDefault(DFLASH2_CONV_PROJ_DIM * H * 2);
            lw.mlp_conv_base = a.allocDefault(2 * 2 * H * 2);
            lw.mlp_conv_proj = a.allocDefault(DFLASH2_CONV_PROJ_DIM * H * 2);
            lw.qkv_proj = a.allocDefault(qkv_alloc);
            lw.q_norm = a.allocDefault(DFLASH2_HEAD_DIM * 2);
            lw.k_norm = a.allocDefault(DFLASH2_HEAD_DIM * 2);
            lw.o_proj = a.allocDefault(o_alloc);
            lw.gate_up_proj = a.allocDefault(gu_alloc);
            lw.down_proj = a.allocDefault(dn_alloc);
            lw.k_cache = a.allocDefault(MAX_DRAFT_SLOTS * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2);
            lw.v_cache = a.allocDefault(MAX_DRAFT_SLOTS * (DFLASH2_KV_HEADS / tp) * DRAFT_KV_CAPACITY * DFLASH2_HEAD_DIM * 2);
        }
        if (rank == 0) {
            sp.sel_hidden_proj = a.allocDefault(DFLASH2_SELECTOR_RANK * H * 2);
            sp.sel_pred_cb = a.allocDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2);
            sp.sel_succ_cb = a.allocDefault(constants.VOCAB_SIZE * DFLASH2_SELECTOR_RANK * 2);
        }

        sp.tok_ids = a.allocDefault(draft_b * 4);
        sp.ctx_fc_part = a.allocDefault(max_ctx_b * fc_rows * 2);
        sp.ctx_fc_full = a.allocDefault(max_ctx_b * H * 2);
        sp.ctx_hidden = a.allocDefault(max_ctx_b * H * 2);
        sp.ctx_kv_tmp = a.allocDefault(max_ctx_b * DRAFT_NUM_LAYERS * 2 * kv_local * 2);
        sp.h_buf = a.allocDefault(draft_b * H * 2);
        sp.res_buf = a.allocDefault(draft_b * H * 2);
        sp.norm_buf = a.allocDefault(draft_b * H * 2);
        sp.conv_proj_buf = a.allocDefault(draft_b * DFLASH2_CONV_PROJ_DIM * 2);
        sp.conv_out_buf = a.allocDefault(draft_b * H * 2);
        sp.qkv_tmp = a.allocDefault(draft_b * (q_local + 2 * kv_local) * 2);
        sp.q_buf = a.allocDefault(draft_b * q_local * 2);
        sp.k_buf = a.allocDefault(draft_b * kv_local * 2);
        sp.v_buf = a.allocDefault(draft_b * kv_local * 2);
        sp.attn_out = a.allocDefault(draft_b * q_local * 2);
        sp.branch_buf = a.allocDefault(draft_b * H * 2);
        sp.gate_up_tmp = a.allocDefault(draft_b * 2 * inter_local * 2);
        sp.mlp_mid = a.allocDefault(draft_b * inter_local * 2);
        sp.sel_hidden_out = a.allocDefault(MAX_MS_DRAFT_LOGITS * DFLASH2_SELECTOR_RANK * 2);
        sp.base_logits = a.allocDefault(MAX_MS_DRAFT_LOGITS * v_local * 4);
        sp.topk_local = a.allocDefault(MAX_MS_DRAFT_LOGITS * @sizeOf(kernels_mod.LocalTopKOutput));
        sp.pred_norm_buf = a.allocDefault(MAX_MS_DRAFT_LOGITS * H * 2);
        sp.ms_meta_buf = a.allocDefault(MAX_TAP_ROWS * 4);
        sp.dummy_zero = a.allocDefault(256);
        @memset(sp.dummy_zero.asBytes(), 0);

        // Load weights from single-file DFlash2 safetensors
        const scratch_io = try allocator.alloc(u8, 8 * 1024 * 1024);
        defer allocator.free(scratch_io);
        const max_raw_w = @max(2 * inter_local * H * 2, fc_rows * NUM_TAP_LAYERS * H * 2);
        const zip_raw_opt: ?[]u8 = if (q4_weights or zip12_weights) try std.heap.c_allocator.alignedAlloc(u8, .@"64", max_raw_w) else null;
        defer if (zip_raw_opt) |zr| std.heap.c_allocator.free(zr);

        if (q4_weights) {
            const fc_raw = zip_raw_opt.?[0 .. fc_rows * NUM_TAP_LAYERS * H * 2];
            try store.readRows(try store.getRequired("fc.weight"), @as(usize, rank) * fc_rows, fc_rows, fc_raw);
            quantizeBf16ToQ4_0(@as([]const u16, @ptrCast(@alignCast(fc_raw))), fc_rows, NUM_TAP_LAYERS * H, sp.fc_w.asBytes());
        } else {
            try store.readRows(try store.getRequired("fc.weight"), @as(usize, rank) * fc_rows, fc_rows, sp.fc_w.asBytes());
        }
        try store.readTensorFull(try store.getRequired("hidden_norm.weight"), sp.hidden_norm.asBytes());
        try store.readTensorFull(try store.getRequired("norm.weight"), sp.final_norm.asBytes());

        var name_buf: [128]u8 = undefined;
        const row_bytes_h = H * 2;
        const kv_pair_bytes = 2 * kv_local * row_bytes_h;
        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &sp.layers[l];
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.input_layernorm.weight", .{l})), lw.input_layernorm.asBytes());
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l})), lw.post_attn_layernorm.asBytes());
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.attention_conv.base_kernel", .{l})), lw.attn_conv_base.asBytes());
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{l})), lw.attn_conv_proj.asBytes());
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{l})), lw.mlp_conv_base.asBytes());
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l})), lw.mlp_conv_proj.asBytes());

            // Fused QKV rows + stacked 5-layer [K_l; V_l] copy
            const q_bytes = q_local * row_bytes_h;
            const k_bytes = kv_local * row_bytes_h;
            const qkv_b = if (zip_raw_opt) |zr| zr[0 .. qkv_rows * row_bytes_h] else lw.qkv_proj.asBytes();
            try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l})), @as(usize, rank) * q_local, q_local, qkv_b[0..q_bytes]);
            try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, qkv_b[q_bytes .. q_bytes + k_bytes]);
            try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l})), @as(usize, rank) * kv_local, kv_local, qkv_b[q_bytes + k_bytes .. q_bytes + 2 * k_bytes]);
            @memcpy(
                sp.ctx_kv_stacked.asBytes()[l * kv_pair_bytes .. (l + 1) * kv_pair_bytes],
                qkv_b[q_bytes .. q_bytes + 2 * k_bytes],
            );
            if (q4_weights) {
                quantizeBf16ToQ4_0(@as([]const u16, @ptrCast(@alignCast(qkv_b))), qkv_rows, H, lw.qkv_proj.asBytes());
            } else if (zip12_weights) {
                _ = try bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(qkv_b))), qkv_rows, H, lw.qkv_proj.asBytes());
            }

            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l})), lw.q_norm.asBytes());
            try store.readTensorFull(try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l})), lw.k_norm.asBytes());

            const o_b = if (zip_raw_opt) |zr| zr[0 .. H * q_local * 2] else lw.o_proj.asBytes();
            try store.readStrided2D(
                try store.getRequired(fmtName(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l})),
                0,
                H,
                H * 2,
                @as(usize, rank) * q_local * 2,
                q_local * 2,
                o_b,
                scratch_io,
            );
            if (q4_weights) {
                quantizeBf16ToQ4_0(@as([]const u16, @ptrCast(@alignCast(o_b))), H, q_local, lw.o_proj.asBytes());
            } else if (zip12_weights) {
                _ = try bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(o_b))), H, q_local, lw.o_proj.asBytes());
            }

            const g_bytes = inter_local * row_bytes_h;
            const gu_b = if (zip_raw_opt) |zr| zr[0 .. 2 * g_bytes] else lw.gate_up_proj.asBytes();
            try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, gu_b[0..g_bytes]);
            try store.readRows(try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l})), @as(usize, rank) * inter_local, inter_local, gu_b[g_bytes .. 2 * g_bytes]);
            if (q4_weights) {
                quantizeBf16ToQ4_0(@as([]const u16, @ptrCast(@alignCast(gu_b))), 2 * inter_local, H, lw.gate_up_proj.asBytes());
            } else if (zip12_weights) {
                _ = try bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(gu_b))), 2 * inter_local, H, lw.gate_up_proj.asBytes());
            }

            const dn_b = if (zip_raw_opt) |zr| zr[0 .. H * inter_local * 2] else lw.down_proj.asBytes();
            try store.readStrided2D(
                try store.getRequired(fmtName(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l})),
                0,
                H,
                DFLASH2_INTERMEDIATE * 2,
                @as(usize, rank) * inter_local * 2,
                inter_local * 2,
                dn_b,
                scratch_io,
            );
            if (q4_weights) {
                quantizeBf16ToQ4_0(@as([]const u16, @ptrCast(@alignCast(dn_b))), H, inter_local, lw.down_proj.asBytes());
            } else if (zip12_weights) {
                _ = try bf16_zip12.compressMatrix(@as([]const u16, @ptrCast(@alignCast(dn_b))), H, inter_local, lw.down_proj.asBytes());
            }
        }

        if (rank == 0) {
            try store.readTensorFull(try store.getRequired("candidate_selector.hidden_projection.weight"), sp.sel_hidden_proj.asBytes());
            try store.readTensorFull(try store.getRequired("candidate_selector.predecessor_codebook"), sp.sel_pred_cb.asBytes());
            try store.readTensorFull(try store.getRequired("candidate_selector.successor_codebook"), sp.sel_succ_cb.asBytes());
        }

        std.debug.print(
            "[spec] rank={d} DFlash2 {s} loaded {d:.2} GiB from '{s}' (K={d}, adaptive_k={})\n",
            .{
                rank,
                if (q4_weights) "Q4_0" else if (zip12_weights) "Zip12" else "BF16",
                @as(f64, @floatFromInt(sp.arena.total_capacity)) / (1024.0 * 1024.0 * 1024.0),
                dir,
                sp.default_draft_k,
                sp.adaptive_k,
            },
        );
        return sp;
    }

    pub fn deinit(self: *Speculator, ctx: *metal.Context) void {
        self.arena.deinit(ctx);
        self.dk.deinit();
    }

    pub fn totalBytes(self: *const Speculator) usize {
        return self.arena.total_capacity;
    }

    pub fn resetKv(self: *Speculator) void {
        self.ctx_len = 0;
        self.active_slot = 0;
        @memset(&self.slot_ctx_len, 0);
    }

    pub fn setCtxLen(self: *Speculator, new_len: usize) void {
        self.ctx_len = new_len;
        self.slot_ctx_len[self.active_slot] = new_len;
    }

    pub fn setActiveSlot(self: *Speculator, slot: usize, new_len: usize) void {
        constants.assertAlways(slot < MAX_DRAFT_SLOTS, "valid draft slot");
        self.active_slot = slot;
        self.ctx_len = new_len;
        self.slot_ctx_len[slot] = new_len;
    }

    inline fn slotKAddr(self: *const Speculator, l: usize) u64 {
        return self.layers[l].k_cache.gpu_addr + @as(u64, self.active_slot * self.kv_slot_bytes);
    }

    inline fn slotVAddr(self: *const Speculator, l: usize) u64 {
        return self.layers[l].v_cache.gpu_addr + @as(u64, self.active_slot * self.kv_slot_bytes);
    }

    /// Ingests `n_tok` verified target hidden-state rows from `self.tap_buf[row_start .. row_start + n_tok]`
    /// into DFlash2's 5-layer SWA-2048 ring KV cache at positions `[pos_offset .. pos_offset + n_tok)`.
    /// Automatically chunks > `max_ctx_batch` (512) rows! Runs in exact SPMD lockstep on Rank 0 & Rank 1.
    pub fn ingestContext(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        row_start: usize,
        n_tok: usize,
        pos_offset: usize,
    ) !void {
        if (n_tok == 0) return;
        constants.assertAlways(row_start + n_tok <= MAX_TAP_ROWS, "ingestContext tap_buf bounds");

        const H: u32 = constants.HIDDEN_SIZE;
        const tp: u32 = self.world_size;
        const fc_rows: u32 = H / tp;
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
        const hk_local: u32 = DFLASH2_KV_HEADS / tp; // 4

        var done: usize = 0;
        while (done < n_tok) {
            const chunk = @min(self.max_ctx_batch, n_tok - done);
            const n_u32: u32 = @intCast(chunk);
            const tap_src = self.tap_buf.gpu_addr + @as(u64, (row_start + done) * NUM_TAP_LAYERS * constants.HIDDEN_SIZE * 2);

            // 1. TP row-sharded fc: [chunk, 40960] @ [fc_rows, 40960]^T -> ctx_fc_part
            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            const fc_dst = if (tp == 2) self.ctx_fc_part.gpu_addr else self.ctx_fc_full.gpu_addr;
            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, tap_src, self.fc_w.gpu_addr, fc_dst, n_u32, fc_rows, NUM_TAP_LAYERS * H);
            } else {
                ks.dispatchLinearBf16(ctx, tap_src, self.fc_w.gpu_addr, fc_dst, n_u32, fc_rows, NUM_TAP_LAYERS * H);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            if (tp == 2) {
                const r = rdma orelse return error.MissingRdma;
                try r.allGatherInterleaveBf16(self.ctx_fc_part.asConstSlice(u16).ptr, self.ctx_fc_full.asSlice(u16).ptr, chunk, fc_rows);
            }

            // 2. hidden_norm + 1 stacked 5-layer [K_0; V_0; ...; K_4; V_4] GEMM + 5 parallel scatters
            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchRmsNormBf16(ctx, self.ctx_fc_full.gpu_addr, self.hidden_norm.gpu_addr, self.ctx_hidden.gpu_addr, n_u32, H, constants.RMS_NORM_EPS);
            ctx.barrier();
            ks.dispatchLinearBf16(
                ctx,
                self.ctx_hidden.gpu_addr,
                self.ctx_kv_stacked.gpu_addr,
                self.ctx_kv_tmp.gpu_addr,
                n_u32,
                @as(u32, DRAFT_NUM_LAYERS) * 2 * kv_local,
                H,
            );
            ctx.barrier();
            for (0..DRAFT_NUM_LAYERS) |l| {
                const lw = &self.layers[l];
                self.dk.dispatchScatterStackedCtxKvLayer(
                    ctx,
                    self.ctx_kv_tmp.gpu_addr,
                    lw.k_norm.gpu_addr,
                    self.slotKAddr(l),
                    self.slotVAddr(l),
                    .{
                        .B = n_u32,
                        .HK = hk_local,
                        .pos_offset = @intCast(pos_offset + done),
                        .layer_idx = @intCast(l),
                    },
                );
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            done += chunk;
        }
        self.ctx_len = pos_offset + n_tok;
        self.slot_ctx_len[self.active_slot] = self.ctx_len;
    }

    /// Move 37 R6-3: Batched Multi-Slot DFlash2 Context Ingestion!
    /// Ingests `row_slot_pos.len` target hidden-state rows from `self.tap_buf[row_start ..]`
    /// across up to `MAX_DRAFT_SLOTS` concurrent streams in ONE Q4_0 fc + ONE RDMA AllGather + ONE stacked KV GEMM!
    /// Entries with `row_slot_pos[i] == 0xFFFF_FFFF` are skipped during KV scatter (rejected spec rows).
    pub fn ingestContextMultiSlot(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        row_start: usize,
        row_slot_pos: []const u32,
    ) !void {
        const n_tok = row_slot_pos.len;
        if (n_tok == 0) return;
        constants.assertAlways(row_start + n_tok <= MAX_TAP_ROWS, "ingestContextMultiSlot tap_buf bounds");

        const H: u32 = constants.HIDDEN_SIZE;
        const tp: u32 = self.world_size;
        const fc_rows: u32 = H / tp;
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM;
        const hk_local: u32 = DFLASH2_KV_HEADS / tp;

        @memcpy(self.ms_meta_buf.asSlice(u32)[0..n_tok], row_slot_pos);

        var done: usize = 0;
        while (done < n_tok) {
            const chunk = @min(self.max_ctx_batch, n_tok - done);
            const n_u32: u32 = @intCast(chunk);
            const tap_src = self.tap_buf.gpu_addr + @as(u64, (row_start + done) * NUM_TAP_LAYERS * constants.HIDDEN_SIZE * 2);
            const meta_src = self.ms_meta_buf.gpu_addr + @as(u64, done * 4);

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            const fc_dst = if (tp == 2) self.ctx_fc_part.gpu_addr else self.ctx_fc_full.gpu_addr;
            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, tap_src, self.fc_w.gpu_addr, fc_dst, n_u32, fc_rows, NUM_TAP_LAYERS * H);
            } else {
                ks.dispatchLinearBf16(ctx, tap_src, self.fc_w.gpu_addr, fc_dst, n_u32, fc_rows, NUM_TAP_LAYERS * H);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            if (tp == 2) {
                const r = rdma orelse return error.MissingRdma;
                try r.allGatherInterleaveBf16(self.ctx_fc_part.asConstSlice(u16).ptr, self.ctx_fc_full.asSlice(u16).ptr, chunk, fc_rows);
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchRmsNormBf16(ctx, self.ctx_fc_full.gpu_addr, self.hidden_norm.gpu_addr, self.ctx_hidden.gpu_addr, n_u32, H, constants.RMS_NORM_EPS);
            ctx.barrier();
            ks.dispatchLinearBf16(
                ctx,
                self.ctx_hidden.gpu_addr,
                self.ctx_kv_stacked.gpu_addr,
                self.ctx_kv_tmp.gpu_addr,
                n_u32,
                @as(u32, DRAFT_NUM_LAYERS) * 2 * kv_local,
                H,
            );
            ctx.barrier();
            for (0..DRAFT_NUM_LAYERS) |l| {
                const lw = &self.layers[l];
                self.dk.dispatchScatterStackedCtxKvLayerMs(
                    ctx,
                    self.ctx_kv_tmp.gpu_addr,
                    lw.k_norm.gpu_addr,
                    lw.k_cache.gpu_addr,
                    lw.v_cache.gpu_addr,
                    meta_src,
                    .{
                        .B = n_u32,
                        .HK = hk_local,
                        .pos_offset = 0,
                        .layer_idx = @intCast(l),
                    },
                );
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            done += chunk;
        }
    }

    /// Move 37 R6-3: Batched Multi-Slot DFlash2 Drafting (`n_slots = 1..16` in ONE 5-layer pass!).
    /// Reads DFlash2 Q4_0 weights ONCE and performs 10 RDMA AllReduces total across all `n_slots`.
    /// 100% bit-exact with calling `proposeDFlash2` individually per slot!
    pub fn proposeDFlash2MultiSlot(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        embed_tokens_gpu: u64,
        lm_head_local_gpu: u64,
        pre_staged_embeds: bool,
        blk_meta: []const u32, // [n_slots] packed (slot_id << 24) | ctx_len
        anchor_toks: []const u32, // [n_slots]
        want_ks: []const u32, // [n_slots], each <= k_per_slot
        k_per_slot: usize,
        temps: []const f32, // [n_slots] (Rank 0 only)
        rngs: anytype, // slice of RNG pointers on Rank 0 (or empty on Rank 1)
        out_props: []DraftProposal, // [n_slots] (Rank 0 only)
    ) !void {
        const n_slots = blk_meta.len;
        if (n_slots == 0 or k_per_slot == 0) return;
        constants.assertAlways(n_slots <= MAX_DRAFT_SLOTS, "proposeDFlash2MultiSlot n_slots <= MAX_DRAFT_SLOTS");
        constants.assertAlways(k_per_slot <= MAX_DRAFT_TOKENS, "proposeDFlash2MultiSlot k_per_slot <= MAX_DRAFT_TOKENS");
        const total_pred = n_slots * k_per_slot;
        constants.assertAlways(total_pred <= MAX_MS_DRAFT_LOGITS, "proposeDFlash2MultiSlot total_pred <= MAX_MS_DRAFT_LOGITS");

        const H: u32 = constants.HIDDEN_SIZE;
        const tp: u32 = self.world_size;
        const v_local: u32 = @intCast(constants.VOCAB_SIZE / tp);
        const B: u32 = @intCast(n_slots * DFLASH2_BLOCK_SIZE);
        const q_local: u32 = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM;
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM;
        const hq_local: u32 = DFLASH2_Q_HEADS / tp;
        const hk_local: u32 = DFLASH2_KV_HEADS / tp;
        const inter_local: u32 = DFLASH2_INTERMEDIATE / tp;

        const tids = self.tok_ids.asSlice(u32);
        if (pre_staged_embeds) {
            for (0..B) |i| tids[i] = @intCast(i);
        } else {
            for (0..n_slots) |blk| {
                const base = blk * DFLASH2_BLOCK_SIZE;
                tids[base] = anchor_toks[blk];
                for (1..DFLASH2_BLOCK_SIZE) |j| tids[base + j] = DFLASH2_MASK_TOKEN_ID;
            }
        }
        @memcpy(self.ms_meta_buf.asSlice(u32)[0..n_slots], blk_meta);

        const draft_nbytes: usize = @as(usize, B) * constants.HIDDEN_SIZE * @sizeOf(u16);
        const use_stream_rdma = blk: {
            if (rdma) |r| {
                if (draft_nbytes <= r.streamMaxBytes()) {
                    try r.streamBeginDual(draft_nbytes, draft_nbytes);
                    break :blk true;
                }
            }
            break :blk false;
        };

        ks.rotateArgTable();
        try ctx.cmdBegin();
        try ctx.encBegin();
        self.dk.dispatchEmbedRaw(ctx, self.tok_ids.gpu_addr, embed_tokens_gpu, self.h_buf.gpu_addr, B);
        ctx.barrier();

        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.layers[l];
            if (l == 0) {
                self.dk.dispatchRmsNormAdd(ctx, self.h_buf.gpu_addr, self.dummy_zero.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, false);
                ctx.barrier();
            } else {
                const prev = &self.layers[l - 1];
                self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, prev.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
                ctx.barrier();
            }

            ks.dispatchLinearBf16(ctx, self.norm_buf.gpu_addr, lw.attn_conv_proj.gpu_addr, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            self.dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            } else {
                ks.dispatchLinearBf16(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            }
            ctx.barrier();
            self.dk.dispatchSplitQkvQkRopeMs(ctx, self.qkv_tmp.gpu_addr, self.q_buf.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, self.ms_meta_buf.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .pos_offset = 0,
                .mode = 1,
                ._p0 = DFLASH2_BLOCK_SIZE,
            });
            ctx.barrier();

            self.dk.dispatchQwen3AttnMs(ctx, self.q_buf.gpu_addr, lw.k_cache.gpu_addr, lw.v_cache.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_out.gpu_addr, self.ms_meta_buf.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .ctx_len = 0,
                .is_causal = 0,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFLASH2_HEAD_DIM))),
                ._p0 = DFLASH2_BLOCK_SIZE,
            });
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            } else {
                ks.dispatchLinearBf16(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(0, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.post_attn_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
            ctx.barrier();

            ks.dispatchLinearBf16(ctx, self.norm_buf.gpu_addr, lw.mlp_conv_proj.gpu_addr, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            self.dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.mlp_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            } else {
                ks.dispatchLinearBf16(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            }
            ctx.barrier();
            self.dk.dispatchSwigluFused(ctx, self.gate_up_tmp.gpu_addr, self.mlp_mid.gpu_addr, B, inter_local);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            } else {
                ks.dispatchLinearBf16(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(1, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
        }

        const last = &self.layers[DRAFT_NUM_LAYERS - 1];
        self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, last.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, self.final_norm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
        ctx.barrier();

        self.dk.dispatchGatherPredRows(ctx, self.norm_buf.gpu_addr, self.pred_norm_buf.gpu_addr, @intCast(n_slots), @intCast(k_per_slot));
        ctx.barrier();

        ks.dispatchLmHeadBf16(ctx, self.pred_norm_buf.gpu_addr, lm_head_local_gpu, self.base_logits.gpu_addr, .{
            .M = @intCast(total_pred),
            .V_local = v_local,
            .K = H,
        });
        if (self.rank == 0) {
            ks.dispatchGemvBf16(ctx, self.pred_norm_buf.gpu_addr, self.sel_hidden_proj.gpu_addr, self.sel_hidden_out.gpu_addr, @intCast(total_pred), @intCast(DFLASH2_SELECTOR_RANK), H);
        }
        ctx.barrier();

        ks.dispatchTopKReduceLocal(ctx, self.base_logits.gpu_addr, self.topk_local.gpu_addr, .{
            .M = @intCast(total_pred),
            .V_local = v_local,
            .vocab_offset = self.rank * v_local,
            .k_out = @intCast(DFLASH2_SELECTOR_TOP_K),
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const peer_topk = try self.allocator.alloc(kernels_mod.LocalTopKOutput, total_pred);
        defer self.allocator.free(peer_topk);
        if (rdma) |r| {
            try r.exchange(self.topk_local.asBytes().ptr, @ptrCast(peer_topk.ptr), total_pred * @sizeOf(kernels_mod.LocalTopKOutput));
        }
        if (self.rank != 0) return;

        // Rank 0 CandidateSelector per slot
        const local_topks = self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        const g_all = self.sel_hidden_out.asConstSlice(u16);
        const pred_cb = self.sel_pred_cb.asConstSlice(u16);
        const succ_cb = self.sel_succ_cb.asConstSlice(u16);

        for (0..n_slots) |blk| {
            const K_blk: usize = @min(@as(usize, want_ks[blk]), k_per_slot);
            var prop = DraftProposal{ .count = K_blk };
            var prev_tok: u32 = anchor_toks[blk];
            var cum_conf: f64 = 1.0;
            const temperature = temps[blk];

            for (0..K_blk) |slot_k| {
                const row_idx = blk * k_per_slot + slot_k;
                var merged: [32]kernels_mod.TopKEntry = undefined;
                var n_m: usize = 0;
                const c0 = @min(local_topks[row_idx].count, DFLASH2_SELECTOR_TOP_K);
                for (0..c0) |i| {
                    merged[n_m] = local_topks[row_idx].entries[i];
                    n_m += 1;
                }
                if (tp == 2) {
                    const c1 = @min(peer_topk[row_idx].count, DFLASH2_SELECTOR_TOP_K);
                    for (0..c1) |i| {
                        merged[n_m] = peer_topk[row_idx].entries[i];
                        n_m += 1;
                    }
                }
                std.mem.sort(kernels_mod.TopKEntry, merged[0..n_m], {}, struct {
                    fn lt(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
                        if (a.logit != b.logit) return a.logit > b.logit;
                        return a.token_id < b.token_id;
                    }
                }.lt);
                const topk_n = @min(n_m, DFLASH2_SELECTOR_TOP_K);

                var q_vec: [DFLASH2_SELECTOR_RANK]f32 = undefined;
                const p_off = @as(usize, prev_tok) * DFLASH2_SELECTOR_RANK;
                const g_off = row_idx * DFLASH2_SELECTOR_RANK;
                for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                    q_vec[r_i] = kernels_mod.bf16ToF32(pred_cb[p_off + r_i]) * kernels_mod.bf16ToF32(g_all[g_off + r_i]);
                }

                var scores: [DFLASH2_SELECTOR_TOP_K]f64 = undefined;
                var best_idx: usize = 0;
                var best_score: f64 = -std.math.inf(f64);
                for (0..topk_n) |c| {
                    const cid = merged[c].token_id;
                    const s_off = @as(usize, cid) * DFLASH2_SELECTOR_RANK;
                    var dot_val: f32 = 0.0;
                    for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                        dot_val += q_vec[r_i] * kernels_mod.bf16ToF32(succ_cb[s_off + r_i]);
                    }
                    const sc = @as(f64, merged[c].logit) + @as(f64, dot_val);
                    scores[c] = sc;
                    prop.q_dists[slot_k].ids[c] = cid;
                    if (sc > best_score) {
                        best_score = sc;
                        best_idx = c;
                    }
                }
                prop.q_dists[slot_k].count = topk_n;

                var slot_conf: f64 = 1.0;
                if (temperature <= 0.0) {
                    const chosen = merged[best_idx].token_id;
                    prop.tokens[slot_k] = chosen;
                    for (0..topk_n) |c| prop.q_dists[slot_k].probs[c] = if (c == best_idx) 1.0 else 0.0;
                    prev_tok = chosen;
                    var sum_e: f64 = 0.0;
                    for (0..topk_n) |c| sum_e += @exp(scores[c] - best_score);
                    slot_conf = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
                } else {
                    const eff_temp: f64 = @max(@as(f64, 1e-4), @as(f64, temperature));
                    const inv_t: f64 = 1.0 / eff_temp;
                    var sum_p: f64 = 0.0;
                    for (0..topk_n) |c| {
                        const pr = @exp((scores[c] - best_score) * inv_t);
                        prop.q_dists[slot_k].probs[c] = pr;
                        sum_p += pr;
                    }
                    const inv_sum = 1.0 / sum_p;
                    for (0..topk_n) |c| prop.q_dists[slot_k].probs[c] *= inv_sum;

                    const u: f64 = @as(f64, rngs[blk].nextF32());
                    var acc: f64 = 0.0;
                    var pick: usize = topk_n - 1;
                    for (0..topk_n) |c| {
                        acc += prop.q_dists[slot_k].probs[c];
                        if (u < acc) {
                            pick = c;
                            break;
                        }
                    }
                    prop.tokens[slot_k] = merged[pick].token_id;
                    prev_tok = merged[pick].token_id;
                    slot_conf = prop.q_dists[slot_k].probs[pick];
                }

                prop.slot_confs[slot_k] = slot_conf;
                cum_conf *= slot_conf;
                prop.cum_confs[slot_k] = cum_conf;
                if (self.adaptive_k and !self.bayes_pruner) {
                    if (adaptiveKShouldStop(slot_k, slot_conf, cum_conf, self.adaptive_slot_thresh, self.adaptive_cum_thresh)) {
                        prop.count = slot_k;
                        break;
                    }
                }
            }
            out_props[blk] = prop;
        }
    }

    /// Runs the 5-layer TP=2 DFlash2 forward pass (`B = 8`) + shared target `lm_head_local` + Rank-0 `CandidateSelector`.
    /// Runs in exact SPMD lockstep on Rank 0 and Rank 1; returns populated `DraftProposal` on Rank 0.
    pub fn proposeDFlash2(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        embed_tokens_gpu: u64,
        lm_head_local_gpu: u64,
        pre_staged_embeds: bool,
        anchor_tok: u32,
        num_draft: usize,
        temperature: f32,
        rng: anytype,
    ) !DraftProposal {
        const K: usize = @min(num_draft, MAX_DRAFT_TOKENS);
        if (K == 0) return .{};

        const H: u32 = constants.HIDDEN_SIZE;
        const tp: u32 = self.world_size;
        const v_local: u32 = @intCast(constants.VOCAB_SIZE / tp);
        const B: u32 = DFLASH2_BLOCK_SIZE; // 8
        const q_local: u32 = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM; // 4096
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM; // 512
        const hq_local: u32 = DFLASH2_Q_HEADS / tp; // 32
        const hk_local: u32 = DFLASH2_KV_HEADS / tp; // 4
        const inter_local: u32 = DFLASH2_INTERMEDIATE / tp; // 14336

        const tids = self.tok_ids.asSlice(u32);
        if (pre_staged_embeds) {
            for (0..DFLASH2_BLOCK_SIZE) |i| tids[i] = @intCast(i);
        } else {
            tids[0] = anchor_tok;
            for (1..DFLASH2_BLOCK_SIZE) |i| tids[i] = DFLASH2_MASK_TOKEN_ID;
        }

        const draft_nbytes: usize = @as(usize, B) * constants.HIDDEN_SIZE * @sizeOf(u16);
        const use_stream_rdma = blk: {
            if (rdma) |r| {
                if (draft_nbytes <= r.streamMaxBytes()) {
                    try r.streamBeginDual(draft_nbytes, draft_nbytes);
                    break :blk true;
                }
            }
            break :blk false;
        };

        ks.rotateArgTable();
        try ctx.cmdBegin();
        try ctx.encBegin();
        self.dk.dispatchEmbedRaw(ctx, self.tok_ids.gpu_addr, embed_tokens_gpu, self.h_buf.gpu_addr, B);
        ctx.barrier();

        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.layers[l];
            if (l == 0) {
                self.dk.dispatchRmsNormAdd(ctx, self.h_buf.gpu_addr, self.dummy_zero.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, false);
                ctx.barrier();
            } else {
                const prev = &self.layers[l - 1];
                self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, prev.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
                ctx.barrier();
            }

            ks.dispatchLinearBf16(ctx, self.norm_buf.gpu_addr, lw.attn_conv_proj.gpu_addr, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            self.dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            } else {
                ks.dispatchLinearBf16(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            }
            ctx.barrier();
            self.dk.dispatchSplitQkvQkRope(ctx, self.qkv_tmp.gpu_addr, self.q_buf.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .pos_offset = @intCast(self.ctx_len),
                .mode = 1,
            });
            ctx.barrier();

            self.dk.dispatchQwen3Attn(ctx, self.q_buf.gpu_addr, self.slotKAddr(l), self.slotVAddr(l), self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_out.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .ctx_len = @intCast(self.ctx_len),
                .is_causal = 0,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFLASH2_HEAD_DIM))),
            });
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            } else {
                ks.dispatchLinearBf16(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(0, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.post_attn_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
            ctx.barrier();

            ks.dispatchLinearBf16(ctx, self.norm_buf.gpu_addr, lw.mlp_conv_proj.gpu_addr, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            self.dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.mlp_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            } else {
                ks.dispatchLinearBf16(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            }
            ctx.barrier();
            self.dk.dispatchSwigluFused(ctx, self.gate_up_tmp.gpu_addr, self.mlp_mid.gpu_addr, B, inter_local);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            } else {
                ks.dispatchLinearBf16(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(1, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
        }

        const last = &self.layers[DRAFT_NUM_LAYERS - 1];
        self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, last.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, self.final_norm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
        ctx.barrier();

        const pred_h_addr = self.norm_buf.gpu_addr + @as(u64, constants.HIDDEN_SIZE * 2); // rows 1..K
        ks.dispatchLmHeadBf16(ctx, pred_h_addr, lm_head_local_gpu, self.base_logits.gpu_addr, .{
            .M = @intCast(K),
            .V_local = v_local,
            .K = H,
        });
        if (self.rank == 0) {
            ks.dispatchGemvBf16(ctx, pred_h_addr, self.sel_hidden_proj.gpu_addr, self.sel_hidden_out.gpu_addr, @intCast(K), @intCast(DFLASH2_SELECTOR_RANK), H);
        }
        ctx.barrier();

        ks.dispatchTopKReduceLocal(ctx, self.base_logits.gpu_addr, self.topk_local.gpu_addr, .{
            .M = @intCast(K),
            .V_local = v_local,
            .vocab_offset = self.rank * v_local,
            .k_out = @intCast(DFLASH2_SELECTOR_TOP_K),
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var peer_topk: [MAX_DRAFT_TOKENS]kernels_mod.LocalTopKOutput = undefined;
        if (rdma) |r| {
            try r.exchange(self.topk_local.asBytes().ptr, @ptrCast(&peer_topk), K * @sizeOf(kernels_mod.LocalTopKOutput));
        }
        if (self.rank != 0) return .{};

        // Rank 0 CandidateSelector sequential walk over K slots
        const local_topks = self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        const g_all = self.sel_hidden_out.asConstSlice(u16);
        const pred_cb = self.sel_pred_cb.asConstSlice(u16);
        const succ_cb = self.sel_succ_cb.asConstSlice(u16);

        var prop = DraftProposal{ .count = K };
        var prev_tok: u32 = anchor_tok;
        var cum_conf: f64 = 1.0;

        for (0..K) |slot_k| {
            var merged: [32]kernels_mod.TopKEntry = undefined;
            var n_m: usize = 0;
            const c0 = @min(local_topks[slot_k].count, DFLASH2_SELECTOR_TOP_K);
            for (0..c0) |i| {
                merged[n_m] = local_topks[slot_k].entries[i];
                n_m += 1;
            }
            if (tp == 2) {
                const c1 = @min(peer_topk[slot_k].count, DFLASH2_SELECTOR_TOP_K);
                for (0..c1) |i| {
                    merged[n_m] = peer_topk[slot_k].entries[i];
                    n_m += 1;
                }
            }
            std.mem.sort(kernels_mod.TopKEntry, merged[0..n_m], {}, struct {
                fn lt(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
                    if (a.logit != b.logit) return a.logit > b.logit;
                    return a.token_id < b.token_id;
                }
            }.lt);
            const topk_n = @min(n_m, DFLASH2_SELECTOR_TOP_K);

            var q_vec: [DFLASH2_SELECTOR_RANK]f32 = undefined;
            const p_off = @as(usize, prev_tok) * DFLASH2_SELECTOR_RANK;
            const g_off = slot_k * DFLASH2_SELECTOR_RANK;
            for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                q_vec[r_i] = kernels_mod.bf16ToF32(pred_cb[p_off + r_i]) * kernels_mod.bf16ToF32(g_all[g_off + r_i]);
            }

            var scores: [DFLASH2_SELECTOR_TOP_K]f64 = undefined;
            var best_idx: usize = 0;
            var best_score: f64 = -std.math.inf(f64);
            for (0..topk_n) |c| {
                const cid = merged[c].token_id;
                const s_off = @as(usize, cid) * DFLASH2_SELECTOR_RANK;
                var dot_val: f32 = 0.0;
                for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                    dot_val += q_vec[r_i] * kernels_mod.bf16ToF32(succ_cb[s_off + r_i]);
                }
                const sc = @as(f64, merged[c].logit) + @as(f64, dot_val);
                scores[c] = sc;
                prop.q_dists[slot_k].ids[c] = cid;
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = c;
                }
            }
            prop.q_dists[slot_k].count = topk_n;

            var slot_conf: f64 = 1.0;
            if (temperature <= 0.0) {
                const chosen = merged[best_idx].token_id;
                prop.tokens[slot_k] = chosen;
                for (0..topk_n) |c| prop.q_dists[slot_k].probs[c] = if (c == best_idx) 1.0 else 0.0;
                prev_tok = chosen;
                var sum_e: f64 = 0.0;
                for (0..topk_n) |c| sum_e += @exp(scores[c] - best_score);
                slot_conf = if (sum_e > 0.0) (1.0 / sum_e) else 1.0;
            } else {
                const eff_temp: f64 = @max(@as(f64, 1e-4), @as(f64, temperature));
                const inv_t: f64 = 1.0 / eff_temp;
                var sum_p: f64 = 0.0;
                for (0..topk_n) |c| {
                    const pr = @exp((scores[c] - best_score) * inv_t);
                    prop.q_dists[slot_k].probs[c] = pr;
                    sum_p += pr;
                }
                const inv_sum = 1.0 / sum_p;
                for (0..topk_n) |c| prop.q_dists[slot_k].probs[c] *= inv_sum;

                const u: f64 = @as(f64, rng.nextF32());
                var acc: f64 = 0.0;
                var pick: usize = topk_n - 1;
                for (0..topk_n) |c| {
                    acc += prop.q_dists[slot_k].probs[c];
                    if (u < acc) {
                        pick = c;
                        break;
                    }
                }
                prop.tokens[slot_k] = merged[pick].token_id;
                prev_tok = merged[pick].token_id;
                slot_conf = prop.q_dists[slot_k].probs[pick];
            }

            prop.slot_confs[slot_k] = slot_conf;
            cum_conf *= slot_conf;
            prop.cum_confs[slot_k] = cum_conf;
            if (self.adaptive_k and !self.bayes_pruner) {
                if (adaptiveKShouldStop(slot_k, slot_conf, cum_conf, self.adaptive_slot_thresh, self.adaptive_cum_thresh)) {
                    // Exclude the low-confidence slot_k itself (slot_k >= 1 always keeps >= 1 draft)
                    prop.count = slot_k;
                    break;
                }
            }
        }
        if (self.bayes_pruner and prop.count > 1) {
            prop.count = self.bayes.chooseDepth(prop.slot_confs[0..prop.count]);
        }
        return prop;
    }

    /// Helper: compute normalized CandidateSelector probability distribution for children of
    /// `prev_tok` at draft slot `slot_k` given pre-merged Top-16 base logits. (~3 us on CPU!)
    fn evalSelectorDist(
        self: *const Speculator,
        prev_tok: u32,
        slot_k: usize,
        merged: []const kernels_mod.TopKEntry,
        eff_temp: f64,
    ) CandidateDist {
        const g_all = self.sel_hidden_out.asConstSlice(u16);
        const pred_cb = self.sel_pred_cb.asConstSlice(u16);
        const succ_cb = self.sel_succ_cb.asConstSlice(u16);
        const topk_n = @min(merged.len, DFLASH2_SELECTOR_TOP_K);

        var q_vec: [DFLASH2_SELECTOR_RANK]f32 = undefined;
        const p_off = @as(usize, prev_tok) * DFLASH2_SELECTOR_RANK;
        const g_off = slot_k * DFLASH2_SELECTOR_RANK;
        for (0..DFLASH2_SELECTOR_RANK) |r_i| {
            q_vec[r_i] = kernels_mod.bf16ToF32(pred_cb[p_off + r_i]) * kernels_mod.bf16ToF32(g_all[g_off + r_i]);
        }

        var dist = CandidateDist{ .count = topk_n };
        var scores: [DFLASH2_SELECTOR_TOP_K]f64 = undefined;
        var best_score: f64 = -std.math.inf(f64);
        for (0..topk_n) |c| {
            const cid = merged[c].token_id;
            const s_off = @as(usize, cid) * DFLASH2_SELECTOR_RANK;
            var dot_val: f32 = 0.0;
            for (0..DFLASH2_SELECTOR_RANK) |r_i| {
                dot_val += q_vec[r_i] * kernels_mod.bf16ToF32(succ_cb[s_off + r_i]);
            }
            const sc = @as(f64, merged[c].logit) + @as(f64, dot_val);
            scores[c] = sc;
            dist.ids[c] = cid;
            if (sc > best_score) best_score = sc;
        }

        const inv_t: f64 = 1.0 / @max(@as(f64, 1e-4), eff_temp);
        var sum_p: f64 = 0.0;
        for (0..topk_n) |c| {
            const pr = @exp((scores[c] - best_score) * inv_t);
            dist.probs[c] = pr;
            sum_p += pr;
        }
        const inv_sum = if (sum_p > 0.0) (1.0 / sum_p) else 1.0;
        for (0..topk_n) |c| dist.probs[c] *= inv_sum;
        return dist;
    }

    /// Move 37 Zero-Extra-GPU-Pass CandidateSelector Best-First Speculative Tree Builder!
    /// Runs the EXACT same single 5-layer DFlash2 forward pass (~9.8 ms), then expands a
    /// Bayes-optimal multi-branch tree up to `max_nodes` (<= 16) in ~40-60 us on CPU.
    pub fn proposeDFlash2TreeInto(
        self: *Speculator,
        ctx: *metal.Context,
        ks: *kernels_mod.KernelSet,
        rdma: ?*rdma_mod.Rdma,
        embed_tokens_gpu: u64,
        lm_head_local_gpu: u64,
        pre_staged_embeds: bool,
        anchor_tok: u32,
        max_depth: usize,
        max_nodes_cap: usize,
        temperature: f32,
        rng: anytype,
        out_tree: *DraftTree,
    ) !void {
        const K: usize = @min(max_depth, MAX_DRAFT_TOKENS);
        const max_nodes: usize = @min(@min(self.tree_max_nodes, max_nodes_cap), MAX_TREE_NODES);
        if (K == 0 or max_nodes <= 1) {
            out_tree.count = 1;
            out_tree.is_tree = false;
            out_tree.is_prompt_lookup = false;
            out_tree.tokens[0] = anchor_tok;
            out_tree.parents[0] = 0xFF;
            out_tree.depths[0] = 0;
            out_tree.masks[0] = 1;
            out_tree.child_dists[0].count = 0;
            return;
        }

        // Run exact same single 5-layer DFlash2 GPU forward pass (populates topk_local + sel_hidden_out)
        const H: u32 = constants.HIDDEN_SIZE;
        const tp: u32 = self.world_size;
        const v_local: u32 = @intCast(constants.VOCAB_SIZE / tp);
        const B: u32 = DFLASH2_BLOCK_SIZE; // 8
        const q_local: u32 = (DFLASH2_Q_HEADS / tp) * DFLASH2_HEAD_DIM;
        const kv_local: u32 = (DFLASH2_KV_HEADS / tp) * DFLASH2_HEAD_DIM;
        const hq_local: u32 = DFLASH2_Q_HEADS / tp;
        const hk_local: u32 = DFLASH2_KV_HEADS / tp;
        const inter_local: u32 = DFLASH2_INTERMEDIATE / tp;

        const tids = self.tok_ids.asSlice(u32);
        if (pre_staged_embeds) {
            for (0..DFLASH2_BLOCK_SIZE) |i| tids[i] = @intCast(i);
        } else {
            tids[0] = anchor_tok;
            for (1..DFLASH2_BLOCK_SIZE) |i| tids[i] = DFLASH2_MASK_TOKEN_ID;
        }

        const draft_nbytes: usize = @as(usize, B) * constants.HIDDEN_SIZE * @sizeOf(u16);
        const use_stream_rdma = blk: {
            if (rdma) |r| {
                if (draft_nbytes <= r.streamMaxBytes()) {
                    try r.streamBeginDual(draft_nbytes, draft_nbytes);
                    break :blk true;
                }
            }
            break :blk false;
        };

        ks.rotateArgTable();
        try ctx.cmdBegin();
        try ctx.encBegin();
        self.dk.dispatchEmbedRaw(ctx, self.tok_ids.gpu_addr, embed_tokens_gpu, self.h_buf.gpu_addr, B);
        ctx.barrier();

        for (0..DRAFT_NUM_LAYERS) |l| {
            const lw = &self.layers[l];
            if (l == 0) {
                self.dk.dispatchRmsNormAdd(ctx, self.h_buf.gpu_addr, self.dummy_zero.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, false);
                ctx.barrier();
            } else {
                const prev = &self.layers[l - 1];
                self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, prev.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.input_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
                ctx.barrier();
            }

            ks.dispatchLinearBf16(ctx, self.norm_buf.gpu_addr, lw.attn_conv_proj.gpu_addr, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            self.dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            } else {
                ks.dispatchLinearBf16(ctx, self.conv_out_buf.gpu_addr, lw.qkv_proj.gpu_addr, self.qkv_tmp.gpu_addr, B, q_local + 2 * kv_local, H);
            }
            ctx.barrier();
            self.dk.dispatchSplitQkvQkRope(ctx, self.qkv_tmp.gpu_addr, self.q_buf.gpu_addr, self.k_buf.gpu_addr, self.v_buf.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .pos_offset = @intCast(self.ctx_len),
                .mode = 1,
            });
            ctx.barrier();

            self.dk.dispatchQwen3Attn(ctx, self.q_buf.gpu_addr, self.slotKAddr(l), self.slotVAddr(l), self.k_buf.gpu_addr, self.v_buf.gpu_addr, self.attn_out.gpu_addr, .{
                .B = B,
                .HQ = hq_local,
                .HK = hk_local,
                .ctx_len = @intCast(self.ctx_len),
                .is_causal = 0,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFLASH2_HEAD_DIM))),
            });
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            } else {
                ks.dispatchLinearBf16(ctx, self.attn_out.gpu_addr, lw.o_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, q_local);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(0, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(0);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
            self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.attn_conv_base.gpu_addr, self.res_buf.gpu_addr, lw.post_attn_layernorm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
            ctx.barrier();

            ks.dispatchLinearBf16(ctx, self.norm_buf.gpu_addr, lw.mlp_conv_proj.gpu_addr, self.conv_proj_buf.gpu_addr, B, DFLASH2_CONV_PROJ_DIM, H);
            ctx.barrier();
            self.dk.dispatchConvPrepare(ctx, self.norm_buf.gpu_addr, self.conv_proj_buf.gpu_addr, lw.mlp_conv_base.gpu_addr, self.conv_out_buf.gpu_addr, B);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            } else {
                ks.dispatchLinearBf16(ctx, self.conv_out_buf.gpu_addr, lw.gate_up_proj.gpu_addr, self.gate_up_tmp.gpu_addr, B, 2 * inter_local, H);
            }
            ctx.barrier();
            self.dk.dispatchSwigluFused(ctx, self.gate_up_tmp.gpu_addr, self.mlp_mid.gpu_addr, B, inter_local);
            ctx.barrier();

            if (self.q4_weights) {
                self.dk.dispatchGemvQ4_0(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            } else if (self.zip12_weights) {
                ks.dispatchLinearZip12(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            } else {
                ks.dispatchLinearBf16(ctx, self.mlp_mid.gpu_addr, lw.down_proj.gpu_addr, self.branch_buf.gpu_addr, B, H, inter_local);
            }
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            if (rdma) |r| {
                const ptr = self.branch_buf.asSlice(u16).ptr;
                if (use_stream_rdma) {
                    try r.streamAllReduceSumBf16(1, ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                    if (l + 1 < DRAFT_NUM_LAYERS) try r.streamRepostRecv(1);
                } else {
                    try r.allReduceSumBf16(ptr, ptr, @as(usize, B) * constants.HIDDEN_SIZE);
                }
            }

            ks.rotateArgTable();
            try ctx.cmdBegin();
            try ctx.encBegin();
        }

        const last = &self.layers[DRAFT_NUM_LAYERS - 1];
        self.dk.dispatchConvFinishAddNorm(ctx, self.branch_buf.gpu_addr, self.conv_proj_buf.gpu_addr, last.mlp_conv_base.gpu_addr, self.res_buf.gpu_addr, self.final_norm.gpu_addr, self.res_buf.gpu_addr, self.norm_buf.gpu_addr, B, true);
        ctx.barrier();

        const pred_h_addr = self.norm_buf.gpu_addr + @as(u64, constants.HIDDEN_SIZE * 2);
        ks.dispatchLmHeadBf16(ctx, pred_h_addr, lm_head_local_gpu, self.base_logits.gpu_addr, .{
            .M = @intCast(K),
            .V_local = v_local,
            .K = H,
        });
        if (self.rank == 0) {
            ks.dispatchGemvBf16(ctx, pred_h_addr, self.sel_hidden_proj.gpu_addr, self.sel_hidden_out.gpu_addr, @intCast(K), @intCast(DFLASH2_SELECTOR_RANK), H);
        }
        ctx.barrier();

        ks.dispatchTopKReduceLocal(ctx, self.base_logits.gpu_addr, self.topk_local.gpu_addr, .{
            .M = @intCast(K),
            .V_local = v_local,
            .vocab_offset = self.rank * v_local,
            .k_out = @intCast(DFLASH2_SELECTOR_TOP_K),
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var peer_topk: [MAX_DRAFT_TOKENS]kernels_mod.LocalTopKOutput = undefined;
        if (rdma) |r| {
            try r.exchange(self.topk_local.asBytes().ptr, @ptrCast(&peer_topk), K * @sizeOf(kernels_mod.LocalTopKOutput));
        }
        if (self.rank != 0) return;

        // Pre-merge Top-16 base logits for all K future slots
        const local_topks = self.topk_local.asConstSlice(kernels_mod.LocalTopKOutput);
        var slot_merged: [MAX_DRAFT_TOKENS][DFLASH2_SELECTOR_TOP_K]kernels_mod.TopKEntry = undefined;
        var slot_merged_n: [MAX_DRAFT_TOKENS]usize = @splat(0);

        for (0..K) |slot_k| {
            var tmp: [32]kernels_mod.TopKEntry = undefined;
            var n_m: usize = 0;
            const c0 = @min(local_topks[slot_k].count, DFLASH2_SELECTOR_TOP_K);
            for (0..c0) |i| {
                tmp[n_m] = local_topks[slot_k].entries[i];
                n_m += 1;
            }
            if (tp == 2) {
                const c1 = @min(peer_topk[slot_k].count, DFLASH2_SELECTOR_TOP_K);
                for (0..c1) |i| {
                    tmp[n_m] = peer_topk[slot_k].entries[i];
                    n_m += 1;
                }
            }
            std.mem.sort(kernels_mod.TopKEntry, tmp[0..n_m], {}, struct {
                fn lt(_: void, a: kernels_mod.TopKEntry, b: kernels_mod.TopKEntry) bool {
                    if (a.logit != b.logit) return a.logit > b.logit;
                    return a.token_id < b.token_id;
                }
            }.lt);
            const topk_n = @min(n_m, DFLASH2_SELECTOR_TOP_K);
            @memcpy(slot_merged[slot_k][0..topk_n], tmp[0..topk_n]);
            slot_merged_n[slot_k] = topk_n;
        }

        // Best-First Bayes-Optimal CandidateSelector Tree Expansion (~40 us on CPU!)
        const eff_temp: f64 = if (temperature <= 0.0) 1.0 else @max(@as(f64, 1e-4), @as(f64, temperature));
        const tree = out_tree;
        tree.count = 1;
        tree.is_tree = false;
        tree.is_prompt_lookup = false;
        tree.tokens[0] = anchor_tok;
        tree.parents[0] = 0xFF;
        tree.depths[0] = 0;
        tree.masks[0] = 1;
        for (0..MAX_TREE_NODES) |ni| tree.child_dists[ni].count = 0;
        tree.child_dists[0] = self.evalSelectorDist(anchor_tok, 0, slot_merged[0][0..slot_merged_n[0]], eff_temp);

        var cum_weight: [MAX_TREE_NODES]f64 = @splat(0.0);
        cum_weight[0] = 1.0;
        var used_mask: [MAX_TREE_NODES]u32 = @splat(0);
        var child_cnt: [MAX_TREE_NODES]u8 = @splat(0);
        const MAX_FANOUT: u8 = 3;

        if (temperature <= 0.0) {
            // Move 37 Dominance-Guaranteed Adaptive-K Spine + Spare-Slot Side-Branch Tree:
            // Phase 1: Build the EXACT adaptive-K linear spine (`adaptive_slot_thresh`, `adaptive_cum_thresh`)
            // so confident coding/markdown prompts incur ZERO extra MoE unique-expert overhead vs baseline!
            var cur_u: usize = 0;
            for (0..K) |slot_k| {
                if (tree.count >= max_nodes) break;
                const dist = &tree.child_dists[cur_u];
                if (dist.count == 0) break;
                var best_c: usize = 0;
                var best_p: f64 = -1.0;
                for (0..dist.count) |c| {
                    if (dist.probs[c] > best_p) {
                        best_p = dist.probs[c];
                        best_c = c;
                    }
                }
                const next_cum = cum_weight[cur_u] * best_p;
                if (self.adaptive_k and adaptiveKShouldStop(slot_k, best_p, next_cum, self.adaptive_slot_thresh, self.adaptive_cum_thresh)) {
                    break;
                }
                const v = tree.count;
                const cand_tok = dist.ids[best_c];
                used_mask[cur_u] |= (@as(u32, 1) << @intCast(best_c));
                child_cnt[cur_u] += 1;
                tree.tokens[v] = cand_tok;
                tree.parents[v] = @intCast(cur_u);
                tree.depths[v] = @intCast(slot_k + 1);
                tree.masks[v] = tree.masks[cur_u] | (@as(u32, 1) << @intCast(v));
                cum_weight[v] = next_cum;
                if (tree.depths[v] < K) {
                    const dk_slot: usize = @intCast(tree.depths[v]);
                    tree.child_dists[v] = self.evalSelectorDist(cand_tok, dk_slot, slot_merged[dk_slot][0..slot_merged_n[dk_slot]], 1.0);
                }
                tree.count += 1;
                cur_u = v;
            }

            // Phase 2: Only when the linear spine stopped early (`tree.count < max_nodes`), invest up to
            // 2 spare Tile-0 slots on the highest-ROI side branch (`cum >= tree_cum_thresh`) + its continuation!
            var side_added: usize = 0;
            const max_side: usize = 2;
            while (tree.count < max_nodes and side_added < max_side) {
                var best_u: usize = 0;
                var best_c: usize = 0;
                var best_score: f64 = -1.0;

                for (0..tree.count) |u| {
                    if (tree.depths[u] >= K or child_cnt[u] >= MAX_FANOUT) continue;
                    const dist = &tree.child_dists[u];
                    for (0..dist.count) |c| {
                        if (((used_mask[u] >> @intCast(c)) & 1) != 0) continue;
                        const sc = cum_weight[u] * dist.probs[c];
                        if (sc > best_score) {
                            best_score = sc;
                            best_u = u;
                            best_c = c;
                        }
                    }
                }
                if (best_score < self.tree_cum_thresh) break;

                const v = tree.count;
                const cand_tok = tree.child_dists[best_u].ids[best_c];
                used_mask[best_u] |= (@as(u32, 1) << @intCast(best_c));
                child_cnt[best_u] += 1;
                tree.tokens[v] = cand_tok;
                tree.parents[v] = @intCast(best_u);
                tree.depths[v] = tree.depths[best_u] + 1;
                tree.masks[v] = tree.masks[best_u] | (@as(u32, 1) << @intCast(v));
                cum_weight[v] = best_score;
                if (tree.depths[v] < K) {
                    const dk_slot: usize = @intCast(tree.depths[v]);
                    tree.child_dists[v] = self.evalSelectorDist(cand_tok, dk_slot, slot_merged[dk_slot][0..slot_merged_n[dk_slot]], 1.0);
                }
                tree.count += 1;
                side_added += 1;
            }
        } else {
            while (tree.count < max_nodes) {
                // Stochastic 100% Unbiased Best-First: select parent u solely from q_rem(u) (no RNG!),
                // THEN sample x_k ~ q_k without replacement so verifyTree is 100% mathematically exact!
                var best_u: usize = 0;
                var best_prio: f64 = -1.0;
                var best_rem_mass: f64 = 0.0;

                for (0..tree.count) |u| {
                    if (tree.depths[u] >= K or child_cnt[u] >= MAX_FANOUT) continue;
                    const dist = &tree.child_dists[u];
                    var rem_m: f64 = 0.0;
                    var max_p: f64 = 0.0;
                    for (0..dist.count) |c| {
                        if (((used_mask[u] >> @intCast(c)) & 1) != 0) continue;
                        rem_m += dist.probs[c];
                        if (dist.probs[c] > max_p) max_p = dist.probs[c];
                    }
                    if (rem_m <= 1e-6) continue;
                    const prio = cum_weight[u] * max_p;
                    if (prio > best_prio) {
                        best_prio = prio;
                        best_u = u;
                        best_rem_mass = rem_m;
                    }
                }
                if (best_prio <= 0.0) break;
                if (tree.count >= 2 and best_prio < self.tree_cum_thresh) break;

                // Sample child c_pick ~ q_k (unbiased without replacement from child_dists[best_u])
                const dist = &tree.child_dists[best_u];
                const r = @as(f64, rng.nextF32()) * best_rem_mass;
                var acc: f64 = 0.0;
                var pick: usize = 0;
                for (0..dist.count) |c| {
                    if (((used_mask[best_u] >> @intCast(c)) & 1) != 0) continue;
                    pick = c;
                    acc += dist.probs[c];
                    if (r < acc) break;
                }

                const v = tree.count;
                const cand_tok = dist.ids[pick];
                used_mask[best_u] |= (@as(u32, 1) << @intCast(pick));
                child_cnt[best_u] += 1;

                tree.tokens[v] = cand_tok;
                tree.parents[v] = @intCast(best_u);
                tree.depths[v] = tree.depths[best_u] + 1;
                tree.masks[v] = tree.masks[best_u] | (@as(u32, 1) << @intCast(v));
                cum_weight[v] = cum_weight[best_u] * dist.probs[pick];
                if (tree.depths[v] < K) {
                    const dk_slot: usize = @intCast(tree.depths[v]);
                    tree.child_dists[v] = self.evalSelectorDist(cand_tok, dk_slot, slot_merged[dk_slot][0..slot_merged_n[dk_slot]], eff_temp);
                }
                tree.count += 1;
            }
        }

        tree.is_tree = false;
        for (1..tree.count) |i| {
            if (tree.parents[i] != i - 1) {
                tree.is_tree = true;
                break;
            }
        }
    }
};

// ============================================================================
// Unit Tests (Exact Greedy & Leviathan/Chen Verification Invariants)
// ============================================================================

test "verifyBlock greedy 100% exact prefix accept & mismatch correction" {
    const DummyRng = struct {
        pub fn nextF32(_: *@This()) f32 {
            return 0.5;
        }
    };
    var rng = DummyRng{};

    var prop = DraftProposal{ .count = 3 };
    prop.tokens[0] = 10;
    prop.tokens[1] = 20;
    prop.tokens[2] = 30;

    var locals: [4]kernels_mod.LocalTopKOutput = @splat(.{
        .max_logit = 0,
        .sum_exp = 0,
        .count = 1,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    });
    locals[0].entries[0] = .{ .logit = 5.0, .token_id = 10 };
    locals[1].entries[0] = .{ .logit = 6.0, .token_id = 20 };
    locals[2].entries[0] = .{ .logit = 7.0, .token_id = 99 }; // mismatch at slot 2!
    locals[3].entries[0] = .{ .logit = 8.0, .token_id = 40 };

    const vr = verifyBlock(&prop, &locals, null, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 2), vr.accepted);
    try std.testing.expectEqual(@as(u32, 99), vr.bonus_token);

    // All accepted -> emits bonus token from slot K
    locals[2].entries[0] = .{ .logit = 7.0, .token_id = 30 };
    const vr2 = verifyBlock(&prop, &locals, null, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 3), vr2.accepted);
    try std.testing.expectEqual(@as(u32, 40), vr2.bonus_token);
}

test "proposePromptLookup finds 6-gram prompt and 8-gram history matches cleanly" {
    const hist = [_]u32{ 1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 9, 8, 1, 2, 3, 4, 5, 6 };
    const t = proposePromptLookup(&hist, 12, 10).?;
    try std.testing.expect(t.is_prompt_lookup);
    try std.testing.expect(!t.is_tree);
    try std.testing.expectEqual(@as(usize, 7), t.count); // root(6) + [100,101,102,103,9,8]
    try std.testing.expectEqual(@as(u32, 6), t.tokens[0]);
    try std.testing.expectEqual(@as(u32, 100), t.tokens[1]);
    try std.testing.expectEqual(@as(u32, 103), t.tokens[4]);

    // Self-overlapping repeated tokens must never underflow
    const rep = [_]u32{ 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7 };
    const tr = proposePromptLookup(&rep, 0, 15).?;
    try std.testing.expect(tr.count >= 5 and tr.count <= 15);

    // Move 37 R6: Escalating >=10-gram linear PLD up to K = 127
    var big_hist: [300]u32 = undefined;
    for (0..200) |i| big_hist[i] = @intCast(1000 + i);
    for (0..12) |i| big_hist[200 + i] = @intCast(1010 + i); // exact 12-gram match at pos 10 -> 178 tokens available!
    var lp: LinearPldProposal = .{};
    try std.testing.expect(proposePromptLookupLinear(big_hist[0..212], 200, 127, 127, 6, &lp));
    try std.testing.expectEqual(@as(usize, 12), lp.match_ngram);
    try std.testing.expectEqual(@as(usize, 128), lp.count);
    try std.testing.expectEqual(@as(u32, 1021), lp.tokens[0]);
    try std.testing.expectEqual(@as(u32, 1022), lp.tokens[1]);
    try std.testing.expectEqual(@as(u32, 1148), lp.tokens[127]);
}

test "verifyTree greedy side-branch acceptance and exact path compaction" {
    const DummyRng = struct {
        pub fn nextF32(_: *@This()) f32 {
            return 0.5;
        }
    };
    var rng = DummyRng{};

    // Tree: 0(anchor) -> 1(tok=10) -> 2(tok=20), and side branch 0 -> 3(tok=11) -> 4(tok=21)
    var tree = DraftTree{ .count = 5, .is_tree = true };
    tree.tokens[0] = 1;
    tree.parents[0] = 0xFF;
    tree.depths[0] = 0;
    tree.masks[0] = 0b00001;

    tree.tokens[1] = 10;
    tree.parents[1] = 0;
    tree.depths[1] = 1;
    tree.masks[1] = 0b00011;

    tree.tokens[2] = 20;
    tree.parents[2] = 1;
    tree.depths[2] = 2;
    tree.masks[2] = 0b00111;

    tree.tokens[3] = 11;
    tree.parents[3] = 0;
    tree.depths[3] = 1;
    tree.masks[3] = 0b01001;

    tree.tokens[4] = 21;
    tree.parents[4] = 3;
    tree.depths[4] = 2;
    tree.masks[4] = 0b11001;

    var locals: [5]kernels_mod.LocalTopKOutput = @splat(.{
        .max_logit = 0,
        .sum_exp = 0,
        .count = 1,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    });
    locals[0].entries[0] = .{ .logit = 5.0, .token_id = 11 }; // chooses side branch node 3!
    locals[1].entries[0] = .{ .logit = 5.0, .token_id = 99 };
    locals[2].entries[0] = .{ .logit = 5.0, .token_id = 99 };
    locals[3].entries[0] = .{ .logit = 6.0, .token_id = 21 }; // chooses node 4!
    locals[4].entries[0] = .{ .logit = 7.0, .token_id = 77 }; // bonus token 77

    const vr = verifyTree(&tree, &locals, null, 0.0, 1.0, 0, &rng);
    try std.testing.expectEqual(@as(usize, 2), vr.accepted);
    try std.testing.expectEqual(@as(usize, 3), vr.n_keep);
    try std.testing.expect(vr.used_side_branch);
    try std.testing.expectEqual(@as(u32, 0), vr.path[0]);
    try std.testing.expectEqual(@as(u32, 3), vr.path[1]);
    try std.testing.expectEqual(@as(u32, 4), vr.path[2]);
    try std.testing.expectEqual(@as(u32, 77), vr.bonus_token);
}

test "verifyTree stochastic T>0 matches exact target distribution over 20k trials" {
    var prng = std.Random.DefaultPrng.init(42);
    const RngWrap = struct {
        r: *std.Random.DefaultPrng,
        pub fn nextF32(self: *@This()) f32 {
            return self.r.random().float(f32);
        }
    };
    var rng = RngWrap{ .r = &prng };

    // Target distribution at root: tok 10 (~0.5), tok 11 (~0.35), tok 12 (~0.15)
    var locals: [3]kernels_mod.LocalTopKOutput = @splat(.{
        .max_logit = 0,
        .sum_exp = 0,
        .count = 3,
        ._pad = 0,
        .entries = @splat(.{ .logit = -1e9, .token_id = 0xFFFF_FFFF }),
    });
    locals[0].entries[0] = .{ .logit = @floatCast(@log(@as(f64, 0.50))), .token_id = 10 };
    locals[0].entries[1] = .{ .logit = @floatCast(@log(@as(f64, 0.35))), .token_id = 11 };
    locals[0].entries[2] = .{ .logit = @floatCast(@log(@as(f64, 0.15))), .token_id = 12 };
    locals[1].count = 1;
    locals[1].entries[0] = .{ .logit = 1.0, .token_id = 99 };
    locals[2].count = 1;
    locals[2].entries[0] = .{ .logit = 1.0, .token_id = 99 };

    // Draft distribution q_base: mismatched! (0.20, 0.60, 0.20)
    var q_base = CandidateDist{ .count = 3 };
    q_base.ids[0] = 10;
    q_base.probs[0] = 0.20;
    q_base.ids[1] = 11;
    q_base.probs[1] = 0.60;
    q_base.ids[2] = 12;
    q_base.probs[2] = 0.20;

    var counts = [3]usize{ 0, 0, 0 };
    const trials: usize = 20000;
    for (0..trials) |_| {
        // Sample 2 children without replacement from q_base
        var tree = DraftTree{ .count = 3, .is_tree = true };
        tree.tokens[0] = 1;
        tree.parents[0] = 0xFF;
        tree.child_dists[0] = q_base;

        const r1: f64 = rng.nextF32();
        var c1: usize = 2;
        if (r1 < 0.20) c1 = 0 else if (r1 < 0.80) c1 = 1;
        tree.tokens[1] = q_base.ids[c1];
        tree.parents[1] = 0;

        const rem_m = 1.0 - q_base.probs[c1];
        const r2: f64 = @as(f64, rng.nextF32()) * rem_m;
        var acc: f64 = 0.0;
        var c2: usize = 0;
        for (0..3) |ci| {
            if (ci == c1) continue;
            c2 = ci;
            acc += q_base.probs[ci];
            if (r2 < acc) break;
        }
        tree.tokens[2] = q_base.ids[c2];
        tree.parents[2] = 0;

        const vr = verifyTree(&tree, &locals, null, 1.0, 1.0, 0, &rng);
        const emitted = if (vr.accepted > 0) tree.tokens[vr.path[1]] else vr.bonus_token;
        counts[emitted - 10] += 1;
    }
    const f0 = @as(f64, @floatFromInt(counts[0])) / @as(f64, trials);
    const f1 = @as(f64, @floatFromInt(counts[1])) / @as(f64, trials);
    const f2 = @as(f64, @floatFromInt(counts[2])) / @as(f64, trials);
    try std.testing.expect(@abs(f0 - 0.50) < 0.015);
    try std.testing.expect(@abs(f1 - 0.35) < 0.015);
    try std.testing.expect(@abs(f2 - 0.15) < 0.015);
}

test "Move 37 R6-3: multi-slot DFlash2 Metal kernels are 100% bit-exact vs single-slot" {
    const metallib = "zig-out/bin/muse_spark_bf16.metallib";
    var ctx = try metal.Context.init(metallib);
    defer ctx.deinit();
    var dk = try DraftKernelSet.init(&ctx);
    defer dk.deinit();

    const n_slots: usize = 3;
    const B_blk: usize = DFLASH2_BLOCK_SIZE; // 8
    const B_tot: usize = n_slots * B_blk; // 24
    const HQ: usize = 32;
    const HK: usize = 4;
    const D: usize = DFLASH2_HEAD_DIM; // 128
    const kv_cap: usize = 64; // tiny ring capacity for unit test
    const qkv_stride: usize = (HQ + 2 * HK) * D;
    const ctx_lens = [n_slots]u32{ 5, 11, 3 };
    const slot_ids = [n_slots]u32{ 0, 2, 1 }; // out-of-order slots!

    // Allocate shared test buffers
    var plan = BudgetPlan.init(64 * 1024 * 1024);
    const stacked_rows: usize = 5 + 11 + 3 + 2; // include 2 skipped rows (0xFFFFFFFF)
    plan.reserveDefault(stacked_rows * DRAFT_NUM_LAYERS * 2 * HK * D * 2); // stacked_kv
    plan.reserveDefault(D * 2); // q_norm
    plan.reserveDefault(D * 2); // k_norm
    plan.reserveDefault(4 * HK * kv_cap * D * 2); // k_cache_ms (4 slots)
    plan.reserveDefault(4 * HK * kv_cap * D * 2); // v_cache_ms
    plan.reserveDefault(4 * HK * kv_cap * D * 2); // k_cache_ref
    plan.reserveDefault(4 * HK * kv_cap * D * 2); // v_cache_ref
    plan.reserveDefault(B_tot * qkv_stride * 2); // qkv_packed
    plan.reserveDefault(B_tot * HQ * D * 2); // q_ms
    plan.reserveDefault(B_tot * HK * D * 2); // k_ms
    plan.reserveDefault(B_tot * HK * D * 2); // v_ms
    plan.reserveDefault(B_tot * HQ * D * 2); // out_ms
    plan.reserveDefault(B_blk * HQ * D * 2); // q_ref
    plan.reserveDefault(B_blk * HK * D * 2); // k_ref
    plan.reserveDefault(B_blk * HK * D * 2); // v_ref
    plan.reserveDefault(B_blk * HQ * D * 2); // out_ref
    plan.reserveDefault(64 * 4); // row_meta
    plan.reserveDefault(16 * 4); // blk_meta

    var arena = try GpuArena.initFromPlan(&ctx, &plan);
    defer arena.deinit(&ctx);
    try arena.commit(&ctx);

    const stacked_kv = arena.allocDefault(stacked_rows * DRAFT_NUM_LAYERS * 2 * HK * D * 2);
    const q_norm = arena.allocDefault(D * 2);
    const k_norm = arena.allocDefault(D * 2);
    const k_cache_ms = arena.allocDefault(4 * HK * kv_cap * D * 2);
    const v_cache_ms = arena.allocDefault(4 * HK * kv_cap * D * 2);
    const k_cache_ref = arena.allocDefault(4 * HK * kv_cap * D * 2);
    const v_cache_ref = arena.allocDefault(4 * HK * kv_cap * D * 2);
    const qkv_packed = arena.allocDefault(B_tot * qkv_stride * 2);
    const q_ms = arena.allocDefault(B_tot * HQ * D * 2);
    const k_ms = arena.allocDefault(B_tot * HK * D * 2);
    const v_ms = arena.allocDefault(B_tot * HK * D * 2);
    const out_ms = arena.allocDefault(B_tot * HQ * D * 2);
    const q_ref = arena.allocDefault(B_blk * HQ * D * 2);
    const k_ref = arena.allocDefault(B_blk * HK * D * 2);
    const v_ref = arena.allocDefault(B_blk * HK * D * 2);
    const out_ref = arena.allocDefault(B_blk * HQ * D * 2);
    const row_meta = arena.allocDefault(64 * 4);
    const blk_meta = arena.allocDefault(16 * 4);

    @memset(k_cache_ms.asBytes(), 0);
    @memset(v_cache_ms.asBytes(), 0);
    @memset(k_cache_ref.asBytes(), 0);
    @memset(v_cache_ref.asBytes(), 0);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rnd = prng.random();
    for (stacked_kv.asSlice(u16)) |*x| x.* = kernels_mod.f32ToBf16((rnd.float(f32) - 0.5) * 1.5);
    for (q_norm.asSlice(u16)) |*x| x.* = kernels_mod.f32ToBf16(0.5 + rnd.float(f32));
    for (k_norm.asSlice(u16)) |*x| x.* = kernels_mod.f32ToBf16(0.5 + rnd.float(f32));
    for (qkv_packed.asSlice(u16)) |*x| x.* = kernels_mod.f32ToBf16((rnd.float(f32) - 0.5) * 1.5);

    // Build interleaved row_meta with 2 skipped rows (0xFFFF_FFFF)
    const rm = row_meta.asSlice(u32);
    var r_idx: usize = 0;
    var slot_row_starts: [n_slots]usize = undefined;
    for (0..n_slots) |s| {
        slot_row_starts[s] = r_idx;
        for (0..ctx_lens[s]) |p| {
            rm[r_idx] = (slot_ids[s] << 24) | @as(u32, @intCast(p));
            r_idx += 1;
        }
        if (s < 2) {
            rm[r_idx] = 0xFFFF_FFFF; // skipped!
            r_idx += 1;
        }
    }
    const bm = blk_meta.asSlice(u32);
    for (0..n_slots) |s| bm[s] = (slot_ids[s] << 24) | ctx_lens[s];

    // 1. Run multi-slot scatter + split + attn in ONE shot
    const layer_idx: u32 = 2;
    try ctx.cmdBegin();
    try ctx.encBegin();
    dk.dispatchScatterStackedCtxKvLayerMs(&ctx, stacked_kv.gpu_addr, k_norm.gpu_addr, k_cache_ms.gpu_addr, v_cache_ms.gpu_addr, row_meta.gpu_addr, .{
        .B = @intCast(r_idx),
        .HK = HK,
        .kv_capacity = kv_cap,
        .pos_offset = 0,
        .layer_idx = layer_idx,
    });
    ctx.barrier();
    dk.dispatchSplitQkvQkRopeMs(&ctx, qkv_packed.gpu_addr, q_ms.gpu_addr, k_ms.gpu_addr, v_ms.gpu_addr, q_norm.gpu_addr, k_norm.gpu_addr, blk_meta.gpu_addr, .{
        .B = B_tot,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 0,
        .kv_capacity = kv_cap,
        .mode = 1,
        ._p0 = B_blk,
    });
    ctx.barrier();
    dk.dispatchQwen3AttnMs(&ctx, q_ms.gpu_addr, k_cache_ms.gpu_addr, v_cache_ms.gpu_addr, k_ms.gpu_addr, v_ms.gpu_addr, out_ms.gpu_addr, blk_meta.gpu_addr, .{
        .B = B_tot,
        .HQ = HQ,
        .HK = HK,
        .ctx_len = 0,
        .kv_capacity = kv_cap,
        .is_causal = 0,
        .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        ._p0 = B_blk,
    });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    // 2. Run single-slot reference per slot & verify 100% BIT-EXACT equality!
    const slot_bytes: u64 = HK * kv_cap * D * 2;
    const stacked_row_bytes: u64 = DRAFT_NUM_LAYERS * 2 * HK * D * 2;
    for (0..n_slots) |s| {
        const sid = slot_ids[s];
        try ctx.cmdBegin();
        try ctx.encBegin();
        dk.dispatchScatterStackedCtxKvLayer(
            &ctx,
            stacked_kv.gpu_addr + @as(u64, slot_row_starts[s]) * stacked_row_bytes,
            k_norm.gpu_addr,
            k_cache_ref.gpu_addr + @as(u64, sid) * slot_bytes,
            v_cache_ref.gpu_addr + @as(u64, sid) * slot_bytes,
            .{
                .B = ctx_lens[s],
                .HK = HK,
                .kv_capacity = kv_cap,
                .pos_offset = 0,
                .layer_idx = layer_idx,
            },
        );
        ctx.barrier();
        dk.dispatchSplitQkvQkRope(
            &ctx,
            qkv_packed.gpu_addr + @as(u64, s * B_blk * qkv_stride * 2),
            q_ref.gpu_addr,
            k_ref.gpu_addr,
            v_ref.gpu_addr,
            q_norm.gpu_addr,
            k_norm.gpu_addr,
            .{
                .B = B_blk,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = ctx_lens[s],
                .kv_capacity = kv_cap,
                .mode = 1,
            },
        );
        ctx.barrier();
        dk.dispatchQwen3Attn(
            &ctx,
            q_ref.gpu_addr,
            k_cache_ref.gpu_addr + @as(u64, sid) * slot_bytes,
            v_cache_ref.gpu_addr + @as(u64, sid) * slot_bytes,
            k_ref.gpu_addr,
            v_ref.gpu_addr,
            out_ref.gpu_addr,
            .{
                .B = B_blk,
                .HQ = HQ,
                .HK = HK,
                .ctx_len = ctx_lens[s],
                .kv_capacity = kv_cap,
                .is_causal = 0,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
            },
        );
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        const ms_slice = out_ms.asConstSlice(u16)[s * B_blk * HQ * D .. (s + 1) * B_blk * HQ * D];
        const ref_slice = out_ref.asConstSlice(u16)[0 .. B_blk * HQ * D];
        try std.testing.expectEqualSlices(u16, ref_slice, ms_slice);
    }
    try std.testing.expectEqualSlices(u8, k_cache_ref.asBytes(), k_cache_ms.asBytes());
    try std.testing.expectEqualSlices(u8, v_cache_ref.asBytes(), v_cache_ms.asBytes());
}
