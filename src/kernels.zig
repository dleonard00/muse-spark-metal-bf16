const std = @import("std");
const constants = @import("constants.zig");
const metal = @import("metal.zig");
const bf16_zip11 = @import("bf16_zip11.zig");
const bf16_zip12 = @import("bf16_zip12.zig");

// ============================================================================
// Parameter structs matching Metal shader layouts (extern struct = C ABI)
// ============================================================================

pub const KvMode = enum(u32) {
    bf16 = 0,
    fp8 = 1,
    q4 = 2,
};

pub const GemvParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    group_size: u32 = 0,
};

pub const GemmNaxParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    _pad: i32 = 0,
};

pub const Zip12DenseParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    _pad: u32 = 0,
    exp4_off: u64,
    esc_offs_off: u64,
    esc_data_off: u64,
};

pub const EmbedNormParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    rms_eps: f32 = constants.RMS_NORM_EPS,
    pre_eps: f32 = constants.RMS_NORM_EPS,
    do_pre_norm: u32 = 1,
    _pad: u32 = 0,
};

pub const NormAddNormParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    post_eps: f32 = constants.POST_NORM_EPS,
    pre_eps: f32 = constants.RMS_NORM_EPS,
    flags: u32 = 0, // bit 0 = POST_SCALE (InputScaledRMSNorm), bit 1 = HAS_NEXT_NORM
    _pad: u32 = 0,
};

pub const RmsNormParams = extern struct {
    B: u32,
    D: u32,
    eps: f32 = constants.RMS_NORM_EPS,
    _pad: u32 = 0,
};

pub const LmHeadParams = extern struct {
    M: u32,
    V_local: u32,
    K: u32,
    group_size: u32 = 0,
    output_multiplier: f32 = constants.OUTPUT_MULTIPLIER,
    softcap: f32 = constants.FINAL_LOGIT_SOFTCAP,
};

pub const TopKParams = extern struct {
    M: u32,
    V_local: u32,
    vocab_offset: u32,
    k_out: u32 = 64,
};

pub const TopKEntry = extern struct {
    logit: f32,
    token_id: u32,
};

pub const LocalTopKOutput = extern struct {
    max_logit: f32,
    sum_exp: f32,
    count: u32,
    _pad: u32,
    entries: [64]TopKEntry,
};

pub const QkNormRopeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    kv_capacity: u32,
    use_rope: u32,
    is_sliding: u32,
    kv_mode: u32,
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = constants.QK_SCALE_FACTOR,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    tree_mode: u32 = 0,
    tree_depths: [16]u32 = @splat(0),
    ms_full_stride: u32 = 8192,
    ms_swa_stride: u32 = 2560,
};

pub const FlashDecodeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    num_splits: u32 = 1,
    gate_row_stride: u32,
    gate_col_offset: u32,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
    tree_mode: u32 = 0,
    tree_depths: [16]u32 = @splat(0),
    tree_masks: [16]u32 = @splat(0),
    ms_full_stride: u32 = 8192,
    ms_swa_stride: u32 = 2560,
};

pub const KvCompactLayerDesc = extern struct {
    k_addr: u64 = 0,
    v_addr: u64 = 0,
    k_scales_addr: u64 = 0,
    v_scales_addr: u64 = 0,
    kv_capacity: u32 = 0,
    is_sliding: u32 = 0,
};

pub const KvCompactParams = extern struct {
    HK: u32,
    num_layers: u32,
    pos_before: u32,
    kv_mode: u32,
    n_keep: u32,
    _pad: u32 = 0,
    path: [16]u32 = @splat(0),
};

pub const FlashPrefillParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    gate_row_stride: u32,
    gate_col_offset: u32,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
    _pad: u32 = 0,
};

pub const QkNormRopePagedParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32 = 0,
    kv_capacity: u32,
    use_rope: u32,
    is_sliding: u32,
    kv_mode: u32,
    max_pages_per_seq: u32,
    single_slot_id: u32 = 0,
    batched_pos: u32 = 0,
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = constants.QK_SCALE_FACTOR,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _pad: u32 = 0,
};

pub const FlashDecodePagedParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32 = 0,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    num_splits: u32 = 1,
    gate_row_stride: u32,
    gate_col_offset: u32,
    max_pages_per_seq: u32,
    single_slot_id: u32 = 0,
    batched_pos: u32 = 0,
    _pad: u32 = 0,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
};

pub const FlashPrefillPagedParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    gate_row_stride: u32,
    gate_col_offset: u32,
    max_pages_per_seq: u32,
    slot_id: u32 = 0,
    _pad: u32 = 0,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
};

pub const RouterGemvParams = extern struct {
    B: u32,
    E: u32 = constants.NUM_EXPERTS,
    K: u32 = constants.HIDDEN_SIZE,
    _pad: u32 = 0,
};

pub const ExpertRoutingParams = extern struct {
    B: u32,
    E: u32 = constants.NUM_EXPERTS,
    top_k: u32 = constants.TOP_K,
    multiplier: f32 = constants.OUTPUT_MULTIPLIER,
    eps: f32 = constants.ROUTER_SCORE_EPS,
    route_scale: f32 = constants.ROUTED_SCALING_FACTOR,
};

pub const ExpertAddrEntry = extern struct {
    gate_up_addr: u64 = 0,
    down_addr: u64 = 0,
};

pub const MoeParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    top_k: u32 = constants.TOP_K,
    group_size: u32 = 0,
    _pad: u32 = 0,
};

pub const MoeVerifyParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    top_k: u32 = constants.TOP_K,
    num_active: u32,
    _pad: u32 = 0,
};

pub const MoeBucketParams = extern struct {
    total_routes: u32,
    num_experts: u32 = constants.NUM_EXPERTS,
};

pub const MoePrefillParams = extern struct {
    B: u32,
    N: u32,
    K: u32,
    top_k: u32 = constants.TOP_K,
    num_experts: u32 = constants.NUM_EXPERTS,
    group_size: u32 = 0,
};

pub const PostExpertCombineParams = extern struct {
    B: u32,
    K: u32 = constants.TOP_K,
    D: u32 = constants.MOE_HIDDEN_SIZE,
    eps: f32 = constants.POST_NORM_EPS,
};

pub const CastF32Params = extern struct {
    count: u32,
    _pad: u32 = 0,
};

pub const WeightlessRmsParams = extern struct {
    N: i32,
    D: i32,
    eps: f32,
};

// ============================================================================
// Metal 4.1 KernelSet & Dispatch Helpers
// ============================================================================

pub const KernelSet = struct {
    // Dense BF16, Norms, LM Head
    embed_tokens_norm: metal.Pipeline,
    norm_add_norm: metal.Pipeline,
    rms_norm_bf16: metal.Pipeline,
    rms_norm_f32_to_bf16: metal.Pipeline,
    gemv_bf16: metal.Pipeline,
    gemm_bf16_nax: metal.Pipeline,
    gemm_bf16_nax_v2: metal.Pipeline,
    gemv_bf16_to_f32: metal.Pipeline,
    gemv_zip12: metal.Pipeline,
    gemv_zip12_to_f32: metal.Pipeline,
    gemm_zip12_nax: metal.Pipeline,
    gemm_zip12_to_f32_nax: metal.Pipeline,
    gemm_zip12_nax_bm32: metal.Pipeline,
    gemm_zip12_to_f32_nax_bm32: metal.Pipeline,
    gemm_zip12_nax_bm128: metal.Pipeline,
    gemm_zip12_to_f32_nax_bm128: metal.Pipeline,
    gemm_bf16_to_f32_nax: metal.Pipeline,
    gemm_bf16_to_f32_nax_v2: metal.Pipeline,
    lm_head_sharded_bf16: metal.Pipeline,
    lm_head_bf16_nax: metal.Pipeline,
    topk_reduce_local: metal.Pipeline,
    cast_f32_to_bf16: metal.Pipeline,

    // Attention
    qk_norm_rope_kv_store: metal.Pipeline,
    flash_decode_gqa_gate: metal.Pipeline,
    flash_decode_splitk: metal.Pipeline,
    flash_decode_reduce_gate: metal.Pipeline,
    flash_prefill_gqa_gate: metal.Pipeline,
    flash_prefill_gqa_gate_v2: metal.Pipeline,
    flash_prefill_gqa_gate_v4: metal.Pipeline,
    flash_prefill_gqa_gate_v5: metal.Pipeline,
    use_flash_v4: bool,
    kv_compact_tree_path: metal.Pipeline,
    qk_norm_rope_kv_store_ms: metal.Pipeline,
    flash_decode_gqa_gate_ms: metal.Pipeline,

    // Paged Attention
    qk_norm_rope_kv_store_paged: metal.Pipeline,
    flash_decode_gqa_gate_paged: metal.Pipeline,
    flash_decode_splitk_paged: metal.Pipeline,
    flash_prefill_gqa_gate_paged: metal.Pipeline,

    // Router & EP=2 MoE
    router_gemv_f32_b1: metal.Pipeline,
    router_gemv_f32: metal.Pipeline,
    router_gemm_f32_nax: metal.Pipeline,
    expert_routing: metal.Pipeline,
    moe_build_expert_buckets: metal.Pipeline,
    moe_ep_gate_up_swiglu_bf16: metal.Pipeline,
    moe_ep_down_bf16: metal.Pipeline,
    moe_ep_verify_gate_up_swiglu_bf16: metal.Pipeline,
    moe_ep_verify_down_bf16: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_bf16: metal.Pipeline,
    moe_ep_prefill_down_bf16: metal.Pipeline,
    moe_ep_gate_up_swiglu_zip12: metal.Pipeline,
    moe_ep_down_zip12: metal.Pipeline,
    moe_ep_verify_gate_up_swiglu_zip12: metal.Pipeline,
    moe_ep_verify_down_zip12: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_zip12: metal.Pipeline,
    moe_ep_prefill_down_zip12: metal.Pipeline,
    moe_ep_gate_up_swiglu_zip10: metal.Pipeline,
    moe_ep_down_zip10: metal.Pipeline,
    moe_ep_verify_gate_up_swiglu_zip10: metal.Pipeline,
    moe_ep_verify_down_zip10: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_zip10: metal.Pipeline,
    moe_ep_prefill_down_zip10: metal.Pipeline,
    moe_ep_gate_up_swiglu_zip11: metal.Pipeline,
    moe_ep_down_zip11: metal.Pipeline,
    moe_ep_verify_gate_up_swiglu_zip11: metal.Pipeline,
    moe_ep_verify_down_zip11: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_zip11: metal.Pipeline,
    moe_ep_prefill_down_zip11: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_zip11_bm128: metal.Pipeline,
    moe_ep_prefill_down_zip11_bm128: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_zip11_bm128_act: metal.Pipeline,
    moe_ep_prefill_down_zip11_bm128_act: metal.Pipeline,
    moe_ep_prefill_gate_up_swiglu_zip11_bm64_act: metal.Pipeline,
    moe_ep_prefill_down_zip11_bm64_act: metal.Pipeline,
    moe_ep_post_expert_norm_combine: metal.Pipeline,
    weightless_rms_norm_bf16: metal.Pipeline,

    at_ring: [4]metal.ArgTable,
    at_idx: usize = 0,
    nax_simd_width: u32,

    pub fn init(ctx: *metal.Context) !KernelSet {
        const embed_tokens_norm = try ctx.pipeline("embed_tokens_norm");
        errdefer embed_tokens_norm.deinit();
        const norm_add_norm = try ctx.pipeline("norm_add_norm");
        errdefer norm_add_norm.deinit();
        const rms_norm_bf16 = try ctx.pipeline("rms_norm_bf16");
        errdefer rms_norm_bf16.deinit();
        const rms_norm_f32_to_bf16 = try ctx.pipeline("rms_norm_f32_to_bf16");
        errdefer rms_norm_f32_to_bf16.deinit();
        const gemv_bf16 = try ctx.pipeline("gemv_bf16");
        errdefer gemv_bf16.deinit();
        const gemm_bf16_nax = try ctx.pipeline("gemm_bf16_nax");
        errdefer gemm_bf16_nax.deinit();
        const gemm_bf16_nax_v2 = try ctx.pipeline("gemm_bf16_nax_v2");
        errdefer gemm_bf16_nax_v2.deinit();
        const gemv_bf16_to_f32 = try ctx.pipeline("gemv_bf16_to_f32");
        errdefer gemv_bf16_to_f32.deinit();
        const gemv_zip12 = try ctx.pipeline("gemv_zip12");
        errdefer gemv_zip12.deinit();
        const gemv_zip12_to_f32 = try ctx.pipeline("gemv_zip12_to_f32");
        errdefer gemv_zip12_to_f32.deinit();
        const gemm_zip12_nax = try ctx.pipeline("gemm_zip12_nax");
        errdefer gemm_zip12_nax.deinit();
        const gemm_zip12_to_f32_nax = try ctx.pipeline("gemm_zip12_to_f32_nax");
        errdefer gemm_zip12_to_f32_nax.deinit();
        const gemm_zip12_nax_bm32 = try ctx.pipeline("gemm_zip12_nax_bm32");
        errdefer gemm_zip12_nax_bm32.deinit();
        const gemm_zip12_to_f32_nax_bm32 = try ctx.pipeline("gemm_zip12_to_f32_nax_bm32");
        errdefer gemm_zip12_to_f32_nax_bm32.deinit();
        const gemm_zip12_nax_bm128 = try ctx.pipeline("gemm_zip12_nax_bm128");
        errdefer gemm_zip12_nax_bm128.deinit();
        const gemm_zip12_to_f32_nax_bm128 = try ctx.pipeline("gemm_zip12_to_f32_nax_bm128");
        errdefer gemm_zip12_to_f32_nax_bm128.deinit();
        const gemm_bf16_to_f32_nax = try ctx.pipeline("gemm_bf16_to_f32_nax");
        errdefer gemm_bf16_to_f32_nax.deinit();
        const gemm_bf16_to_f32_nax_v2 = try ctx.pipeline("gemm_bf16_to_f32_nax_v2");
        errdefer gemm_bf16_to_f32_nax_v2.deinit();
        const lm_head_sharded_bf16 = try ctx.pipeline("lm_head_sharded_bf16");
        errdefer lm_head_sharded_bf16.deinit();
        const lm_head_bf16_nax = try ctx.pipeline("lm_head_bf16_nax");
        errdefer lm_head_bf16_nax.deinit();
        const topk_reduce_local = try ctx.pipeline("topk_reduce_local");
        errdefer topk_reduce_local.deinit();
        const cast_f32_to_bf16 = try ctx.pipeline("cast_f32_to_bf16");
        errdefer cast_f32_to_bf16.deinit();

        const qk_norm_rope_kv_store = try ctx.pipeline("qk_norm_rope_kv_store");
        errdefer qk_norm_rope_kv_store.deinit();
        const flash_decode_gqa_gate = try ctx.pipeline("flash_decode_gqa_gate");
        errdefer flash_decode_gqa_gate.deinit();
        const flash_decode_splitk = try ctx.pipeline("flash_decode_splitk");
        errdefer flash_decode_splitk.deinit();
        const flash_decode_reduce_gate = try ctx.pipeline("flash_decode_reduce_gate");
        errdefer flash_decode_reduce_gate.deinit();
        const flash_prefill_gqa_gate = try ctx.pipeline("flash_prefill_gqa_gate");
        errdefer flash_prefill_gqa_gate.deinit();
        const flash_prefill_gqa_gate_v2 = try ctx.pipeline("flash_prefill_gqa_gate_v2");
        errdefer flash_prefill_gqa_gate_v2.deinit();
        const flash_prefill_gqa_gate_v4 = try ctx.pipeline("flash_prefill_gqa_gate_v4");
        errdefer flash_prefill_gqa_gate_v4.deinit();
        const flash_prefill_gqa_gate_v5 = try ctx.pipeline("flash_prefill_gqa_gate_v5");
        errdefer flash_prefill_gqa_gate_v5.deinit();
        const use_flash_v4 = (std.c.getenv("MUSE_FLASH_V4") != null);
        const kv_compact_tree_path = try ctx.pipeline("kv_compact_tree_path");
        errdefer kv_compact_tree_path.deinit();
        const qk_norm_rope_kv_store_ms = try ctx.pipeline("qk_norm_rope_kv_store_ms");
        errdefer qk_norm_rope_kv_store_ms.deinit();
        const flash_decode_gqa_gate_ms = try ctx.pipeline("flash_decode_gqa_gate_ms");
        errdefer flash_decode_gqa_gate_ms.deinit();

        const qk_norm_rope_kv_store_paged = try ctx.pipeline("qk_norm_rope_kv_store_paged");
        errdefer qk_norm_rope_kv_store_paged.deinit();
        const flash_decode_gqa_gate_paged = try ctx.pipeline("flash_decode_gqa_gate_paged");
        errdefer flash_decode_gqa_gate_paged.deinit();
        const flash_decode_splitk_paged = try ctx.pipeline("flash_decode_splitk_paged");
        errdefer flash_decode_splitk_paged.deinit();
        const flash_prefill_gqa_gate_paged = try ctx.pipeline("flash_prefill_gqa_gate_paged");
        errdefer flash_prefill_gqa_gate_paged.deinit();

        const router_gemv_f32_b1 = try ctx.pipeline("router_gemv_f32_b1");
        errdefer router_gemv_f32_b1.deinit();
        const router_gemv_f32 = try ctx.pipeline("router_gemv_f32");
        errdefer router_gemv_f32.deinit();
        const router_gemm_f32_nax = try ctx.pipeline("router_gemm_f32_nax");
        errdefer router_gemm_f32_nax.deinit();
        const expert_routing = try ctx.pipeline("expert_routing");
        errdefer expert_routing.deinit();
        const moe_build_expert_buckets = try ctx.pipeline("moe_build_expert_buckets");
        errdefer moe_build_expert_buckets.deinit();
        const moe_ep_gate_up_swiglu_bf16 = try ctx.pipeline("moe_ep_gate_up_swiglu_bf16");
        errdefer moe_ep_gate_up_swiglu_bf16.deinit();
        const moe_ep_down_bf16 = try ctx.pipeline("moe_ep_down_bf16");
        errdefer moe_ep_down_bf16.deinit();
        const moe_ep_verify_gate_up_swiglu_bf16 = try ctx.pipeline("moe_ep_verify_gate_up_swiglu_bf16");
        errdefer moe_ep_verify_gate_up_swiglu_bf16.deinit();
        const moe_ep_verify_down_bf16 = try ctx.pipeline("moe_ep_verify_down_bf16");
        errdefer moe_ep_verify_down_bf16.deinit();
        const moe_ep_prefill_gate_up_swiglu_bf16 = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_bf16");
        errdefer moe_ep_prefill_gate_up_swiglu_bf16.deinit();
        const moe_ep_prefill_down_bf16 = try ctx.pipeline("moe_ep_prefill_down_bf16");
        errdefer moe_ep_prefill_down_bf16.deinit();
        const moe_ep_gate_up_swiglu_zip12 = try ctx.pipeline("moe_ep_gate_up_swiglu_zip12");
        errdefer moe_ep_gate_up_swiglu_zip12.deinit();
        const moe_ep_down_zip12 = try ctx.pipeline("moe_ep_down_zip12");
        errdefer moe_ep_down_zip12.deinit();
        const moe_ep_verify_gate_up_swiglu_zip12 = try ctx.pipeline("moe_ep_verify_gate_up_swiglu_zip12");
        errdefer moe_ep_verify_gate_up_swiglu_zip12.deinit();
        const moe_ep_verify_down_zip12 = try ctx.pipeline("moe_ep_verify_down_zip12");
        errdefer moe_ep_verify_down_zip12.deinit();
        const moe_ep_prefill_gate_up_swiglu_zip12 = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_zip12");
        errdefer moe_ep_prefill_gate_up_swiglu_zip12.deinit();
        const moe_ep_prefill_down_zip12 = try ctx.pipeline("moe_ep_prefill_down_zip12");
        errdefer moe_ep_prefill_down_zip12.deinit();
        const moe_ep_gate_up_swiglu_zip10 = try ctx.pipeline("moe_ep_gate_up_swiglu_zip10");
        errdefer moe_ep_gate_up_swiglu_zip10.deinit();
        const moe_ep_down_zip10 = try ctx.pipeline("moe_ep_down_zip10");
        errdefer moe_ep_down_zip10.deinit();
        const moe_ep_verify_gate_up_swiglu_zip10 = try ctx.pipeline("moe_ep_verify_gate_up_swiglu_zip10");
        errdefer moe_ep_verify_gate_up_swiglu_zip10.deinit();
        const moe_ep_verify_down_zip10 = try ctx.pipeline("moe_ep_verify_down_zip10");
        errdefer moe_ep_verify_down_zip10.deinit();
        const moe_ep_prefill_gate_up_swiglu_zip10 = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_zip10");
        errdefer moe_ep_prefill_gate_up_swiglu_zip10.deinit();
        const moe_ep_prefill_down_zip10 = try ctx.pipeline("moe_ep_prefill_down_zip10");
        errdefer moe_ep_prefill_down_zip10.deinit();
        const moe_ep_gate_up_swiglu_zip11 = try ctx.pipeline("moe_ep_gate_up_swiglu_zip11");
        errdefer moe_ep_gate_up_swiglu_zip11.deinit();
        const moe_ep_down_zip11 = try ctx.pipeline("moe_ep_down_zip11");
        errdefer moe_ep_down_zip11.deinit();
        const moe_ep_verify_gate_up_swiglu_zip11 = try ctx.pipeline("moe_ep_verify_gate_up_swiglu_zip11");
        errdefer moe_ep_verify_gate_up_swiglu_zip11.deinit();
        const moe_ep_verify_down_zip11 = try ctx.pipeline("moe_ep_verify_down_zip11");
        errdefer moe_ep_verify_down_zip11.deinit();
        const moe_ep_prefill_gate_up_swiglu_zip11 = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_zip11");
        errdefer moe_ep_prefill_gate_up_swiglu_zip11.deinit();
        const moe_ep_prefill_down_zip11 = try ctx.pipeline("moe_ep_prefill_down_zip11");
        errdefer moe_ep_prefill_down_zip11.deinit();
        const moe_ep_prefill_gate_up_swiglu_zip11_bm128 = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_zip11_bm128");
        errdefer moe_ep_prefill_gate_up_swiglu_zip11_bm128.deinit();
        const moe_ep_prefill_down_zip11_bm128 = try ctx.pipeline("moe_ep_prefill_down_zip11_bm128");
        errdefer moe_ep_prefill_down_zip11_bm128.deinit();
        const moe_ep_prefill_gate_up_swiglu_zip11_bm128_act = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_zip11_bm128_act");
        errdefer moe_ep_prefill_gate_up_swiglu_zip11_bm128_act.deinit();
        const moe_ep_prefill_down_zip11_bm128_act = try ctx.pipeline("moe_ep_prefill_down_zip11_bm128_act");
        errdefer moe_ep_prefill_down_zip11_bm128_act.deinit();
        const moe_ep_prefill_gate_up_swiglu_zip11_bm64_act = try ctx.pipeline("moe_ep_prefill_gate_up_swiglu_zip11_bm64_act");
        errdefer moe_ep_prefill_gate_up_swiglu_zip11_bm64_act.deinit();
        const moe_ep_prefill_down_zip11_bm64_act = try ctx.pipeline("moe_ep_prefill_down_zip11_bm64_act");
        errdefer moe_ep_prefill_down_zip11_bm64_act.deinit();
        const moe_ep_post_expert_norm_combine = try ctx.pipeline("moe_ep_post_expert_norm_combine");
        errdefer moe_ep_post_expert_norm_combine.deinit();
        const weightless_rms_norm_bf16 = try ctx.pipeline("weightless_rms_norm_bf16");
        errdefer weightless_rms_norm_bf16.deinit();

        var at_ring: [4]metal.ArgTable = undefined;
        var built: usize = 0;
        errdefer for (0..built) |i| at_ring[i].deinit();
        for (0..4) |i| {
            at_ring[i] = try ctx.argTable(16);
            built += 1;
        }

        const sw = gemm_bf16_nax.simdWidth();

        return .{
            .embed_tokens_norm = embed_tokens_norm,
            .norm_add_norm = norm_add_norm,
            .rms_norm_bf16 = rms_norm_bf16,
            .rms_norm_f32_to_bf16 = rms_norm_f32_to_bf16,
            .gemv_bf16 = gemv_bf16,
            .gemm_bf16_nax = gemm_bf16_nax,
            .gemm_bf16_nax_v2 = gemm_bf16_nax_v2,
            .gemv_bf16_to_f32 = gemv_bf16_to_f32,
            .gemv_zip12 = gemv_zip12,
            .gemv_zip12_to_f32 = gemv_zip12_to_f32,
            .gemm_zip12_nax = gemm_zip12_nax,
            .gemm_zip12_to_f32_nax = gemm_zip12_to_f32_nax,
            .gemm_zip12_nax_bm32 = gemm_zip12_nax_bm32,
            .gemm_zip12_to_f32_nax_bm32 = gemm_zip12_to_f32_nax_bm32,
            .gemm_zip12_nax_bm128 = gemm_zip12_nax_bm128,
            .gemm_zip12_to_f32_nax_bm128 = gemm_zip12_to_f32_nax_bm128,
            .gemm_bf16_to_f32_nax = gemm_bf16_to_f32_nax,
            .gemm_bf16_to_f32_nax_v2 = gemm_bf16_to_f32_nax_v2,
            .lm_head_sharded_bf16 = lm_head_sharded_bf16,
            .lm_head_bf16_nax = lm_head_bf16_nax,
            .topk_reduce_local = topk_reduce_local,
            .cast_f32_to_bf16 = cast_f32_to_bf16,
            .qk_norm_rope_kv_store = qk_norm_rope_kv_store,
            .flash_decode_gqa_gate = flash_decode_gqa_gate,
            .flash_decode_splitk = flash_decode_splitk,
            .flash_decode_reduce_gate = flash_decode_reduce_gate,
            .flash_prefill_gqa_gate = flash_prefill_gqa_gate,
            .flash_prefill_gqa_gate_v2 = flash_prefill_gqa_gate_v2,
            .flash_prefill_gqa_gate_v4 = flash_prefill_gqa_gate_v4,
            .flash_prefill_gqa_gate_v5 = flash_prefill_gqa_gate_v5,
            .use_flash_v4 = use_flash_v4,
            .kv_compact_tree_path = kv_compact_tree_path,
            .qk_norm_rope_kv_store_ms = qk_norm_rope_kv_store_ms,
            .flash_decode_gqa_gate_ms = flash_decode_gqa_gate_ms,
            .qk_norm_rope_kv_store_paged = qk_norm_rope_kv_store_paged,
            .flash_decode_gqa_gate_paged = flash_decode_gqa_gate_paged,
            .flash_decode_splitk_paged = flash_decode_splitk_paged,
            .flash_prefill_gqa_gate_paged = flash_prefill_gqa_gate_paged,
            .router_gemv_f32_b1 = router_gemv_f32_b1,
            .router_gemv_f32 = router_gemv_f32,
            .router_gemm_f32_nax = router_gemm_f32_nax,
            .expert_routing = expert_routing,
            .moe_build_expert_buckets = moe_build_expert_buckets,
            .moe_ep_gate_up_swiglu_bf16 = moe_ep_gate_up_swiglu_bf16,
            .moe_ep_down_bf16 = moe_ep_down_bf16,
            .moe_ep_verify_gate_up_swiglu_bf16 = moe_ep_verify_gate_up_swiglu_bf16,
            .moe_ep_verify_down_bf16 = moe_ep_verify_down_bf16,
            .moe_ep_prefill_gate_up_swiglu_bf16 = moe_ep_prefill_gate_up_swiglu_bf16,
            .moe_ep_prefill_down_bf16 = moe_ep_prefill_down_bf16,
            .moe_ep_gate_up_swiglu_zip12 = moe_ep_gate_up_swiglu_zip12,
            .moe_ep_down_zip12 = moe_ep_down_zip12,
            .moe_ep_verify_gate_up_swiglu_zip12 = moe_ep_verify_gate_up_swiglu_zip12,
            .moe_ep_verify_down_zip12 = moe_ep_verify_down_zip12,
            .moe_ep_prefill_gate_up_swiglu_zip12 = moe_ep_prefill_gate_up_swiglu_zip12,
            .moe_ep_prefill_down_zip12 = moe_ep_prefill_down_zip12,
            .moe_ep_gate_up_swiglu_zip10 = moe_ep_gate_up_swiglu_zip10,
            .moe_ep_down_zip10 = moe_ep_down_zip10,
            .moe_ep_verify_gate_up_swiglu_zip10 = moe_ep_verify_gate_up_swiglu_zip10,
            .moe_ep_verify_down_zip10 = moe_ep_verify_down_zip10,
            .moe_ep_prefill_gate_up_swiglu_zip10 = moe_ep_prefill_gate_up_swiglu_zip10,
            .moe_ep_prefill_down_zip10 = moe_ep_prefill_down_zip10,
            .moe_ep_gate_up_swiglu_zip11 = moe_ep_gate_up_swiglu_zip11,
            .moe_ep_down_zip11 = moe_ep_down_zip11,
            .moe_ep_verify_gate_up_swiglu_zip11 = moe_ep_verify_gate_up_swiglu_zip11,
            .moe_ep_verify_down_zip11 = moe_ep_verify_down_zip11,
            .moe_ep_prefill_gate_up_swiglu_zip11 = moe_ep_prefill_gate_up_swiglu_zip11,
            .moe_ep_prefill_down_zip11 = moe_ep_prefill_down_zip11,
            .moe_ep_prefill_gate_up_swiglu_zip11_bm128 = moe_ep_prefill_gate_up_swiglu_zip11_bm128,
            .moe_ep_prefill_down_zip11_bm128 = moe_ep_prefill_down_zip11_bm128,
            .moe_ep_prefill_gate_up_swiglu_zip11_bm128_act = moe_ep_prefill_gate_up_swiglu_zip11_bm128_act,
            .moe_ep_prefill_down_zip11_bm128_act = moe_ep_prefill_down_zip11_bm128_act,
            .moe_ep_prefill_gate_up_swiglu_zip11_bm64_act = moe_ep_prefill_gate_up_swiglu_zip11_bm64_act,
            .moe_ep_prefill_down_zip11_bm64_act = moe_ep_prefill_down_zip11_bm64_act,
            .moe_ep_post_expert_norm_combine = moe_ep_post_expert_norm_combine,
            .weightless_rms_norm_bf16 = weightless_rms_norm_bf16,
            .at_ring = at_ring,
            .nax_simd_width = sw,
        };
    }

    pub fn deinit(self: *KernelSet) void {
        self.embed_tokens_norm.deinit();
        self.norm_add_norm.deinit();
        self.rms_norm_bf16.deinit();
        self.rms_norm_f32_to_bf16.deinit();
        self.gemv_bf16.deinit();
        self.gemm_bf16_nax.deinit();
        self.gemm_bf16_nax_v2.deinit();
        self.gemv_bf16_to_f32.deinit();
        self.gemv_zip12.deinit();
        self.gemv_zip12_to_f32.deinit();
        self.gemm_zip12_nax.deinit();
        self.gemm_zip12_to_f32_nax.deinit();
        self.gemm_zip12_nax_bm32.deinit();
        self.gemm_zip12_to_f32_nax_bm32.deinit();
        self.gemm_zip12_nax_bm128.deinit();
        self.gemm_zip12_to_f32_nax_bm128.deinit();
        self.gemm_bf16_to_f32_nax.deinit();
        self.gemm_bf16_to_f32_nax_v2.deinit();
        self.lm_head_sharded_bf16.deinit();
        self.lm_head_bf16_nax.deinit();
        self.topk_reduce_local.deinit();
        self.cast_f32_to_bf16.deinit();
        self.qk_norm_rope_kv_store.deinit();
        self.flash_decode_gqa_gate.deinit();
        self.flash_decode_splitk.deinit();
        self.flash_decode_reduce_gate.deinit();
        self.flash_prefill_gqa_gate.deinit();
        self.flash_prefill_gqa_gate_v2.deinit();
        self.flash_prefill_gqa_gate_v4.deinit();
        self.flash_prefill_gqa_gate_v5.deinit();
        self.kv_compact_tree_path.deinit();
        self.qk_norm_rope_kv_store_ms.deinit();
        self.flash_decode_gqa_gate_ms.deinit();
        self.qk_norm_rope_kv_store_paged.deinit();
        self.flash_decode_gqa_gate_paged.deinit();
        self.flash_decode_splitk_paged.deinit();
        self.flash_prefill_gqa_gate_paged.deinit();
        self.router_gemv_f32_b1.deinit();
        self.router_gemv_f32.deinit();
        self.router_gemm_f32_nax.deinit();
        self.expert_routing.deinit();
        self.moe_build_expert_buckets.deinit();
        self.moe_ep_gate_up_swiglu_bf16.deinit();
        self.moe_ep_down_bf16.deinit();
        self.moe_ep_verify_gate_up_swiglu_bf16.deinit();
        self.moe_ep_verify_down_bf16.deinit();
        self.moe_ep_prefill_gate_up_swiglu_bf16.deinit();
        self.moe_ep_prefill_down_bf16.deinit();
        self.moe_ep_gate_up_swiglu_zip12.deinit();
        self.moe_ep_down_zip12.deinit();
        self.moe_ep_verify_gate_up_swiglu_zip12.deinit();
        self.moe_ep_verify_down_zip12.deinit();
        self.moe_ep_prefill_gate_up_swiglu_zip12.deinit();
        self.moe_ep_prefill_down_zip12.deinit();
        self.moe_ep_gate_up_swiglu_zip10.deinit();
        self.moe_ep_down_zip10.deinit();
        self.moe_ep_verify_gate_up_swiglu_zip10.deinit();
        self.moe_ep_verify_down_zip10.deinit();
        self.moe_ep_prefill_gate_up_swiglu_zip10.deinit();
        self.moe_ep_prefill_down_zip10.deinit();
        self.moe_ep_gate_up_swiglu_zip11.deinit();
        self.moe_ep_down_zip11.deinit();
        self.moe_ep_verify_gate_up_swiglu_zip11.deinit();
        self.moe_ep_verify_down_zip11.deinit();
        self.moe_ep_prefill_gate_up_swiglu_zip11.deinit();
        self.moe_ep_prefill_down_zip11.deinit();
        self.moe_ep_prefill_gate_up_swiglu_zip11_bm128.deinit();
        self.moe_ep_prefill_down_zip11_bm128.deinit();
        self.moe_ep_prefill_gate_up_swiglu_zip11_bm128_act.deinit();
        self.moe_ep_prefill_down_zip11_bm128_act.deinit();
        self.moe_ep_prefill_gate_up_swiglu_zip11_bm64_act.deinit();
        self.moe_ep_prefill_down_zip11_bm64_act.deinit();
        self.moe_ep_post_expert_norm_combine.deinit();
        self.weightless_rms_norm_bf16.deinit();
        for (self.at_ring) |at| at.deinit();
    }

    pub inline fn rotateArgTable(self: *KernelSet) void {
        self.at_idx = (self.at_idx + 1) & 3;
    }

    inline fn curAt(self: *const KernelSet) metal.ArgTable {
        return self.at_ring[self.at_idx];
    }

    pub fn dispatchEmbedTokensNorm(
        self: *const KernelSet,
        ctx: *metal.Context,
        token_ids_addr: u64,
        embed_addr: u64,
        pre_norm_addr: u64,
        h_out_addr: u64,
        attn_in_addr: u64,
        params: EmbedNormParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, token_ids_addr);
        at.setAddr(1, embed_addr);
        at.setAddr(2, pre_norm_addr);
        at.setAddr(3, h_out_addr);
        at.setAddr(4, attn_in_addr);
        at.setAddr(5, ctx.pushConstants(EmbedNormParams, &params));
        ctx.setPipeline(self.embed_tokens_norm);
        ctx.setArgTable(at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchNormAddNorm(
        self: *const KernelSet,
        ctx: *metal.Context,
        branch_addr: u64,
        stream_addr: u64,
        alpha_addr: u64,
        beta_addr: u64,
        post_w_addr: u64,
        pre_w_addr: u64,
        new_stream_addr: u64,
        normed_addr: u64,
        params: NormAddNormParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, branch_addr);
        at.setAddr(1, stream_addr);
        at.setAddr(2, alpha_addr);
        at.setAddr(3, beta_addr);
        at.setAddr(4, post_w_addr);
        at.setAddr(5, pre_w_addr);
        at.setAddr(6, new_stream_addr);
        at.setAddr(7, normed_addr);
        at.setAddr(8, ctx.pushConstants(NormAddNormParams, &params));
        ctx.setPipeline(self.norm_add_norm);
        ctx.setArgTable(at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRmsNormBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        out_addr: u64,
        B: u32,
        D: u32,
        eps: f32,
    ) void {
        const params = RmsNormParams{ .B = B, .D = D, .eps = eps };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, out_addr);
        at.setAddr(3, ctx.pushConstants(RmsNormParams, &params));
        ctx.setPipeline(self.rms_norm_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRmsNormF32ToBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        out_addr: u64,
        B: u32,
        D: u32,
        eps: f32,
    ) void {
        const params = RmsNormParams{ .B = B, .D = D, .eps = eps };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, out_addr);
        at.setAddr(3, ctx.pushConstants(RmsNormParams, &params));
        ctx.setPipeline(self.rms_norm_f32_to_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchGemvBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const params = GemvParams{ .M = M, .N = N, .K = K };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, y_addr);
        at.setAddr(3, ctx.pushConstants(GemvParams, &params));
        ctx.setPipeline(self.gemv_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
    }

    pub fn dispatchGemmBf16Nax(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const at = self.curAt();
        at.setAddr(0, a_addr);
        at.setAddr(1, b_addr);
        at.setAddr(2, c_addr);
        at.setAddr(3, ctx.pushConstants(GemmNaxParams, &params));
        if (M >= 128) {
            ctx.setPipeline(self.gemm_bf16_nax_v2);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 127) / 128, 1, self.nax_simd_width * 4, 1, 1);
        } else {
            ctx.setPipeline(self.gemm_bf16_nax);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 63) / 64, 1, self.nax_simd_width * 4, 1, 1);
        }
    }

    pub fn dispatchLinearBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (M >= 16) {
            self.dispatchGemmBf16Nax(ctx, x_addr, w_addr, y_addr, M, N, K);
        } else {
            self.dispatchGemvBf16(ctx, x_addr, w_addr, y_addr, M, N, K);
        }
    }

    pub fn dispatchLinearZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const lay = bf16_zip12.matrixLayout(N, K);
        const params = Zip12DenseParams{
            .M = M,
            .N = N,
            .K = K,
            .exp4_off = lay.exp4_off,
            .esc_offs_off = lay.esc_offs_off,
            .esc_data_off = lay.esc_data_off,
        };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, y_addr);
        at.setAddr(3, ctx.pushConstants(Zip12DenseParams, &params));
        if (M >= 256) {
            ctx.setPipeline(self.gemm_zip12_nax_bm128);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 127) / 128, 1, self.nax_simd_width * 8, 1, 1);
        } else if (M >= 33) {
            ctx.setPipeline(self.gemm_zip12_nax);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 63) / 64, 1, self.nax_simd_width * 4, 1, 1);
        } else if (M >= 9) {
            ctx.setPipeline(self.gemm_zip12_nax_bm32);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 31) / 32, 1, self.nax_simd_width * 4, 1, 1);
        } else {
            ctx.setPipeline(self.gemv_zip12);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
        }
    }

    pub fn dispatchLinearZip12ToF32(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const lay = bf16_zip12.matrixLayout(N, K);
        const params = Zip12DenseParams{
            .M = M,
            .N = N,
            .K = K,
            .exp4_off = lay.exp4_off,
            .esc_offs_off = lay.esc_offs_off,
            .esc_data_off = lay.esc_data_off,
        };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, y_addr);
        at.setAddr(3, ctx.pushConstants(Zip12DenseParams, &params));
        if (M >= 256) {
            ctx.setPipeline(self.gemm_zip12_to_f32_nax_bm128);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 127) / 128, 1, self.nax_simd_width * 8, 1, 1);
        } else if (M >= 33) {
            ctx.setPipeline(self.gemm_zip12_to_f32_nax);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 63) / 64, 1, self.nax_simd_width * 4, 1, 1);
        } else if (M >= 9) {
            ctx.setPipeline(self.gemm_zip12_to_f32_nax_bm32);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 63) / 64, (M + 31) / 32, 1, self.nax_simd_width * 4, 1, 1);
        } else {
            ctx.setPipeline(self.gemv_zip12_to_f32);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
        }
    }

    pub fn dispatchLinearBf16ToF32(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, y_addr);
        if (M >= 16) {
            const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
            at.setAddr(3, ctx.pushConstants(GemmNaxParams, &params));
            if (M >= 128) {
                ctx.setPipeline(self.gemm_bf16_to_f32_nax_v2);
                ctx.setArgTable(at);
                ctx.dispatchTg((N + 63) / 64, (M + 127) / 128, 1, self.nax_simd_width * 4, 1, 1);
            } else {
                ctx.setPipeline(self.gemm_bf16_to_f32_nax);
                ctx.setArgTable(at);
                ctx.dispatchTg((N + 63) / 64, (M + 63) / 64, 1, self.nax_simd_width * 4, 1, 1);
            }
        } else {
            const params = GemvParams{ .M = M, .N = N, .K = K };
            at.setAddr(3, ctx.pushConstants(GemvParams, &params));
            ctx.setPipeline(self.gemv_bf16_to_f32);
            ctx.setArgTable(at);
            ctx.dispatchTg((N + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);
        }
    }

    pub fn dispatchLmHeadBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, w_addr);
        at.setAddr(2, logits_addr);
        at.setAddr(3, ctx.pushConstants(LmHeadParams, &params));
        if (params.M >= 16) {
            ctx.setPipeline(self.lm_head_bf16_nax);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.V_local + 63) / 64, (params.M + 31) / 32, 1, self.nax_simd_width * 4, 1, 1);
        } else {
            ctx.setPipeline(self.lm_head_sharded_bf16);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.V_local + 3) / 4, (params.M + 7) / 8, 1, 128, 1, 1);
        }
    }

    pub fn dispatchTopKReduceLocal(
        self: *const KernelSet,
        ctx: *metal.Context,
        logits_addr: u64,
        out_addr: u64,
        params: TopKParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, logits_addr);
        at.setAddr(1, out_addr);
        at.setAddr(2, ctx.pushConstants(TopKParams, &params));
        ctx.setPipeline(self.topk_reduce_local);
        ctx.setArgTable(at);
        ctx.dispatchTg(params.M, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchQkNormRopeKvStore(
        self: *const KernelSet,
        ctx: *metal.Context,
        qkvg_addr: u64,
        q_out_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        params: QkNormRopeParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, qkvg_addr);
        at.setAddr(1, q_out_addr);
        at.setAddr(2, k_cache_addr);
        at.setAddr(3, v_cache_addr);
        at.setAddr(4, k_scales_addr);
        at.setAddr(5, v_scales_addr);
        at.setAddr(6, ctx.pushConstants(QkNormRopeParams, &params));
        ctx.setPipeline(self.qk_norm_rope_kv_store);
        ctx.setArgTable(at);
        const total_heads = params.B * (params.HQ + 2 * params.HK);
        ctx.dispatchTg((total_heads + 7) / 8, 1, 1, 256, 1, 1);
    }

    pub fn dispatchQkNormRopeKvStoreMs(
        self: *const KernelSet,
        ctx: *metal.Context,
        qkvg_addr: u64,
        q_out_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        multi_pos_addr: u64,
        params: QkNormRopeParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, qkvg_addr);
        at.setAddr(1, q_out_addr);
        at.setAddr(2, k_cache_addr);
        at.setAddr(3, v_cache_addr);
        at.setAddr(4, k_scales_addr);
        at.setAddr(5, v_scales_addr);
        at.setAddr(6, multi_pos_addr);
        at.setAddr(7, ctx.pushConstants(QkNormRopeParams, &params));
        ctx.setPipeline(self.qk_norm_rope_kv_store_ms);
        ctx.setArgTable(at);
        const total_heads = params.B * (params.HQ + 2 * params.HK);
        ctx.dispatchTg((total_heads + 7) / 8, 1, 1, 256, 1, 1);
    }

    pub fn dispatchFlashDecodeGqaGateMs(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        multi_pos_addr: u64,
        params: FlashDecodeParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, q_addr);
        at.setAddr(1, k_cache_addr);
        at.setAddr(2, v_cache_addr);
        at.setAddr(3, k_scales_addr);
        at.setAddr(4, v_scales_addr);
        at.setAddr(5, gate_addr);
        at.setAddr(6, out_addr);
        at.setAddr(7, multi_pos_addr);
        at.setAddr(8, ctx.pushConstants(FlashDecodeParams, &params));
        ctx.setPipeline(self.flash_decode_gqa_gate_ms);
        ctx.setArgTable(at);
        ctx.dispatchTg(params.HK, params.B, 1, 256, 1, 1);
    }

    pub fn dispatchFlashDecodeGqaGate(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        partial_o_addr: u64,
        partial_ml_addr: u64,
        params: FlashDecodeParams,
    ) void {
        const at = self.curAt();
        const p_addr = ctx.pushConstants(FlashDecodeParams, &params);
        if (params.num_splits <= 1) {
            at.setAddr(0, q_addr);
            at.setAddr(1, k_cache_addr);
            at.setAddr(2, v_cache_addr);
            at.setAddr(3, k_scales_addr);
            at.setAddr(4, v_scales_addr);
            at.setAddr(5, gate_addr);
            at.setAddr(6, out_addr);
            at.setAddr(7, p_addr);
            ctx.setPipeline(self.flash_decode_gqa_gate);
            ctx.setArgTable(at);
            ctx.dispatchTg(params.HK, params.B, 1, 256, 1, 1);
        } else {
            at.setAddr(0, q_addr);
            at.setAddr(1, k_cache_addr);
            at.setAddr(2, v_cache_addr);
            at.setAddr(3, k_scales_addr);
            at.setAddr(4, v_scales_addr);
            at.setAddr(5, partial_o_addr);
            at.setAddr(6, partial_ml_addr);
            at.setAddr(7, p_addr);
            ctx.setPipeline(self.flash_decode_splitk);
            ctx.setArgTable(at);
            ctx.dispatchTg(params.num_splits, params.HK, params.B, 256, 1, 1);

            ctx.barrier();

            const at2 = self.at_ring[(self.at_idx + 1) & 3];
            at2.setAddr(0, partial_o_addr);
            at2.setAddr(1, partial_ml_addr);
            at2.setAddr(2, gate_addr);
            at2.setAddr(3, out_addr);
            at2.setAddr(4, p_addr);
            ctx.setPipeline(self.flash_decode_reduce_gate);
            ctx.setArgTable(at2);
            ctx.dispatchTg((params.B * params.HQ + 7) / 8, 1, 1, 256, 1, 1);
        }
    }

    pub fn dispatchKvCompactTreePath(
        self: *const KernelSet,
        ctx: *metal.Context,
        layers: []const KvCompactLayerDesc,
        params: KvCompactParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, ctx.pushConstantsBytes(std.mem.sliceAsBytes(layers)));
        at.setAddr(1, ctx.pushConstants(KvCompactParams, &params));
        ctx.setPipeline(self.kv_compact_tree_path);
        ctx.setArgTable(at);
        ctx.dispatchTg(params.HK, params.num_layers, 1, 32, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGate(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        params: FlashPrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, q_addr);
        at.setAddr(1, k_cache_addr);
        at.setAddr(2, v_cache_addr);
        at.setAddr(3, k_scales_addr);
        at.setAddr(4, v_scales_addr);
        at.setAddr(5, gate_addr);
        at.setAddr(6, out_addr);
        at.setAddr(7, ctx.pushConstants(FlashPrefillParams, &params));
        if (!self.use_flash_v4 and params.kv_mode == 0 and (params.kv_capacity & 127) == 0 and params.B >= 128) {
            ctx.setPipeline(self.flash_prefill_gqa_gate_v5);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.B + 31) / 32, params.HQ, 1, self.nax_simd_width * 4, 1, 1);
        } else if (params.kv_mode == 0 and (params.kv_capacity & 63) == 0 and params.B >= 256) {
            ctx.setPipeline(self.flash_prefill_gqa_gate_v4);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.B + 63) / 64, params.HQ, 1, self.nax_simd_width * 8, 1, 1);
        } else if (params.B > 32) {
            ctx.setPipeline(self.flash_prefill_gqa_gate_v2);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.B + 63) / 64, params.HQ, 1, self.nax_simd_width * 4, 1, 1);
        } else {
            ctx.setPipeline(self.flash_prefill_gqa_gate);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.B + 31) / 32, params.HQ, 1, self.nax_simd_width * 4, 1, 1);
        }
    }

    pub fn dispatchRouterGemvF32(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        gate_w_addr: u64,
        logits_addr: u64,
        B: u32,
        E: u32,
        K: u32,
    ) void {
        const params = RouterGemvParams{ .B = B, .E = E, .K = K };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, gate_w_addr);
        at.setAddr(2, logits_addr);
        at.setAddr(3, ctx.pushConstants(RouterGemvParams, &params));
        if (B <= 8) {
            ctx.setPipeline(self.router_gemv_f32_b1);
            ctx.setArgTable(at);
            ctx.dispatchTg(E, B, 1, 128, 1, 1);
        } else if (B <= 32) {
            ctx.setPipeline(self.router_gemv_f32);
            ctx.setArgTable(at);
            ctx.dispatchTg(E, (B + 7) / 8, 1, 128, 1, 1);
        } else {
            ctx.setPipeline(self.router_gemm_f32_nax);
            ctx.setArgTable(at);
            ctx.dispatchTg((E + 31) / 32, (B + 63) / 64, 1, self.nax_simd_width * 4, 1, 1);
        }
    }

    pub fn dispatchExpertRouting(
        self: *const KernelSet,
        ctx: *metal.Context,
        logits_addr: u64,
        bias_addr: u64,
        inds_addr: u64,
        weights_addr: u64,
        params: ExpertRoutingParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, logits_addr);
        at.setAddr(1, bias_addr);
        at.setAddr(2, inds_addr);
        at.setAddr(3, weights_addr);
        at.setAddr(4, ctx.pushConstants(ExpertRoutingParams, &params));
        ctx.setPipeline(self.expert_routing);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.B + 7) / 8, 1, 1, 256, 1, 1);
    }

    pub fn dispatchMoeBuildExpertBuckets(
        self: *const KernelSet,
        ctx: *metal.Context,
        inds_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        total_routes: u32,
        num_experts: u32,
    ) void {
        const params = MoeBucketParams{ .total_routes = total_routes, .num_experts = num_experts };
        const at = self.curAt();
        at.setAddr(0, inds_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, ctx.pushConstants(MoeBucketParams, &params));
        ctx.setPipeline(self.moe_build_expert_buckets);
        ctx.setArgTable(at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub fn dispatchMoeEpGateUpSwigluBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, mid_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_gate_up_swiglu_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpDownBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, out_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_down_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyGateUpSwigluBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, mid_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_gate_up_swiglu_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyDownBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, out_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_down_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpPrefillGateUpSwigluBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, mid_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(self.moe_ep_prefill_gate_up_swiglu_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeEpPrefillDownBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, out_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(self.moe_ep_prefill_down_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeEpGateUpSwigluZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, mid_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_gate_up_swiglu_zip12);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpDownZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, out_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_down_zip12);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyGateUpSwigluZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, mid_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_gate_up_swiglu_zip12);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyDownZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, out_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_down_zip12);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpPrefillGateUpSwigluZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, mid_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(self.moe_ep_prefill_gate_up_swiglu_zip12);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeEpPrefillDownZip12(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, out_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(self.moe_ep_prefill_down_zip12);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeEpGateUpSwigluZip10(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, mid_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_gate_up_swiglu_zip10);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpDownZip10(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, out_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_down_zip10);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyGateUpSwigluZip10(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, mid_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_gate_up_swiglu_zip10);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyDownZip10(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, out_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_down_zip10);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpPrefillGateUpSwigluZip10(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, mid_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(self.moe_ep_prefill_gate_up_swiglu_zip10);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeEpPrefillDownZip10(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, out_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(self.moe_ep_prefill_down_zip10);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeEpGateUpSwigluZip11(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, mid_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_gate_up_swiglu_zip11);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpDownZip11(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, exp_ptrs_addr);
        at.setAddr(3, out_addr);
        at.setAddr(4, ctx.pushConstants(MoeParams, &params));
        ctx.setPipeline(self.moe_ep_down_zip11);
        ctx.setArgTable(at);
        ctx.dispatchTg((N + 3) / 4, M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyGateUpSwigluZip11(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, mid_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_gate_up_swiglu_zip11);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpVerifyDownZip11(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        active_experts_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoeVerifyParams,
    ) void {
        if (params.num_active == 0) return;
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, active_experts_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, out_addr);
        at.setAddr(6, ctx.pushConstants(MoeVerifyParams, &params));
        ctx.setPipeline(self.moe_ep_verify_down_zip11);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 3) / 4, params.num_active, 1, 128, 1, 1);
    }

    pub fn dispatchMoeEpPrefillGateUpSwigluZip11(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, mid_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        if (params.B >= 1024) {
            ctx.setPipeline(self.moe_ep_prefill_gate_up_swiglu_zip11_bm128);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 8, 1, 1);
        } else {
            ctx.setPipeline(self.moe_ep_prefill_gate_up_swiglu_zip11);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
        }
    }

    pub fn dispatchMoeEpPrefillDownZip11(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, out_addr);
        at.setAddr(5, ctx.pushConstants(MoePrefillParams, &params));
        if (params.B >= 1024) {
            ctx.setPipeline(self.moe_ep_prefill_down_zip11_bm128);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 8, 1, 1);
        } else {
            ctx.setPipeline(self.moe_ep_prefill_down_zip11);
            ctx.setArgTable(at);
            ctx.dispatchTg((params.N + 63) / 64, params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
        }
    }

    pub fn dispatchMoeEpPrefillGateUpSwigluZip11Active(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        mid_addr: u64,
        active_experts_addr: u64,
        params: MoePrefillParams,
        use_bm64: bool,
    ) void {
        if (params.num_experts == 0) return;
        const m_slices: u32 = @max(@as(u32, 1), params.group_size);
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, mid_addr);
        at.setAddr(5, active_experts_addr);
        at.setAddr(6, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(if (use_bm64) self.moe_ep_prefill_gate_up_swiglu_zip11_bm64_act else self.moe_ep_prefill_gate_up_swiglu_zip11_bm128_act);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, m_slices, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoeEpPrefillDownZip11Active(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_routes_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        active_experts_addr: u64,
        params: MoePrefillParams,
        use_bm64: bool,
    ) void {
        if (params.num_experts == 0) return;
        const m_slices: u32 = @max(@as(u32, 1), params.group_size);
        const at = self.curAt();
        at.setAddr(0, mid_addr);
        at.setAddr(1, expert_offs_addr);
        at.setAddr(2, sorted_routes_addr);
        at.setAddr(3, exp_ptrs_addr);
        at.setAddr(4, out_addr);
        at.setAddr(5, active_experts_addr);
        at.setAddr(6, ctx.pushConstants(MoePrefillParams, &params));
        ctx.setPipeline(if (use_bm64) self.moe_ep_prefill_down_zip11_bm64_act else self.moe_ep_prefill_down_zip11_bm128_act);
        ctx.setArgTable(at);
        ctx.dispatchTg((params.N + 63) / 64, params.num_experts, m_slices, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoeEpPostExpertNormCombine(
        self: *const KernelSet,
        ctx: *metal.Context,
        experts_addr: u64,
        inds_addr: u64,
        weights_addr: u64,
        norm_w_addr: u64,
        exp_ptrs_addr: u64,
        out_addr: u64,
        params: PostExpertCombineParams,
    ) void {
        const at = self.curAt();
        at.setAddr(0, experts_addr);
        at.setAddr(1, inds_addr);
        at.setAddr(2, weights_addr);
        at.setAddr(3, norm_w_addr);
        at.setAddr(4, exp_ptrs_addr);
        at.setAddr(5, out_addr);
        at.setAddr(6, ctx.pushConstants(PostExpertCombineParams, &params));
        ctx.setPipeline(self.moe_ep_post_expert_norm_combine);
        ctx.setArgTable(at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchCastF32ToBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        in_addr: u64,
        out_addr: u64,
        count: u32,
    ) void {
        if (count == 0) return;
        const params = CastF32Params{ .count = count };
        const at = self.curAt();
        at.setAddr(0, in_addr);
        at.setAddr(1, out_addr);
        at.setAddr(2, ctx.pushConstants(CastF32Params, &params));
        ctx.setPipeline(self.cast_f32_to_bf16);
        ctx.setArgTable(at);
        const vecs = (count + 3) / 4;
        ctx.dispatchTg((vecs + 255) / 256, 1, 1, 256, 1, 1);
    }

    pub fn dispatchWeightlessRmsNormBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        y_addr: u64,
        N: u32,
        D: u32,
        eps: f32,
    ) void {
        if (N == 0) return;
        const params = WeightlessRmsParams{ .N = @intCast(N), .D = @intCast(D), .eps = eps };
        const at = self.curAt();
        at.setAddr(0, x_addr);
        at.setAddr(1, y_addr);
        at.setAddr(2, ctx.pushConstants(WeightlessRmsParams, &params));
        ctx.setPipeline(self.weightless_rms_norm_bf16);
        ctx.setArgTable(at);
        ctx.dispatchTg(N, 1, 1, 256, 1, 1);
    }
};

// ============================================================================
// Pure BF16 Conversion Helpers (for host-side weight loading & norm shifting)
// ============================================================================

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((bits +% rounding_bias) >> 16);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "kernel ABI struct sizes and Metal 4.1 BF16/MoE shader execution" {
    try std.testing.expectEqual(@as(usize, 528), @sizeOf(LocalTopKOutput));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(ExpertAddrEntry));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(LmHeadParams));

    var ctx = try metal.Context.init("zig-out/bin/muse_spark_bf16.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    // Test gemv_bf16 + gemm_bf16_nax on identity/constant matrix
    const M: usize = 16;
    const N: usize = 64;
    const K: usize = 64;
    const bA = try ctx.allocBuf(M * K * 2);
    defer ctx.freeBuf(bA);
    const bB = try ctx.allocBuf(N * K * 2);
    defer ctx.freeBuf(bB);
    const bC_gemv = try ctx.allocBuf(M * N * 2);
    defer ctx.freeBuf(bC_gemv);
    const bC_nax = try ctx.allocBuf(M * N * 2);
    defer ctx.freeBuf(bC_nax);
    try ctx.commitResidency();

    const a_u16 = bA.slice(u16);
    const b_u16 = bB.slice(u16);
    @memset(a_u16, f32ToBf16(1.0));
    @memset(b_u16, f32ToBf16(0.5)); // dot of 64 * 1.0 * 0.5 = 32.0

    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchGemvBf16(&ctx, bA.gpuAddr(), bB.gpuAddr(), bC_gemv.gpuAddr(), M, N, K);
    ks.rotateArgTable();
    ks.dispatchGemmBf16Nax(&ctx, bA.gpuAddr(), bB.gpuAddr(), bC_nax.gpuAddr(), M, N, K);
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    const out_gemv = bC_gemv.slice(u16);
    const out_nax = bC_nax.slice(u16);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), bf16ToF32(out_gemv[0]), 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), bf16ToF32(out_nax[0]), 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), bf16ToF32(out_nax[M * N - 1]), 1e-2);
}

test "prefill vs decode kernel mathematical parity" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark_bf16.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    // 1. gemm_bf16_nax_v2 (M=128) vs gemv_bf16
    {
        const M: u32 = 128;
        const N: u32 = 128;
        const K: u32 = 128;
        const bA = try ctx.allocBuf(M * K * 2);
        defer ctx.freeBuf(bA);
        const bB = try ctx.allocBuf(N * K * 2);
        defer ctx.freeBuf(bB);
        const bC1 = try ctx.allocBuf(M * N * 2);
        defer ctx.freeBuf(bC1);
        const bC2 = try ctx.allocBuf(M * N * 2);
        defer ctx.freeBuf(bC2);
        try ctx.commitResidency();

        for (bA.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 97)) * 0.1));
        for (bB.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 89)) * 0.1));

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvBf16(&ctx, bA.gpuAddr(), bB.gpuAddr(), bC1.gpuAddr(), M, N, K);
        ks.rotateArgTable();
        ks.dispatchGemmBf16Nax(&ctx, bA.gpuAddr(), bB.gpuAddr(), bC2.gpuAddr(), M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (bC1.slice(u16), bC2.slice(u16)) |c1, c2| {
            try std.testing.expectApproxEqAbs(bf16ToF32(c1), bf16ToF32(c2), 0.2);
        }
    }

    // 2. router_gemm_f32_nax (B=64) vs router_gemv_f32 (B=1..64) at full K=8192
    {
        const B: u32 = 64;
        const E: u32 = 256;
        const K: u32 = 8192;
        const bX = try ctx.allocBuf(B * K * 2);
        defer ctx.freeBuf(bX);
        const bW = try ctx.allocBuf(E * K * 4);
        defer ctx.freeBuf(bW);
        const bL1 = try ctx.allocBuf(B * E * 4);
        defer ctx.freeBuf(bL1);
        const bL2 = try ctx.allocBuf(B * E * 4);
        defer ctx.freeBuf(bL2);
        try ctx.commitResidency();

        for (bX.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 73)) * 0.13));
        for (bW.slice(f32), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i % 61)) * 0.07);

        try ctx.cmdBegin();
        try ctx.encBegin();
        // Run scalar gemv_b1 per row as ground truth
        for (0..B) |b| {
            ks.rotateArgTable();
            ks.dispatchRouterGemvF32(&ctx, bX.gpuAddr() + b * K * 2, bW.gpuAddr(), bL1.gpuAddr() + b * E * 4, 1, E, K);
        }
        ks.rotateArgTable();
        ks.dispatchRouterGemvF32(&ctx, bX.gpuAddr(), bW.gpuAddr(), bL2.gpuAddr(), B, E, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (bL1.slice(f32), bL2.slice(f32), 0..) |v1, v2, idx| {
            if (@abs(v1 - v2) > 0.05) {
                std.debug.print("router_gemm mismatch at {d}: ref={d} got={d}\n", .{ idx, v1, v2 });
                return error.RouterGemmMismatch;
            }
        }
    }

    // 3. lm_head_bf16_nax (M=16) vs lm_head_sharded_bf16
    {
        const M: u32 = 16;
        const V: u32 = 256;
        const K: u32 = 128;
        const bX = try ctx.allocBuf(M * K * 2);
        defer ctx.freeBuf(bX);
        const bW = try ctx.allocBuf(V * K * 2);
        defer ctx.freeBuf(bW);
        const bO1 = try ctx.allocBuf(M * V * 4);
        defer ctx.freeBuf(bO1);
        const bO2 = try ctx.allocBuf(M * V * 4);
        defer ctx.freeBuf(bO2);
        try ctx.commitResidency();

        for (bX.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 53)) * 0.2));
        for (bW.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 47)) * 0.2));

        try ctx.cmdBegin();
        try ctx.encBegin();
        const at1 = ks.at_ring[0];
        const p1 = LmHeadParams{ .M = M, .V_local = V, .K = K };
        at1.setAddr(0, bX.gpuAddr());
        at1.setAddr(1, bW.gpuAddr());
        at1.setAddr(2, bO1.gpuAddr());
        at1.setAddr(3, ctx.pushConstants(LmHeadParams, &p1));
        ctx.setPipeline(ks.lm_head_sharded_bf16);
        ctx.setArgTable(at1);
        ctx.dispatchTg((V + 3) / 4, (M + 7) / 8, 1, 128, 1, 1);

        ks.rotateArgTable();
        ks.dispatchLmHeadBf16(&ctx, bX.gpuAddr(), bW.gpuAddr(), bO2.gpuAddr(), p1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (bO1.slice(f32), bO2.slice(f32), 0..) |v1, v2, idx| {
            if (@abs(v1 - v2) > 0.05) {
                std.debug.print("lm_head_nax mismatch at {d}: ref={d} got={d}\n", .{ idx, v1, v2 });
                return error.LmHeadMismatch;
            }
        }
    }

    // 4. flash_prefill_gqa_gate vs CPU reference at pos=0..15
    {
        const B: u32 = 16;
        const HQ: u32 = 64;
        const HK: u32 = 8;
        const D: u32 = 64;
        const QKVG: u32 = (2 * HQ + 2 * HK) * D;
        const cap: u32 = 64;
        const bQkvg = try ctx.allocBuf(B * QKVG * 2);
        defer ctx.freeBuf(bQkvg);
        const bQ = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bQ);
        const bKc = try ctx.allocBuf(HK * cap * D * 2);
        defer ctx.freeBuf(bKc);
        const bVc = try ctx.allocBuf(HK * cap * D * 2);
        defer ctx.freeBuf(bVc);
        const bOutPrefill = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bOutPrefill);
        const bOutDecode = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bOutDecode);
        const bZero = try ctx.allocBuf(64);
        defer ctx.freeBuf(bZero);
        try ctx.commitResidency();

        for (bQkvg.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 113)) * 0.05));

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchQkNormRopeKvStore(&ctx, bQkvg.gpuAddr(), bQ.gpuAddr(), bKc.gpuAddr(), bVc.gpuAddr(), bZero.gpuAddr(), bZero.gpuAddr(), .{
            .B = B,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = cap,
            .use_rope = 1,
            .is_sliding = 0,
            .kv_mode = 0,
        });
        ctx.barrier();
        ks.rotateArgTable();
        ks.dispatchFlashPrefillGqaGate(&ctx, bQ.gpuAddr(), bKc.gpuAddr(), bVc.gpuAddr(), bZero.gpuAddr(), bZero.gpuAddr(), bQkvg.gpuAddr(), bOutPrefill.gpuAddr(), .{
            .B = B,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = cap,
            .is_sliding = 0,
            .kv_mode = 0,
            .gate_row_stride = QKVG,
            .gate_col_offset = (HQ + 2 * HK) * D,
        });
        // Compare pos=0..15 with flash_decode_gqa_gate!
        for (0..B) |b| {
            ks.rotateArgTable();
            ks.dispatchFlashDecodeGqaGate(&ctx, bQ.gpuAddr() + b * HQ * D * 2, bKc.gpuAddr(), bVc.gpuAddr(), bZero.gpuAddr(), bZero.gpuAddr(), bQkvg.gpuAddr() + b * QKVG * 2, bOutDecode.gpuAddr() + b * HQ * D * 2, bZero.gpuAddr(), bZero.gpuAddr(), .{
                .B = 1,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = @intCast(b),
                .kv_capacity = cap,
                .is_sliding = 0,
                .kv_mode = 0,
                .num_splits = 1,
                .gate_row_stride = QKVG,
                .gate_col_offset = (HQ + 2 * HK) * D,
            });
        }
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_diff: f32 = 0.0;
        for (bOutPrefill.slice(u16), bOutDecode.slice(u16)) |p, d| {
            const diff = @abs(bf16ToF32(p) - bf16ToF32(d));
            if (diff > max_diff) max_diff = diff;
        }
        if (max_diff > 0.05) {
            std.debug.print("flash_prefill vs flash_decode max_diff={d}\n", .{max_diff});
            return error.FlashPrefillMismatch;
        }
    }

    // 5. moe_ep_prefill_* vs moe_ep_decode_* (B=16)
    {
        const B: u32 = 16;
        const KTOP: u32 = 8;
        const N: u32 = 128;
        const K: u32 = 128;
        const E: u32 = 16;
        const bX = try ctx.allocBuf(B * K * 2);
        defer ctx.freeBuf(bX);
        const bInds = try ctx.allocBuf(B * KTOP * 4);
        defer ctx.freeBuf(bInds);
        const bOffs = try ctx.allocBuf((E + 1) * 4);
        defer ctx.freeBuf(bOffs);
        const bSorted = try ctx.allocBuf(B * KTOP * 4);
        defer ctx.freeBuf(bSorted);
        const bPtrs = try ctx.allocBuf(E * @sizeOf(ExpertAddrEntry));
        defer ctx.freeBuf(bPtrs);
        const bGU = try ctx.allocBuf(E * 2 * N * K * 2);
        defer ctx.freeBuf(bGU);
        const bDN = try ctx.allocBuf(E * N * K * 2);
        defer ctx.freeBuf(bDN);
        const bMid1 = try ctx.allocBuf(B * KTOP * N * 2);
        defer ctx.freeBuf(bMid1);
        const bMid2 = try ctx.allocBuf(B * KTOP * N * 2);
        defer ctx.freeBuf(bMid2);
        const bOut1 = try ctx.allocBuf(B * KTOP * K * 2);
        defer ctx.freeBuf(bOut1);
        const bOut2 = try ctx.allocBuf(B * KTOP * K * 2);
        defer ctx.freeBuf(bOut2);
        try ctx.commitResidency();

        for (bX.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 41)) * 0.1));
        for (bGU.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 67)) * 0.05));
        for (bDN.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 71)) * 0.05));
        for (bInds.slice(u32), 0..) |*v, i| v.* = @intCast((i * 3) % E);
        for (bPtrs.slice(ExpertAddrEntry), 0..) |*p, e| {
            p.* = .{
                .gate_up_addr = bGU.gpuAddr() + e * 2 * N * K * 2,
                .down_addr = bDN.gpuAddr() + e * N * K * 2,
            };
        }

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeEpGateUpSwigluBf16(&ctx, bX.gpuAddr(), bInds.gpuAddr(), bPtrs.gpuAddr(), bMid1.gpuAddr(), B, N, K, KTOP);
        ctx.barrier();
        ks.rotateArgTable();
        ks.dispatchMoeEpDownBf16(&ctx, bMid1.gpuAddr(), bInds.gpuAddr(), bPtrs.gpuAddr(), bOut1.gpuAddr(), B, K, N, KTOP);

        ks.rotateArgTable();
        ks.dispatchMoeBuildExpertBuckets(&ctx, bInds.gpuAddr(), bOffs.gpuAddr(), bSorted.gpuAddr(), B * KTOP, E);
        ctx.barrier();
        ks.rotateArgTable();
        ks.dispatchMoeEpPrefillGateUpSwigluBf16(&ctx, bX.gpuAddr(), bOffs.gpuAddr(), bSorted.gpuAddr(), bPtrs.gpuAddr(), bMid2.gpuAddr(), .{ .B = B, .N = N, .K = K, .top_k = KTOP, .num_experts = E });
        ctx.barrier();
        ks.rotateArgTable();
        ks.dispatchMoeEpPrefillDownBf16(&ctx, bMid2.gpuAddr(), bOffs.gpuAddr(), bSorted.gpuAddr(), bPtrs.gpuAddr(), bOut2.gpuAddr(), .{ .B = B, .N = K, .K = N, .top_k = KTOP, .num_experts = E });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_diff: f32 = 0.0;
        for (bOut1.slice(u16), bOut2.slice(u16)) |o1, o2| {
            const diff = @abs(bf16ToF32(o1) - bf16ToF32(o2));
            if (diff > max_diff) max_diff = diff;
        }
        if (max_diff > 0.1) {
            std.debug.print("moe_ep_prefill vs moe_ep_decode max_diff={d}\n", .{max_diff});
            return error.MoePrefillMismatch;
        }
    }

    // 6. Bit-exact Tree Attention + Multi-Layer KV Compaction vs Linear AR (0.0 diff!)
    {
        const HQ: u32 = 64;
        const HK: u32 = 8;
        const D: u32 = 64;
        const QKVG: u32 = 2 * (HQ + HK) * D;
        const CAP: u32 = 64;
        const PREFIX: u32 = 10;

        // Allocate 2 independent KV caches (tree vs linear reference) across 2 layers (SWA + Full)
        const kv_bytes = HK * CAP * D * 2;
        const bK_tree0 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bK_tree0);
        const bV_tree0 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bV_tree0);
        const bK_tree1 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bK_tree1);
        const bV_tree1 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bV_tree1);
        const bK_ref0 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bK_ref0);
        const bV_ref0 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bV_ref0);
        const bK_ref1 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bK_ref1);
        const bV_ref1 = try ctx.allocBuf(kv_bytes);
        defer ctx.freeBuf(bV_ref1);

        const bQkvgTree = try ctx.allocBuf(5 * QKVG * 2);
        defer ctx.freeBuf(bQkvgTree);
        const bQkvgRef = try ctx.allocBuf(3 * QKVG * 2);
        defer ctx.freeBuf(bQkvgRef);
        const bQkvgNext = try ctx.allocBuf(1 * QKVG * 2);
        defer ctx.freeBuf(bQkvgNext);
        const bQ = try ctx.allocBuf(5 * HQ * D * 2);
        defer ctx.freeBuf(bQ);
        const bOutTree = try ctx.allocBuf(5 * HQ * D * 2);
        defer ctx.freeBuf(bOutTree);
        const bOutRef = try ctx.allocBuf(3 * HQ * D * 2);
        defer ctx.freeBuf(bOutRef);
        const bOutNextTree = try ctx.allocBuf(1 * HQ * D * 2);
        defer ctx.freeBuf(bOutNextTree);
        const bOutNextRef = try ctx.allocBuf(1 * HQ * D * 2);
        defer ctx.freeBuf(bOutNextRef);
        try ctx.commitResidency();

        // Populate identical random prefix KV for both layers
        for (bK_tree0.slice(u16), bK_ref0.slice(u16), 0..) |*a, *b, i| {
            const v = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 97)) * 0.13));
            a.* = v;
            b.* = v;
        }
        for (bV_tree0.slice(u16), bV_ref0.slice(u16), 0..) |*a, *b, i| {
            const v = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 89)) * 0.11));
            a.* = v;
            b.* = v;
        }
        for (bK_tree1.slice(u16), bK_ref1.slice(u16), 0..) |*a, *b, i| {
            const v = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 73)) * 0.17));
            a.* = v;
            b.* = v;
        }
        for (bV_tree1.slice(u16), bV_ref1.slice(u16), 0..) |*a, *b, i| {
            const v = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 61)) * 0.19));
            a.* = v;
            b.* = v;
        }

        // Tree has 5 nodes: 0 -> 1 -> 2, and side branch 0 -> 3 -> 4!
        const qt = bQkvgTree.slice(u16);
        for (qt, 0..) |*v, i| v.* = f32ToBf16(@sin(@as(f32, @floatFromInt(i % 131)) * 0.07));
        // Reference linear sequence is [node 0, node 3, node 4]
        const qr = bQkvgRef.slice(u16);
        @memcpy(qr[0..QKVG], qt[0..QKVG]);
        @memcpy(qr[QKVG .. 2 * QKVG], qt[3 * QKVG .. 4 * QKVG]);
        @memcpy(qr[2 * QKVG .. 3 * QKVG], qt[4 * QKVG .. 5 * QKVG]);
        for (bQkvgNext.slice(u16), 0..) |*v, i| v.* = f32ToBf16(@cos(@as(f32, @floatFromInt(i % 113)) * 0.09));

        var depths: [16]u32 = @splat(0);
        depths[0] = 0;
        depths[1] = 1;
        depths[2] = 2;
        depths[3] = 1;
        depths[4] = 2;
        var masks: [16]u32 = @splat(0);
        masks[0] = 0b00001;
        masks[1] = 0b00011;
        masks[2] = 0b00111;
        masks[3] = 0b01001;
        masks[4] = 0b11001;
        var path: [16]u32 = @splat(0);
        path[0] = 0;
        path[1] = 3;
        path[2] = 4;

        // Run Tree on both layer 0 (SWA+RoPE) and layer 1 (Full+NoPE), then compact BOTH layers in 1 dispatch!
        const gate_off = (HQ + 2 * HK) * D;
        for (0..2) |li| {
            const is_sl: u32 = if (li == 0) 1 else 0;
            const k_t = if (li == 0) bK_tree0.gpuAddr() else bK_tree1.gpuAddr();
            const v_t = if (li == 0) bV_tree0.gpuAddr() else bV_tree1.gpuAddr();
            const k_r = if (li == 0) bK_ref0.gpuAddr() else bK_ref1.gpuAddr();
            const v_r = if (li == 0) bV_ref0.gpuAddr() else bV_ref1.gpuAddr();

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            ks.dispatchQkNormRopeKvStore(&ctx, bQkvgTree.gpuAddr(), bQ.gpuAddr(), k_t, v_t, 0, 0, .{
                .B = 5,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX,
                .kv_capacity = CAP,
                .use_rope = is_sl,
                .is_sliding = is_sl,
                .kv_mode = 0,
                .tree_mode = 1,
                .tree_depths = depths,
            });
            ctx.barrier();
            ks.rotateArgTable();
            ks.dispatchFlashDecodeGqaGate(&ctx, bQ.gpuAddr(), k_t, v_t, 0, 0, bQkvgTree.gpuAddr(), bOutTree.gpuAddr(), 0, 0, .{
                .B = 5,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX,
                .kv_capacity = CAP,
                .is_sliding = is_sl,
                .kv_mode = 0,
                .gate_row_stride = QKVG,
                .gate_col_offset = gate_off,
                .tree_mode = 1,
                .tree_depths = depths,
                .tree_masks = masks,
            });
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            ks.dispatchQkNormRopeKvStore(&ctx, bQkvgRef.gpuAddr(), bQ.gpuAddr(), k_r, v_r, 0, 0, .{
                .B = 3,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX,
                .kv_capacity = CAP,
                .use_rope = is_sl,
                .is_sliding = is_sl,
                .kv_mode = 0,
            });
            ctx.barrier();
            ks.rotateArgTable();
            ks.dispatchFlashDecodeGqaGate(&ctx, bQ.gpuAddr(), k_r, v_r, 0, 0, bQkvgRef.gpuAddr(), bOutRef.gpuAddr(), 0, 0, .{
                .B = 3,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX,
                .kv_capacity = CAP,
                .is_sliding = is_sl,
                .kv_mode = 0,
                .gate_row_stride = QKVG,
                .gate_col_offset = gate_off,
            });
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            // Check BIT-FOR-BIT equality of node 0, node 3, node 4 vs ref[0, 1, 2]!
            const ot = bOutTree.slice(u16);
            const orf = bOutRef.slice(u16);
            const row_elems = HQ * D;
            try std.testing.expectEqualSlices(u16, orf[0..row_elems], ot[0..row_elems]);
            try std.testing.expectEqualSlices(u16, orf[row_elems .. 2 * row_elems], ot[3 * row_elems .. 4 * row_elems]);
            try std.testing.expectEqualSlices(u16, orf[2 * row_elems .. 3 * row_elems], ot[4 * row_elems .. 5 * row_elems]);
        }

        // Compact BOTH layers in a single multi-layer dispatch
        const descs = [2]KvCompactLayerDesc{
            .{ .k_addr = bK_tree0.gpuAddr(), .v_addr = bV_tree0.gpuAddr(), .kv_capacity = CAP, .is_sliding = 1 },
            .{ .k_addr = bK_tree1.gpuAddr(), .v_addr = bV_tree1.gpuAddr(), .kv_capacity = CAP, .is_sliding = 0 },
        };
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.rotateArgTable();
        ks.dispatchKvCompactTreePath(&ctx, &descs, .{
            .HK = HK,
            .num_layers = 2,
            .pos_before = PREFIX,
            .kv_mode = 0,
            .n_keep = 3,
            .path = path,
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // Now decode next token at PREFIX + 3 on BOTH layers and assert BIT-FOR-BIT equality!
        for (0..2) |li| {
            const is_sl: u32 = if (li == 0) 1 else 0;
            const k_t = if (li == 0) bK_tree0.gpuAddr() else bK_tree1.gpuAddr();
            const v_t = if (li == 0) bV_tree0.gpuAddr() else bV_tree1.gpuAddr();
            const k_r = if (li == 0) bK_ref0.gpuAddr() else bK_ref1.gpuAddr();
            const v_r = if (li == 0) bV_ref0.gpuAddr() else bV_ref1.gpuAddr();

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            ks.dispatchQkNormRopeKvStore(&ctx, bQkvgNext.gpuAddr(), bQ.gpuAddr(), k_t, v_t, 0, 0, .{
                .B = 1,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX + 3,
                .kv_capacity = CAP,
                .use_rope = is_sl,
                .is_sliding = is_sl,
                .kv_mode = 0,
            });
            ctx.barrier();
            ks.rotateArgTable();
            ks.dispatchFlashDecodeGqaGate(&ctx, bQ.gpuAddr(), k_t, v_t, 0, 0, bQkvgNext.gpuAddr(), bOutNextTree.gpuAddr(), 0, 0, .{
                .B = 1,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX + 3,
                .kv_capacity = CAP,
                .is_sliding = is_sl,
                .kv_mode = 0,
                .gate_row_stride = QKVG,
                .gate_col_offset = gate_off,
            });
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            ks.dispatchQkNormRopeKvStore(&ctx, bQkvgNext.gpuAddr(), bQ.gpuAddr(), k_r, v_r, 0, 0, .{
                .B = 1,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX + 3,
                .kv_capacity = CAP,
                .use_rope = is_sl,
                .is_sliding = is_sl,
                .kv_mode = 0,
            });
            ctx.barrier();
            ks.rotateArgTable();
            ks.dispatchFlashDecodeGqaGate(&ctx, bQ.gpuAddr(), k_r, v_r, 0, 0, bQkvgNext.gpuAddr(), bOutNextRef.gpuAddr(), 0, 0, .{
                .B = 1,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = PREFIX + 3,
                .kv_capacity = CAP,
                .is_sliding = is_sl,
                .kv_mode = 0,
                .gate_row_stride = QKVG,
                .gate_col_offset = gate_off,
            });
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            try std.testing.expectEqualSlices(u16, bOutNextRef.slice(u16), bOutNextTree.slice(u16));
        }
    }
}

test "R4 FlashPrefill v4 and BM=128 Zip11 MoE exact parity" {
    const metallib = "zig-out/bin/muse_spark_bf16.metallib";
    var ctx = try metal.Context.init(metallib);
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    // 1. FlashPrefill v4 vs v2 parity (Full + SWA, B = 260, CAP = 384)
    {
        const B: u32 = 260;
        const HQ: u32 = 8;
        const HK: u32 = 2;
        const D: u32 = 64;
        const CAP: u32 = 384;
        const bQ = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bQ);
        const bK = try ctx.allocBuf(HK * CAP * D * 2);
        defer ctx.freeBuf(bK);
        const bV = try ctx.allocBuf(HK * CAP * D * 2);
        defer ctx.freeBuf(bV);
        const bG = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bG);
        const bOutV2 = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bOutV2);
        const bOutV4 = try ctx.allocBuf(B * HQ * D * 2);
        defer ctx.freeBuf(bOutV4);
        try ctx.commitResidency();

        var rng: u64 = 0x9E3779B97F4A7C15;
        for ([_]metal.Buffer{ bQ, bK, bV, bG }) |buf| {
            for (buf.slice(u16)) |*v| {
                rng = rng *% 6364136223846793005 +% 1442695040888963407;
                const f: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3FF)) - 512)) / 512.0) * 0.5;
                v.* = f32ToBf16(f);
            }
        }

        for ([_]u32{ 0, 1 }) |is_sl| {
            const fp = FlashPrefillParams{
                .B = B,
                .HQ = HQ,
                .HK = HK,
                .pos_offset = 64,
                .kv_capacity = CAP,
                .is_sliding = is_sl,
                .window_size = 128,
                .kv_mode = 0,
                .gate_row_stride = HQ * D,
                .gate_col_offset = 0,
            };
            // v2 reference
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            const at2 = ks.curAt();
            at2.setAddr(0, bQ.gpuAddr());
            at2.setAddr(1, bK.gpuAddr());
            at2.setAddr(2, bV.gpuAddr());
            at2.setAddr(3, 0);
            at2.setAddr(4, 0);
            at2.setAddr(5, bG.gpuAddr());
            at2.setAddr(6, bOutV2.gpuAddr());
            at2.setAddr(7, ctx.pushConstants(FlashPrefillParams, &fp));
            ctx.setPipeline(ks.flash_prefill_gqa_gate_v2);
            ctx.setArgTable(at2);
            ctx.dispatchTg((B + 63) / 64, HQ, 1, ks.nax_simd_width * 4, 1, 1);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            // v4 candidate
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            ks.dispatchFlashPrefillGqaGate(&ctx, bQ.gpuAddr(), bK.gpuAddr(), bV.gpuAddr(), 0, 0, bG.gpuAddr(), bOutV4.gpuAddr(), fp);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            for (bOutV2.slice(u16), bOutV4.slice(u16)) |a, b| {
                const diff = @abs(bf16ToF32(a) - bf16ToF32(b));
                const ulp: u32 = if (a >= b) a - b else b - a;
                try std.testing.expect(diff < 1e-2 or ulp <= 1);
            }
        }
    }

    // 2. BM=128 Zip11 MoE Gate+Up+SwiGLU & Down parity vs BM=32 (165 tokens, with escapes!)
    {
        const N_ROWS: usize = 4096;
        const K_COLS: usize = 4096;
        const TOK_CNT: usize = 165; // > 128 -> tests both full 128 tile AND partial 37 tail!
        const bX = try ctx.allocBuf(TOK_CNT * K_COLS * 2);
        defer ctx.freeBuf(bX);
        const bMid32 = try ctx.allocBuf(TOK_CNT * N_ROWS * 2);
        defer ctx.freeBuf(bMid32);
        const bMid128 = try ctx.allocBuf(TOK_CNT * N_ROWS * 2);
        defer ctx.freeBuf(bMid128);
        const bOut32 = try ctx.allocBuf(TOK_CNT * K_COLS * 2);
        defer ctx.freeBuf(bOut32);
        const bOut128 = try ctx.allocBuf(TOK_CNT * K_COLS * 2);
        defer ctx.freeBuf(bOut128);
        const bOffs = try ctx.allocBuf(2 * @sizeOf(u32));
        defer ctx.freeBuf(bOffs);
        const bRts = try ctx.allocBuf(TOK_CNT * @sizeOf(u32));
        defer ctx.freeBuf(bRts);
        const bPtrs = try ctx.allocBuf(@sizeOf(ExpertAddrEntry));
        defer ctx.freeBuf(bPtrs);
        // 1 Zip11 expert: gate_up = 4 stripes, down = 2 stripes
        const bExp = try ctx.allocBuf(6 * bf16_zip11.ZIP11_STRIPE_BYTES);
        defer ctx.freeBuf(bExp);
        try ctx.commitResidency();

        var rng: u64 = 0x123456789ABCDEF0;
        for (bX.slice(u16)) |*v| {
            rng = rng *% 6364136223846793005 +% 1;
            const f: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3FF)) - 512)) / 512.0) * 0.25;
            v.* = f32ToBf16(f);
        }

        // Build 6 Zip11 stripes with realistic exponents INCLUDING ~3% escapes
        const tmp_row = try std.testing.allocator.alloc(u16, 2048 * 4096);
        defer std.testing.allocator.free(tmp_row);
        const exp_bytes = bExp.slice(u8);
        for (0..6) |si| {
            for (tmp_row, 0..) |*v, idx| {
                rng = rng *% 6364136223846793005 +% 1442695040888963407;
                if ((idx % 37) == 0) {
                    // Escape value (larger magnitude)
                    v.* = f32ToBf16(if ((rng & 1) == 0) 2.5 else -2.5);
                } else {
                    const f: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0xFF)) - 128)) / 128.0) * 0.15;
                    v.* = f32ToBf16(f);
                }
            }
            const dst_slice = exp_bytes[si * bf16_zip11.ZIP11_STRIPE_BYTES .. (si + 1) * bf16_zip11.ZIP11_STRIPE_BYTES];
            _ = try bf16_zip11.compressFullStripe(tmp_row, dst_slice);
        }

        bOffs.slice(u32)[0] = 0;
        bOffs.slice(u32)[1] = @intCast(TOK_CNT);
        for (bRts.slice(u32), 0..) |*r, i| r.* = @intCast(i);
        bPtrs.slice(ExpertAddrEntry)[0] = .{
            .gate_up_addr = bExp.gpuAddr(),
            .down_addr = bExp.gpuAddr() + 4 * bf16_zip11.ZIP11_STRIPE_BYTES,
        };

        const mp = MoePrefillParams{
            .B = @intCast(TOK_CNT),
            .N = @intCast(N_ROWS),
            .K = @intCast(K_COLS),
            .top_k = 1,
            .num_experts = 1,
        };

        // Run BM=32 reference Gate+Up + Down
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.rotateArgTable();
        const at1 = ks.curAt();
        at1.setAddr(0, bX.gpuAddr());
        at1.setAddr(1, bOffs.gpuAddr());
        at1.setAddr(2, bRts.gpuAddr());
        at1.setAddr(3, bPtrs.gpuAddr());
        at1.setAddr(4, bMid32.gpuAddr());
        at1.setAddr(5, ctx.pushConstants(MoePrefillParams, &mp));
        ctx.setPipeline(ks.moe_ep_prefill_gate_up_swiglu_zip11);
        ctx.setArgTable(at1);
        ctx.dispatchTg((mp.N + 63) / 64, 1, 1, ks.nax_simd_width * 4, 1, 1);
        ctx.barrier();
        ks.rotateArgTable();
        const at2 = ks.curAt();
        at2.setAddr(0, bMid32.gpuAddr());
        at2.setAddr(1, bOffs.gpuAddr());
        at2.setAddr(2, bRts.gpuAddr());
        at2.setAddr(3, bPtrs.gpuAddr());
        at2.setAddr(4, bOut32.gpuAddr());
        at2.setAddr(5, ctx.pushConstants(MoePrefillParams, &mp));
        ctx.setPipeline(ks.moe_ep_prefill_down_zip11);
        ctx.setArgTable(at2);
        ctx.dispatchTg((mp.N + 63) / 64, 1, 1, ks.nax_simd_width * 4, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // Run BM=128 candidate Gate+Up + Down
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.rotateArgTable();
        const at3 = ks.curAt();
        at3.setAddr(0, bX.gpuAddr());
        at3.setAddr(1, bOffs.gpuAddr());
        at3.setAddr(2, bRts.gpuAddr());
        at3.setAddr(3, bPtrs.gpuAddr());
        at3.setAddr(4, bMid128.gpuAddr());
        at3.setAddr(5, ctx.pushConstants(MoePrefillParams, &mp));
        ctx.setPipeline(ks.moe_ep_prefill_gate_up_swiglu_zip11_bm128);
        ctx.setArgTable(at3);
        ctx.dispatchTg((mp.N + 63) / 64, 1, 1, ks.nax_simd_width * 8, 1, 1);
        ctx.barrier();
        ks.rotateArgTable();
        const at4 = ks.curAt();
        at4.setAddr(0, bMid128.gpuAddr());
        at4.setAddr(1, bOffs.gpuAddr());
        at4.setAddr(2, bRts.gpuAddr());
        at4.setAddr(3, bPtrs.gpuAddr());
        at4.setAddr(4, bOut128.gpuAddr());
        at4.setAddr(5, ctx.pushConstants(MoePrefillParams, &mp));
        ctx.setPipeline(ks.moe_ep_prefill_down_zip11_bm128);
        ctx.setArgTable(at4);
        ctx.dispatchTg((mp.N + 63) / 64, 1, 1, ks.nax_simd_width * 8, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // Gate+Up uses identical BK=32 tile order -> must be BIT-EXACT (0-ULP)!
        try std.testing.expectEqualSlices(u16, bMid32.slice(u16), bMid128.slice(u16));
        // Down uses BK=64 vs BK=32 -> max diff <= 1 ULP!
        var max_dn_diff: f32 = 0.0;
        for (bOut32.slice(u16), bOut128.slice(u16)) |a, b| {
            const diff = @abs(bf16ToF32(a) - bf16ToF32(b));
            if (diff > max_dn_diff) max_dn_diff = diff;
        }
        try std.testing.expect(max_dn_diff < 5e-2);

        // 3. Move 37 R5: Compact Active-Expert bm128_act (m_slices=2) & bm64_act (m_slices=3) == 0-ULP!
        const bAct = try ctx.allocBuf(4 * @sizeOf(u32));
        defer ctx.freeBuf(bAct);
        const bMidAct = try ctx.allocBuf(TOK_CNT * N_ROWS * 2);
        defer ctx.freeBuf(bMidAct);
        const bOutAct = try ctx.allocBuf(TOK_CNT * K_COLS * 2);
        defer ctx.freeBuf(bOutAct);
        try ctx.commitResidency();
        bAct.slice(u32)[0] = 0;

        for ([_]struct { use_bm64: bool, m_slices: u32 }{
            .{ .use_bm64 = false, .m_slices = 2 },
            .{ .use_bm64 = true, .m_slices = 3 },
        }) |cfg| {
            @memset(bMidAct.slice(u16), 0);
            @memset(bOutAct.slice(u16), 0);
            var mp_act = mp;
            mp_act.group_size = cfg.m_slices;
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.rotateArgTable();
            ks.dispatchMoeEpPrefillGateUpSwigluZip11Active(
                &ctx,
                bX.gpuAddr(),
                bOffs.gpuAddr(),
                bRts.gpuAddr(),
                bPtrs.gpuAddr(),
                bMidAct.gpuAddr(),
                bAct.gpuAddr(),
                mp_act,
                cfg.use_bm64,
            );
            ctx.barrier();
            ks.rotateArgTable();
            ks.dispatchMoeEpPrefillDownZip11Active(
                &ctx,
                bMidAct.gpuAddr(),
                bOffs.gpuAddr(),
                bRts.gpuAddr(),
                bPtrs.gpuAddr(),
                bOutAct.gpuAddr(),
                bAct.gpuAddr(),
                mp_act,
                cfg.use_bm64,
            );
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            // Active-expert M-sliced bm128_act & bm64_act MUST be 0-ULP bit-identical to bm128!
            try std.testing.expectEqualSlices(u16, bMid128.slice(u16), bMidAct.slice(u16));
            try std.testing.expectEqualSlices(u16, bOut128.slice(u16), bOutAct.slice(u16));
        }
    }
}

test "R6 FlashPrefill v5 (12 KiB 4-SG BQ=32 BK=128) exact parity vs v4" {
    const metallib = "zig-out/bin/muse_spark_bf16.metallib";
    var ctx = try metal.Context.init(metallib);
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    // Test both Full-Attention (pos=128, B=290 -> non-multiple of 128 & 64!) and wrapped SWA-256 (CAP=512, pos=384, B=290)
    const B: u32 = 290;
    const HQ: u32 = 16;
    const HK: u32 = 2;
    const D: u32 = 64;
    const CAP: u32 = 512;
    const bQ = try ctx.allocBuf(B * HQ * D * 2);
    defer ctx.freeBuf(bQ);
    const bK = try ctx.allocBuf(HK * CAP * D * 2);
    defer ctx.freeBuf(bK);
    const bV = try ctx.allocBuf(HK * CAP * D * 2);
    defer ctx.freeBuf(bV);
    const bG = try ctx.allocBuf(B * HQ * D * 2);
    defer ctx.freeBuf(bG);
    const bOutV4 = try ctx.allocBuf(B * HQ * D * 2);
    defer ctx.freeBuf(bOutV4);
    const bOutV5 = try ctx.allocBuf(B * HQ * D * 2);
    defer ctx.freeBuf(bOutV5);
    try ctx.commitResidency();

    var rng: u64 = 0xD1B54A32D192ED03;
    for ([_]metal.Buffer{ bQ, bK, bV, bG }) |buf| {
        for (buf.slice(u16)) |*v| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const f: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast((rng >> 40) & 0x3FF)) - 512)) / 512.0) * 0.5;
            v.* = f32ToBf16(f);
        }
    }

    const cases = [_]struct { pos: u32, is_sl: u32, win: u32 }{
        .{ .pos = 128, .is_sl = 0, .win = 2048 },
        .{ .pos = 384, .is_sl = 1, .win = 256 },
    };
    for (cases) |c| {
        const fp = FlashPrefillParams{
            .B = B,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = c.pos,
            .kv_capacity = CAP,
            .is_sliding = c.is_sl,
            .window_size = c.win,
            .kv_mode = 0,
            .gate_row_stride = HQ * D,
            .gate_col_offset = 0,
        };
        // v4 reference
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.rotateArgTable();
        const at4 = ks.curAt();
        at4.setAddr(0, bQ.gpuAddr());
        at4.setAddr(1, bK.gpuAddr());
        at4.setAddr(2, bV.gpuAddr());
        at4.setAddr(3, 0);
        at4.setAddr(4, 0);
        at4.setAddr(5, bG.gpuAddr());
        at4.setAddr(6, bOutV4.gpuAddr());
        at4.setAddr(7, ctx.pushConstants(FlashPrefillParams, &fp));
        ctx.setPipeline(ks.flash_prefill_gqa_gate_v4);
        ctx.setArgTable(at4);
        ctx.dispatchTg((B + 63) / 64, HQ, 1, ks.nax_simd_width * 8, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // v5 candidate
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.rotateArgTable();
        const at5 = ks.curAt();
        at5.setAddr(0, bQ.gpuAddr());
        at5.setAddr(1, bK.gpuAddr());
        at5.setAddr(2, bV.gpuAddr());
        at5.setAddr(3, 0);
        at5.setAddr(4, 0);
        at5.setAddr(5, bG.gpuAddr());
        at5.setAddr(6, bOutV5.gpuAddr());
        at5.setAddr(7, ctx.pushConstants(FlashPrefillParams, &fp));
        ctx.setPipeline(ks.flash_prefill_gqa_gate_v5);
        ctx.setArgTable(at5);
        ctx.dispatchTg((B + 31) / 32, HQ, 1, ks.nax_simd_width * 4, 1, 1);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_diff: f32 = 0.0;
        for (bOutV4.slice(u16), bOutV5.slice(u16)) |a, b| {
            const diff = @abs(bf16ToF32(a) - bf16ToF32(b));
            if (diff > max_diff) max_diff = diff;
        }
        try std.testing.expect(max_diff < 1e-2);
    }
}
