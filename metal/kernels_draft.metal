#include "common.metal"

// ============================================================================
// kernels_draft.metal — Metal 4.1 DFlash2 Lossless Speculative Drafting Kernels
// Supports Muse-Spark-Open-DFlash2 (5L Qwen3 non-causal block diffusion +
// 2-tap GroupedDynamicCausalConv + CandidateSelector, block_size = 8).
// ============================================================================

struct TapCopyParams {
    uint32_t B;
    uint32_t D;
    uint32_t num_slots;
    uint32_t slot_idx;
};

struct TapCompactParams {
    uint32_t D;
    uint32_t num_slots;
    uint32_t n_keep;
    uint32_t _pad;
    uint32_t path[16];
};

struct DraftEmbedParams {
    uint32_t B;
    uint32_t D;
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftConvParams {
    uint32_t B;
    uint32_t H;
    uint32_t block_size;
    uint32_t group_size;
    uint32_t num_groups;
    uint32_t side;      // 0 = prepare, 1 = finish
    uint32_t has_norm;  // finish_add_norm: 1 = also write RMSNorm(new_res, w)
    float eps;
};

struct DraftRmsAddParams {
    uint32_t B;
    uint32_t D;
    uint32_t has_res;   // 1 = new_res = res + x, 0 = new_res = x
    float eps;
};

struct DraftQkRopeParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;           // 128 for DFlash2
    uint32_t pos_offset;
    uint32_t kv_capacity;
    uint32_t mode;        // 0 = ctx K/V write, 1 = block Q+K
    float eps;
    float query_scale;    // 1.0 for DFlash2
    float log2_base;      // log2(500000.0)
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftAttnParams {
    uint32_t B;           // draft block length (8 for DFlash2)
    uint32_t HQ;          // 32 per rank
    uint32_t HK;          // 4 per rank
    uint32_t D;           // 128
    uint32_t ctx_len;     // number of verified target ctx tokens in draft KV cache
    uint32_t window_size; // 2048
    uint32_t kv_capacity; // 2560
    uint32_t is_causal;   // 0 for DFlash2
    float attn_scale;     // 1/sqrt(128)
    float rms_eps;        // 1e-5
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftFusedSwigluParams {
    uint32_t B;
    uint32_t N; // inter_local (14336)
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftStackedCtxParams {
    uint32_t B;
    uint32_t HK;           // 4
    uint32_t num_layers;   // 5
    uint32_t pos_offset;
    uint32_t kv_capacity;  // 2560
    float eps;
    float log2_base;
    uint32_t layer_idx;
};

// ----------------------------------------------------------------------------
// 1. copy_f32_to_bf16_concat_slot:
// Zero-sync in-CB target hidden-state tap:
// h_f32 [B, D] FP32 -> tap_buf [B, num_slots, D] BF16 at slot `slot_idx`.
// Dispatch: grid = (ceil(B * (D/4) / 256), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void copy_f32_to_bf16_concat_slot(
    device const float4* h_f32    [[buffer(0)]],
    device ushort4* tap_buf       [[buffer(1)]],
    constant TapCopyParams& p     [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint d4 = p.D >> 2;
    uint total = p.B * d4;
    if (gid >= total) return;
    uint b = gid / d4;
    uint c = gid - b * d4;
    uint64_t dst_idx = ((uint64_t)b * (uint64_t)p.num_slots + (uint64_t)p.slot_idx) * (uint64_t)d4 + (uint64_t)c;
    tap_buf[dst_idx] = as_type<ushort4>(bfloat4(h_f32[gid]));
}

kernel void tap_compact_tree_path(
    device ushort4* tap_buf       [[buffer(0)]],
    constant TapCompactParams& p  [[buffer(1)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint row_v4 = (p.D >> 2) * p.num_slots;
    if (gid >= row_v4) return;
    for (uint i = 1u; i < p.n_keep; ++i) {
        uint src = p.path[i];
        if (src == i) continue;
        tap_buf[(uint64_t)i * (uint64_t)row_v4 + gid] = tap_buf[(uint64_t)src * (uint64_t)row_v4 + gid];
    }
}

// ----------------------------------------------------------------------------
// 2. draft_embed_raw_bf16:
// Raw embedding lookup without RMSNorm (exact DFlash2 target.embed_tokens(ids)).
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_embed_raw_bf16(
    device const uint32_t* token_ids [[buffer(0)]],
    device const ushort4* embed_tbl  [[buffer(1)]],
    device ushort4* out              [[buffer(2)]],
    constant DraftEmbedParams& p     [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint d4 = p.D >> 2;
    uint tok = token_ids[tgid];
    uint64_t src_base = (uint64_t)tok * (uint64_t)d4;
    uint64_t dst_base = (uint64_t)tgid * (uint64_t)d4;
    for (uint c = tid; c < d4; c += 1024u) {
        out[dst_base + c] = embed_tbl[src_base + c];
    }
}

// ----------------------------------------------------------------------------
// 3a. draft_grouped_conv_prepare:
// proj layout: [B, 2 (side), 2 (tap), num_groups] BF16
// base_kernel layout: [2 (side), 2 (tap), H] BF16
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_grouped_conv_prepare(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant DraftConvParams& p      [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t x_cur_off = (uint64_t)b * (uint64_t)p.H;
    uint64_t x_prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * (uint64_t)p.H) : 0ull;
    uint64_t p_tap0_off = (((uint64_t)b * 2ull + (uint64_t)p.side) * 2ull + 0ull) * (uint64_t)p.num_groups;
    uint64_t p_tap1_off = (((uint64_t)b * 2ull + (uint64_t)p.side) * 2ull + 1ull) * (uint64_t)p.num_groups;
    uint64_t bk0_off = ((uint64_t)p.side * 2ull + 0ull) * (uint64_t)p.H;
    uint64_t bk1_off = ((uint64_t)p.side * 2ull + 1ull) * (uint64_t)p.H;

    for (uint d = tid; d < p.H; d += 1024u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0_off + d] + (float)proj[p_tap0_off + g];
        float v = c0 * (float)x[x_cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1_off + d] + (float)proj[p_tap1_off + g];
            v = fma(c1, (float)x[x_prv_off + d], v);
        }
        out[x_cur_off + d] = (bfloat)v;
    }
}

// ----------------------------------------------------------------------------
// 3b. draft_grouped_conv_finish_add_norm:
// side=1 conv + residual add + 1-centered RMSNorm.
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_grouped_conv_finish_add_norm(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device const bfloat* res_in      [[buffer(3)]],
    device const bfloat* norm_w      [[buffer(4)]],
    device bfloat* res_out           [[buffer(5)]],
    device bfloat* normed_out        [[buffer(6)]],
    constant DraftConvParams& p      [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[32];

    uint pos_in_blk = b % p.block_size;
    uint64_t row_off = (uint64_t)b * (uint64_t)p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * (uint64_t)p.H) : 0ull;
    uint64_t p_tap0_off = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * (uint64_t)p.num_groups;
    uint64_t p_tap1_off = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * (uint64_t)p.num_groups;
    uint64_t bk0_off = (1ull * 2ull + 0ull) * (uint64_t)p.H;
    uint64_t bk1_off = (1ull * 2ull + 1ull) * (uint64_t)p.H;

    int r_cnt = (int)((p.H + TG - 1u) / TG);
    float r_vals[R_MAX];
    float sum_sq = 0.0f;

    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = 0.0f;
        if (d < p.H) {
            uint g = d / p.group_size;
            float c0 = (float)base_kernel[bk0_off + d] + (float)proj[p_tap0_off + g];
            float cv = c0 * (float)x[row_off + d];
            if (pos_in_blk > 0u) {
                float c1 = (float)base_kernel[bk1_off + d] + (float)proj[p_tap1_off + g];
                cv = fma(c1, (float)x[prv_off + d], cv);
            }
            float cv_bf = (float)(bfloat)cv;
            val = (float)res_in[row_off + d] + cv_bf;
            bfloat res_bf = (bfloat)val;
            res_out[row_off + d] = res_bf;
            val = (float)res_bf;
        }
        r_vals[i] = val;
        sum_sq += val * val;
    }

    if (p.has_norm != 0u) {
        float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.H + p.eps);
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.H) {
                normed_out[row_off + d] = (bfloat)(r_vals[i] * rstd * (float)norm_w[d]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. draft_rms_norm_add_bf16:
// Qwen3 / DFlash2 1-centered fused residual add + RMSNorm.
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_rms_norm_add_bf16(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* res_in    [[buffer(1)]],
    device const bfloat* norm_w    [[buffer(2)]],
    device bfloat* res_out         [[buffer(3)]],
    device bfloat* normed_out      [[buffer(4)]],
    constant DraftRmsAddParams& p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[32];

    uint64_t base = (uint64_t)tgid * (uint64_t)p.D;
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    float v[R_MAX];
    float sum_sq = 0.0f;

    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = 0.0f;
        if (d < p.D) {
            val = (float)x[base + d];
            if (p.has_res != 0u) {
                val += (float)res_in[base + d];
            }
            bfloat rbf = (bfloat)val;
            res_out[base + d] = rbf;
            val = (float)rbf;
        }
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            normed_out[base + d] = (bfloat)(v[i] * rstd * (float)norm_w[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. draft_split_qkv_qk_norm_rope_d128:
// Fused unpack [B, (HQ + 2*HK) * 128] -> Q, K, V with QK-Norm + NeoX RoPE.
// Dispatch: grid = (ceil(B * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_split_qkv_qk_norm_rope_d128(
    device const bfloat* qkv_packed [[buffer(0)]],
    device bfloat* q_out            [[buffer(1)]],
    device bfloat* k_out            [[buffer(2)]],
    device bfloat* v_out            [[buffer(3)]],
    device const bfloat* q_norm_w   [[buffer(4)]],
    device const bfloat* k_norm_w   [[buffer(5)]],
    constant DraftQkRopeParams& p   [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint row_stride = heads_per_tok * 128u;
    device const bfloat* src = qkv_packed + (uint64_t)b * row_stride + (uint64_t)h * 128ull;

    uint i0 = lane, i1 = lane + 32u;
    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        device bfloat* dst = v_out + ((uint64_t)b * p.HK + vh) * 128ull;
        dst[i0]       = src[i0];
        dst[i1]       = src[i1];
        dst[i0 + 64u] = src[i0 + 64u];
        dst[i1 + 64u] = src[i1 + 64u];
        return;
    }

    uint pos = p.pos_offset + b;
    float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
    float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
    float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
    float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

    bool is_q = (h < p.HQ);
    device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
    float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
    float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
    x0 = (float)(bfloat)(x0 * rstd * (float)nw[i0]);
    x1 = (float)(bfloat)(x1 * rstd * (float)nw[i1]);
    x2 = (float)(bfloat)(x2 * rstd * (float)nw[i0 + 64u]);
    x3 = (float)(bfloat)(x3 * rstd * (float)nw[i1 + 64u]);

    device bfloat* dst = is_q
        ? (q_out + ((uint64_t)b * p.HQ + h) * 128ull)
        : (k_out + ((uint64_t)b * p.HK + (h - p.HQ)) * 128ull);
    dst[i0]       = (bfloat)(x0 * c0 - x2 * s0);
    dst[i1]       = (bfloat)(x1 * c1 - x3 * s1);
    dst[i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
    dst[i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
}

// ----------------------------------------------------------------------------
// 6. draft_qwen3_attn_d128:
// Non-causal GQA FlashAttention for DFlash2 (HQ=32, HK=4, D=128) over:
//   - cached ctx SWA-2048 ring KV [p_min .. ctx_len - 1]
//   - plus in-block (k_blk, v_blk)[0 .. B - 1]
// Dispatch: grid = (HQ, B, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_qwen3_attn_d128(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* k_blk    [[buffer(3)]],
    device const bfloat* v_blk    [[buffer(4)]],
    device bfloat* out            [[buffer(5)]],
    constant DraftAttnParams& p   [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;

    uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 128ull;
    float q0 = (float)Q[q_off + lane]       * p.attn_scale;
    float q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
    float q2 = (float)Q[q_off + lane + 64u] * p.attn_scale;
    float q3 = (float)Q[q_off + lane + 96u] * p.attn_scale;

    uint q_pos = p.ctx_len + b;
    uint p_min = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p_min > p.ctx_len) p_min = p.ctx_len;
    uint ctx_cnt = p.ctx_len - p_min;
    uint blk_cnt = (p.is_causal != 0u) ? (b + 1u) : p.B;
    uint total_k = ctx_cnt + blk_cnt;

    uint chunk = (total_k + 7u) >> 3;
    uint k_start = min(sg * chunk, total_k);
    uint k_end   = min((sg + 1u) * chunk, total_k);

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (ki < ctx_cnt) {
            uint pos_k = p_min + ki;
            uint slot = pos_k % p.kv_capacity;
            uint64_t off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 128ull;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            uint jb = ki - ctx_cnt;
            uint64_t off = ((uint64_t)jb * (uint64_t)p.HK + (uint64_t)kh) * 128ull;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = simd_sum(
            q0 * (float)kp[lane] + q1 * (float)kp[lane + 32u] +
            q2 * (float)kp[lane + 64u] + q3 * (float)kp[lane + 96u]
        );
        float m_new = max(m_i, dot);
        float alpha = (l_i > 0.0f) ? metal::precise::exp(m_i - m_new) : 0.0f;
        float pw = metal::precise::exp(dot - m_new);
        l_i = l_i * alpha + pw;
        o0 = o0 * alpha + pw * (float)vp[lane];
        o1 = o1 * alpha + pw * (float)vp[lane + 32u];
        o2 = o2 * alpha + pw * (float)vp[lane + 64u];
        o3 = o3 * alpha + pw * (float)vp[lane + 96u];
        m_i = m_new;
    }

    threadgroup float sm_o[8][128];
    threadgroup float2 sm_ml[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    sm_o[sg][lane]       = o0 * inv_l;
    sm_o[sg][lane + 32u] = o1 * inv_l;
    sm_o[sg][lane + 64u] = o2 * inv_l;
    sm_o[sg][lane + 96u] = o3 * inv_l;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = -1e38f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) m_max = max(m_max, sm_ml[s].x);
        }
        float l_sum = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = ml.y * metal::precise::exp(ml.x - m_max);
                l_sum += w;
                fo0 = fma(w, sm_o[s][lane],       fo0);
                fo1 = fma(w, sm_o[s][lane + 32u], fo1);
                fo2 = fma(w, sm_o[s][lane + 64u], fo2);
                fo3 = fma(w, sm_o[s][lane + 96u], fo3);
            }
        }
        float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out[q_off + lane]       = (bfloat)(fo0 * finv);
        out[q_off + lane + 32u] = (bfloat)(fo1 * finv);
        out[q_off + lane + 64u] = (bfloat)(fo2 * finv);
        out[q_off + lane + 96u] = (bfloat)(fo3 * finv);
    }
}

// ----------------------------------------------------------------------------
// 7. draft_swiglu_fused_bf16:
// Fused SwiGLU on row-concatenated gate_up [B, 2*N] -> out [B, N]
// Dispatch: grid = (ceil(B * N / 256), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_swiglu_fused_bf16(
    device const bfloat* gate_up       [[buffer(0)]],
    device bfloat* out                 [[buffer(1)]],
    constant DraftFusedSwigluParams& p [[buffer(2)]],
    uint gid                           [[thread_position_in_grid]]
) {
    uint total = p.B * p.N;
    if (gid >= total) return;
    uint b = gid / p.N;
    uint d = gid - b * p.N;
    uint64_t row = (uint64_t)b * (2ull * (uint64_t)p.N);
    float g = (float)gate_up[row + d];
    float u = (float)gate_up[row + (uint64_t)p.N + d];
    out[gid] = (bfloat)(silu_f32(g) * u);
}

// ----------------------------------------------------------------------------
// 8. draft_scatter_stacked_ctx_kv_layer_d128:
// Scatter stacked 5-layer [B, 5 * 2 * HK * 128] context KV output for ONE layer `layer_idx`
// into k_cache / v_cache SWA ring buffers with Qwen3 k_norm + NeoX RoPE.
// Dispatch: grid = (ceil(B * 2 * HK / 8), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_scatter_stacked_ctx_kv_layer_d128(
    device const bfloat* stacked_kv   [[buffer(0)]],
    device const bfloat* k_norm_w     [[buffer(1)]],
    device bfloat* k_cache            [[buffer(2)]],
    device bfloat* v_cache            [[buffer(3)]],
    constant DraftStackedCtxParams& p [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint row_stride = p.num_layers * 2u * p.HK * 128u;
    uint layer_col_off = p.layer_idx * 2u * p.HK * 128u;
    device const bfloat* src = stacked_kv + (uint64_t)b * row_stride + layer_col_off + (uint64_t)h * 128ull;

    uint pos = p.pos_offset + b;
    uint slot = pos % p.kv_capacity;
    uint i0 = lane, i1 = lane + 32u;

    if (h < p.HK) {
        float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
        float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
        x0 = (float)(bfloat)(x0 * rstd * (float)k_norm_w[i0]);
        x1 = (float)(bfloat)(x1 * rstd * (float)k_norm_w[i1]);
        x2 = (float)(bfloat)(x2 * rstd * (float)k_norm_w[i0 + 64u]);
        x3 = (float)(bfloat)(x3 * rstd * (float)k_norm_w[i1 + 64u]);

        float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
        float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
        float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
        float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

        uint64_t dst_off = ((uint64_t)h * p.kv_capacity + slot) * 128ull;
        k_cache[dst_off + i0]       = (bfloat)(x0 * c0 - x2 * s0);
        k_cache[dst_off + i1]       = (bfloat)(x1 * c1 - x3 * s1);
        k_cache[dst_off + i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
        k_cache[dst_off + i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
    } else {
        uint kh = h - p.HK;
        uint64_t dst_off = ((uint64_t)kh * p.kv_capacity + slot) * 128ull;
        v_cache[dst_off + i0]       = src[i0];
        v_cache[dst_off + i1]       = src[i1];
        v_cache[dst_off + i0 + 64u] = src[i0 + 64u];
        v_cache[dst_off + i1 + 64u] = src[i1 + 64u];
    }
}

// ----------------------------------------------------------------------------
// 9. draft_gemv_q4_0:
// Draft-only Planar Q4_0 (group-32, 16-byte aligned q4 + fp16 scales) batched GEMV.
// Target inference remains 100% bit-exact BF16; Q4_0 applies strictly to DFlash2 drafter
// weights, freeing ~2.26 GiB/rank for Tier-1 BF16 experts & cutting draft latency ~2x.
// Layout:
//   W[0 .. scale_off)  : uint4[N * (K / 32)] (each uint4 = 32 packed 4-bit biased nibbles)
//   W[scale_off ..)    : half[N * (K / 32)]  (1 FP16 scale per 32-weight group)
// Dispatch: grid = (ceil(N / 4), ceil(M / 8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
struct DraftQ4Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _p0;
    uint64_t scale_off;
};

template <uint BN>
static inline void draft_gemv_q4_0_impl(
    device const bfloat* X,
    device const uchar* W,
    device bfloat* Y,
    constant DraftQ4Params& p,
    uint b0,
    uint row,
    uint lane
) {
    float acc[BN];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) acc[b] = 0.0f;

    uint n_groups = p.K >> 5;
    device const uint4* q4_row = (device const uint4*)(W + (uint64_t)row * (uint64_t)(p.K >> 1));
    device const half* sc_row = (device const half*)(W + p.scale_off + (uint64_t)row * (uint64_t)n_groups * 2ull);

    for (uint g = lane; g < n_groups; g += 32u) {
        uint4 qv = q4_row[g];
        float sc = (float)sc_row[g];
        uint k_base = g << 5;

        float grp[BN];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) grp[b] = 0.0f;

        uint words[4] = { qv.x, qv.y, qv.z, qv.w };
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint w = words[u];
            float4 w0 = float4(
                (float)((w >>  0u) & 0xFu) - 8.0f,
                (float)((w >>  4u) & 0xFu) - 8.0f,
                (float)((w >>  8u) & 0xFu) - 8.0f,
                (float)((w >> 12u) & 0xFu) - 8.0f
            );
            float4 w1 = float4(
                (float)((w >> 16u) & 0xFu) - 8.0f,
                (float)((w >> 20u) & 0xFu) - 8.0f,
                (float)((w >> 24u) & 0xFu) - 8.0f,
                (float)((w >> 28u) & 0xFu) - 8.0f
            );
            uint k = k_base + (u << 3);
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < BN; ++b) {
                ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k);
                grp[b] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
            }
        }
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            acc[b] = fma(grp[b], sc, acc[b]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)sum;
        }
    }
}

kernel void draft_gemv_q4_0(
    device const bfloat* X        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device bfloat* Y              [[buffer(2)]],
    constant DraftQ4Params& p     [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    switch (b_cnt) {
        case 1u: draft_gemv_q4_0_impl<1u>(X, W, Y, p, b0, row, lane); break;
        case 2u: draft_gemv_q4_0_impl<2u>(X, W, Y, p, b0, row, lane); break;
        case 3u: draft_gemv_q4_0_impl<3u>(X, W, Y, p, b0, row, lane); break;
        case 4u: draft_gemv_q4_0_impl<4u>(X, W, Y, p, b0, row, lane); break;
        case 5u: draft_gemv_q4_0_impl<5u>(X, W, Y, p, b0, row, lane); break;
        case 6u: draft_gemv_q4_0_impl<6u>(X, W, Y, p, b0, row, lane); break;
        case 7u: draft_gemv_q4_0_impl<7u>(X, W, Y, p, b0, row, lane); break;
        default: draft_gemv_q4_0_impl<8u>(X, W, Y, p, b0, row, lane); break;
    }
}

// ============================================================================
// 10. Move 37 R6-3: Batched Multi-Slot DFlash2 Kernels (c = 2..16 in ONE pass!)
//     Reads DFlash2 Q4_0 weights ONCE across all active streams (`B = N * 8`).
//     100% bit-exact with calling single-slot kernels per stream!
// ============================================================================

struct DraftGatherPredParams {
    uint32_t n_slots;
    uint32_t k_per_slot;
    uint32_t block_size; // 8
    uint32_t H;          // 8192
};

// Gathers rows `blk * block_size + 1 + k` -> `blk * k_per_slot + k` in BF16 (ushort4).
// Dispatch: grid = (ceil(n_slots * k_per_slot * (H/4) / 256), 1, 1), tg = (256, 1, 1)
kernel void draft_gather_pred_rows_bf16(
    device const ushort4* src         [[buffer(0)]],
    device ushort4* dst               [[buffer(1)]],
    constant DraftGatherPredParams& p [[buffer(2)]],
    uint gid                          [[thread_position_in_grid]]
) {
    uint h4 = p.H >> 2;
    uint total_rows = p.n_slots * p.k_per_slot;
    uint total = total_rows * h4;
    if (gid >= total) return;
    uint dst_row = gid / h4;
    uint c = gid - dst_row * h4;
    uint blk = dst_row / p.k_per_slot;
    uint k = dst_row - blk * p.k_per_slot;
    uint src_row = blk * p.block_size + 1u + k;
    dst[gid] = src[(uint64_t)src_row * (uint64_t)h4 + (uint64_t)c];
}

// Multi-slot QKV unpack + QK-Norm + NeoX RoPE using per-block packed `(slot_id << 24) | ctx_len`.
// p._p0 = block_size (8).
// Dispatch: grid = (ceil(B * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1)
kernel void draft_split_qkv_qk_norm_rope_d128_ms(
    device const bfloat* qkv_packed    [[buffer(0)]],
    device bfloat* q_out               [[buffer(1)]],
    device bfloat* k_out               [[buffer(2)]],
    device bfloat* v_out               [[buffer(3)]],
    device const bfloat* q_norm_w      [[buffer(4)]],
    device const bfloat* k_norm_w      [[buffer(5)]],
    device const uint32_t* blk_meta    [[buffer(6)]],
    constant DraftQkRopeParams& p      [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint row_stride = heads_per_tok * 128u;
    device const bfloat* src = qkv_packed + (uint64_t)b * row_stride + (uint64_t)h * 128ull;

    uint i0 = lane, i1 = lane + 32u;
    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        device bfloat* dst = v_out + ((uint64_t)b * p.HK + vh) * 128ull;
        dst[i0]       = src[i0];
        dst[i1]       = src[i1];
        dst[i0 + 64u] = src[i0 + 64u];
        dst[i1 + 64u] = src[i1 + 64u];
        return;
    }

    uint blk_sz = (p._p0 != 0u) ? p._p0 : 8u;
    uint blk = b / blk_sz;
    uint in_blk = b - blk * blk_sz;
    uint ctx_len = blk_meta[blk] & 0x00FFFFFFu;
    uint pos = ctx_len + in_blk;

    float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
    float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
    float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
    float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

    bool is_q = (h < p.HQ);
    device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
    float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
    float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
    x0 = (float)(bfloat)(x0 * rstd * (float)nw[i0]);
    x1 = (float)(bfloat)(x1 * rstd * (float)nw[i1]);
    x2 = (float)(bfloat)(x2 * rstd * (float)nw[i0 + 64u]);
    x3 = (float)(bfloat)(x3 * rstd * (float)nw[i1 + 64u]);

    device bfloat* dst = is_q
        ? (q_out + ((uint64_t)b * p.HQ + h) * 128ull)
        : (k_out + ((uint64_t)b * p.HK + (h - p.HQ)) * 128ull);
    dst[i0]       = (bfloat)(x0 * c0 - x2 * s0);
    dst[i1]       = (bfloat)(x1 * c1 - x3 * s1);
    dst[i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
    dst[i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
}

// Multi-slot non-causal GQA FlashAttention for DFlash2 across N concurrent slots (`B = N * 8`).
// k_cache / v_cache point to slot 0 base of `[MAX_DRAFT_SLOTS, HK, kv_capacity, 128]`.
// blk_meta[blk] = (slot_id << 24) | ctx_len. p._p0 = block_size (8).
// Dispatch: grid = (HQ, B, 1), tg = (256, 1, 1)
kernel void draft_qwen3_attn_d128_ms(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* k_blk      [[buffer(3)]],
    device const bfloat* v_blk      [[buffer(4)]],
    device bfloat* out              [[buffer(5)]],
    device const uint32_t* blk_meta [[buffer(6)]],
    constant DraftAttnParams& p     [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;

    uint blk_sz = (p._p0 != 0u) ? p._p0 : 8u;
    uint blk = b / blk_sz;
    uint in_blk = b - blk * blk_sz;
    uint packed = blk_meta[blk];
    uint sid = packed >> 24;
    uint ctx_len = packed & 0x00FFFFFFu;

    uint64_t slot_elem_off = (uint64_t)sid * (uint64_t)p.HK * (uint64_t)p.kv_capacity * 128ull;
    device const bfloat* kc = k_cache + slot_elem_off;
    device const bfloat* vc = v_cache + slot_elem_off;

    uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 128ull;
    float q0 = (float)Q[q_off + lane]       * p.attn_scale;
    float q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
    float q2 = (float)Q[q_off + lane + 64u] * p.attn_scale;
    float q3 = (float)Q[q_off + lane + 96u] * p.attn_scale;

    uint q_pos = ctx_len + in_blk;
    uint p_min = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p_min > ctx_len) p_min = ctx_len;
    uint ctx_cnt = ctx_len - p_min;
    uint blk_cnt = (p.is_causal != 0u) ? (in_blk + 1u) : blk_sz;
    uint total_k = ctx_cnt + blk_cnt;

    uint chunk = (total_k + 7u) >> 3;
    uint k_start = min(sg * chunk, total_k);
    uint k_end   = min((sg + 1u) * chunk, total_k);

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (ki < ctx_cnt) {
            uint pos_k = p_min + ki;
            uint slot = pos_k % p.kv_capacity;
            uint64_t off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 128ull;
            kp = kc + off;
            vp = vc + off;
        } else {
            uint jb = blk * blk_sz + (ki - ctx_cnt);
            uint64_t off = ((uint64_t)jb * (uint64_t)p.HK + (uint64_t)kh) * 128ull;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = simd_sum(
            q0 * (float)kp[lane] + q1 * (float)kp[lane + 32u] +
            q2 * (float)kp[lane + 64u] + q3 * (float)kp[lane + 96u]
        );
        float m_new = max(m_i, dot);
        float alpha = (l_i > 0.0f) ? metal::precise::exp(m_i - m_new) : 0.0f;
        float pw = metal::precise::exp(dot - m_new);
        l_i = l_i * alpha + pw;
        o0 = o0 * alpha + pw * (float)vp[lane];
        o1 = o1 * alpha + pw * (float)vp[lane + 32u];
        o2 = o2 * alpha + pw * (float)vp[lane + 64u];
        o3 = o3 * alpha + pw * (float)vp[lane + 96u];
        m_i = m_new;
    }

    threadgroup float sm_o[8][128];
    threadgroup float2 sm_ml[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    sm_o[sg][lane]       = o0 * inv_l;
    sm_o[sg][lane + 32u] = o1 * inv_l;
    sm_o[sg][lane + 64u] = o2 * inv_l;
    sm_o[sg][lane + 96u] = o3 * inv_l;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = -1e38f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) m_max = max(m_max, sm_ml[s].x);
        }
        float l_sum = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = ml.y * metal::precise::exp(ml.x - m_max);
                l_sum += w;
                fo0 = fma(w, sm_o[s][lane],       fo0);
                fo1 = fma(w, sm_o[s][lane + 32u], fo1);
                fo2 = fma(w, sm_o[s][lane + 64u], fo2);
                fo3 = fma(w, sm_o[s][lane + 96u], fo3);
            }
        }
        float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out[q_off + lane]       = (bfloat)(fo0 * finv);
        out[q_off + lane + 32u] = (bfloat)(fo1 * finv);
        out[q_off + lane + 64u] = (bfloat)(fo2 * finv);
        out[q_off + lane + 96u] = (bfloat)(fo3 * finv);
    }
}

// Multi-slot stacked context KV scatter: row_meta[b] = (slot_id << 24) | pos (0xFFFFFFFFu = skip!).
// Dispatch: grid = (ceil(B * 2 * HK / 8), 1, 1), tg = (256, 1, 1)
kernel void draft_scatter_stacked_ctx_kv_layer_d128_ms(
    device const bfloat* stacked_kv   [[buffer(0)]],
    device const bfloat* k_norm_w     [[buffer(1)]],
    device bfloat* k_cache            [[buffer(2)]],
    device bfloat* v_cache            [[buffer(3)]],
    device const uint32_t* row_meta   [[buffer(4)]],
    constant DraftStackedCtxParams& p [[buffer(5)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint packed = row_meta[b];
    if (packed == 0xFFFFFFFFu) return;

    uint h = idx - b * heads_per_tok;
    uint row_stride = p.num_layers * 2u * p.HK * 128u;
    uint layer_col_off = p.layer_idx * 2u * p.HK * 128u;
    device const bfloat* src = stacked_kv + (uint64_t)b * row_stride + layer_col_off + (uint64_t)h * 128ull;

    uint sid = packed >> 24;
    uint pos = packed & 0x00FFFFFFu;
    uint slot = pos % p.kv_capacity;
    uint64_t slot_elem_off = (uint64_t)sid * (uint64_t)p.HK * (uint64_t)p.kv_capacity * 128ull;
    uint i0 = lane, i1 = lane + 32u;

    if (h < p.HK) {
        float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
        float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
        x0 = (float)(bfloat)(x0 * rstd * (float)k_norm_w[i0]);
        x1 = (float)(bfloat)(x1 * rstd * (float)k_norm_w[i1]);
        x2 = (float)(bfloat)(x2 * rstd * (float)k_norm_w[i0 + 64u]);
        x3 = (float)(bfloat)(x3 * rstd * (float)k_norm_w[i1 + 64u]);

        float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
        float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
        float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
        float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

        uint64_t dst_off = slot_elem_off + ((uint64_t)h * p.kv_capacity + slot) * 128ull;
        k_cache[dst_off + i0]       = (bfloat)(x0 * c0 - x2 * s0);
        k_cache[dst_off + i1]       = (bfloat)(x1 * c1 - x3 * s1);
        k_cache[dst_off + i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
        k_cache[dst_off + i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
    } else {
        uint kh = h - p.HK;
        uint64_t dst_off = slot_elem_off + ((uint64_t)kh * p.kv_capacity + slot) * 128ull;
        v_cache[dst_off + i0]       = src[i0];
        v_cache[dst_off + i1]       = src[i1];
        v_cache[dst_off + i0 + 64u] = src[i0 + 64u];
        v_cache[dst_off + i1 + 64u] = src[i1 + 64u];
    }
}
