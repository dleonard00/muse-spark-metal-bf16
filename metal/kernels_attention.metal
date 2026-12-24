#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_attention.metal — QK-Norm, RoPE, FlashDecode & NAX FlashPrefill
// ============================================================================

struct QkNormRopeParams {
    uint32_t B;
    uint32_t HQ;          // 64 per rank
    uint32_t HK;          // 8 per rank
    uint32_t D;           // 64
    uint32_t pos_offset;  // current KV offset before storing these B tokens
    uint32_t kv_capacity; // ring capacity for SWA or max_ctx for full
    uint32_t use_rope;    // 1 = SWA RoPE, 0 = NoPE
    uint32_t is_sliding;  // 1 = modulo ring slot, 0 = linear slot
    uint32_t kv_mode;     // 0 = BF16, 1 = FP8, 2 = Q4
    float eps;            // 1e-5
    float query_scale;    // 5.4730064863875
    float log2_base;      // log2(500000.0)
    uint32_t tree_mode;   // 0 = linear (pos_offset + n), 1 = tree (pos_offset + tree_depths[n])
    uint32_t tree_depths[16];
    uint32_t ms_full_stride; // 0 => 8192 (elastic c<=8: 16384, c=9..16: 8192)
    uint32_t ms_swa_stride;  // 0 => 2560 (elastic c<=8: 2176,  c=9..16: 1088)
};

struct FlashDecodeParams {
    uint32_t B;
    uint32_t HQ;              // 64 per rank
    uint32_t HK;              // 8 per rank
    uint32_t D;               // 64
    uint32_t pos_offset;      // KV offset of token b=0 (q_pos = pos_offset + b)
    uint32_t window_size;     // 2048 for SWA
    uint32_t kv_capacity;     // physical KV stride per head
    uint32_t is_sliding;      // 1 = SWA window + ring modulo
    uint32_t kv_mode;         // 0 = BF16, 1 = FP8, 2 = Q4
    uint32_t num_splits;      // Split-K factor (>= 1)
    uint32_t gate_row_stride; // 2*(HQ+HK)*D when reading gate in-place from qkvg
    uint32_t gate_col_offset; // (HQ+2*HK)*D when in-place from qkvg
    float attn_scale;         // 1 / sqrt(64) = 0.125
    float rms_eps;            // 1e-5
    uint32_t tree_mode;       // 0 = linear causal, 1 = arbitrary tree mask (B <= 16)
    uint32_t tree_depths[16];
    uint32_t tree_masks[16];  // bit j = 1 iff tree node j is ancestor of node b (or j == b)
    uint32_t ms_full_stride;  // 0 => 8192
    uint32_t ms_swa_stride;   // 0 => 2560
};

struct KvCompactLayerDesc {
    uint64_t k_addr;
    uint64_t v_addr;
    uint64_t k_scales_addr;
    uint64_t v_scales_addr;
    uint32_t kv_capacity;
    uint32_t is_sliding;
};

struct KvCompactParams {
    uint32_t HK;
    uint32_t num_layers;
    uint32_t pos_before;
    uint32_t kv_mode;
    uint32_t n_keep;
    uint32_t _pad;
    uint32_t path[16];
};

struct FlashPrefillParams {
    uint32_t B;               // query tokens in this chunk
    uint32_t HQ;              // 64 per rank
    uint32_t HK;              // 8 per rank
    uint32_t D;               // 64
    uint32_t pos_offset;      // cached prefix length before this chunk
    uint32_t window_size;     // 2048 for SWA
    uint32_t kv_capacity;     // physical KV stride per head
    uint32_t is_sliding;      // 1 = SWA window + ring modulo
    uint32_t kv_mode;         // 0 = BF16, 1 = FP8, 2 = Q4
    uint32_t gate_row_stride; // 2*(HQ+HK)*D when in-place in qkvg
    uint32_t gate_col_offset; // (HQ+2*HK)*D when in-place in qkvg
    float attn_scale;         // 1 / sqrt(64) = 0.125
    float rms_eps;            // 1e-5
    uint32_t _pad;
};

struct QkNormRopePagedParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t kv_capacity;
    uint32_t use_rope;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t max_pages_per_seq;
    uint32_t single_slot_id;
    uint32_t batched_pos;
    float eps;
    float query_scale;
    float log2_base;
    uint32_t _pad;
};

struct FlashDecodePagedParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t window_size;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t num_splits;
    uint32_t gate_row_stride;
    uint32_t gate_col_offset;
    uint32_t max_pages_per_seq;
    uint32_t single_slot_id;
    uint32_t batched_pos;
    uint32_t _pad;
    float attn_scale;
    float rms_eps;
};

struct FlashPrefillPagedParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t window_size;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t gate_row_stride;
    uint32_t gate_col_offset;
    uint32_t max_pages_per_seq;
    uint32_t slot_id;
    uint32_t _pad;
    float attn_scale;
    float rms_eps;
};

// ----------------------------------------------------------------------------
// 1. qk_norm_rope_kv_store:
// Splits fused qkvg [B, 2*(HQ+HK)*D], applies head-wise RMSNorm + Q scale +
// neighbor-interleaved RoPE (2i, 2i+1), writes Q [B, HQ, D] BF16, and stores
// K & V into head-major KV cache [HK, kv_capacity, D].
// Dispatch: grid = (ceil(B * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1) [8 SGs]
// ----------------------------------------------------------------------------
kernel void qk_norm_rope_kv_store(
    device const bfloat* qkvg    [[buffer(0)]],
    device bfloat* q_out         [[buffer(1)]],
    device uchar* k_cache        [[buffer(2)]],
    device uchar* v_cache        [[buffer(3)]],
    device half2* k_scales       [[buffer(4)]],
    device half2* v_scales       [[buffer(5)]],
    constant QkNormRopeParams& p [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint row_stride = 2u * (p.HQ + p.HK) * p.D;
    device const bfloat* x = qkvg + (uint64_t)n * (uint64_t)row_stride + (uint64_t)h * (uint64_t)p.D;

    uint slot_pos = p.pos_offset + n;
    uint pos = (p.tree_mode != 0u && n < 16u) ? (p.pos_offset + p.tree_depths[n]) : slot_pos;
    uint slot = (p.is_sliding != 0u) ? (slot_pos % p.kv_capacity) : slot_pos;

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t head_slot = (uint64_t)vh * (uint64_t)p.kv_capacity + (uint64_t)slot;
        float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
        float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
        store_kv_head_d64(v_cache, v_scales, head_slot, p.kv_mode, lane, v0, v1);
        return;
    }

    float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
    float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
    float sum_sq = v0 * v0 + v1 * v1;
    float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / (float)p.D + p.eps);

    bfloat y0 = (bfloat)(v0 * rstd);
    bfloat y1 = (bfloat)(v1 * rstd);
    if (h < p.HQ) {
        y0 = (bfloat)((float)y0 * p.query_scale);
        y1 = (bfloat)((float)y1 * p.query_scale);
    }

    if (p.use_rope != 0u) {
        float fpos = (float)pos;
        float half_d = (float)(p.D >> 1);

        {
            float self = (float)y0;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(lane >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y0 = (bfloat)(((lane & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
        {
            uint d1 = lane + 32u;
            float self = (float)y1;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(d1 >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y1 = (bfloat)(((d1 & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
    }

    if (h < p.HQ) {
        uint64_t q_off = ((uint64_t)n * (uint64_t)p.HQ + (uint64_t)h) * (uint64_t)p.D;
        if (lane < p.D) q_out[q_off + lane] = y0;
        if (lane + 32u < p.D) q_out[q_off + lane + 32u] = y1;
    } else {
        uint kh = h - p.HQ;
        uint64_t head_slot = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
        store_kv_head_d64(k_cache, k_scales, head_slot, p.kv_mode, lane, (float)y0, (float)y1);
    }
}

// ----------------------------------------------------------------------------
// 2a. flash_decode_gqa_gate (single-pass decode + fused o_norm + sigmoid(gate))
// Dispatch: grid = (HK, B, 1), tg = (256, 1, 1) [8 SIMD groups]
// ----------------------------------------------------------------------------
kernel void flash_decode_gqa_gate(
    device const bfloat* Q        [[buffer(0)]],
    device const uchar* k_cache   [[buffer(1)]],
    device const uchar* v_cache   [[buffer(2)]],
    device const half2* k_scales  [[buffer(3)]],
    device const half2* v_scales  [[buffer(4)]],
    device const bfloat* gate_buf [[buffer(5)]],
    device bfloat* out            [[buffer(6)]],
    constant FlashDecodeParams& p [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos = (p.tree_mode != 0u && b < 16u) ? (p.pos_offset + p.tree_depths[b]) : (p.pos_offset + b);
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = (p.tree_mode != 0u) ? (p.pos_offset + p.B) : (q_pos + 1u);
    uint t_mask = (p.tree_mode != 0u && b < 16u) ? p.tree_masks[b] : 0xFFFFu;

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = p_start; kp < p_end; kp += 8u) {
            uint tile_cnt = min(8u, p_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint slot = (p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    if (p.tree_mode != 0u) {
                        uint pos_t = kp + t;
                        if (pos_t >= p.pos_offset) {
                            uint j = pos_t - p.pos_offset;
                            if (j >= 16u || ((t_mask >> j) & 1u) == 0u) continue;
                        }
                    }
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            o0 *= inv_l;
            o1 *= inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

// ----------------------------------------------------------------------------
// 2b. flash_decode_splitk (Stage 1 of Split-K FlashDecoding)
// Dispatch: grid = (num_splits, HK, B), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void flash_decode_splitk(
    device const bfloat* Q        [[buffer(0)]],
    device const uchar* k_cache   [[buffer(1)]],
    device const uchar* v_cache   [[buffer(2)]],
    device const half2* k_scales  [[buffer(3)]],
    device const half2* v_scales  [[buffer(4)]],
    device float* partial_o       [[buffer(5)]],
    device float2* partial_ml     [[buffer(6)]],
    constant FlashDecodeParams& p [[buffer(7)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x;
    uint kh = tgid.y;
    uint b  = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos = (p.tree_mode != 0u && b < 16u) ? (p.pos_offset + p.tree_depths[b]) : (p.pos_offset + b);
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = (p.tree_mode != 0u) ? (p.pos_offset + p.B) : (q_pos + 1u);
    uint t_mask = (p.tree_mode != 0u && b < 16u) ? p.tree_masks[b] : 0xFFFFu;
    uint total_len = p_end - p_start;

    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = sp_start; kp < sp_end; kp += 8u) {
            uint tile_cnt = min(8u, sp_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint slot = (p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    if (p.tree_mode != 0u) {
                        uint pos_t = kp + t;
                        if (pos_t >= p.pos_offset) {
                            uint j = pos_t - p.pos_offset;
                            if (j >= 16u || ((t_mask >> j) & 1u) == 0u) continue;
                        }
                    }
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            partial_o[idx * 64ull + lane]       = o0 * inv_l;
            partial_o[idx * 64ull + lane + 32u] = o1 * inv_l;
            if (lane == 0u) {
                partial_ml[idx] = float2(m_i, l_i);
            }
        }
    }
}

kernel void kv_compact_tree_path(
    device const KvCompactLayerDesc* layers [[buffer(0)]],
    constant KvCompactParams& p             [[buffer(1)]],
    uint2 tgid                              [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]]
) {
    uint kh = tgid.x;
    uint l  = tgid.y;
    if (kh >= p.HK || l >= p.num_layers || tid >= 32u) return;
    KvCompactLayerDesc ld = layers[l];
    device uchar* k_cache = (device uchar*)ld.k_addr;
    device uchar* v_cache = (device uchar*)ld.v_addr;
    device half2* k_scales = (device half2*)ld.k_scales_addr;
    device half2* v_scales = (device half2*)ld.v_scales_addr;
    for (uint i = 1u; i < p.n_keep; ++i) {
        uint src_node = p.path[i];
        if (src_node == i) continue;
        uint src_pos = p.pos_before + src_node;
        uint dst_pos = p.pos_before + i;
        uint src_slot = (ld.is_sliding != 0u) ? (src_pos % ld.kv_capacity) : src_pos;
        uint dst_slot = (ld.is_sliding != 0u) ? (dst_pos % ld.kv_capacity) : dst_pos;
        uint64_t hs_src = (uint64_t)kh * (uint64_t)ld.kv_capacity + (uint64_t)src_slot;
        uint64_t hs_dst = (uint64_t)kh * (uint64_t)ld.kv_capacity + (uint64_t)dst_slot;
        if (p.kv_mode == KV_MODE_BF16) {
            device uint32_t* kp = (device uint32_t*)k_cache;
            device uint32_t* vp = (device uint32_t*)v_cache;
            kp[hs_dst * 32ull + tid] = kp[hs_src * 32ull + tid];
            vp[hs_dst * 32ull + tid] = vp[hs_src * 32ull + tid];
        } else if (p.kv_mode == KV_MODE_FP8) {
            device uint16_t* kp = (device uint16_t*)k_cache;
            device uint16_t* vp = (device uint16_t*)v_cache;
            kp[hs_dst * 32ull + tid] = kp[hs_src * 32ull + tid];
            vp[hs_dst * 32ull + tid] = vp[hs_src * 32ull + tid];
        } else {
            k_cache[hs_dst * 32ull + tid] = k_cache[hs_src * 32ull + tid];
            v_cache[hs_dst * 32ull + tid] = v_cache[hs_src * 32ull + tid];
            if (tid == 0u) {
                k_scales[hs_dst] = k_scales[hs_src];
                v_scales[hs_dst] = v_scales[hs_src];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2c. flash_decode_reduce_gate (Stage 2 of Split-K + fused o_norm + sigmoid(gate))
// Dispatch: grid = (ceil(B * HQ / 8), 1, 1), tg = (256, 1, 1) [1 SG per (b, qh)]
// ----------------------------------------------------------------------------
kernel void flash_decode_reduce_gate(
    device const float* partial_o  [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const bfloat* gate_buf  [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant FlashDecodeParams& p  [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 8u + sg;
    if (row >= p.B * p.HQ) return;

    uint b  = row / p.HQ;
    uint qh = row - b * p.HQ;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
        float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            m_max = max(m_max, ml.x);
        }
    }

    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
        float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            float w = ml.y * metal::precise::exp(ml.x - m_max);
            l_sum += w;
            o0 = fma(w, partial_o[idx * 64ull + lane], o0);
            o1 = fma(w, partial_o[idx * 64ull + lane + 32u], o1);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;

    float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
    uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
    float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
    float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

    uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
    out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
    out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
}

// ----------------------------------------------------------------------------
// 3. flash_prefill_gqa_gate (Metal 4.1 NAX Tensor-Core FlashAttention-2)
// BQ=32, BK=32, D=64, causal + SWA-2048 ring + fused o_norm + sigmoid(gate).
// Dispatch: grid = (ceil(B/32), HQ, 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
kernel void flash_prefill_gqa_gate(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 32u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(32u, p.B - q_base);

    uint q_base64 = q_base & ~63u;
    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base64 + 1u) > p.window_size)
                     ? (p.pos_offset + q_base64 + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 32,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][64];
    threadgroup bfloat smKV[32][64];
    threadgroup float  smS[32][32];
    threadgroup bfloat smP[32][32];
    threadgroup float  smO[32][64];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],  extents<int32_t, 64, 32>());
    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(&smS[0][0],  extents<int32_t, 32, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smP[0][0],  extents<int32_t, 32, 32>());
    auto tO  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smO[0][0],  extents<int32_t, 64, 32>());

    uint qr = tid >> 2;
    uint qc = (tid & 3u) << 4;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    for (uint j = 0u; j < 16u; ++j) smO[qr][qc + j] = 0.0f;
    if (tid < 32u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 32u) {
        uint tile_cnt = min(32u, p_max - kp);

        for (uint pass = 0u; pass < 8u; ++pass) {
            uint t = pass * 4u + sg;
            if (t < tile_cnt) {
                uint k_pos = kp + t;
                uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                smKV[t][lane]       = (bfloat)k0;
                smKV[t][lane + 32u] = (bfloat)k1;
            } else {
                smKV[t][lane]       = (bfloat)0.0f;
                smKV[t][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_pos = kp + lane;
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool valid_k = (lane < tile_cnt) && (k_pos <= q_pos) &&
                               ((p.is_sliding == 0u) || (q_pos < k_pos + p.window_size));
                float s = valid_k ? (smS[r][lane] * qscale) : -1e38f;
                float row_max = simd_max(s);
                float m_old = sm_m[r];
                float m_new = max(m_old, row_max);
                float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float p_val = (valid_k && m_new > -1e30f) ? exp2(s - m_new) : 0.0f;
                float row_l = simd_sum(p_val);

                smP[r][lane] = (bfloat)p_val;
                smO[r][lane]       *= alpha;
                smO[r][lane + 32u] *= alpha;
                if (lane == 0u) {
                    sm_l[r] = sm_l[r] * alpha + row_l;
                    sm_m[r] = m_new;
                }
            } else {
                smP[r][lane] = (bfloat)0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint t = pass * 4u + sg;
            if (t < tile_cnt) {
                uint k_pos_t = kp + t;
                uint slot = (p.is_sliding != 0u) ? (k_pos_t % p.kv_capacity) : k_pos_t;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float v0, v1;
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                smKV[t][lane]       = (bfloat)v0;
                smKV[t][lane + 32u] = (bfloat)v1;
            } else {
                smKV[t][lane]       = (bfloat)0.0f;
                smKV[t][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            float o0 = smO[r][lane] * inv_l;
            float o1 = smO[r][lane + 32u] * inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Paged KV Variants (64-tok global pages + per-slot SWA rings)
// ----------------------------------------------------------------------------

kernel void qk_norm_rope_kv_store_paged(
    device const bfloat* qkvg         [[buffer(0)]],
    device bfloat* q_out              [[buffer(1)]],
    device uchar* k_cache             [[buffer(2)]],
    device uchar* v_cache             [[buffer(3)]],
    device half2* k_scales            [[buffer(4)]],
    device half2* v_scales            [[buffer(5)]],
    device const uint32_t* page_table [[buffer(6)]],
    device const uint32_t* seq_slots  [[buffer(7)]],
    device const uint32_t* seq_pos    [[buffer(8)]],
    constant QkNormRopePagedParams& p [[buffer(9)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint row_stride = 2u * (p.HQ + p.HK) * p.D;
    device const bfloat* x = qkvg + (uint64_t)n * (uint64_t)row_stride + (uint64_t)h * (uint64_t)p.D;

    uint pos = (p.batched_pos != 0u) ? seq_pos[n] : (p.pos_offset + n);
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[n] : p.single_slot_id;

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos, vh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
        float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
        float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
        store_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
        return;
    }

    float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
    float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
    float sum_sq = v0 * v0 + v1 * v1;
    float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / (float)p.D + p.eps);

    bfloat y0 = (bfloat)(v0 * rstd);
    bfloat y1 = (bfloat)(v1 * rstd);
    if (h < p.HQ) {
        y0 = (bfloat)((float)y0 * p.query_scale);
        y1 = (bfloat)((float)y1 * p.query_scale);
    }

    if (p.use_rope != 0u) {
        float fpos = (float)pos;
        float half_d = (float)(p.D >> 1);
        {
            float self = (float)y0;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(lane >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y0 = (bfloat)(((lane & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
        {
            uint d1 = lane + 32u;
            float self = (float)y1;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(d1 >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y1 = (bfloat)(((d1 & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
    }

    if (h < p.HQ) {
        uint64_t q_off = ((uint64_t)n * (uint64_t)p.HQ + (uint64_t)h) * (uint64_t)p.D;
        if (lane < p.D) q_out[q_off + lane] = y0;
        if (lane + 32u < p.D) q_out[q_off + lane + 32u] = y1;
    } else {
        uint kh = h - p.HQ;
        uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
        store_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, (float)y0, (float)y1);
    }
}

kernel void flash_decode_gqa_gate_paged(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache        [[buffer(1)]],
    device const uchar* v_cache        [[buffer(2)]],
    device const half2* k_scales       [[buffer(3)]],
    device const half2* v_scales       [[buffer(4)]],
    device const bfloat* gate_buf      [[buffer(5)]],
    device bfloat* out                 [[buffer(6)]],
    device const uint32_t* page_table  [[buffer(7)]],
    device const uint32_t* seq_slots   [[buffer(8)]],
    device const uint32_t* seq_pos     [[buffer(9)]],
    constant FlashDecodePagedParams& p [[buffer(10)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos   = (p.batched_pos != 0u) ? seq_pos[b]   : (p.pos_offset + b);
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[b] : p.single_slot_id;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end   = q_pos + 1u;

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = p_start; kp < p_end; kp += 8u) {
            uint tile_cnt = min(8u, p_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            o0 *= inv_l;
            o1 *= inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

kernel void flash_decode_splitk_paged(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache        [[buffer(1)]],
    device const uchar* v_cache        [[buffer(2)]],
    device const half2* k_scales       [[buffer(3)]],
    device const half2* v_scales       [[buffer(4)]],
    device float* partial_o            [[buffer(5)]],
    device float2* partial_ml          [[buffer(6)]],
    device const uint32_t* page_table  [[buffer(7)]],
    device const uint32_t* seq_slots   [[buffer(8)]],
    device const uint32_t* seq_pos     [[buffer(9)]],
    constant FlashDecodePagedParams& p [[buffer(10)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x;
    uint kh = tgid.y;
    uint b  = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos   = (p.batched_pos != 0u) ? seq_pos[b]   : (p.pos_offset + b);
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[b] : p.single_slot_id;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end   = q_pos + 1u;
    uint total_len = p_end - p_start;

    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = sp_start; kp < sp_end; kp += 8u) {
            uint tile_cnt = min(8u, sp_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            partial_o[idx * 64ull + lane]       = o0 * inv_l;
            partial_o[idx * 64ull + lane + 32u] = o1 * inv_l;
            if (lane == 0u) {
                partial_ml[idx] = float2(m_i, l_i);
            }
        }
    }
}

kernel void flash_prefill_gqa_gate_paged(
    device const bfloat* Q              [[buffer(0)]],
    device const uchar* k_cache         [[buffer(1)]],
    device const uchar* v_cache         [[buffer(2)]],
    device const half2* k_scales        [[buffer(3)]],
    device const half2* v_scales        [[buffer(4)]],
    device const bfloat* gate_buf       [[buffer(5)]],
    device bfloat* out                  [[buffer(6)]],
    device const uint32_t* page_table   [[buffer(7)]],
    constant FlashPrefillPagedParams& p [[buffer(8)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 32u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(32u, p.B - q_base);

    uint q_base64 = q_base & ~63u;
    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base64 + 1u) > p.window_size)
                     ? (p.pos_offset + q_base64 + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 32,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][64];
    threadgroup bfloat smKV[32][64];
    threadgroup float  smS[32][32];
    threadgroup bfloat smP[32][32];
    threadgroup float  smO[32][64];
    threadgroup float  sm_m[32];
    threadgroup float  sm_l[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],  extents<int32_t, 64, 32>());
    auto tK  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 32>());
    auto tV  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(&smS[0][0],  extents<int32_t, 32, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smP[0][0],  extents<int32_t, 32, 32>());
    auto tO  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smO[0][0],  extents<int32_t, 64, 32>());

    uint qr = tid >> 2;
    uint qc = (tid & 3u) << 4;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    for (uint j = 0u; j < 16u; ++j) smO[qr][qc + j] = 0.0f;
    if (tid < 32u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 32u) {
        uint tile_cnt = min(32u, p_max - kp);

        for (uint pass = 0u; pass < 8u; ++pass) {
            uint t = pass * 4u + sg;
            if (t < tile_cnt) {
                uint k_pos = kp + t;
                uint64_t hs = paged_kv_head_slot(page_table, p.slot_id, k_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
                float k0, k1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                smKV[t][lane]       = (bfloat)k0;
                smKV[t][lane + 32u] = (bfloat)k1;
            } else {
                smKV[t][lane]       = (bfloat)0.0f;
                smKV[t][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_pos = kp + lane;
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool valid_k = (lane < tile_cnt) && (k_pos <= q_pos) &&
                               ((p.is_sliding == 0u) || (q_pos < k_pos + p.window_size));
                float s = valid_k ? (smS[r][lane] * qscale) : -1e38f;
                float row_max = simd_max(s);
                float m_old = sm_m[r];
                float m_new = max(m_old, row_max);
                float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float p_val = (valid_k && m_new > -1e30f) ? exp2(s - m_new) : 0.0f;
                float row_l = simd_sum(p_val);

                smP[r][lane] = (bfloat)p_val;
                smO[r][lane]       *= alpha;
                smO[r][lane + 32u] *= alpha;
                if (lane == 0u) {
                    sm_l[r] = sm_l[r] * alpha + row_l;
                    sm_m[r] = m_new;
                }
            } else {
                smP[r][lane] = (bfloat)0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass < 8u; ++pass) {
            uint t = pass * 4u + sg;
            if (t < tile_cnt) {
                uint k_pos_t = kp + t;
                uint64_t hs = paged_kv_head_slot(page_table, p.slot_id, k_pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
                float v0, v1;
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                smKV[t][lane]       = (bfloat)v0;
                smKV[t][lane + 32u] = (bfloat)v1;
            } else {
                smKV[t][lane]       = (bfloat)0.0f;
                smKV[t][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            float o0 = smO[r][lane] * inv_l;
            float o1 = smO[r][lane + 32u] * inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

inline void load_kv_row_half_d64(
    device const uchar* kv_cache,
    device const half2* kv_scales,
    uint64_t hs,
    uint kv_mode,
    uint half_idx,
    threadgroup bfloat* dst_row
) {
    uint qc = half_idx << 5;
    if (kv_mode == KV_MODE_BF16) {
        device const bfloat* ptr = (device const bfloat*)kv_cache + hs * 64ull + qc;
        *(threadgroup ulong2*)(dst_row + qc)       = *(device const ulong2*)(ptr);
        *(threadgroup ulong2*)(dst_row + qc + 8u)  = *(device const ulong2*)(ptr + 8u);
        *(threadgroup ulong2*)(dst_row + qc + 16u) = *(device const ulong2*)(ptr + 16u);
        *(threadgroup ulong2*)(dst_row + qc + 24u) = *(device const ulong2*)(ptr + 24u);
    } else if (kv_mode == KV_MODE_FP8) {
        device const uchar* ptr = kv_cache + hs * 64ull + qc;
        uint4 b0 = *(device const uint4*)(ptr);
        uint4 b1 = *(device const uint4*)(ptr + 16u);
        uint words[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; ++w) {
            uint wd = words[w];
            bfloat4 bv = bfloat4(float4(
                fp8_e4m3_to_float((uchar)(wd      )),
                fp8_e4m3_to_float((uchar)(wd >>  8)),
                fp8_e4m3_to_float((uchar)(wd >> 16)),
                fp8_e4m3_to_float((uchar)(wd >> 24))
            ));
            *(threadgroup ulong*)(dst_row + qc + w * 4u) = as_type<ulong>(bv);
        }
    } else {
        uint base_d = half_idx << 4;
        device const uchar* ptr = kv_cache + hs * 32ull + base_d;
        uint4 raw = *(device const uint4*)(ptr);
        half2 sc = kv_scales[hs];
        float s = (float)sc.x;
        float b = (float)sc.y;
        uint words[4] = { raw.x, raw.y, raw.z, raw.w };
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            uint wd = words[w];
            uchar p0 = (uchar)(wd      );
            uchar p1 = (uchar)(wd >>  8);
            uchar p2 = (uchar)(wd >> 16);
            uchar p3 = (uchar)(wd >> 24);
            bfloat4 lo = bfloat4(float4(
                fma(s, (float)(p0 & 0xFu), b),
                fma(s, (float)(p1 & 0xFu), b),
                fma(s, (float)(p2 & 0xFu), b),
                fma(s, (float)(p3 & 0xFu), b)
            ));
            bfloat4 hi = bfloat4(float4(
                fma(s, (float)(p0 >> 4), b),
                fma(s, (float)(p1 >> 4), b),
                fma(s, (float)(p2 >> 4), b),
                fma(s, (float)(p3 >> 4), b)
            ));
            *(threadgroup ulong*)(dst_row + base_d + w * 4u)       = as_type<ulong>(lo);
            *(threadgroup ulong*)(dst_row + base_d + w * 4u + 32u) = as_type<ulong>(hi);
        }
    }
}

kernel void flash_prefill_gqa_gate_v2(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 64u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint q_cnt = min(64u, p.B - q_base);
    bool has_half1 = (q_cnt > 32u);

    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base + 1u) > p.window_size)
                     ? (p.pos_offset + q_base + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 64, 64,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[64][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP0[32][64];
    threadgroup bfloat smP1[32][64];
    threadgroup union {
        float smS[32][64];
        float sm_alpha[32];
    } smW;

    auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],     extents<int32_t, 64, 32>());
    auto tQ1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[32][0],    extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0],    extents<int32_t, 64, 64>());
    auto tP0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP0[0][0],    extents<int32_t, 64, 32>());
    auto tP1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP1[0][0],    extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smW.smS[0][0], extents<int32_t, 64, 32>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    uint qr = tid >> 1;
    uint qh_half = tid & 1u;
    uint qc = qh_half << 5;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]       = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = *(device const ulong2*)(Q + q_off + 8u);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = *(device const ulong2*)(Q + q_off + 16u);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = *(device const ulong2*)(Q + q_off + 24u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]       = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0[8], l0[8], m1[8], l1[8];
    for (uint i = 0u; i < 8u; ++i) {
        m0[i] = -1e38f; l0[i] = 0.0f;
        m1[i] = -1e38f; l1[i] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);

        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            load_kv_row_half_d64(k_cache, k_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_pos0 = kp + lane;
        uint k_pos1 = kp + lane + 32u;
        float a0_reg[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                          ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                          ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                float m_new = max(m0[i], simd_max(max(s0, s1)));
                float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                m0[i] = m_new;
                a0_reg[i] = alpha;
                smP0[r][lane]       = (bfloat)p0;
                smP0[r][lane + 32u] = (bfloat)p1;
            } else {
                a0_reg[i] = 1.0f;
                smP0[r][lane]       = (bfloat)0.0f;
                smP0[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a0_reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                cO0[i] *= smW.sm_alpha[(uint)idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_half1) {
            op_qk.run(tQ1, tKV, tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float a1_reg[8];
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                uint rq = 32u + r;
                if (rq < q_cnt) {
                    uint q_pos = p.pos_offset + q_base + rq;
                    bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) &&
                              ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                    float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                    float m_new = max(m1[i], simd_max(max(s0, s1)));
                    float alpha = (m1[i] > -1e30f && m_new > -1e30f) ? exp2(m1[i] - m_new) : 0.0f;
                    float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l1[i] = l1[i] * alpha + simd_sum(p0 + p1);
                    m1[i] = m_new;
                    a1_reg[i] = alpha;
                    smP1[r][lane]       = (bfloat)p0;
                    smP1[r][lane + 32u] = (bfloat)p1;
                } else {
                    a1_reg[i] = 1.0f;
                    smP1[r][lane]       = (bfloat)0.0f;
                    smP1[r][lane + 32u] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a1_reg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
                if (cO1.is_valid_element(i)) {
                    auto idx = cO1.get_multidimensional_index(i);
                    cO1[i] *= smW.sm_alpha[(uint)idx[1]];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            load_kv_row_half_d64(v_cache, v_scales, hs, p.kv_mode, qh_half, &smKV[qr][0]);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP0, tKV, cO0);
        if (has_half1) {
            op_pv.run(tP1, tKV, cO1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cO0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            float o0 = smW.smS[r][lane] * inv_l;
            float o1 = smW.smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }

    if (has_half1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cO1.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            uint rq = 32u + r;
            if (rq < q_cnt) {
                uint b = q_base + rq;
                float inv_l = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
                float o0 = smW.smS[r][lane] * inv_l;
                float o1 = smW.smS[r][lane + 32u] * inv_l;
                float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
                uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
                uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
                out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
                out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
            }
        }
    }
}

// ============================================================================
// 5. Direct-KV BQ=64, BK=64, 8-SG NAX FlashPrefill v4 (BF16 KV, zero smKV copies!)
//    Adapted from sibling muse-spark-metal-fp8 R2: reads K/V directly from device
//    memory into NAX matrix registers (requires kv_mode == 0 and kv_capacity % 64 == 0).
//    Dispatch: grid = (ceil(B/64), HQ, 1), tg = (simd_width * 8, 1, 1) [256 threads]
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_gqa_gate_v4(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)k_scales; (void)v_scales;
    const uint q_base = tgid.x * 64u;
    const uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    const uint gqa = p.HQ / p.HK;
    const uint kh = qh / gqa;
    const uint q_cnt = min(64u, p.B - q_base);
    const uint q_pos_min = p.pos_offset + q_base;
    const uint q_pos_max = q_pos_min + q_cnt - 1u;
    const uint p_min_raw = (p.is_sliding != 0u && (q_pos_min + 1u) > p.window_size)
                         ? (q_pos_min + 1u - p.window_size) : 0u;
    const uint p_min = p_min_raw & ~63u;
    const uint p_max = q_pos_min + q_cnt;

    threadgroup bfloat smQ[64][64];
    threadgroup float  smS[64][64];
    threadgroup bfloat* smP_base = (threadgroup bfloat*)(&smS[0][0]);
    threadgroup float  sm_m[64];
    threadgroup float  sm_l[64];
    threadgroup float  sm_alpha[64];
    threadgroup uint   sm_any_rescale;

    const uint qr = tid >> 2;
    const uint qc = (tid & 3u) << 4;
    if (qr < q_cnt) {
        const uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    if (tid < 64u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smQ[0][0], extents<int32_t, 64, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP_base, extents<int32_t, 64, 64>());
    device bfloat* k_head = (device bfloat*)k_cache + (uint64_t)kh * (uint64_t)p.kv_capacity * 64ull;
    device bfloat* v_head = (device bfloat*)v_cache + (uint64_t)kh * (uint64_t)p.kv_capacity * 64ull;

    auto tK_dummy = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_head, dextents<int32_t, 2>(64, 64));
    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tK_dummy), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        const uint tile_cnt = min(64u, p_max - kp);
        const uint slot = (p.is_sliding != 0u) ? (kp % p.kv_capacity) : kp;
        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_head + (uint64_t)slot * 64ull, dextents<int32_t, 2>(64, (int32_t)tile_cnt));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_head + (uint64_t)slot * 64ull, dextents<int32_t, 2>(64, (int32_t)tile_cnt));

        auto cS = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op_qk.run(tQ, tK, cS);
        if (kp > p_min) threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * qscale;
            }
        }
        if (tid == 0u) sm_any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_interior = (tile_cnt == 64u) && (kp + 63u <= q_pos_min) &&
                                   ((p.is_sliding == 0u) || (q_pos_max < kp + p.window_size));
        bfloat rp0[8], rp1[8];
        uint local_changed = 0u;
        if (full_interior) {
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg + ri * 8u;
                if (r < q_cnt) {
                    const float s0 = smS[r][lane];
                    const float s1 = smS[r][lane + 32u];
                    const float m_old = sm_m[r];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = exp2(s0 - m_new);
                    const float p1 = exp2(s1 - m_new);
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[r] = alpha;
                        sm_l[r] = sm_l[r] * alpha + p_sum;
                        sm_m[r] = m_new;
                    }
                } else {
                    rp0[ri] = (bfloat)0.0f;
                    rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
        } else {
            const uint k_pos0 = kp + lane;
            const uint k_pos1 = kp + lane + 32u;
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg + ri * 8u;
                if (r < q_cnt) {
                    const uint q_pos = q_pos_min + r;
                    const bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    const bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    const float s0 = v0 ? smS[r][lane] : -1e38f;
                    const float s1 = v1 ? smS[r][lane + 32u] : -1e38f;
                    const float m_old = sm_m[r];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f && m_new > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    const float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[r] = alpha;
                        sm_l[r] = sm_l[r] * alpha + p_sum;
                        sm_m[r] = m_new;
                    }
                } else {
                    rp0[ri] = (bfloat)0.0f;
                    rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
        }
        if (lane == 0u && local_changed != 0u) sm_any_rescale = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            const uint r = sg + ri * 8u;
            smP_base[r * 64u + lane]       = rp0[ri];
            smP_base[r * 64u + lane + 32u] = rp1[ri];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kp > p_min && sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        op_pv.run(tP, tV, cO);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = cO[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        const uint r = sg + ri * 8u;
        if (r < q_cnt) {
            const uint b = q_base + r;
            const float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            const float o0 = smS[r][lane] * inv_l;
            const float o1 = smS[r][lane + 32u] * inv_l;
            const float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            const uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            const uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// ============================================================================
// 5b. Move 37 R6: <=16 KiB (12.13 KiB -> 2x Occupancy!) 4-SG BQ=32 BK=128 Direct-KV NAX FlashPrefill v5
//     - 4 SGs (128 threads), smQ[32][64] (4 KiB) + aliased smS[32][64]/smP[32][128] (8 KiB)
//       + sm_alpha[32] (128 B) = 12.13 KiB TG memory -> >=2 concurrent TGs/core!
//     - Register-resident m[8]/l[8], BK=128 halves cO rescalings & launches 32x64x128 PV NAX op!
//     Requires kv_mode == 0 and kv_capacity % 128 == 0.
//     Dispatch: grid = (ceil(B/32), HQ, 1), tg = (simd_width * 4, 1, 1) [128 threads]
// ============================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void flash_prefill_gqa_gate_v5(
    device const bfloat* Q         [[buffer(0)]],
    device const uchar* k_cache    [[buffer(1)]],
    device const uchar* v_cache    [[buffer(2)]],
    device const half2* k_scales   [[buffer(3)]],
    device const half2* v_scales   [[buffer(4)]],
    device const bfloat* gate_buf  [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FlashPrefillParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    (void)k_scales; (void)v_scales;
    const uint q_base = tgid.x * 32u;
    const uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    const uint gqa = p.HQ / p.HK;
    const uint kh = qh / gqa;
    const uint q_cnt = min(32u, p.B - q_base);
    const uint q_pos_min = p.pos_offset + q_base;
    const uint q_pos_max = q_pos_min + q_cnt - 1u;
    const uint p_min_raw = (p.is_sliding != 0u && (q_pos_min + 1u) > p.window_size)
                         ? (q_pos_min + 1u - p.window_size) : 0u;
    const uint p_min = p_min_raw & ~127u;
    const uint p_max = q_pos_min + q_cnt;

    threadgroup bfloat smQ[32][64];
    threadgroup float  smS[32][64];
    threadgroup bfloat* smP_base = (threadgroup bfloat*)(&smS[0][0]); // [32][128] = 8192 B exact alias!
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any_rescale;

    const uint qr = tid >> 2;        // 0..31
    const uint qc = (tid & 3u) << 4; // 0, 16, 32, 48
    if (qr < q_cnt) {
        const uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk64 = matmul2d_descriptor(32, 64, 64, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv64 = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk64, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv64, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],            extents<int32_t, 64, 32>());
    auto tP0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smP_base,              extents<int32_t, 64, 32>());
    auto tP1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(smP_base + 32u * 64u,  extents<int32_t, 64, 32>());

    device bfloat* k_head = (device bfloat*)k_cache + (uint64_t)kh * (uint64_t)p.kv_capacity * 64ull;
    device bfloat* v_head = (device bfloat*)v_cache + (uint64_t)kh * (uint64_t)p.kv_capacity * 64ull;

    auto tV_dummy = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_head, dextents<int32_t, 2>(64, 64));
    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP0), decltype(tV_dummy), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    // Register-resident online softmax state for sg's 8 rows (r = sg*8 + ri)
    float m_reg[8], l_reg[8];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) { m_reg[ri] = -1e38f; l_reg[ri] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    const float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 128u) {
        const uint tile_cnt = min(128u, p_max - kp);
        const uint cnt0 = min(64u, tile_cnt);
        const bool has_hi = (tile_cnt > 64u);
        const uint cnt1 = has_hi ? (tile_cnt - 64u) : 0u;
        const uint slot = (p.is_sliding != 0u) ? (kp % p.kv_capacity) : kp;

        // Pass 1: Q @ K0^T (32 x 64)
        auto tK0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_head + (uint64_t)slot * 64ull, dextents<int32_t, 2>(64, (int32_t)cnt0));
        auto cS0 = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK0), float>();
        op_qk.run(tQ, tK0, cS0);
        if (kp > p_min) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS0.get_capacity(); ++i) {
            if (cS0.is_valid_element(i)) {
                auto idx = cS0.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS0[i] * qscale;
            }
        }
        if (tid == 0u) sm_any_rescale = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool full_interior = (tile_cnt == 128u) && (kp + 127u <= q_pos_min) &&
                                   ((p.is_sliding == 0u) || (q_pos_max < kp + p.window_size));

        float rs0[8], rs1[8];
        if (full_interior) {
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg * 8u + ri;
                rs0[ri] = smS[r][lane];
                rs1[ri] = smS[r][lane + 32u];
            }
        } else {
            const uint k_pos0 = kp + lane;
            const uint k_pos1 = kp + lane + 32u;
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg * 8u + ri;
                if (r < q_cnt) {
                    const uint q_pos = q_pos_min + r;
                    const bool v0 = (lane < cnt0) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                    const bool v1 = ((lane + 32u) < cnt0) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                    rs0[ri] = v0 ? smS[r][lane] : -1e38f;
                    rs1[ri] = v1 ? smS[r][lane + 32u] : -1e38f;
                } else {
                    rs0[ri] = -1e38f;
                    rs1[ri] = -1e38f;
                }
            }
        }

        if (has_hi) {
            // Pass 2: Q @ K1^T (32 x 64) reusing smS[32][64]
            auto tK1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_head + (uint64_t)(slot + 64u) * 64ull, dextents<int32_t, 2>(64, (int32_t)cnt1));
            auto cS1 = op_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK1), float>();
            op_qk.run(tQ, tK1, cS1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS1.get_capacity(); ++i) {
                if (cS1.is_valid_element(i)) {
                    auto idx = cS1.get_multidimensional_index(i);
                    smS[(uint)idx[1]][(uint)idx[0]] = cS1[i] * qscale;
                }
            }
            if (tid == 0u) sm_any_rescale = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bfloat rp0[8], rp1[8], rp2[8], rp3[8];
            uint local_changed = 0u;
            if (full_interior) {
                #pragma clang loop unroll(full)
                for (uint ri = 0u; ri < 8u; ++ri) {
                    const uint r = sg * 8u + ri;
                    if (r < q_cnt) {
                        const float s0 = rs0[ri], s1 = rs1[ri];
                        const float s2 = smS[r][lane], s3 = smS[r][lane + 32u];
                        const float m_old = m_reg[ri];
                        const float m_new = max(m_old, simd_max(max(max(s0, s1), max(s2, s3))));
                        const float alpha = (m_old > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                        if (alpha != 1.0f) local_changed = 1u;
                        const float p0 = exp2(s0 - m_new);
                        const float p1 = exp2(s1 - m_new);
                        const float p2 = exp2(s2 - m_new);
                        const float p3 = exp2(s3 - m_new);
                        l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                        m_reg[ri] = m_new;
                        rp0[ri] = (bfloat)p0; rp1[ri] = (bfloat)p1;
                        rp2[ri] = (bfloat)p2; rp3[ri] = (bfloat)p3;
                        if (lane == 0u) sm_alpha[r] = alpha;
                    } else {
                        rp0[ri] = (bfloat)0.0f; rp1[ri] = (bfloat)0.0f;
                        rp2[ri] = (bfloat)0.0f; rp3[ri] = (bfloat)0.0f;
                        if (lane == 0u) sm_alpha[r] = 1.0f;
                    }
                }
            } else {
                const uint k_pos2 = kp + 64u + lane;
                const uint k_pos3 = kp + 64u + lane + 32u;
                #pragma clang loop unroll(full)
                for (uint ri = 0u; ri < 8u; ++ri) {
                    const uint r = sg * 8u + ri;
                    if (r < q_cnt) {
                        const uint q_pos = q_pos_min + r;
                        const bool v2 = (lane < cnt1) && (k_pos2 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos2 + p.window_size));
                        const bool v3 = ((lane + 32u) < cnt1) && (k_pos3 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos3 + p.window_size));
                        const float s0 = rs0[ri], s1 = rs1[ri];
                        const float s2 = v2 ? smS[r][lane] : -1e38f;
                        const float s3 = v3 ? smS[r][lane + 32u] : -1e38f;
                        const float m_old = m_reg[ri];
                        const float m_new = max(m_old, simd_max(max(max(s0, s1), max(s2, s3))));
                        const float alpha = (m_old > -1e30f && m_new > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                        if (alpha != 1.0f) local_changed = 1u;
                        const float p0 = (s0 > -1e30f && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                        const float p1 = (s1 > -1e30f && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                        const float p2 = (v2 && m_new > -1e30f) ? exp2(s2 - m_new) : 0.0f;
                        const float p3 = (v3 && m_new > -1e30f) ? exp2(s3 - m_new) : 0.0f;
                        l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                        m_reg[ri] = m_new;
                        rp0[ri] = (bfloat)p0; rp1[ri] = (bfloat)p1;
                        rp2[ri] = (bfloat)p2; rp3[ri] = (bfloat)p3;
                        if (lane == 0u) sm_alpha[r] = alpha;
                    } else {
                        rp0[ri] = (bfloat)0.0f; rp1[ri] = (bfloat)0.0f;
                        rp2[ri] = (bfloat)0.0f; rp3[ri] = (bfloat)0.0f;
                        if (lane == 0u) sm_alpha[r] = 1.0f;
                    }
                }
            }
            if (lane == 0u && local_changed != 0u) sm_any_rescale = 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg * 8u + ri;
                smP_base[r * 64u + lane]                 = rp0[ri];
                smP_base[r * 64u + lane + 32u]           = rp1[ri];
                smP_base[32u * 64u + r * 64u + lane]     = rp2[ri];
                smP_base[32u * 64u + r * 64u + lane + 32u] = rp3[ri];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kp > p_min && sm_any_rescale != 0u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= sm_alpha[(uint)idx[1]];
                    }
                }
            }
            auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_head + (uint64_t)slot * 64ull,         dextents<int32_t, 2>(64, (int32_t)cnt0));
            auto tV1 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_head + (uint64_t)(slot + 64u) * 64ull, dextents<int32_t, 2>(64, (int32_t)cnt1));
            op_pv.run(tP0, tV0, cO);
            op_pv.run(tP1, tV1, cO);
        } else {
            // Tail block <= 64 keys: single 32x64 PV NAX op (sm_any_rescale already zeroed before barrier!)
            bfloat rp0[8], rp1[8];
            uint local_changed = 0u;
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg * 8u + ri;
                if (r < q_cnt) {
                    const float s0 = rs0[ri], s1 = rs1[ri];
                    const float m_old = m_reg[ri];
                    const float m_new = max(m_old, simd_max(max(s0, s1)));
                    const float alpha = (m_old > -1e30f && m_new > -1e30f) ? ((m_new == m_old) ? 1.0f : exp2(m_old - m_new)) : 0.0f;
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = (s0 > -1e30f && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    const float p1 = (s1 > -1e30f && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    l_reg[ri] = l_reg[ri] * alpha + simd_sum(p0 + p1);
                    m_reg[ri] = m_new;
                    rp0[ri] = (bfloat)p0; rp1[ri] = (bfloat)p1;
                    if (lane == 0u) sm_alpha[r] = alpha;
                } else {
                    rp0[ri] = (bfloat)0.0f; rp1[ri] = (bfloat)0.0f;
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                }
            }
            if (lane == 0u && local_changed != 0u) sm_any_rescale = 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint r = sg * 8u + ri;
                smP_base[r * 64u + lane]       = rp0[ri];
                smP_base[r * 64u + lane + 32u] = rp1[ri];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kp > p_min && sm_any_rescale != 0u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= sm_alpha[(uint)idx[1]];
                    }
                }
            }
            auto tV64 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_head + (uint64_t)slot * 64ull, dextents<int32_t, 2>(64, (int32_t)cnt0));
            op_pv.run(tP0, tV64, cO);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            smS[(uint)idx[1]][(uint)idx[0]] = cO[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 8u; ++ri) {
        const uint r = sg * 8u + ri;
        if (r < q_cnt) {
            const uint b = q_base + r;
            const float inv_l = (l_reg[ri] > 0.0f) ? (1.0f / l_reg[ri]) : 0.0f;
            const float o0 = smS[r][lane] * inv_l;
            const float o1 = smS[r][lane + 32u] * inv_l;
            const float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            const uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            const uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// ============================================================================
// 8. Move 37 R5 (M37-2): Multi-Slot Contiguous-Partition Attention Kernels
//    Each token `n` carries packed `(slot_id << 24) | local_pos` in `multi_pos[n]`.
//    Full-attention slots partition existing 131K KV at [sid*8192 .. (sid+1)*8192) (0 B extra!).
//    SWA slots partition 10240-slot SWA KV at [sid*2560 .. (sid+1)*2560).
// ============================================================================
constant uint MS_FULL_STRIDE = 8192u;
constant uint MS_SWA_STRIDE  = 2560u;

kernel void qk_norm_rope_kv_store_ms(
    device const bfloat* qkvg        [[buffer(0)]],
    device bfloat* q_out             [[buffer(1)]],
    device uchar* k_cache            [[buffer(2)]],
    device uchar* v_cache            [[buffer(3)]],
    device half2* k_scales           [[buffer(4)]],
    device half2* v_scales           [[buffer(5)]],
    device const uint32_t* multi_pos [[buffer(6)]],
    constant QkNormRopeParams& p     [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint row_stride = 2u * (p.HQ + p.HK) * p.D;
    device const bfloat* x = qkvg + (uint64_t)n * (uint64_t)row_stride + (uint64_t)h * (uint64_t)p.D;

    uint packed = multi_pos[n];
    uint sid = packed >> 24;
    uint pos = packed & 0x00FFFFFFu;
    uint full_stride = (p.ms_full_stride != 0u) ? p.ms_full_stride : MS_FULL_STRIDE;
    uint swa_stride  = (p.ms_swa_stride  != 0u) ? p.ms_swa_stride  : MS_SWA_STRIDE;
    uint slot = (p.is_sliding != 0u) ? (sid * swa_stride + (pos % swa_stride)) : (sid * full_stride + pos);

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t head_slot = (uint64_t)vh * (uint64_t)p.kv_capacity + (uint64_t)slot;
        float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
        float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
        store_kv_head_d64(v_cache, v_scales, head_slot, p.kv_mode, lane, v0, v1);
        return;
    }

    float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
    float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
    float sum_sq = v0 * v0 + v1 * v1;
    float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / (float)p.D + p.eps);

    bfloat y0 = (bfloat)(v0 * rstd);
    bfloat y1 = (bfloat)(v1 * rstd);
    if (h < p.HQ) {
        y0 = (bfloat)((float)y0 * p.query_scale);
        y1 = (bfloat)((float)y1 * p.query_scale);
    }

    if (p.use_rope != 0u) {
        float fpos = (float)pos;
        float half_d = (float)(p.D >> 1);
        {
            float self = (float)y0;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(lane >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y0 = (bfloat)(((lane & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
        {
            uint d1 = lane + 32u;
            float self = (float)y1;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(d1 >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y1 = (bfloat)(((d1 & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
    }

    if (h < p.HQ) {
        uint64_t q_off = ((uint64_t)n * (uint64_t)p.HQ + (uint64_t)h) * (uint64_t)p.D;
        if (lane < p.D) q_out[q_off + lane] = y0;
        if (lane + 32u < p.D) q_out[q_off + lane + 32u] = y1;
    } else {
        uint kh = h - p.HQ;
        uint64_t head_slot = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
        store_kv_head_d64(k_cache, k_scales, head_slot, p.kv_mode, lane, (float)y0, (float)y1);
    }
}

kernel void flash_decode_gqa_gate_ms(
    device const bfloat* Q           [[buffer(0)]],
    device const uchar* k_cache      [[buffer(1)]],
    device const uchar* v_cache      [[buffer(2)]],
    device const half2* k_scales     [[buffer(3)]],
    device const half2* v_scales     [[buffer(4)]],
    device const bfloat* gate_buf    [[buffer(5)]],
    device bfloat* out               [[buffer(6)]],
    device const uint32_t* multi_pos [[buffer(7)]],
    constant FlashDecodeParams& p    [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint packed = multi_pos[b];
    uint sid = packed >> 24;
    uint q_pos = packed & 0x00FFFFFFu;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = q_pos + 1u;

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = p_start; kp < p_end; kp += 8u) {
            uint tile_cnt = min(8u, p_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint full_stride = (p.ms_full_stride != 0u) ? p.ms_full_stride : MS_FULL_STRIDE;
                uint swa_stride  = (p.ms_swa_stride  != 0u) ? p.ms_swa_stride  : MS_SWA_STRIDE;
                uint slot = (p.is_sliding != 0u) ? (sid * swa_stride + (pos_t % swa_stride)) : (sid * full_stride + pos_t);
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            o0 *= inv_l;
            o1 *= inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}
