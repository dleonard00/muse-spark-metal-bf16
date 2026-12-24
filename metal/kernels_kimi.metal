#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_kimi.metal — Native Metal 4.1 Shernels for Kimi-K3.1-Pro (2.8T / A104B)
//   - Attention Residuals (AttnRes block=12) + KimiRMSNorm
//   - KDA (Kimi Delta Attention, 69 layers, 4-tap causal conv1d + delta rule)
//   - Gated-DSA NoPE MLA + Top-2048 Sparse Indexer (24 layers)
//   - Latent MoE Sigmoid Router + MXFP4 (E2M1 + full-range E8M0) + SiTU-GLU
//   - MoonViT-V2 (27 blocks, 2D RoPE, bilinear pos_emb) + PatchMergerV2
// ============================================================================

inline float k3_sigmoid(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float4 k3_bf16x4(uint2 w) {
    return float4(float2(as_type<bfloat2>(w.x)), float2(as_type<bfloat2>(w.y)));
}

// Two E2M1 codes of a byte as half bits scaled by 2^-14 (0.5 is a half subnormal), low nibble first.
inline float2 k3_fp4_pair(uint b) {
    const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;
    const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;
    return float2(as_type<half2>(mags | signs));
}

// E8M0 scale 2^(e-127) * 2^14: exact single-FMA fast path for e in 1..240.
inline float k3_e8m0(uchar e) {
    return as_type<float>((uint(e) + 14u) << 23);
}

// Exact full-range E8M0 scale multiply-add for all e in 0..254 (255 = NaN).
inline float k3_scaled_fma(float p, uchar e, float acc) {
    if (uint(e) - 1u < 240u) return fma(p, k3_e8m0(e), acc);
    if (e == 255u) return NAN;
    const int d = int(e) - 127;
    const int d1 = d / 2;
    return fma(
        p * 16384.0f * as_type<float>(uint(d1 + 127) << 23),
        as_type<float>(uint(d - d1 + 127) << 23),
        acc
    );
}

// SiTU-GLU activation: [beta * tanh(g / beta) * sigmoid(g)] * [lin * tanh(u / lin)]
inline float k3_situ(float g, float u, float beta, float lin) {
    return beta * metal::precise::tanh(g / beta) * k3_sigmoid(g) * (lin * metal::precise::tanh(u / lin));
}

// High-accuracy erf(x) (Abramowitz & Stegun 7.1.26, max abs error < 1.5e-7)
inline float k3_erf(float x) {
    const float sign = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = metal::abs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float y = 1.0f - poly * metal::precise::exp(-ax * ax);
    return sign * y;
}

template <uint TG_SZ>
inline float k3_tg_sum(float v, threadgroup float* part, uint sg, uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (uint i = 0; i < TG_SZ / 32u; ++i) s += part[i];
    return s;
}

// ============================================================================
// 1. Embeddings, AttnRes, Strided RMSNorm, SiTU-GLU, Elementwise Add
// ============================================================================

struct K3EmbedParams {
    uint32_t rows;
    uint32_t D;
};

kernel void k3_embed(
    device const uint32_t* ids   [[buffer(0)]],
    device const uint2* table    [[buffer(1)]],
    device uint2* out            [[buffer(2)]],
    constant K3EmbedParams& p    [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    const uint q = p.D >> 2;
    if (gid.x < q && gid.y < p.rows) {
        out[(uint64_t)gid.y * q + gid.x] = table[(uint64_t)ids[gid.y] * q + gid.x];
    }
}

struct K3ResNormParams {
    uint32_t D;
    uint32_t rows;
    uint32_t blocks;
    uint32_t flags; // bit0=RES_DELTA(1), bit1=RES_PREFIX(2), bit2=RES_APPEND(4)
    float eps;
    uint32_t max_rows_plane; // stride in rows between block planes in B
};

constant constexpr uint K3_RES_DELTA = 1u;
constant constexpr uint K3_RES_PREFIX = 2u;
constant constexpr uint K3_RES_APPEND = 4u;
constant constexpr uint K3_RES_TG = 256u;
constant constexpr uint K3_RES_MAXE = 10u; // up to 8 blocks + 1 running prefix

// Dispatch: grid = (rows, 1, 1), tg = (256, 1, 1)
kernel void k3_res_norm(
    device bfloat* P                 [[buffer(0)]],
    device const bfloat* delta       [[buffer(1)]],
    device bfloat* B                 [[buffer(2)]],
    device const bfloat* w_norm      [[buffer(3)]],
    device const bfloat* w_proj      [[buffer(4)]],
    device const bfloat* w_out       [[buffer(5)]],
    device bfloat* out               [[buffer(6)]],
    constant K3ResNormParams& a      [[buffer(7)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint t                           [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    threadgroup float part[K3_RES_TG / 32u];
    const uint D = a.D;
    const uint nb = a.blocks;
    device bfloat* p = P + (uint64_t)row * D;
    device const bfloat* d = delta + (uint64_t)row * D;
    const uint64_t plane = (uint64_t)a.max_rows_plane * (uint64_t)D;

    float sq[K3_RES_MAXE];
    float dotv[K3_RES_MAXE];
    for (uint e = 0; e <= nb; ++e) {
        sq[e] = 0.0f;
        dotv[e] = 0.0f;
    }

    for (uint i = t; i < D; i += K3_RES_TG) {
        float v = (a.flags & K3_RES_PREFIX) ? float(p[i]) : 0.0f;
        if (a.flags & K3_RES_DELTA) {
            v = (a.flags & K3_RES_PREFIX) ? float(bfloat(v + float(d[i]))) : float(d[i]);
        }
        p[i] = bfloat(v);
        if (nb == 0u) continue;
        const float sw = float(w_norm[i]) * float(w_proj[i]);
        for (uint e = 0; e < nb; ++e) {
            const float bv = float(B[(uint64_t)e * plane + (uint64_t)row * D + i]);
            sq[e] = fma(bv, bv, sq[e]);
            dotv[e] = fma(bv, sw, dotv[e]);
        }
        sq[nb] = fma(v, v, sq[nb]);
        dotv[nb] = fma(v, sw, dotv[nb]);
    }

    float prob[K3_RES_MAXE];
    if (nb > 0u) {
        float m = -INFINITY;
        for (uint e = 0; e <= nb; ++e) {
            const float var = k3_tg_sum<K3_RES_TG>(sq[e], part, sg, lane) / float(D);
            prob[e] = k3_tg_sum<K3_RES_TG>(dotv[e], part, sg, lane) * metal::precise::rsqrt(var + a.eps);
            m = max(m, prob[e]);
        }
        float z = 0.0f;
        for (uint e = 0; e <= nb; ++e) {
            prob[e] = metal::precise::exp(prob[e] - m);
            z += prob[e];
        }
        for (uint e = 0; e <= nb; ++e) prob[e] /= z;
    }

    float hs[28]; // ceil(7168 / 256) = 28
    float ss = 0.0f;
    uint n = 0;
    for (uint i = t; i < D; i += K3_RES_TG, ++n) {
        float h = float(p[i]);
        if (nb > 0u) {
            float acc = 0.0f;
            for (uint e = 0; e < nb; ++e) {
                acc = fma(prob[e], float(B[(uint64_t)e * plane + (uint64_t)row * D + i]), acc);
            }
            h = float(bfloat(fma(prob[nb], h, acc)));
        }
        if (a.flags & K3_RES_APPEND) {
            B[(uint64_t)nb * plane + (uint64_t)row * D + i] = p[i];
        }
        hs[n] = h;
        ss = fma(h, h, ss);
    }

    const float r = metal::precise::rsqrt(k3_tg_sum<K3_RES_TG>(ss, part, sg, lane) / float(D) + a.eps);
    n = 0;
    for (uint i = t; i < D; i += K3_RES_TG, ++n) {
        out[(uint64_t)row * D + i] = bfloat(float(w_out[i]) * float(bfloat(hs[n] * r)));
    }
}

struct K3StridedNormParams {
    uint32_t rows;
    uint32_t D;
    uint32_t x_stride;
    uint32_t y_stride;
    float eps;
    uint32_t _pad;
};

// Dispatch: grid = (rows, 1, 1), tg = (256, 1, 1)
kernel void k3_rms_norm_strided(
    device const bfloat* X           [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* Y                 [[buffer(2)]],
    constant K3StridedNormParams& a  [[buffer(3)]],
    uint row                         [[threadgroup_position_in_grid]],
    uint t                           [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    threadgroup float part[K3_RES_TG / 32u];
    device const bfloat* x = X + (uint64_t)row * a.x_stride;
    float ss = 0.0f;
    for (uint i = t; i < a.D; i += K3_RES_TG) {
        float xv = float(x[i]);
        ss = fma(xv, xv, ss);
    }
    const float r = metal::precise::rsqrt(k3_tg_sum<K3_RES_TG>(ss, part, sg, lane) / float(a.D) + a.eps);
    device bfloat* y = Y + (uint64_t)row * a.y_stride;
    for (uint i = t; i < a.D; i += K3_RES_TG) {
        y[i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * r)));
    }
}

struct K3SituMulParams {
    uint32_t count;
    float beta;
    float lin;
    uint32_t _pad;
};

kernel void k3_situ_mul(
    device const bfloat* gate    [[buffer(0)]],
    device const bfloat* up      [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant K3SituMulParams& p  [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid < p.count) {
        out[gid] = bfloat(k3_situ(float(gate[gid]), float(up[gid]), p.beta, p.lin));
    }
}

struct K3AddParams {
    uint32_t count;
    uint32_t _pad;
};

kernel void k3_add_bf16(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* y       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant K3AddParams& p      [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base + 4u <= p.count) {
        float4 a4 = k3_bf16x4(*(device const uint2*)(x + base));
        float4 b4 = k3_bf16x4(*(device const uint2*)(y + base));
        float4 s = a4 + b4;
        *(device uint2*)(out + base) = uint2(as_type<uint>(bfloat2(s.xy)), as_type<uint>(bfloat2(s.zw)));
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            out[i] = bfloat(float(x[i]) + float(y[i]));
        }
    }
}

struct K3AddMoeSharedParams {
    uint32_t rows;
    uint32_t D;           // 7168
    uint32_t comm_stride; // 10752
    uint32_t sh_offset;   // 3584
};

kernel void k3_add_moe_shared(
    device const bfloat* up_out      [[buffer(0)]],
    device const bfloat* comm_buf    [[buffer(1)]],
    device bfloat* delta_out         [[buffer(2)]],
    constant K3AddMoeSharedParams& p [[buffer(3)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d0 = gid.x * 4u;
    uint r = gid.y;
    if (r >= p.rows || d0 >= p.D) return;
    uint64_t u_idx = (uint64_t)r * p.D + d0;
    uint64_t c_idx = (uint64_t)r * p.comm_stride + p.sh_offset + d0;
    float4 u4 = k3_bf16x4(*(device const uint2*)(up_out + u_idx));
    float4 s4 = k3_bf16x4(*(device const uint2*)(comm_buf + c_idx));
    float4 sum = u4 + s4;
    *(device uint2*)(delta_out + u_idx) = uint2(as_type<uint>(bfloat2(sum.xy)), as_type<uint>(bfloat2(sum.zw)));
}

// ============================================================================
// 2. Kimi Delta Attention (KDA) — 4-tap Causal ShortConv1d + Recurrent Delta Rule
// ============================================================================

constant constexpr uint KDA_D = 128u;
constant constexpr uint KDA_TAPS = 4u;

struct K3KdaParams {
    uint32_t heads;       // local heads = 48
    uint32_t rows;        // number of sequential tokens in this chunk
    uint32_t proj_stride; // 3 * W_local = 18432
    uint32_t gate_stride; // W_local = 6144
    uint32_t out_stride;  // W_local = 6144
    float lower_bound;    // -5.0
    float eps;            // 1e-5
    uint32_t _pad;
};

inline void k3_kda_delta_update(
    thread float (&st)[16][4],
    thread const float* a,
    thread const float* kn,
    thread const float* u
) {
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 4; ++i) {
            st[j][i] = fma(kn[i], u[j], st[j][i] * a[i]);
        }
    }
}

// Dispatch: grid = (heads_local=48, 1, 1), tg = (256, 1, 1)
kernel void k3_kda_step(
    device const bfloat* proj   [[buffer(0)]], // [rows, 3 * W_local]
    device const bfloat* fgate  [[buffer(1)]], // [rows, W_local]
    device const bfloat* braw   [[buffer(2)]], // [rows, heads_local]
    device const bfloat* g2     [[buffer(3)]], // [rows, W_local]
    device bfloat* y            [[buffer(4)]], // [rows, W_local]
    device float* S_base        [[buffer(5)]], // [heads_local, 128, 128] FP32
    device bfloat* conv_state   [[buffer(6)]], // [3, 3 * W_local] BF16
    device const float* conv_q  [[buffer(7)]], // [W_local, 4] FP32
    device const float* conv_k  [[buffer(8)]], // [W_local, 4] FP32
    device const float* conv_v  [[buffer(9)]], // [W_local, 4] FP32
    device const float* A_log   [[buffer(10)]], // [heads_local] FP32
    device const float* dt_bias [[buffer(11)]], // [W_local] FP32
    device const float* o_norm  [[buffer(12)]], // [128] FP32
    constant K3KdaParams& a     [[buffer(13)]],
    uint hl                     [[threadgroup_position_in_grid]],
    uint t                      [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (hl >= a.heads) return;

    threadgroup float tq[KDA_D], tk[KDA_D], tv[KDA_D], ta[KDA_D], part[8];
    threadgroup float beta;

    const uint W = a.heads * KDA_D;
    device float* S = S_base + (uint64_t)hl * KDA_D * KDA_D;

    float st[16][4];
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 4; ++i) {
            st[j][i] = S[(16u * sg + (uint)j) * KDA_D + 4u * lane + (uint)i];
        }
    }

    uint ch[2];
    float cw[2][KDA_TAPS];
    float win[2][KDA_TAPS - 1u];
    const uint nch = (t < 128u) ? 2u : 1u;
    for (uint c = 0; c < nch; ++c) {
        const uint lc = t + 256u * c;
        const uint part3 = lc / KDA_D;
        const uint d = lc % KDA_D;
        ch[c] = part3 * W + hl * KDA_D + d;
        device const float* cwp = (part3 == 0u ? conv_q : (part3 == 1u ? conv_k : conv_v)) + (hl * KDA_D + d) * KDA_TAPS;
        for (uint j = 0; j < KDA_TAPS; ++j) cw[c][j] = cwp[j];
        for (uint j = 0; j < KDA_TAPS - 1u; ++j) win[c][j] = float(conv_state[(uint64_t)j * 3ull * W + ch[c]]);
    }

    const float A = metal::precise::exp(A_log[hl]);

    for (uint row = 0; row < a.rows; ++row) {
        for (uint c = 0; c < nch; ++c) {
            const float x = float(proj[(uint64_t)row * a.proj_stride + ch[c]]);
            float acc = win[c][0] * cw[c][0];
            acc = fma(win[c][1], cw[c][1], acc);
            acc = fma(win[c][2], cw[c][2], acc);
            acc = fma(x, cw[c][3], acc);
            const float act = float(bfloat(acc * k3_sigmoid(acc)));
            const uint lc = t + 256u * c;
            if (lc < KDA_D) {
                tq[lc] = act;
            } else if (lc < 2u * KDA_D) {
                tk[lc - KDA_D] = act;
            } else {
                tv[lc - 2u * KDA_D] = act;
            }
            win[c][0] = win[c][1];
            win[c][1] = win[c][2];
            win[c][2] = x;
        }
        if (t < KDA_D) {
            const float g = float(fgate[(uint64_t)row * a.gate_stride + hl * KDA_D + t]) + dt_bias[hl * KDA_D + t];
            ta[t] = metal::precise::exp(a.lower_bound * k3_sigmoid(A * g));
        }
        if (t == 0u) {
            beta = k3_sigmoid(float(braw[(uint64_t)row * a.heads + hl]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float qn[4], kn[4], av[4];
        float ss_q = 0.0f, ss_k = 0.0f;
        for (int i = 0; i < 4; ++i) {
            qn[i] = tq[4u * lane + (uint)i];
            kn[i] = tk[4u * lane + (uint)i];
            av[i] = ta[4u * lane + (uint)i];
            ss_q = fma(qn[i], qn[i], ss_q);
            ss_k = fma(kn[i], kn[i], ss_k);
        }
        const float rq = metal::precise::sqrt(simd_sum(ss_q) + 1e-6f);
        const float rk = metal::precise::sqrt(simd_sum(ss_k) + 1e-6f);
        // 1 / sqrt(128) = 0.08838834764831845f
        for (int i = 0; i < 4; ++i) {
            qn[i] = (qn[i] / rq) * 0.08838834764831845f;
            kn[i] = kn[i] / rk;
        }

        float u[16], o[16];
        for (int j = 0; j < 16; ++j) {
            float p = 0.0f;
            for (int i = 0; i < 4; ++i) p = fma(st[j][i] * av[i], kn[i], p);
            u[j] = (tv[16u * sg + (uint)j] - simd_sum(p)) * beta;
        }
        k3_kda_delta_update(st, av, kn, u);

        for (int j = 0; j < 16; ++j) {
            float p = 0.0f;
            for (int i = 0; i < 4; ++i) p = fma(st[j][i], qn[i], p);
            o[j] = float(bfloat(simd_sum(p)));
        }

        float ss = 0.0f;
        for (int j = 0; j < 16; ++j) ss = fma(o[j], o[j], ss);
        if (lane == 0u) part[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float var = 0.0f;
        for (uint g = 0; g < 8u; ++g) var += part[g];
        const float rstd = 1.0f / metal::precise::sqrt(var / float(KDA_D) + a.eps);
        if (lane < 16u) {
            const uint v = 16u * sg + lane;
            const float gate = k3_sigmoid(float(g2[(uint64_t)row * a.gate_stride + hl * KDA_D + v]));
            y[(uint64_t)row * a.out_stride + hl * KDA_D + v] = bfloat(o[lane] * rstd * o_norm[v] * gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Commit updated recurrent state S and conv ring window
    for (int j = 0; j < 16; ++j) {
        for (int i = 0; i < 4; ++i) {
            S[(16u * sg + (uint)j) * KDA_D + 4u * lane + (uint)i] = st[j][i];
        }
    }
    for (uint c = 0; c < nch; ++c) {
        for (uint j = 0; j < KDA_TAPS - 1u; ++j) {
            conv_state[(uint64_t)j * 3ull * W + ch[c]] = bfloat(win[c][j]);
        }
    }
}

// ============================================================================
// 3. Gated-DSA NoPE MLA + Top-2048 Sparse Indexer (24 Layers)
// ============================================================================

constant constexpr uint MLA_LAT = 512u;
constant constexpr uint MLA_ROPE = 64u;
constant constexpr uint MLA_KEY = MLA_LAT + MLA_ROPE; // 576
constant constexpr uint MLA_NOPE = 128u;
constant constexpr uint MLA_VD = 128u;
constant constexpr uint MLA_QD = MLA_NOPE + MLA_ROPE; // 192
constant constexpr uint MLA_SPLITS = 16u;
constant constexpr uint MLA_TILE = 16u;

constant constexpr uint DSA_IH = 32u;
constant constexpr uint DSA_ID = 128u;
constant constexpr uint DSA_TOPK = 2048u;

struct K3MlaParams {
    uint32_t start_pos;
    uint32_t rows;
    uint32_t heads;       // local heads = 48
    uint32_t q_stride;    // 48 * 192 = 9216
    uint32_t kv_stride;   // 576
    uint32_t gate_stride; // 48 * 128 = 6144
    uint32_t out_stride;  // 48 * 128 = 6144
    float eps;            // 1e-5
    float scale;          // 1 / sqrt(192) = 0.07216878364870323f
    uint32_t score_stride; // max_ctx aligned stride for DSA indexer scores
    float idx_w_scale;    // 1 / sqrt(32 * 128) = 1 / 64.0f = 0.015625f
    uint32_t _pad;
};

// Dispatch: grid = (rows, 1, 1), tg = (256, 1, 1)
kernel void k3_mla_cache(
    device const bfloat* kv      [[buffer(0)]], // [rows, 576]
    device const bfloat* w_norm  [[buffer(1)]], // [512]
    device bfloat* cache         [[buffer(2)]], // [max_ctx, 576]
    constant K3MlaParams& a      [[buffer(3)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    threadgroup float part[8];
    device const bfloat* x = kv + (uint64_t)row * a.kv_stride;
    device bfloat* dst = cache + (uint64_t)(a.start_pos + row) * MLA_KEY;
    float ss = 0.0f;
    for (uint i = t; i < MLA_LAT; i += 256u) {
        float xv = float(x[i]);
        ss = fma(xv, xv, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint g = 0; g < 8u; ++g) var += part[g];
    const float r = metal::precise::rsqrt(var / float(MLA_LAT) + a.eps);
    for (uint i = t; i < MLA_LAT; i += 256u) {
        dst[i] = bfloat(float(w_norm[i]) * float(bfloat(float(x[i]) * r)));
    }
    if (t < MLA_ROPE) {
        dst[MLA_LAT + t] = x[MLA_LAT + t];
    }
}

// Dispatch: grid = (2, heads_local=48, 1), tg = (256, 1, 1) [2 * 256 = 512 latent cols]
kernel void k3_mla_qlat(
    device const bfloat* q       [[buffer(0)]], // [rows, heads * 192]
    device const bfloat* kvb     [[buffer(1)]], // [heads * 256, 512] local shard
    device float* qlat           [[buffer(2)]], // [rows, heads, 512]
    constant K3MlaParams& a      [[buffer(3)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]]
) {
    const uint hl = tg.y;
    const uint c = tg.x * 256u + t;
    if (hl >= a.heads || c >= MLA_LAT) return;
    device const bfloat* wk = kvb + (uint64_t)hl * (MLA_NOPE + MLA_VD) * MLA_LAT + c;
    for (uint r0 = 0; r0 < a.rows; r0 += 16u) {
        float acc[16];
        for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
        for (uint d = 0; d < MLA_NOPE; ++d) {
            const float wv = float(wk[(uint64_t)d * MLA_LAT]);
            for (int r = 0; r < 16; ++r) {
                if (r0 + (uint)r < a.rows) {
                    acc[r] = fma(float(q[(uint64_t)(r0 + (uint)r) * a.q_stride + hl * MLA_QD + d]), wv, acc[r]);
                }
            }
        }
        for (int r = 0; r < 16; ++r) {
            if (r0 + (uint)r < a.rows) {
                qlat[((uint64_t)(r0 + (uint)r) * a.heads + hl) * MLA_LAT + c] = acc[r];
            }
        }
    }
}

inline uint2 k3_dense_split(uint n, uint s) {
    const uint span = 512u * ((n + 512u * MLA_SPLITS - 1u) / (512u * MLA_SPLITS));
    return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// Dense causal MLA attend (exact when visible keys <= 2048)
// Dispatch: grid = (ceil(heads/4), 16, rows), tg = (128, 1, 1)
kernel void k3_mla_attend(
    device const bfloat* q       [[buffer(0)]],
    device const float* qlat     [[buffer(1)]],
    device const bfloat* cache   [[buffer(2)]],
    device float* partial        [[buffer(3)]],
    constant K3MlaParams& a      [[buffer(4)]],
    uint3 tg                     [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint nsg                     [[simdgroups_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat tile[MLA_TILE * MLA_KEY];
    const uint r = tg.z;
    const uint s = tg.y;
    const uint hl = tg.x * nsg + sg;
    if (r >= a.rows) return;
    const uint n = a.start_pos + r + 1u;
    const uint2 span = k3_dense_split(n, s);
    if (span.x >= span.y) return;

    const bool live = hl < a.heads;
    float qv[16], qr[2], o[16];
    float m = -INFINITY, l = 0.0f;
    for (int i = 0; i < 16; ++i) {
        qv[i] = live ? qlat[((uint64_t)r * a.heads + hl) * MLA_LAT + 16u * lane + (uint)i] : 0.0f;
        o[i] = 0.0f;
    }
    for (int i = 0; i < 2; ++i) {
        qr[i] = live ? float(q[(uint64_t)r * a.q_stride + hl * MLA_QD + MLA_NOPE + 2u * lane + (uint)i]) : 0.0f;
    }

    for (uint k0 = span.x; k0 < span.y; k0 += MLA_TILE) {
        const uint kn = min(MLA_TILE, span.y - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < kn * MLA_KEY / 4u; i += nsg * 32u) {
            ((threadgroup uint2*)tile)[i] = ((device const uint2*)(cache + (uint64_t)k0 * MLA_KEY))[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < kn; ++j) {
            threadgroup const bfloat* key = tile + j * MLA_KEY;
            float p = 0.0f;
            for (int i = 0; i < 16; ++i) p = fma(qv[i], float(key[16u * lane + (uint)i]), p);
            for (int i = 0; i < 2; ++i) p = fma(qr[i], float(key[MLA_LAT + 2u * lane + (uint)i]), p);
            const float sc = simd_sum(p) * a.scale;
            const float mn = max(m, sc);
            const float corr = metal::precise::exp(m - mn);
            const float e = metal::precise::exp(sc - mn);
            l = fma(l, corr, e);
            for (int i = 0; i < 16; ++i) o[i] = fma(e, float(key[16u * lane + (uint)i]), o[i] * corr);
            m = mn;
        }
    }
    if (!live) return;
    device float* out = partial + (((uint64_t)r * a.heads + hl) * MLA_SPLITS + s) * (MLA_LAT + 2u);
    if (lane == 0u) {
        out[0] = m;
        out[1] = l;
    }
    for (int i = 0; i < 16; ++i) out[2u + 16u * lane + (uint)i] = o[i];
}

// Dispatch: grid = (heads_local=48, rows, 1), tg = (256, 1, 1)
kernel void k3_mla_merge(
    device const float* partial  [[buffer(0)]],
    device float* olat           [[buffer(1)]],
    constant K3MlaParams& a      [[buffer(2)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]]
) {
    const uint hl = tg.x;
    const uint r = tg.y;
    if (hl >= a.heads || r >= a.rows) return;
    const uint n = a.start_pos + r + 1u;
    device const float* p = partial + ((uint64_t)r * a.heads + hl) * MLA_SPLITS * (MLA_LAT + 2u);
    float M = -INFINITY;
    for (uint s = 0; s < MLA_SPLITS; ++s) {
        uint2 sp = k3_dense_split(n, s);
        if (sp.x < sp.y) M = max(M, p[s * (MLA_LAT + 2u)]);
    }
    float L = 0.0f;
    float acc[2] = {0.0f, 0.0f};
    for (uint s = 0; s < MLA_SPLITS; ++s) {
        uint2 sp = k3_dense_split(n, s);
        if (sp.x >= sp.y) continue;
        const float f = metal::precise::exp(p[s * (MLA_LAT + 2u)] - M);
        L = fma(p[s * (MLA_LAT + 2u) + 1u], f, L);
        for (int i = 0; i < 2; ++i) acc[i] = fma(p[s * (MLA_LAT + 2u) + 2u + 2u * t + (uint)i], f, acc[i]);
    }
    for (int i = 0; i < 2; ++i) {
        olat[((uint64_t)r * a.heads + hl) * MLA_LAT + 2u * t + (uint)i] = acc[i] / L;
    }
}

// DSA Top-2048 Indexer: LayerNorm(128, eps=1e-5) on wk_out -> idx_cache [max_ctx, 128] BF16 (NoPE: index_rope_dim=0)
// Dispatch: grid = (rows, 1, 1), tg = (32, 1, 1)
kernel void k3_dsa_index_key(
    device const float* wk_out   [[buffer(0)]], // [rows, 128] FP32
    device const bfloat* w_ln    [[buffer(1)]], // [128] BF16
    device const bfloat* b_ln    [[buffer(2)]], // [128] BF16
    device bfloat* idx_cache     [[buffer(3)]], // [max_ctx, 128] BF16
    constant K3MlaParams& a      [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    device const float* x = wk_out + (uint64_t)row * DSA_ID;
    float v[4];
    float s = 0.0f;
    for (uint q = 0; q < 4u; ++q) {
        v[q] = x[lane + 32u * q];
        s += v[q];
    }
    const float mean = simd_sum(s) / float(DSA_ID);
    float d = 0.0f;
    for (uint q = 0; q < 4u; ++q) {
        float diff = v[q] - mean;
        d = fma(diff, diff, d);
    }
    const float rstd = metal::precise::rsqrt(simd_sum(d) / float(DSA_ID) + a.eps);
    device bfloat* dst = idx_cache + (uint64_t)(a.start_pos + row) * DSA_ID;
    for (uint q = 0; q < 4u; ++q) {
        const uint i = lane + 32u * q;
        dst[i] = bfloat(fma((v[q] - mean) * rstd, float(w_ln[i]), float(b_ln[i])));
    }
}

// DSA Indexer score: S[r, k] = sum_{h=0..31} (w_idx[r, h] * (1/64)) * max(dot(q_idx[r, h], idx_cache[k]), 0)
// Dispatch: grid = (ceil((start_pos + rows) / 256), rows, 1), tg = (128, 1, 1) [2 keys/thread]
kernel void k3_dsa_index_scores(
    device const float* q_idx    [[buffer(0)]], // [rows, 4096] FP32
    device const float* w_idx    [[buffer(1)]], // [rows, 32] FP32
    device const bfloat* cache   [[buffer(2)]], // [max_ctx, 128] BF16
    device float* scores         [[buffer(3)]], // [rows, score_stride] FP32
    constant K3MlaParams& a      [[buffer(4)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]]
) {
    threadgroup float qs[DSA_IH * DSA_ID];
    threadgroup float ws[DSA_IH];
    const uint r = tg.y;
    if (r >= a.rows) return;
    const uint max_pos = a.start_pos + r;

    device const float* qr = q_idx + (uint64_t)r * (DSA_IH * DSA_ID);
    for (uint i = t; i < DSA_IH * DSA_ID; i += 128u) qs[i] = qr[i];
    if (t < DSA_IH) ws[t] = w_idx[(uint64_t)r * DSA_IH + t] * a.idx_w_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kbase = tg.x * 256u + t;
    float d[2][DSA_IH];
    for (uint b = 0; b < 2u; ++b) {
        for (uint h = 0; h < DSA_IH; ++h) d[b][h] = 0.0f;
    }
    uint kk[2] = { kbase, kbase + 128u };
    device const bfloat* kb[2] = {
        cache + (uint64_t)kk[0] * DSA_ID,
        cache + (uint64_t)kk[1] * DSA_ID
    };
    for (uint i = 0; i < DSA_ID; ++i) {
        float kv0 = (kk[0] <= max_pos) ? float(kb[0][i]) : 0.0f;
        float kv1 = (kk[1] <= max_pos) ? float(kb[1][i]) : 0.0f;
        for (uint h = 0; h < DSA_IH; ++h) {
            const float qv = qs[h * DSA_ID + i];
            d[0][h] = fma(qv, kv0, d[0][h]);
            d[1][h] = fma(qv, kv1, d[1][h]);
        }
    }
    for (uint b = 0; b < 2u; ++b) {
        if (kk[b] > max_pos) continue;
        float s = 0.0f;
        for (uint h = 0; h < DSA_IH; ++h) s = fma(ws[h], max(d[b][h], 0.0f), s);
        scores[(uint64_t)r * a.score_stride + kk[b]] = s;
    }
}

inline uint k3_float_order_key(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 4-pass 8-bit radix Top-2048 selection (ties broken to lower position, output sorted by position)
// Dispatch: grid = (rows, 1, 1), tg = (1024, 1, 1)
kernel void k3_dsa_index_topk(
    device const float* scores   [[buffer(0)]], // [rows, score_stride]
    device uint32_t* topk_list   [[buffer(1)]], // [rows, 2048]
    device uint32_t* nkeys_out   [[buffer(2)]], // [rows]
    constant K3MlaParams& a      [[buffer(3)]],
    uint r                       [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (r >= a.rows) return;
    threadgroup atomic_uint hist[256];
    threadgroup uint found[2];
    threadgroup uint sums[2][32];

    const uint n = a.start_pos + r + 1u;
    device uint32_t* out = topk_list + (uint64_t)r * DSA_TOPK;
    device const float* sc = scores + (uint64_t)r * a.score_stride;

    if (n <= DSA_TOPK) {
        for (uint i = t; i < n; i += 1024u) out[i] = i;
        if (t == 0u) nkeys_out[r] = n;
        return;
    }

    uint prefix = 0u, mask = 0u, need = DSA_TOPK;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256u) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < n; i += 1024u) {
            const uint k = k3_float_order_key(sc[i]);
            if ((k & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(k >> (uint)shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint above = 0u, b = 255u;
            for (;; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (above + c >= need || b == 0u) break;
                above += c;
            }
            found[0] = b;
            found[1] = need - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= (found[0] << (uint)shift);
        mask |= (255u << (uint)shift);
        need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint gt_seen = 0u, eq_seen = 0u;
    for (uint base = 0; base < n; base += 1024u) {
        const uint i = base + t;
        const uint k = (i < n) ? k3_float_order_key(sc[i]) : 0u;
        const uint gt = (i < n && k > prefix) ? 1u : 0u;
        const uint eq = (i < n && k == prefix) ? 1u : 0u;
        const uint gx = simd_prefix_exclusive_sum(gt);
        const uint ex = simd_prefix_exclusive_sum(eq);
        if (lane == 31u) {
            sums[0][sg] = gx + gt;
            sums[1][sg] = ex + eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gb = 0u, eb = 0u, gall = 0u, eall = 0u;
        for (uint g = 0; g < 32u; ++g) {
            if (g < sg) {
                gb += sums[0][g];
                eb += sums[1][g];
            }
            gall += sums[0][g];
            eall += sums[1][g];
        }
        const uint eq_before = eq_seen + eb + ex;
        const uint take = gt | ((eq != 0u && eq_before < need) ? 1u : 0u);
        if (take != 0u) {
            out[gt_seen + gb + gx + min(eq_before, need)] = i;
        }
        gt_seen += gall;
        eq_seen += eall;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0u) nkeys_out[r] = DSA_TOPK;
}

inline uint2 k3_indexed_split(uint n, uint s) {
    const uint span = 128u * ((n + 128u * MLA_SPLITS - 1u) / (128u * MLA_SPLITS));
    return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// Sparse Top-2048 indexed MLA attend
// Dispatch: grid = (ceil(heads/4), 16, rows), tg = (128, 1, 1)
kernel void k3_mla_attend_indexed(
    device const bfloat* q         [[buffer(0)]],
    device const float* qlat       [[buffer(1)]],
    device const bfloat* cache     [[buffer(2)]],
    device const uint32_t* key_ids [[buffer(3)]], // [rows, 2048]
    device const uint32_t* nkeys   [[buffer(4)]], // [rows]
    device float* partial          [[buffer(5)]],
    constant K3MlaParams& a        [[buffer(6)]],
    uint3 tg                       [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint nsg                       [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    const uint r = tg.z;
    const uint s = tg.y;
    const uint hl = tg.x * nsg + sg;
    if (r >= a.rows || hl >= a.heads) return;
    const uint nk = nkeys[r];
    const uint2 span = k3_indexed_split(nk, s);
    if (span.x >= span.y) return;

    float qv[16], qr[2], o[16];
    float m = -INFINITY, l = 0.0f;
    for (int i = 0; i < 16; ++i) {
        qv[i] = qlat[((uint64_t)r * a.heads + hl) * MLA_LAT + 16u * lane + (uint)i];
        o[i] = 0.0f;
    }
    for (int i = 0; i < 2; ++i) {
        qr[i] = float(q[(uint64_t)r * a.q_stride + hl * MLA_QD + MLA_NOPE + 2u * lane + (uint)i]);
    }

    device const uint32_t* row_keys = key_ids + (uint64_t)r * DSA_TOPK;
    for (uint j = span.x; j < span.y; ++j) {
        device const bfloat* key = cache + (uint64_t)row_keys[j] * MLA_KEY;
        float p = 0.0f;
        for (int i = 0; i < 16; ++i) p = fma(qv[i], float(key[16u * lane + (uint)i]), p);
        for (int i = 0; i < 2; ++i) p = fma(qr[i], float(key[MLA_LAT + 2u * lane + (uint)i]), p);
        const float sc = simd_sum(p) * a.scale;
        const float mn = max(m, sc);
        const float corr = metal::precise::exp(m - mn);
        const float e = metal::precise::exp(sc - mn);
        l = fma(l, corr, e);
        for (int i = 0; i < 16; ++i) o[i] = fma(e, float(key[16u * lane + (uint)i]), o[i] * corr);
        m = mn;
    }

    device float* out = partial + (((uint64_t)r * a.heads + hl) * MLA_SPLITS + s) * (MLA_LAT + 2u);
    if (lane == 0u) {
        out[0] = m;
        out[1] = l;
    }
    for (int i = 0; i < 16; ++i) out[2u + 16u * lane + (uint)i] = o[i];
}

// Dispatch: grid = (heads_local=48, rows, 1), tg = (256, 1, 1)
kernel void k3_mla_merge_indexed(
    device const float* partial    [[buffer(0)]],
    device const uint32_t* nkeys   [[buffer(1)]],
    device float* olat             [[buffer(2)]],
    constant K3MlaParams& a        [[buffer(3)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint t                         [[thread_index_in_threadgroup]]
) {
    const uint hl = tg.x;
    const uint r = tg.y;
    if (hl >= a.heads || r >= a.rows) return;
    const uint nk = nkeys[r];
    device const float* p = partial + ((uint64_t)r * a.heads + hl) * MLA_SPLITS * (MLA_LAT + 2u);
    float M = -INFINITY;
    for (uint s = 0; s < MLA_SPLITS; ++s) {
        uint2 sp = k3_indexed_split(nk, s);
        if (sp.x < sp.y) M = max(M, p[s * (MLA_LAT + 2u)]);
    }
    float L = 0.0f;
    float acc[2] = {0.0f, 0.0f};
    for (uint s = 0; s < MLA_SPLITS; ++s) {
        uint2 sp = k3_indexed_split(nk, s);
        if (sp.x >= sp.y) continue;
        const float f = metal::precise::exp(p[s * (MLA_LAT + 2u)] - M);
        L = fma(p[s * (MLA_LAT + 2u) + 1u], f, L);
        for (int i = 0; i < 2; ++i) acc[i] = fma(p[s * (MLA_LAT + 2u) + 2u + 2u * t + (uint)i], f, acc[i]);
    }
    for (int i = 0; i < 2; ++i) {
        olat[((uint64_t)r * a.heads + hl) * MLA_LAT + 2u * t + (uint)i] = acc[i] / L;
    }
}

// W_uv projection + sigmoid output gate
// Dispatch: grid = (32, heads_local=48, 1), tg = (128, 1, 1) [4 simdgroups * 32 = 128 v_dims]
kernel void k3_mla_uv(
    device const float* olat     [[buffer(0)]], // [rows, heads, 512]
    device const bfloat* kvb     [[buffer(1)]], // [heads * 256, 512] local shard
    device const bfloat* gate    [[buffer(2)]], // [rows, heads * 128]
    device bfloat* y             [[buffer(3)]], // [rows, heads * 128]
    constant K3MlaParams& a      [[buffer(4)]],
    uint2 tg                     [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint nsg                     [[simdgroups_per_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    const uint hl = tg.y;
    const uint v = tg.x * nsg + sg;
    if (hl >= a.heads || v >= MLA_VD) return;
    device const bfloat* wv = kvb + ((uint64_t)hl * (MLA_NOPE + MLA_VD) + MLA_NOPE + v) * MLA_LAT;
    constexpr int RB = 16;
    for (uint r0 = 0; r0 < a.rows; r0 += (uint)RB) {
        float acc[RB];
        for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
        for (uint c = lane * 4u; c < MLA_LAT; c += 128u) {
            const float4 w4 = k3_bf16x4(*(device const uint2*)(wv + c));
            for (int r = 0; r < RB; ++r) {
                if (r0 + (uint)r >= a.rows) break;
                const float4 x4 = *(device const float4*)(olat + (((uint64_t)(r0 + (uint)r) * a.heads + hl) * MLA_LAT + c));
                for (int j = 0; j < 4; ++j) acc[r] = fma(x4[j], w4[j], acc[r]);
            }
        }
        for (int r = 0; r < RB; ++r) {
            const float sv = simd_sum(acc[r]);
            if (lane == 0u && r0 + (uint)r < a.rows) {
                const uint row = r0 + (uint)r;
                const uint col = hl * MLA_VD + v;
                const float g = float(bfloat(k3_sigmoid(float(gate[(uint64_t)row * a.gate_stride + col]))));
                y[(uint64_t)row * a.out_stride + col] = bfloat(float(bfloat(sv)) * g);
            }
        }
    }
}

// ============================================================================
// 4. Latent MoE Sigmoid Router + MXFP4 Routed Experts
// ============================================================================

struct K3RouteParams {
    uint32_t rows;
    uint32_t experts; // 896
    uint32_t topk;    // 16
    uint32_t _pad;
};

// Dispatch: grid = (rows, 1, 1), tg = (1024, 1, 1)
kernel void k3_router(
    device const float* logits   [[buffer(0)]], // [rows, 896] FP32
    device const float* bias     [[buffer(1)]], // [896] FP32
    device uint32_t* ids         [[buffer(2)]], // [rows, 16]
    device float* weights        [[buffer(3)]], // [rows, 16]
    constant K3RouteParams& a    [[buffer(4)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint t                       [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint nt                      [[threads_per_threadgroup]]
) {
    if (row >= a.rows) return;
    threadgroup float s_val[1024];
    threadgroup float best_v[32];
    threadgroup uint best_i[32];
    threadgroup uint chosen[32];

    for (uint e = t; e < a.experts; e += nt) {
        s_val[e] = k3_sigmoid(logits[(uint64_t)row * a.experts + e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float c = (t < a.experts) ? (s_val[t] + bias[t]) : -INFINITY;
    for (uint k = 0; k < a.topk; ++k) {
        float v = c;
        uint i = t;
        for (ushort off = 16; off >= 1; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const uint oi = simd_shuffle_down(i, off);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (lane == 0u) {
            best_v[sg] = v;
            best_i[sg] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            float bv = best_v[0];
            uint bi = best_i[0];
            for (uint g = 1; g < (nt + 31u) / 32u; ++g) {
                if (best_v[g] > bv || (best_v[g] == bv && best_i[g] < bi)) {
                    bv = best_v[g];
                    bi = best_i[g];
                }
            }
            chosen[k] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == chosen[k]) c = -INFINITY;
    }

    if (t == 0u) {
        float z = 0.0f;
        for (uint k = 0; k < a.topk; ++k) z += s_val[chosen[k]];
        z += 1e-20f;
        for (uint k = 0; k < a.topk; ++k) {
            ids[(uint64_t)row * a.topk + k] = chosen[k];
            weights[(uint64_t)row * a.topk + k] = s_val[chosen[k]] / z;
        }
    }
}

struct K3ExpertPtrs {
    device const uchar* w1p;
    device const uchar* w1s;
    device const uchar* w3p;
    device const uchar* w3s;
    device const uchar* w2p;
    device const uchar* w2s;
};

struct K3PlanParams {
    uint32_t pairs;
    uint32_t experts;
    uint32_t first;
    uint32_t last;
};

constant constexpr uint K3_NOWHERE = 0xFFFFFFFFu;

// Dispatch: grid = (1, 1, 1), tg = (1024, 1, 1)
kernel void k3_route_plan(
    device const uint32_t* ids   [[buffer(0)]],
    device uint32_t* slots       [[buffer(1)]],
    device uint32_t* nslots      [[buffer(2)]],
    device uint32_t* pairs       [[buffer(3)]],
    device uint32_t* where       [[buffer(4)]],
    constant K3PlanParams& a     [[buffer(5)]],
    uint t                       [[thread_index_in_threadgroup]],
    uint nt                      [[threads_per_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint count[1024], cursor[1024];
    threadgroup uint start[1024], part_n[32], part_s[32];

    for (uint e = t; e < 1024u; e += nt) {
        atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = t; p < a.pairs; p += nt) {
        const uint e = ids[p];
        if (e >= a.first && e < a.last) {
            atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = (t < a.experts) ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
    const uint before_n = simd_prefix_exclusive_sum(n);
    const uint before_s = simd_prefix_exclusive_sum(n > 0u ? 1u : 0u);
    if (lane == 31u) {
        part_n[sg] = before_n + n;
        part_s[sg] = before_s + (n > 0u ? 1u : 0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_n = 0u, base_s = 0u;
    for (uint g = 0; g < sg; ++g) {
        base_n += part_n[g];
        base_s += part_s[g];
    }
    if (t < a.experts) start[t] = base_n + before_n;
    if (t < a.experts && n > 0u) {
        slots[3u * (base_s + before_s)] = t;
        slots[3u * (base_s + before_s) + 1u] = base_n + before_n;
        slots[3u * (base_s + before_s) + 2u] = n;
    }
    if (t == nt - 1u) {
        uint total = 0u;
        for (uint g = 0; g < nt / 32u; ++g) total += part_s[g];
        nslots[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = t; p < a.pairs; p += nt) {
        const uint e = ids[p];
        uint pos = K3_NOWHERE;
        if (e >= a.first && e < a.last) {
            pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            pairs[pos] = p;
        }
        where[p] = pos;
    }
}

struct K3XpParams {
    uint32_t K;
    uint32_t N;
    uint32_t topk;
    uint32_t rows;
    float beta;
    float lin;
    uint32_t out_stride; // for combine into [rows, 10752]
    uint32_t _pad;
};

template <int RP>
inline uint k3_stage_rows(
    threadgroup bfloat* xs,
    device const bfloat* X,
    device const uint32_t* pairs,
    uint first,
    uint count,
    uint r0,
    uint K,
    uint topk,
    bool by_row,
    uint t,
    uint nt
) {
    const uint rn = min(uint(RP), count - r0);
    for (uint r = 0; r < rn; ++r) {
        const uint p = pairs[first + r0 + r];
        device const bfloat* src = X + (uint64_t)(by_row ? (p / topk) : (first + r0 + r)) * K;
        for (uint i = t; i < K / 4u; i += nt) {
            ((threadgroup uint2*)(xs + r * K))[i] = ((device const uint2*)src)[i];
        }
    }
    return rn;
}

template <int RP, int NW>
inline void k3_xp_chains(
    thread float (&acc)[NW][RP],
    threadgroup const bfloat* xs,
    uint K,
    uint rn,
    device const uchar* const thread (&wp)[NW],
    device const uchar* const thread (&ws)[NW],
    uint c
) {
    for (int v = 0; v < NW; ++v) {
        for (int r = 0; r < RP; ++r) acc[v][r] = 0.0f;
    }
    for (uint g = c; g < K / 32u; g += 8u) {
        float p[NW][RP];
        for (int v = 0; v < NW; ++v) {
            for (int r = 0; r < RP; ++r) p[v][r] = 0.0f;
        }
        for (int h = 0; h < 2; ++h) {
            float w[NW][16];
            for (int v = 0; v < NW; ++v) {
                const uint2 q = *(device const uint2*)(wp[v] + 16u * g + 8u * (uint)h);
                for (int b = 0; b < 8; ++b) {
                    const float2 f = k3_fp4_pair(((b < 4 ? q.x : q.y) >> (8 * (b & 3))) & 0xFFu);
                    w[v][2 * b] = f.x;
                    w[v][2 * b + 1] = f.y;
                }
            }
            for (int r = 0; r < RP; ++r) {
                if (uint(r) >= rn) break;
                threadgroup const bfloat* x = xs + (uint)r * K + 32u * g + 16u * (uint)h;
                for (int j = 0; j < 16; j += 2) {
                    const float2 x2 = float2(*(threadgroup const bfloat2*)(x + j));
                    for (int v = 0; v < NW; ++v) {
                        p[v][r] = fma(x2.x, w[v][j], p[v][r]);
                        p[v][r] = fma(x2.y, w[v][j + 1], p[v][r]);
                    }
                }
            }
        }
        for (int v = 0; v < NW; ++v) {
            const uchar sc = ws[v][g];
            for (int r = 0; r < RP; ++r) {
                acc[v][r] = k3_scaled_fma(p[v][r], sc, acc[v][r]);
            }
        }
    }
}

inline float k3_xtree8(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v;
}

// Dispatch: grid = (N / 16, max_active_experts, 1), tg = (128, 1, 1) [4 simdgroups * 4 outputs = 16 outputs/TG]
template <int RP>
kernel void k3_xp_up(
    device const bfloat* X         [[buffer(0)]],
    device const K3ExpertPtrs* tbl [[buffer(1)]],
    device const uint32_t* slots   [[buffer(2)]],
    device const uint32_t* nslots  [[buffer(3)]],
    device const uint32_t* pairs   [[buffer(4)]],
    device bfloat* act             [[buffer(5)]],
    constant K3XpParams& a         [[buffer(6)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint t                         [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint nsg                       [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat xs[RP * 3584];
    if (tg.y >= nslots[0]) return;
    const uint e = slots[3u * tg.y];
    const uint first = slots[3u * tg.y + 1u];
    const uint count = slots[3u * tg.y + 2u];
    const K3ExpertPtrs w = tbl[e];
    const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
    const uint c = lane & 7u;
    const uint rowb = a.K / 2u;
    const uint groups = a.K / 32u;
    device const uchar* const wp[2] = { w.w1p + (uint64_t)n * rowb, w.w3p + (uint64_t)n * rowb };
    device const uchar* const ws[2] = { w.w1s + (uint64_t)n * groups, w.w3s + (uint64_t)n * groups };

    for (uint r0 = 0; r0 < count; r0 += (uint)RP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rn = k3_stage_rows<RP>(xs, X, pairs, first, count, r0, a.K, a.topk, true, t, nsg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc[2][RP];
        k3_xp_chains<RP, 2>(acc, xs, a.K, rn, wp, ws, c);
        for (int r = 0; r < RP; ++r) {
            const float gv = float(bfloat(k3_xtree8(acc[0][r])));
            const float uv = float(bfloat(k3_xtree8(acc[1][r])));
            if (c == 0u && uint(r) < rn && n < a.N) {
                act[(uint64_t)(first + r0 + (uint)r) * a.N + n] = bfloat(k3_situ(gv, uv, a.beta, a.lin));
            }
        }
    }
}

template <int RP>
kernel void k3_xp_down(
    device const bfloat* act       [[buffer(0)]],
    device const K3ExpertPtrs* tbl [[buffer(1)]],
    device const uint32_t* slots   [[buffer(2)]],
    device const uint32_t* nslots  [[buffer(3)]],
    device const uint32_t* pairs   [[buffer(4)]],
    device bfloat* out             [[buffer(5)]],
    constant K3XpParams& a         [[buffer(6)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint t                         [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint nsg                       [[simdgroups_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat xs[RP * 3072];
    if (tg.y >= nslots[0]) return;
    const uint e = slots[3u * tg.y];
    const uint first = slots[3u * tg.y + 1u];
    const uint count = slots[3u * tg.y + 2u];
    const K3ExpertPtrs w = tbl[e];
    const uint n = (tg.x * nsg + sg) * 4u + (lane >> 3);
    const uint c = lane & 7u;
    const uint rowb = a.K / 2u;
    const uint groups = a.K / 32u;
    device const uchar* const wp[1] = { w.w2p + (uint64_t)n * rowb };
    device const uchar* const ws[1] = { w.w2s + (uint64_t)n * groups };

    for (uint r0 = 0; r0 < count; r0 += (uint)RP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rn = k3_stage_rows<RP>(xs, act, pairs, first, count, r0, a.K, a.topk, false, t, nsg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc[1][RP];
        k3_xp_chains<RP, 1>(acc, xs, a.K, rn, wp, ws, c);
        for (int r = 0; r < RP; ++r) {
            const float v = k3_xtree8(acc[0][r]);
            if (c == 0u && uint(r) < rn && n < a.N) {
                out[(uint64_t)(first + r0 + (uint)r) * a.N + n] = bfloat(v);
            }
        }
    }
}

template [[host_name("k3_xp_up_r1")]] kernel void k3_xp_up<1>(
    device const bfloat*, device const K3ExpertPtrs*, device const uint32_t*, device const uint32_t*,
    device const uint32_t*, device bfloat*, constant K3XpParams&, uint2, uint, uint, uint, uint);
template [[host_name("k3_xp_up_r4")]] kernel void k3_xp_up<4>(
    device const bfloat*, device const K3ExpertPtrs*, device const uint32_t*, device const uint32_t*,
    device const uint32_t*, device bfloat*, constant K3XpParams&, uint2, uint, uint, uint, uint);
template [[host_name("k3_xp_down_r1")]] kernel void k3_xp_down<1>(
    device const bfloat*, device const K3ExpertPtrs*, device const uint32_t*, device const uint32_t*,
    device const uint32_t*, device bfloat*, constant K3XpParams&, uint2, uint, uint, uint, uint);
template [[host_name("k3_xp_down_r4")]] kernel void k3_xp_down<4>(
    device const bfloat*, device const K3ExpertPtrs*, device const uint32_t*, device const uint32_t*,
    device const uint32_t*, device bfloat*, constant K3XpParams&, uint2, uint, uint, uint, uint);

// Combines local routed expert outputs into comm_buf[row * out_stride + col] (BF16)
kernel void k3_xp_combine_comm(
    device const bfloat* xout    [[buffer(0)]],
    device const uint32_t* where [[buffer(1)]],
    device const float* weights  [[buffer(2)]],
    device bfloat* comm_buf      [[buffer(3)]],
    constant K3XpParams& a       [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= a.N || gid.y >= a.rows) return;
    float sum = 0.0f;
    for (uint k = 0; k < a.topk; ++k) {
        const uint p = where[(uint64_t)gid.y * a.topk + k];
        if (p == K3_NOWHERE) continue;
        sum = fma(weights[(uint64_t)gid.y * a.topk + k], float(xout[(uint64_t)p * a.N + gid.x]), sum);
    }
    comm_buf[(uint64_t)gid.y * a.out_stride + gid.x] = bfloat(sum);
}

// Writes strided row slice src[row * src_D + col] into dst[row * dst_stride + dst_off + col]
struct K3CopySliceParams {
    uint32_t rows;
    uint32_t src_D;
    uint32_t dst_stride;
    uint32_t dst_offset;
};

kernel void k3_copy_slice_bf16(
    device const bfloat* src         [[buffer(0)]],
    device bfloat* dst               [[buffer(1)]],
    constant K3CopySliceParams& p    [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    uint d0 = gid.x * 4u;
    uint r = gid.y;
    if (r >= p.rows || d0 >= p.src_D) return;
    *(device uint2*)(dst + (uint64_t)r * p.dst_stride + p.dst_offset + d0) =
        *(device const uint2*)(src + (uint64_t)r * p.src_D + d0);
}

// ============================================================================
// 5. MoonViT-V2 (27 Blocks, 1024->1536 QKV, 2D RoPE) + PatchMergerV2
// ============================================================================

struct MoonVitPosParams {
    uint32_t gh;
    uint32_t gw;
    uint32_t D;     // 1024
    uint32_t init_h; // 64
    uint32_t init_w; // 64
    uint32_t _pad;
};

// Bilinear interpolation (align_corners=False) of pos_emb [64, 64, 1024] added in-place to x [gh*gw, 1024]
kernel void moonvit_add_pos_2d(
    device bfloat* x               [[buffer(0)]], // [gh * gw, 1024]
    device const bfloat* pos_emb   [[buffer(1)]], // [64, 64, 1024]
    constant MoonVitPosParams& p   [[buffer(2)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint idx = gid.y;
    const uint L = p.gh * p.gw;
    if (d >= p.D || idx >= L) return;

    const uint r = idx / p.gw;
    const uint c = idx % p.gw;

    float pos_val;
    if (p.gh == p.init_h && p.gw == p.init_w) {
        pos_val = float(pos_emb[((uint64_t)r * p.init_w + c) * p.D + d]);
    } else {
        float sy = ((float(r) + 0.5f) * (float(p.init_h) / float(p.gh))) - 0.5f;
        float sx = ((float(c) + 0.5f) * (float(p.init_w) / float(p.gw))) - 0.5f;
        sy = clamp(sy, 0.0f, float(p.init_h - 1u));
        sx = clamp(sx, 0.0f, float(p.init_w - 1u));
        uint r0 = uint(floor(sy));
        uint c0 = uint(floor(sx));
        uint r1 = min(r0 + 1u, p.init_h - 1u);
        uint c1 = min(c0 + 1u, p.init_w - 1u);
        float rf = sy - float(r0);
        float cf = sx - float(c0);

        float v00 = float(pos_emb[((uint64_t)r0 * p.init_w + c0) * p.D + d]);
        float v01 = float(pos_emb[((uint64_t)r0 * p.init_w + c1) * p.D + d]);
        float v10 = float(pos_emb[((uint64_t)r1 * p.init_w + c0) * p.D + d]);
        float v11 = float(pos_emb[((uint64_t)r1 * p.init_w + c1) * p.D + d]);
        float top = v00 * (1.0f - cf) + v01 * cf;
        float bot = v10 * (1.0f - cf) + v11 * cf;
        pos_val = top * (1.0f - rf) + bot * rf;
    }

    uint64_t off = (uint64_t)idx * p.D + d;
    x[off] = bfloat(float(x[off]) + float(bfloat(pos_val)));
}

struct MoonVitAttnParams {
    uint32_t L;        // gh * gw
    uint32_t gw;
    uint32_t heads;    // 12
    uint32_t head_dim; // 128
    float scale;       // 1 / sqrt(128) = 0.08838834764831845f
    uint32_t _pad;
};

// Apply 2D RoPE to Q and K inside qkv [L, 3, 12, 128] AND transpose Q, K, V into
// head-major contiguous buffers Q_hm [12, L, 128], K_hm [12, L, 128], V_hm [12, L, 128]!
// Dispatch: threads = (64, 12, L), tg = (64, 1, 1)
kernel void moonvit_apply_rope2d(
    device const bfloat* qkv       [[buffer(0)]], // [L, 3, 12, 128]
    device bfloat* q_hm            [[buffer(1)]], // [12, L, 128]
    device bfloat* k_hm            [[buffer(2)]], // [12, L, 128]
    device bfloat* v_hm            [[buffer(3)]], // [12, L, 128]
    constant MoonVitAttnParams& p  [[buffer(4)]],
    uint3 gid                      [[thread_position_in_grid]]
) {
    const uint pair_idx = gid.x; // 0..63
    const uint h = gid.y;        // 0..11
    const uint pos = gid.z;      // 0..L-1
    if (pair_idx >= 64u || h >= p.heads || pos >= p.L) return;

    const uint freq_i = pair_idx >> 1; // 0..31
    const bool is_y = (pair_idx & 1u) != 0u;
    const float coord = is_y ? float(pos / p.gw) : float(pos % p.gw);
    const float inv_freq = metal::precise::exp(-9.210340371976184f * float(4u * freq_i) / 128.0f);
    const float ang = coord * inv_freq;
    const float c = metal::precise::cos(ang);
    const float s = metal::precise::sin(ang);

    const uint64_t qkv_stride = 3ull * p.heads * p.head_dim; // 4608
    const uint64_t h_stride = (uint64_t)p.heads * p.head_dim; // 1536
    const uint d0 = 2u * pair_idx;
    const uint64_t dst_off = ((uint64_t)h * p.L + pos) * p.head_dim + d0;

    // Q (part 0)
    {
        uint64_t idx = (uint64_t)pos * qkv_stride + (uint64_t)h * p.head_dim + d0;
        float xe = float(qkv[idx]);
        float xo = float(qkv[idx + 1u]);
        q_hm[dst_off]      = bfloat(fma(xe, c, -(xo * s)));
        q_hm[dst_off + 1u] = bfloat(fma(xe, s, xo * c));
    }
    // K (part 1)
    {
        uint64_t idx = (uint64_t)pos * qkv_stride + h_stride + (uint64_t)h * p.head_dim + d0;
        float xe = float(qkv[idx]);
        float xo = float(qkv[idx + 1u]);
        k_hm[dst_off]      = bfloat(fma(xe, c, -(xo * s)));
        k_hm[dst_off + 1u] = bfloat(fma(xe, s, xo * c));
    }
    // V (part 2, unrotated)
    {
        uint64_t idx = (uint64_t)pos * qkv_stride + 2ull * h_stride + (uint64_t)h * p.head_dim + d0;
        v_hm[dst_off]      = qkv[idx];
        v_hm[dst_off + 1u] = qkv[idx + 1u];
    }
}

// Metal 4.1 NAX 64x64x128 FlashAttention directly over head-major contiguous Q_hm, K_hm, V_hm [12, L, 128]
// Dispatch: grid = (ceil(L / 64), 12, 1), tg = (128, 1, 1)
kernel void moonvit_full_attn(
    device bfloat* q_hm            [[buffer(0)]], // [12, L, 128]
    device bfloat* k_hm            [[buffer(1)]], // [12, L, 128]
    device bfloat* v_hm            [[buffer(2)]], // [12, L, 128]
    device bfloat* out             [[buffer(3)]], // [L, 1536]
    constant MoonVitAttnParams& p  [[buffer(4)]],
    uint2 tg                       [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    constexpr int32_t BQ = 64;
    constexpr int32_t BK = 64;
    constexpr int32_t HD = 128;

    const int32_t head = (int32_t)tg.y;
    const int32_t total_len = (int32_t)p.L;
    const int32_t q_base = (int32_t)tg.x * BQ;
    if (head >= (int32_t)p.heads || q_base >= total_len) return;
    const int32_t q_valid = min(BQ, total_len - q_base);

    const size_t head_plane = (size_t)total_len * (size_t)HD;
    const size_t h_stride = (size_t)(p.heads * p.head_dim); // 1536

    device bfloat* Qh = q_hm + (size_t)head * head_plane;
    device bfloat* Kh = k_hm + (size_t)head * head_plane;
    device bfloat* Vh = v_hm + (size_t)head * head_plane;

    threadgroup float  S_smem[BQ * BK];
    threadgroup bfloat P_smem[BQ * BK];
    threadgroup float  row_m[BQ];
    threadgroup float  row_l[BQ];
    threadgroup float  row_alpha[BQ];

    if (tid < (uint)BQ) {
        row_m[tid] = -3.402823466e+38f;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, HD, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, HD, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Qh, dextents<int32_t, 2>(HD, total_len));
    auto tK_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Kh, dextents<int32_t, 2>(HD, total_len));
    auto tV_all = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Vh, dextents<int32_t, 2>(HD, total_len));
    auto mQ = tQ_all.slice(0, q_base);

    auto tS = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(S_smem, dextents<int32_t, 2>(BK, BQ));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(P_smem, dextents<int32_t, 2>(BK, BQ));

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV_all.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    const int32_t c0 = (int32_t)lane;
    const int32_t c1 = (int32_t)lane + 32;

    for (int32_t kb = 0; kb < total_len; kb += BK) {
        const int32_t bk_valid = min(BK, total_len - kb);
        auto mK = tK_all.slice(0, kb);
        op_qk.run(mQ, mK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int32_t rr = 0; rr < 16; ++rr) {
            const int32_t r = (int32_t)sg * 16 + rr;
            const float sc0 = (c0 < bk_valid) ? (S_smem[r * BK + c0] * p.scale) : -3.402823466e+38f;
            const float sc1 = (c1 < bk_valid) ? (S_smem[r * BK + c1] * p.scale) : -3.402823466e+38f;
            const float m_block = simd_max(max(sc0, sc1));
            const float m_old = row_m[r];
            const float m_new = (kb == 0) ? m_block : max(m_old, m_block);
            const float alpha = (kb == 0) ? 0.0f : metal::precise::exp(m_old - m_new);
            const float p0 = (c0 < bk_valid) ? metal::precise::exp(sc0 - m_new) : 0.0f;
            const float p1 = (c1 < bk_valid) ? metal::precise::exp(sc1 - m_new) : 0.0f;
            const float l_block = simd_sum(p0 + p1);
            P_smem[r * BK + c0] = (bfloat)p0;
            P_smem[r * BK + c1] = (bfloat)p1;
            if (lane == 0u) {
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_block;
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb > 0) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= row_alpha[idx[1]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mV = tV_all.slice(0, kb);
        op_pv.run(tP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            int32_t d = idx[0];
            int32_t r = idx[1];
            if (r < q_valid && d < HD) {
                out[(size_t)(q_base + r) * h_stride + (size_t)(head * HD + d)] =
                    (bfloat)(cO[i] / row_l[r]);
            }
        }
    }
}

struct MoonVitCountParams {
    uint32_t count;
    uint32_t _pad;
};

kernel void moonvit_gelu_tanh(
    device const bfloat* x           [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant MoonVitCountParams& p   [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = float(x[gid]);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    y[gid] = bfloat(0.5f * v * (1.0f + metal::precise::tanh(inner)));
}

kernel void moonvit_gelu_erf(
    device const bfloat* x           [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant MoonVitCountParams& p   [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = float(x[gid]);
    y[gid] = bfloat(0.5f * v * (1.0f + k3_erf(v * 0.7071067811865475f)));
}

struct MoonVitMergeParams {
    uint32_t gh; // divisible by 2
    uint32_t gw; // divisible by 2
    uint32_t D;  // 1024
    uint32_t _pad;
};

// 2x2 spatial patch merge: (nh, 2, nw, 2, 1024) -> (nh * nw, 4096)
// Dispatch: grid = (1024, 4, nh * nw) or threads = (4096, nh * nw, 1)
kernel void moonvit_patch_merge_2x2(
    device const bfloat* src         [[buffer(0)]], // [gh * gw, 1024]
    device bfloat* dst               [[buffer(1)]], // [(gh/2)*(gw/2), 4096]
    constant MoonVitMergeParams& p   [[buffer(2)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    const uint out_col = gid.x; // 0 .. 4095
    const uint out_tok = gid.y; // 0 .. (nh * nw - 1)
    const uint nh = p.gh >> 1;
    const uint nw = p.gw >> 1;
    if (out_col >= 4u * p.D || out_tok >= nh * nw) return;

    const uint th = out_tok / nw;
    const uint tw = out_tok % nw;
    const uint sub = out_col / p.D; // 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    const uint d = out_col % p.D;
    const uint kh = sub >> 1;
    const uint kw = sub & 1u;

    const uint src_r = 2u * th + kh;
    const uint src_c = 2u * tw + kw;
    dst[(uint64_t)out_tok * (4u * p.D) + out_col] = src[((uint64_t)src_r * p.gw + src_c) * p.D + d];
}
