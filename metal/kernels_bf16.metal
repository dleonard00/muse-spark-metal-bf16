#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_bf16.metal — M1 Foundation, Dense BF16 GEMV/NAX GEMM, Norms & LM Head
// ============================================================================

struct TouchParams {
    uint64_t num_vec;
    uint64_t seed;
};

struct MatMulParams {
    int32_t M;
    int32_t N;
    int32_t K;
};

struct GemvParams {
    uint32_t M;          // batch size B
    uint32_t N;          // output rows
    uint32_t K;          // input cols
    uint32_t group_size; // reserved (0 for BF16)
};

struct GemmNaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t _pad;
};

struct EmbedNormParams {
    uint32_t B;
    uint32_t D;           // 8192
    float rms_eps;        // 1e-5
    float pre_eps;        // 1e-5
    uint32_t do_pre_norm; // 1 = also emit layer0 attn_in BF16
    uint32_t _pad;
};

struct NormAddNormParams {
    uint32_t B;
    uint32_t D;          // 8192
    float post_eps;      // 1e-8
    float pre_eps;       // 1e-5
    uint32_t flags;      // bit 0 = POST_SCALE (InputScaledRMSNorm), bit 1 = HAS_NEXT_NORM
    uint32_t _pad;
};

struct RmsNormParams {
    uint32_t B;
    uint32_t D;
    float eps;
    uint32_t _pad;
};

struct LmHeadParams {
    uint32_t M;              // batch size B
    uint32_t V_local;        // local vocab rows (101024)
    uint32_t K;              // hidden_size (8192)
    uint32_t group_size;     // 0 for BF16
    float output_multiplier; // 0.17677669529663687
    float softcap;           // 20.0 (<=0 disables softcap)
};

struct TopKParams {
    uint32_t M;            // batch size B
    uint32_t V_local;      // local vocab size (101024)
    uint32_t vocab_offset; // rank * V_local
    uint32_t k_out;        // <= 64 (default 64)
};

struct TopKEntry {
    float logit;
    uint32_t token_id;
};

struct LocalTopKOutput {
    float max_logit;
    float sum_exp;
    uint32_t count;
    uint32_t _pad;
    TopKEntry entries[64];
};

// ----------------------------------------------------------------------------
// M1 Foundation Kernels (required by metal_bridge.mm, tier_bank, and hw-bench)
// ----------------------------------------------------------------------------

kernel void mm_first_touch_striped(
    device ulong2* dst       [[buffer(0)]],
    constant TouchParams& p  [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]],
    uint grid_size           [[threads_per_grid]]
) {
    uint64_t n = p.num_vec;
    ulong2 val = ulong2(p.seed, p.seed ^ 0xA5A55A5A3C3CC3C3ull);
    for (uint64_t i = (uint64_t)tid; i < n; i += (uint64_t)grid_size) {
        dst[i] = val;
    }
}

kernel void mm_bench_copy_bw(
    device const ulong2* src [[buffer(0)]],
    device ulong2* dst       [[buffer(1)]],
    constant TouchParams& p  [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]],
    uint grid_size           [[threads_per_grid]]
) {
    uint64_t n = p.num_vec;
    for (uint64_t i = (uint64_t)tid; i < n; i += (uint64_t)grid_size) {
        dst[i] = src[i];
    }
}

kernel void mm_bench_nax_bf16(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device float* C          [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, (int32_t)(tgid.y * 64));
    auto mB = tB.slice(0, (int32_t)(tgid.x * 64));
    auto mC = tC.slice((int32_t)(tgid.x * 64), (int32_t)(tgid.y * 64));
    op.run(mA, mB, mC);
}

// ----------------------------------------------------------------------------
// 1. embed_tokens_norm:
// Weightless RMSNorm(D=8192, eps=1e-5) on embed_tokens[token_id] -> BF16 cast -> FP32 h_out,
// plus optional layer0 input_layernorm -> BF16 attn_in.
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void embed_tokens_norm(
    device const uint32_t* token_ids [[buffer(0)]],
    device const bfloat* embed_table [[buffer(1)]],
    device const bfloat* pre_norm_w  [[buffer(2)]],
    device float* h_out              [[buffer(3)]],
    device bfloat* attn_in           [[buffer(4)]],
    constant EmbedNormParams& p      [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[2][32];

    uint tok = token_ids[tgid];
    device const bfloat* src = embed_table + (uint64_t)tok * (uint64_t)p.D;
    uint64_t out_base = (uint64_t)tgid * (uint64_t)p.D;

    float v[R_MAX];
    float sum_sq = 0.0f;
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = (d < p.D) ? (float)src[d] : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / (float)p.D + p.rms_eps);

    float sum_sq2 = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float h = 0.0f;
        if (d < p.D) {
            h = (float)(bfloat)(v[i] * rstd);
            h_out[out_base + d] = h;
        }
        v[i] = h;
        sum_sq2 += h * h;
    }

    if (p.do_pre_norm != 0u) {
        float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / (float)p.D + p.pre_eps);
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.D) {
                attn_in[out_base + d] = (bfloat)(v[i] * rstd2 * (float)pre_norm_w[d]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. norm_add_norm:
// Post-layer RMSNorm (weightless or InputScaledRMSNorm) -> residual gate ->
// optional next-layer pre-norm.
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void norm_add_norm(
    device const bfloat* branch   [[buffer(0)]],
    device const float* stream    [[buffer(1)]],
    device const float* alpha     [[buffer(2)]],
    device const float* beta      [[buffer(3)]],
    device const bfloat* post_w   [[buffer(4)]],
    device const bfloat* pre_w    [[buffer(5)]],
    device float* new_stream      [[buffer(6)]],
    device bfloat* normed         [[buffer(7)]],
    constant NormAddNormParams& p [[buffer(8)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    threadgroup float buf[2][32];

    bool post_scale    = (p.flags & 1u) != 0u;
    bool has_next      = (p.flags & 2u) != 0u;
    bool branch_is_f32 = (p.flags & 4u) != 0u;
    uint64_t base = (uint64_t)tgid * (uint64_t)p.D;

    // Zero-spill specialized fast path for H == 8192 (n4 == 2048 == 2 * TG), 100% bit-exact
    if (p.D == 8192u) {
        device const float4*  st4  = (device const float4*)(stream + base);
        device const float4*  al4  = (device const float4*)alpha;
        device const float4*  be4  = (device const float4*)beta;
        device const ushort4* pow4 = (device const ushort4*)post_w;
        device const ushort4* prw4 = (device const ushort4*)pre_w;
        device float4*        ns4  = (device float4*)(new_stream + base);
        device ushort4*       nm4  = (device ushort4*)(normed + base);

        uint d0 = tid;
        uint d1 = tid + 1024u;
        float4 v0, v1;
        if (branch_is_f32) {
            device const float4* brf4 = (device const float4*)(((device const float*)branch) + base);
            v0 = float4(bfloat4(brf4[d0]));
            v1 = float4(bfloat4(brf4[d1]));
        } else {
            device const ushort4* br4 = (device const ushort4*)(branch + base);
            v0 = float4(as_type<bfloat4>(br4[d0]));
            v1 = float4(as_type<bfloat4>(br4[d1]));
        }
        if (post_scale) {
            v0 = float4(bfloat4(float4(as_type<bfloat4>(pow4[d0])) * v0));
            v1 = float4(bfloat4(float4(as_type<bfloat4>(pow4[d1])) * v1));
        }
        float sum_sq = dot(v0, v0) + dot(v1, v1);
        float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / 8192.0f + p.post_eps);

        float4 s0 = fma(be4[d0], float4(bfloat4(v0 * rstd)), al4[d0] * st4[d0]);
        float4 s1 = fma(be4[d1], float4(bfloat4(v1 * rstd)), al4[d1] * st4[d1]);
        ns4[d0] = s0;
        ns4[d1] = s1;

        if (has_next) {
            float sum_sq2 = dot(s0, s0) + dot(s1, s1);
            float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / 8192.0f + p.pre_eps);
            nm4[d0] = as_type<ushort4>(bfloat4(s0 * rstd2 * float4(as_type<bfloat4>(prw4[d0]))));
            nm4[d1] = as_type<ushort4>(bfloat4(s1 * rstd2 * float4(as_type<bfloat4>(prw4[d1]))));
        }
        return;
    }

    if ((p.D & 3u) == 0u && p.D <= 16384u) {
        constexpr int V_MAX = 4;
        uint n4 = p.D >> 2;
        int v_cnt = (int)((n4 + TG - 1u) / TG);

        device const ushort4* br4  = (device const ushort4*)(branch + base);
        device const float4*  st4  = (device const float4*)(stream + base);
        device const float4*  al4  = (device const float4*)alpha;
        device const float4*  be4  = (device const float4*)beta;
        device const ushort4* pow4 = (device const ushort4*)post_w;
        device const ushort4* prw4 = (device const ushort4*)pre_w;
        device float4*        ns4  = (device float4*)(new_stream + base);
        device ushort4*       nm4  = (device ushort4*)(normed + base);

        float4 v[V_MAX], st[V_MAX], al[V_MAX], be[V_MAX], pw[V_MAX];
        float sum_sq = 0.0f;

        for (int i = 0; i < v_cnt; ++i) {
            uint d4 = tid + (uint)i * TG;
            v[i] = float4(0.0f); st[i] = float4(0.0f); al[i] = float4(0.0f); be[i] = float4(0.0f); pw[i] = float4(0.0f);
            if (d4 < n4) {
                v[i]  = float4(as_type<bfloat4>(br4[d4]));
                st[i] = st4[d4];
                al[i] = al4[d4];
                be[i] = be4[d4];
                if (has_next) pw[i] = float4(as_type<bfloat4>(prw4[d4]));
                if (post_scale) {
                    float4 w = float4(as_type<bfloat4>(pow4[d4]));
                    v[i] = float4(bfloat4(w * v[i]));
                }
            }
            sum_sq += dot(v[i], v[i]);
        }

        float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / (float)p.D + p.post_eps);

        float sum_sq2 = 0.0f;
        for (int i = 0; i < v_cnt; ++i) {
            uint d4 = tid + (uint)i * TG;
            float4 s = float4(0.0f);
            if (d4 < n4) {
                float4 n = float4(bfloat4(v[i] * rstd));
                s = fma(be[i], n, al[i] * st[i]);
                ns4[d4] = s;
            }
            v[i] = s;
            sum_sq2 += dot(s, s);
        }

        if (has_next) {
            float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / (float)p.D + p.pre_eps);
            for (int i = 0; i < v_cnt; ++i) {
                uint d4 = tid + (uint)i * TG;
                if (d4 < n4) {
                    nm4[d4] = as_type<ushort4>(bfloat4(v[i] * rstd2 * pw[i]));
                }
            }
        }
        return;
    }

    constexpr int R_MAX = 16;
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    float v[R_MAX], st[R_MAX], al[R_MAX], be[R_MAX], pw[R_MAX];
    float sum_sq = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        v[i] = st[i] = al[i] = be[i] = pw[i] = 0.0f;
        if (d < p.D) {
            v[i]  = (float)branch[base + d];
            st[i] = stream[base + d];
            al[i] = alpha[d];
            be[i] = beta[d];
            if (has_next) pw[i] = (float)pre_w[d];
            if (post_scale) {
                float w = (float)post_w[d];
                v[i] = (float)(bfloat)(w * v[i]);
            }
        }
        sum_sq += v[i] * v[i];
    }
    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / (float)p.D + p.post_eps);
    float sum_sq2 = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float s = 0.0f;
        if (d < p.D) {
            float n = (float)(bfloat)(v[i] * rstd);
            s = al[i] * st[i] + be[i] * n;
            new_stream[base + d] = s;
        }
        v[i] = s;
        sum_sq2 += s * s;
    }
    if (has_next) {
        float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / (float)p.D + p.pre_eps);
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.D) {
                normed[base + d] = (bfloat)(v[i] * rstd2 * pw[i]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3a. rms_norm_bf16: BF16 -> BF16 RMSNorm
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void rms_norm_bf16(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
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
        float val = (d < p.D) ? (float)x[base + d] : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            out[base + d] = (bfloat)(v[i] * rstd * (float)w[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. rms_norm_f32_to_bf16: FP32 -> BF16 RMSNorm (final model.norm [8192])
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void rms_norm_f32_to_bf16(
    device const float* x     [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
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
        float val = (d < p.D) ? x[base + d] : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            out[base + d] = (bfloat)(v[i] * rstd * (float)w[d]);
        }
    }
}

// Template helper eliminating runtime-indexed `float acc[8]` stack spills on Apple GPU!
template <uint BN>
static inline void gemv_bf16_batched_impl(
    device const bfloat* X,
    device const bfloat* w_row,
    device bfloat* Y,
    uint b0,
    uint row,
    uint N,
    uint K,
    uint k_vec,
    uint lane
) {
    float acc[BN];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) acc[b] = 0.0f;

    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 wraw = *(device const ulong2*)(w_row + k);
        float wv[8];
        unpack_bf16x8(wraw, wv);

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            ulong2 xraw = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)K + k);
            float xv[8];
            unpack_bf16x8(xraw, xv);
            float s0 = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])));
            float s1 = fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
            acc[b] += s0 + s1;
        }
    }
    for (uint k = k_vec + lane; k < K; k += 32u) {
        float w = (float)w_row[k];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * (uint64_t)K + k], acc[b]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)N + row] = (bfloat)sum;
        }
    }
}

template <uint BN>
static inline void gemv_bf16_to_f32_batched_impl(
    device const bfloat* X,
    device const bfloat* w_row,
    device float* Y,
    uint b0,
    uint row,
    uint N,
    uint K,
    uint k_vec,
    uint lane
) {
    float acc[BN];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) acc[b] = 0.0f;

    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        ulong2 wraw = *(device const ulong2*)(w_row + k);
        float wv[8];
        unpack_bf16x8(wraw, wv);

        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            ulong2 xraw = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)K + k);
            float xv[8];
            unpack_bf16x8(xraw, xv);
            float s0 = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])));
            float s1 = fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
            acc[b] += s0 + s1;
        }
    }
    for (uint k = k_vec + lane; k < K; k += 32u) {
        float w = (float)w_row[k];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * (uint64_t)K + k], acc[b]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)N + row] = sum;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. gemv_bf16: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 x BF16 -> BF16, FP32 accum)
// Dispatch: grid = (ceil(N/4), ceil(M/8), 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
kernel void gemv_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;

    if (b_cnt == 1u) {
        device const bfloat* x0 = X + (uint64_t)b0 * (uint64_t)p.K;
        float acc0 = 0.0f;
        for (uint k = lane * 8u; k < k_vec; k += 256u) {
            float wv[8], xv[8];
            unpack_bf16x8(*(device const ulong2*)(w_row + k), wv);
            unpack_bf16x8(*(device const ulong2*)(x0 + k), xv);
            float s0 = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])));
            float s1 = fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
            acc0 += s0 + s1;
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            acc0 = fma((float)w_row[k], (float)x0[k], acc0);
        }
        float sum0 = simd_sum(acc0);
        if (lane == 0u) {
            Y[(uint64_t)b0 * (uint64_t)p.N + row] = (bfloat)sum0;
        }
        return;
    }

    switch (b_cnt) {
        case 2u: gemv_bf16_batched_impl<2u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 3u: gemv_bf16_batched_impl<3u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 4u: gemv_bf16_batched_impl<4u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 5u: gemv_bf16_batched_impl<5u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 6u: gemv_bf16_batched_impl<6u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 7u: gemv_bf16_batched_impl<7u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        default: gemv_bf16_batched_impl<8u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
    }
}

// ----------------------------------------------------------------------------
// 5a. gemm_bf16_nax: Metal 4.1 NAX BF16 x BF16 -> BF16 (64x64, arbitrary M, N, K)
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tg = (simd_width * 4, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5b. gemm_bf16_nax_v2: Metal 4.1 NAX BF16 128x64 direct-store for prefill
// Dispatch: grid = (ceil(N/64), ceil(M/128), 1), tg = (simd_width * 4, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_nax_v2(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 128 <= p.M && n0 + 64 <= p.N) {
        auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)cT[i];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 6a. lm_head_sharded_bf16: [M, V_local] FP32 logits w/ multiplier + softcap
// Dispatch: grid = (ceil(V_local/4), ceil(M/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void lm_head_sharded_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device float* logits     [[buffer(2)]],
    constant LmHeadParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.V_local + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.V_local) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;

    if (b_cnt == 1u) {
        device const bfloat* x0 = X + (uint64_t)b0 * (uint64_t)p.K;
        float acc0 = 0.0f;
        for (uint k = lane * 8u; k < k_vec; k += 256u) {
            float wv[8], xv[8];
            unpack_bf16x8(*(device const ulong2*)(w_row + k), wv);
            unpack_bf16x8(*(device const ulong2*)(x0 + k), xv);
            acc0 += fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])))
                  + fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            acc0 = fma((float)w_row[k], (float)x0[k], acc0);
        }
        float sum0 = simd_sum(acc0);
        if (lane == 0u) {
            float v = sum0 * p.output_multiplier;
            logits[(uint64_t)b0 * (uint64_t)p.V_local + row] = softcap_f32(v, p.softcap);
        }
        return;
    }

    float acc[8];
    for (uint b = 0u; b < b_cnt; ++b) acc[b] = 0.0f;

    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float wv[8];
        unpack_bf16x8(*(device const ulong2*)(w_row + k), wv);
        for (uint b = 0u; b < b_cnt; ++b) {
            float xv[8];
            unpack_bf16x8(*(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k), xv);
            acc[b] += fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])))
                    + fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
        }
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float w = (float)w_row[k];
        for (uint b = 0u; b < b_cnt; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * (uint64_t)p.K + k], acc[b]);
        }
    }

    for (uint b = 0u; b < b_cnt; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            float v = sum * p.output_multiplier;
            logits[(uint64_t)(b0 + b) * (uint64_t)p.V_local + row] = softcap_f32(v, p.softcap);
        }
    }
}

// ----------------------------------------------------------------------------
// 6b. lm_head_bf16_nax: Metal 4.1 NAX BF16 LM Head for M >= 8
// Dispatch: grid = (ceil(V_local/64), ceil(M/32), 1), tg = (simd_width * 4, 1, 1)
// ----------------------------------------------------------------------------
kernel void lm_head_bf16_nax(
    device bfloat* X         [[buffer(0)]],
    device bfloat* W         [[buffer(1)]],
    device float* logits     [[buffer(2)]],
    constant LmHeadParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    uint nt = (p.V_local + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 32u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= (int32_t)p.M || n0 >= (int32_t)p.V_local) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.V_local));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.V_local) {
                float v = cT[i] * p.output_multiplier;
                logits[(uint64_t)row * (uint64_t)p.V_local + (uint64_t)col] = softcap_f32(v, p.softcap);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7. topk_reduce_local:
// Exact local top-K (K <= 64) + exact max_logit + exact sum_exp per token.
// Dispatch: grid = (M, 1, 1), tg = (1024, 1, 1) [32 SIMD groups]
// ----------------------------------------------------------------------------
kernel void topk_reduce_local(
    device const float* logits   [[buffer(0)]],
    device LocalTopKOutput* out  [[buffer(1)]],
    constant TopKParams& p       [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_position_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.M) return;

    device const float* row = logits + (uint64_t)tgid * (uint64_t)p.V_local;
    bool skip_softmax = (p.k_out & 0x80000000u) != 0u;
    uint K_out = min(p.k_out & 0x7FFFFFFFu, min(64u, p.V_local));

    threadgroup float sm_val[32];
    threadgroup uint  sm_id[32];
    threadgroup float sm_sum[32];

    float my_max = -INFINITY;
    float my_sum = 0.0f;
    float top_v[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    uint  top_i[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
    float cutoff5 = -INFINITY;

    for (uint v = tid; v < p.V_local; v += 1024u) {
        float x = row[v];
        uint gid = p.vocab_offset + v;

        if (!skip_softmax) {
            if (x > my_max) {
                my_sum = (my_max > -INFINITY) ? (my_sum * metal::precise::exp(my_max - x) + 1.0f) : 1.0f;
                my_max = x;
            } else {
                my_sum += metal::precise::exp(x - my_max);
            }
        } else {
            if (x > my_max) my_max = x;
        }

        bool better3 = (x > top_v[3]) || (x == top_v[3] && gid < top_i[3]);
        if (better3) {
            cutoff5 = max(cutoff5, top_v[3]);
            top_v[3] = x;
            top_i[3] = gid;
            for (int j = 2; j >= 0; --j) {
                bool swap_j = (top_v[j + 1] > top_v[j]) ||
                              (top_v[j + 1] == top_v[j] && top_i[j + 1] < top_i[j]);
                if (swap_j) {
                    float tv = top_v[j]; uint ti = top_i[j];
                    top_v[j] = top_v[j + 1]; top_i[j] = top_i[j + 1];
                    top_v[j + 1] = tv; top_i[j + 1] = ti;
                }
            }
        } else {
            cutoff5 = max(cutoff5, x);
        }
    }

    float sg_m = simd_max(my_max);
    float sg_c5 = simd_max(cutoff5);
    if (lane == 0u) {
        sm_val[sg] = sg_m;
        sm_sum[sg] = sg_c5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_max = simd_max(sm_val[lane]);
    float g_cutoff5 = simd_max(sm_sum[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g_sum = 1.0f;
    if (!skip_softmax) {
        float adj_sum = (my_max > -INFINITY) ? (my_sum * metal::precise::exp(my_max - g_max)) : 0.0f;
        g_sum = block_sum<1024>(adj_sum, sm_sum, lane, sg);
    }

    float last_picked_val = -INFINITY;
    for (uint k = 0u; k < K_out; ++k) {
        float bv = top_v[0];
        uint  bi = top_i[0];
        float smax = simd_max(bv);
        uint  smin_id = simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            sm_val[sg] = smax;
            sm_id[sg] = smin_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tmax = simd_max(sm_val[lane]);
        uint  tmin_id = simd_min((sm_val[lane] == tmax) ? sm_id[lane] : 0xFFFFFFFFu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        last_picked_val = tmax;
        if (tid == 0u) {
            out[tgid].entries[k].logit = tmax;
            out[tgid].entries[k].token_id = tmin_id;
        }
        if (top_i[0] == tmin_id && top_v[0] == tmax) {
            top_v[0] = top_v[1]; top_i[0] = top_i[1];
            top_v[1] = top_v[2]; top_i[1] = top_i[2];
            top_v[2] = top_v[3]; top_i[2] = top_i[3];
            top_v[3] = -INFINITY; top_i[3] = 0xFFFFFFFFu;
        }
    }

    if (last_picked_val < g_cutoff5) {
        float prev_v = INFINITY;
        uint  prev_id = 0u;
        for (uint k = 0u; k < K_out; ++k) {
            float bv = -INFINITY;
            uint  bi = 0xFFFFFFFFu;
            for (uint v = tid; v < p.V_local; v += 1024u) {
                float x = row[v];
                uint gid = p.vocab_offset + v;
                bool below_prev = (k == 0u) || (x < prev_v) || (x == prev_v && gid > prev_id);
                if (below_prev && ((x > bv) || (x == bv && gid < bi))) {
                    bv = x;
                    bi = gid;
                }
            }
            float smax = simd_max(bv);
            uint  smin_id = simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) {
                sm_val[sg] = smax;
                sm_id[sg] = smin_id;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tmax = simd_max(sm_val[lane]);
            uint  tmin_id = simd_min((sm_val[lane] == tmax) ? sm_id[lane] : 0xFFFFFFFFu);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prev_v = tmax;
            prev_id = tmin_id;
            if (tid == 0u) {
                out[tgid].entries[k].logit = tmax;
                out[tgid].entries[k].token_id = tmin_id;
            }
        }
    }

    if (tid == 0u) {
        out[tgid].max_logit = g_max;
        out[tgid].sum_exp = g_sum;
        out[tgid].count = K_out;
        out[tgid]._pad = 0u;
    }
}

struct CastF32Params {
    uint32_t count;
    uint32_t _pad;
};

kernel void cast_f32_to_bf16(
    device const float* in       [[buffer(0)]],
    device bfloat* out           [[buffer(1)]],
    constant CastF32Params& p    [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]])
{
    uint base = gid * 4u;
    if (base + 4u <= p.count) {
        float4 v = *((device const float4*)(in + base));
        *((device ushort4*)(out + base)) = as_type<ushort4>(bfloat4(v));
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            out[i] = (bfloat)in[i];
        }
    }
}

kernel void gemv_bf16_to_f32(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device float* Y          [[buffer(2)]],
    constant GemvParams& p   [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);

    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;

    if (b_cnt == 1u) {
        device const bfloat* x0 = X + (uint64_t)b0 * (uint64_t)p.K;
        float acc0 = 0.0f;
        for (uint k = lane * 8u; k < k_vec; k += 256u) {
            float wv[8], xv[8];
            unpack_bf16x8(*(device const ulong2*)(w_row + k), wv);
            unpack_bf16x8(*(device const ulong2*)(x0 + k), xv);
            float s0 = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2], wv[3] * xv[3])));
            float s1 = fma(wv[4], xv[4], fma(wv[5], xv[5], fma(wv[6], xv[6], wv[7] * xv[7])));
            acc0 += s0 + s1;
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            acc0 = fma((float)w_row[k], (float)x0[k], acc0);
        }
        float sum0 = simd_sum(acc0);
        if (lane == 0u) {
            Y[(uint64_t)b0 * (uint64_t)p.N + row] = sum0;
        }
        return;
    }

    switch (b_cnt) {
        case 2u: gemv_bf16_to_f32_batched_impl<2u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 3u: gemv_bf16_to_f32_batched_impl<3u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 4u: gemv_bf16_to_f32_batched_impl<4u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 5u: gemv_bf16_to_f32_batched_impl<5u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 6u: gemv_bf16_to_f32_batched_impl<6u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        case 7u: gemv_bf16_to_f32_batched_impl<7u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
        default: gemv_bf16_to_f32_batched_impl<8u>(X, w_row, Y, b0, row, p.N, p.K, k_vec, lane); break;
    }
}

kernel void gemm_bf16_to_f32_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* C           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 64 <= p.M && n0 + 64 <= p.N) {
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
                }
            }
        }
    }
}

kernel void gemm_bf16_to_f32_nax_v2(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* C           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    if (m0 + 128 <= p.M && n0 + 64 <= p.N) {
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
    } else {
        auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(mA, mB, cT);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int32_t col = n0 + (int32_t)idx[0];
                int32_t row = m0 + (int32_t)idx[1];
                if (row < p.M && col < p.N) {
                    C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
                }
            }
        }
    }
}

// ============================================================================
// 11. Bit-Exact Lossless BF16-Zip12 Dense Matrix Kernels (`--zip12-dense`)
//     Saves +5.1 GiB/rank on Tier-0 dense weights AND cuts dense DRAM BW -25%!
// ============================================================================

struct Zip12DenseParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _pad;
    uint64_t exp4_off;
    uint64_t esc_offs_off;
    uint64_t esc_data_off;
};

static inline void unpack_zip12_dense_x8_f32(
    device const uchar* w_base,
    uint row,
    uint k,
    uint K,
    uint64_t exp4_off,
    uint64_t esc_data_off,
    uint base_exp,
    uint esc_start,
    uint esc_end,
    thread float out[8]
) {
    uint64_t sm8 = *(device const uint64_t*)(w_base + (uint64_t)row * (uint64_t)K + k);
    uint32_t e4  = *(device const uint32_t*)(w_base + exp4_off + (uint64_t)row * (uint64_t)(K >> 1) + (k >> 1));
    uint32_t has_esc = (e4 & (e4 >> 1) & (e4 >> 2) & (e4 >> 3)) & 0x11111111u;
    uint sm_lo = (uint)sm8;
    uint sm_hi = (uint)(sm8 >> 32);
    if (has_esc == 0u) {
        uint base_sh = base_exp << 7;
        ushort4 b0, b1;
        uint e_lo = e4;
        uint s0 = sm_lo & 0xFFu;         b0.x = (ushort)(((s0 & 0x80u) << 8) | (base_sh + ((e_lo & 0xFu) << 7)) | (s0 & 0x7Fu));
        uint s1 = (sm_lo >> 8) & 0xFFu;  b0.y = (ushort)(((s1 & 0x80u) << 8) | (base_sh + (((e_lo >> 4) & 0xFu) << 7)) | (s1 & 0x7Fu));
        uint s2 = (sm_lo >> 16) & 0xFFu; b0.z = (ushort)(((s2 & 0x80u) << 8) | (base_sh + (((e_lo >> 8) & 0xFu) << 7)) | (s2 & 0x7Fu));
        uint s3 = sm_lo >> 24;           b0.w = (ushort)(((s3 & 0x80u) << 8) | (base_sh + (((e_lo >> 12) & 0xFu) << 7)) | (s3 & 0x7Fu));
        uint e_hi = e4 >> 16;
        uint s4 = sm_hi & 0xFFu;         b1.x = (ushort)(((s4 & 0x80u) << 8) | (base_sh + ((e_hi & 0xFu) << 7)) | (s4 & 0x7Fu));
        uint s5 = (sm_hi >> 8) & 0xFFu;  b1.y = (ushort)(((s5 & 0x80u) << 8) | (base_sh + (((e_hi >> 4) & 0xFu) << 7)) | (s5 & 0x7Fu));
        uint s6 = (sm_hi >> 16) & 0xFFu; b1.z = (ushort)(((s6 & 0x80u) << 8) | (base_sh + (((e_hi >> 8) & 0xFu) << 7)) | (s6 & 0x7Fu));
        uint s7 = sm_hi >> 24;           b1.w = (ushort)(((s7 & 0x80u) << 8) | (base_sh + (((e_hi >> 12) & 0xFu) << 7)) | (s7 & 0x7Fu));
        float4 f0 = float4(as_type<bfloat4>(b0));
        float4 f1 = float4(as_type<bfloat4>(b1));
        out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
        out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
    } else {
        device const uint32_t* esc_data = (device const uint32_t*)(w_base + esc_data_off);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint code = (e4 >> (j * 4u)) & 0xFu;
            ushort bits;
            if (code == 0xFu) {
                uint target_k = k + j;
                uint lo = esc_start, hi = esc_end;
                bits = 0u;
                while (lo < hi) {
                    uint mid_i = (lo + hi) >> 1;
                    uint entry = esc_data[mid_i];
                    uint ek = entry & 0xFFFFu;
                    if (ek == target_k) {
                        bits = (ushort)(entry >> 16);
                        break;
                    } else if (ek < target_k) {
                        lo = mid_i + 1u;
                    } else {
                        hi = mid_i;
                    }
                }
            } else {
                uint s_m = (uint)((sm8 >> (j * 8u)) & 0xFFu);
                bits = (ushort)(((s_m & 0x80u) << 8) | ((base_exp + code) << 7) | (s_m & 0x7Fu));
            }
            out[j] = (float)as_type<bfloat>(bits);
        }
    }
}

static inline void unpack_zip12_dense_x8_bf16_tg(
    device const uchar* w_base,
    uint row,
    uint k,
    uint K,
    uint64_t exp4_off,
    uint64_t esc_data_off,
    uint base_exp,
    uint esc_start,
    uint esc_end,
    threadgroup bfloat* dst
) {
    uint64_t sm8 = *(device const uint64_t*)(w_base + (uint64_t)row * (uint64_t)K + k);
    uint32_t e4  = *(device const uint32_t*)(w_base + exp4_off + (uint64_t)row * (uint64_t)(K >> 1) + (k >> 1));
    uint32_t has_esc = (e4 & (e4 >> 1) & (e4 >> 2) & (e4 >> 3)) & 0x11111111u;
    if (has_esc == 0u) {
        uint sm_lo = (uint)sm8;
        uint sm_hi = (uint)(sm8 >> 32);
        uint e_lo = e4;
        uint e_hi = e4 >> 16;
        uint base_sh = base_exp << 7;
        ushort4 b0, b1;
        uint s0 = sm_lo & 0xFFu;         b0.x = (ushort)(((s0 & 0x80u) << 8) | (base_sh + ((e_lo & 0xFu) << 7)) | (s0 & 0x7Fu));
        uint s1 = (sm_lo >> 8) & 0xFFu;  b0.y = (ushort)(((s1 & 0x80u) << 8) | (base_sh + (((e_lo >> 4) & 0xFu) << 7)) | (s1 & 0x7Fu));
        uint s2 = (sm_lo >> 16) & 0xFFu; b0.z = (ushort)(((s2 & 0x80u) << 8) | (base_sh + (((e_lo >> 8) & 0xFu) << 7)) | (s2 & 0x7Fu));
        uint s3 = sm_lo >> 24;           b0.w = (ushort)(((s3 & 0x80u) << 8) | (base_sh + (((e_lo >> 12) & 0xFu) << 7)) | (s3 & 0x7Fu));
        uint s4 = sm_hi & 0xFFu;         b1.x = (ushort)(((s4 & 0x80u) << 8) | (base_sh + ((e_hi & 0xFu) << 7)) | (s4 & 0x7Fu));
        uint s5 = (sm_hi >> 8) & 0xFFu;  b1.y = (ushort)(((s5 & 0x80u) << 8) | (base_sh + (((e_hi >> 4) & 0xFu) << 7)) | (s5 & 0x7Fu));
        uint s6 = (sm_hi >> 16) & 0xFFu; b1.z = (ushort)(((s6 & 0x80u) << 8) | (base_sh + (((e_hi >> 8) & 0xFu) << 7)) | (s6 & 0x7Fu));
        uint s7 = sm_hi >> 24;           b1.w = (ushort)(((s7 & 0x80u) << 8) | (base_sh + (((e_hi >> 12) & 0xFu) << 7)) | (s7 & 0x7Fu));
        *(threadgroup ulong2*)dst = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
    } else {
        device const uint32_t* esc_data = (device const uint32_t*)(w_base + esc_data_off);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint code = (e4 >> (j * 4u)) & 0xFu;
            ushort bits;
            if (code == 0xFu) {
                uint target_k = k + j;
                uint lo = esc_start, hi = esc_end;
                bits = 0u;
                while (lo < hi) {
                    uint mid_i = (lo + hi) >> 1;
                    uint entry = esc_data[mid_i];
                    uint ek = entry & 0xFFFFu;
                    if (ek == target_k) {
                        bits = (ushort)(entry >> 16);
                        break;
                    } else if (ek < target_k) {
                        lo = mid_i + 1u;
                    } else {
                        hi = mid_i;
                    }
                }
            } else {
                uint s_m = (uint)((sm8 >> (j * 8u)) & 0xFFu);
                bits = (ushort)(((s_m & 0x80u) << 8) | ((base_exp + code) << 7) | (s_m & 0x7Fu));
            }
            dst[j] = as_type<bfloat>(bits);
        }
    }
}

template <uint BN, typename OutT>
static inline void gemv_zip12_batched_impl(
    device const bfloat* X,
    device const uchar* W,
    device OutT* Y,
    constant Zip12DenseParams& p,
    uint b0,
    uint row,
    uint base_exp,
    uint esc0,
    uint esc1,
    uint lane
) {
    float acc[BN];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) acc[b] = 0.0f;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        float wv[8];
        unpack_zip12_dense_x8_f32(W, row, k, p.K, p.exp4_off, p.esc_data_off, base_exp, esc0, esc1, wv);
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            float s0 = fma(wv[0], x0.x, fma(wv[1], x0.y, fma(wv[2], x0.z, wv[3] * x0.w)));
            float s1 = fma(wv[4], x1.x, fma(wv[5], x1.y, fma(wv[6], x1.z, wv[7] * x1.w)));
            acc[b] += s0 + s1;
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) {
        float sum = simd_sum(acc[b]);
        if (lane == 0u) {
            Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (OutT)sum;
        }
    }
}

kernel void gemv_zip12(
    device const bfloat* X        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device bfloat* Y              [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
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

    device const uint32_t* offs = (device const uint32_t*)(W + p.esc_offs_off);
    uint base_exp = offs[p.N + 1u];
    uint esc0 = offs[row];
    uint esc1 = offs[row + 1u];

    switch (b_cnt) {
        case 1u: gemv_zip12_batched_impl<1u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 2u: gemv_zip12_batched_impl<2u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 3u: gemv_zip12_batched_impl<3u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 4u: gemv_zip12_batched_impl<4u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 5u: gemv_zip12_batched_impl<5u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 6u: gemv_zip12_batched_impl<6u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 7u: gemv_zip12_batched_impl<7u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        default: gemv_zip12_batched_impl<8u, bfloat>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
    }
}

kernel void gemv_zip12_to_f32(
    device const bfloat* X        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device float* Y               [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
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

    device const uint32_t* offs = (device const uint32_t*)(W + p.esc_offs_off);
    uint base_exp = offs[p.N + 1u];
    uint esc0 = offs[row];
    uint esc1 = offs[row + 1u];

    switch (b_cnt) {
        case 1u: gemv_zip12_batched_impl<1u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 2u: gemv_zip12_batched_impl<2u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 3u: gemv_zip12_batched_impl<3u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 4u: gemv_zip12_batched_impl<4u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 5u: gemv_zip12_batched_impl<5u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 6u: gemv_zip12_batched_impl<6u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        case 7u: gemv_zip12_batched_impl<7u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
        default: gemv_zip12_batched_impl<8u, float>(X, W, Y, p, b0, row, base_exp, esc0, esc1, lane); break;
    }
}

template <uint BM, typename OutT>
static inline void gemm_zip12_nax_coalesced_impl(
    device const bfloat* A,
    device const uchar* W,
    device OutT* C,
    constant Zip12DenseParams& p,
    uint2 tgid,
    uint tid,
    threadgroup bfloat (*smA)[32],
    threadgroup bfloat (*smB)[32]
) {
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    uint m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) return;
    uint cnt = min(BM, p.M - m0);

    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, BM>, tensor_inline>(&smA[0][0], extents<int32_t, 32, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smB[0][0], extents<int32_t, 32, 64>());

    // Coalesced BK=32: 4 consecutive lanes (lane_k = tid & 3) read 32 contiguous bytes of 1 row!
    // 32 rows per pass x 2 passes = 64 rows of W (smB[64][32], only 4 KiB!).
    uint lane_k = tid & 3u;
    uint rg = tid >> 2; // 0..31
    device const uint32_t* offs = (device const uint32_t*)(W + p.esc_offs_off);
    uint base_exp = offs[p.N + 1u];

    uint es0[2], es1[2];
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint row_g = n0 + pass * 32u + rg;
        if (row_g < p.N) {
            es0[pass] = offs[row_g];
            es1[pass] = offs[row_g + 1u];
        } else {
            es0[pass] = 0u;
            es1[pass] = 0u;
        }
    }

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint a_c = lane_k << 3; // 0, 8, 16, 24
    constexpr uint A_PASSES = BM / 32u;
    for (uint k = 0u; k < p.K; k += 32u) {
        #pragma clang loop unroll(full)
        for (uint ap = 0u; ap < A_PASSES; ++ap) {
            uint ar = ap * 32u + rg;
            if (ar < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[ar][a_c] = *(device const ulong2*)(A + (uint64_t)(m0 + ar) * (uint64_t)p.K + k + a_c);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 8u; ++j) {
                    smA[ar][a_c + j] = (ar < cnt && (k + a_c + j) < p.K) ? A[(uint64_t)(m0 + ar) * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
        }

        uint k_col = k + a_c;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint wr = pass * 32u + rg;
            uint row_g = n0 + wr;
            if (row_g < p.N && (k_col + 8u) <= p.K) {
                unpack_zip12_dense_x8_bf16_tg(W, row_g, k_col, p.K, p.exp4_off, p.esc_data_off, base_exp, es0[pass], es1[pass], &smB[wr][a_c]);
            } else {
                *(threadgroup ulong2*)&smB[wr][a_c] = ulong2(0ull, 0ull);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint r   = (uint)idx[1];
            if (r < cnt && col < p.N) {
                C[(uint64_t)(m0 + r) * (uint64_t)p.N + col] = (OutT)cT[i];
            }
        }
    }
}

kernel void gemm_zip12_nax(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device bfloat* C              [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[64][32];
    threadgroup bfloat smB[64][32];
    gemm_zip12_nax_coalesced_impl<64u, bfloat>(A, W, C, p, tgid, tid, smA, smB);
}

kernel void gemm_zip12_to_f32_nax(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device float* C               [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[64][32];
    threadgroup bfloat smB[64][32];
    gemm_zip12_nax_coalesced_impl<64u, float>(A, W, C, p, tgid, tid, smA, smB);
}

// Move 37 R5 (S4): 6-KiB Max-Occupancy BM=32 BN=64 BK=32 Zip12 Dense NAX GEMM (M = 9..32)
// Eliminates gemv_zip12's 2x DRAM read cliff at M = 9..15 for escalating PLD & multi-stream c2..c4!
kernel void gemm_zip12_nax_bm32(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device bfloat* C              [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[32][32];
    threadgroup bfloat smB[64][32];
    gemm_zip12_nax_coalesced_impl<32u, bfloat>(A, W, C, p, tgid, tid, smA, smB);
}

kernel void gemm_zip12_to_f32_nax_bm32(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device float* C               [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[32][32];
    threadgroup bfloat smB[64][32];
    gemm_zip12_nax_coalesced_impl<32u, float>(A, W, C, p, tgid, tid, smA, smB);
}

// Move 37 R4: 8-SG BM=128 BN=64 BK=32 Low-TG-Mem (12 KiB -> 2x occupancy!) Zip12 Dense NAX GEMM (M >= 128)
// 256 threads = 64 rows x 4 lanes/row (1 single pass loads all 64 rows of W simultaneously!)
// Dispatch: grid = (ceil(N/64), ceil(M/128), 1), tg = (simd_width * 8, 1, 1) [256 threads]
template <typename OutT>
static inline void gemm_zip12_nax_bm128_bk64_impl(
    device const bfloat* A,
    device const uchar* W,
    device OutT* C,
    constant Zip12DenseParams& p,
    uint2 tgid,
    uint tid,
    threadgroup bfloat (*smA)[32],
    threadgroup bfloat (*smB)[32]
) {
    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    uint m0 = tgid.y * 128u;
    if (m0 >= p.M || n0 >= p.N) return;
    uint cnt = min(128u, p.M - m0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 128>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 128>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smB[0][0], extents<int32_t, 32, 64>());

    // 256 threads = 64 rows x 4 lanes/row -> 1 SINGLE PASS loads all 64 rows of smB[64][32]!
    uint lane_k = tid & 3u;       // 0..3
    uint wr     = tid >> 2;       // 0..63
    uint a_c    = lane_k << 3;    // 0, 8, 16, 24
    device const uint32_t* offs = (device const uint32_t*)(W + p.esc_offs_off);
    uint base_exp = offs[p.N + 1u];
    uint row_g = n0 + wr;
    uint es0 = 0u, es1 = 0u;
    if (row_g < p.N) {
        es0 = offs[row_g];
        es1 = offs[row_g + 1u];
    }

    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint k = 0u; k < p.K; k += 32u) {
        uint ar0 = wr;
        uint ar1 = wr + 64u;
        if (ar0 < cnt && (k + a_c + 8u) <= p.K) {
            *(threadgroup ulong2*)&smA[ar0][a_c] = *(device const ulong2*)(A + (uint64_t)(m0 + ar0) * (uint64_t)p.K + k + a_c);
        } else {
            *(threadgroup ulong2*)&smA[ar0][a_c] = ulong2(0ull, 0ull);
        }
        if (ar1 < cnt && (k + a_c + 8u) <= p.K) {
            *(threadgroup ulong2*)&smA[ar1][a_c] = *(device const ulong2*)(A + (uint64_t)(m0 + ar1) * (uint64_t)p.K + k + a_c);
        } else {
            *(threadgroup ulong2*)&smA[ar1][a_c] = ulong2(0ull, 0ull);
        }

        uint k_col = k + a_c;
        if (row_g < p.N && (k_col + 8u) <= p.K) {
            unpack_zip12_dense_x8_bf16_tg(W, row_g, k_col, p.K, p.exp4_off, p.esc_data_off, base_exp, es0, es1, &smB[wr][a_c]);
        } else {
            *(threadgroup ulong2*)&smB[wr][a_c] = ulong2(0ull, 0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint r   = (uint)idx[1];
            if (r < cnt && col < p.N) {
                C[(uint64_t)(m0 + r) * (uint64_t)p.N + col] = (OutT)cT[i];
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_zip12_nax_bm128(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device bfloat* C              [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[128][32];
    threadgroup bfloat smB[64][32];
    gemm_zip12_nax_bm128_bk64_impl<bfloat>(A, W, C, p, tgid, tid, smA, smB);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gemm_zip12_to_f32_nax_bm128(
    device const bfloat* A        [[buffer(0)]],
    device const uchar* W         [[buffer(1)]],
    device float* C               [[buffer(2)]],
    constant Zip12DenseParams& p  [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[128][32];
    threadgroup bfloat smB[64][32];
    gemm_zip12_nax_bm128_bk64_impl<float>(A, W, C, p, tgid, tid, smA, smB);
}
