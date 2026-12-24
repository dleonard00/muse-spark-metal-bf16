#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_moe.metal — Router, Top-8 Routing & EP=2 TierBank MoE Kernels
// ============================================================================

struct RouterGemvParams {
    uint32_t B;
    uint32_t E;          // 256
    uint32_t K;          // 8192
    uint32_t _pad;
};

struct ExpertRoutingParams {
    uint32_t B;
    uint32_t E;          // 256
    uint32_t top_k;      // 8
    float multiplier;    // 0.17677669529663687
    float eps;           // 1e-15
    float route_scale;   // 1.0
};

struct ExpertAddrEntry {
    uint64_t gate_up_addr; // 0 if expert not owned by this rank
    uint64_t down_addr;    // 0 if expert not owned by this rank
};

struct MoeParams {
    uint32_t M;          // batch size B
    uint32_t N;          // output cols (gate/up=4096, down=4096)
    uint32_t K;          // input cols  (gate/up=4096, down=4096)
    uint32_t top_k;      // 8
    uint32_t group_size; // 0 for BF16
    uint32_t _pad;
};

struct MoeBucketParams {
    uint32_t total_routes; // B * top_k
    uint32_t num_experts;  // 256
};

struct MoePrefillParams {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t group_size;
};

struct PostExpertCombineParams {
    uint32_t B;
    uint32_t K;          // top_k = 8
    uint32_t D;          // 4096
    float eps;           // 1e-8
};

// ----------------------------------------------------------------------------
// 1a. router_gemv_f32_b1: High-occupancy B==1 Split-K router GEMV (FP32)
// Dispatch: grid = (E, B, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void router_gemv_f32_b1(
    device const bfloat* X       [[buffer(0)]],
    device const float* gate_w   [[buffer(1)]],
    device float* logits         [[buffer(2)]],
    constant RouterGemvParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint b   = tgid.y;
    if (row >= p.E || b >= p.B) return;

    device const float* w_row = gate_w + (uint64_t)row * (uint64_t)p.K;
    device const bfloat* x_row = X + (uint64_t)b * (uint64_t)p.K;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    uint k_main = p.K & ~1023u;
    for (uint k = sg * 256u + lane * 8u; k < k_main; k += 1024u) {
        float4 w0 = *(device const float4*)(w_row + k);
        float4 w1 = *(device const float4*)(w_row + k + 4u);
        ulong2 xr = *(device const ulong2*)(x_row + k);
        acc0 = fma(w0, float4(as_type<bfloat4>(xr.x)), acc0);
        acc1 = fma(w1, float4(as_type<bfloat4>(xr.y)), acc1);
    }
    float4 s4 = acc0 + acc1;
    float acc = (s4.x + s4.y) + (s4.z + s4.w);
    uint tid = sg * 32u + lane;
    for (uint k = k_main + tid; k < p.K; k += 128u) {
        acc = fma(w_row[k], (float)x_row[k], acc);
    }

    float sg_sum = simd_sum(acc);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        logits[(uint64_t)b * (uint64_t)p.E + row] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    }
}

// ----------------------------------------------------------------------------
// 1b. router_gemv_f32: Multi-batch FP32 router GEMV
// Dispatch: grid = (E, ceil(B/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
template <uint BN>
static inline void router_gemv_f32_impl(
    device const bfloat* X,
    device const float* w_row,
    device float* logits,
    uint b0,
    uint row,
    uint K,
    uint E,
    uint sg,
    uint lane,
    threadgroup float (*sm)[4]
) {
    uint64_t K64 = (uint64_t)K;
    uint64_t E64 = (uint64_t)E;
    float acc[BN];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) acc[b] = 0.0f;
    uint k_main = K & ~1023u;
    for (uint k = sg * 256u + lane * 8u; k < k_main; k += 1024u) {
        float4 w0 = *(device const float4*)(w_row + k);
        float4 w1 = *(device const float4*)(w_row + k + 4u);
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * K64 + k);
            acc[b] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
        }
    }
    uint tid = sg * 32u + lane;
    for (uint k = k_main + tid; k < K; k += 128u) {
        float w = w_row[k];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < BN; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * K64 + k], acc[b]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < BN; ++b) {
        float r = simd_sum(acc[b]);
        if (lane == 0u) sm[b][sg] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < BN) {
        logits[(uint64_t)(b0 + lane) * E64 + row] = (sm[lane][0] + sm[lane][1]) + (sm[lane][2] + sm[lane][3]);
    }
}

kernel void router_gemv_f32(
    device const bfloat* X       [[buffer(0)]],
    device const float* gate_w   [[buffer(1)]],
    device float* logits         [[buffer(2)]],
    constant RouterGemvParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.E) return;
    uint row = stripe_tile_id(tgid.x, p.E);

    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint b_cnt = min(8u, p.B - b0);

    device const float* w_row = gate_w + (uint64_t)row * (uint64_t)p.K;
    threadgroup float sm[8][4];

    switch (b_cnt) {
        case 1u: router_gemv_f32_impl<1u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        case 2u: router_gemv_f32_impl<2u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        case 3u: router_gemv_f32_impl<3u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        case 4u: router_gemv_f32_impl<4u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        case 5u: router_gemv_f32_impl<5u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        case 6u: router_gemv_f32_impl<6u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        case 7u: router_gemv_f32_impl<7u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
        default: router_gemv_f32_impl<8u>(X, w_row, logits, b0, row, p.K, p.E, sg, lane, sm); break;
    }
}

// ----------------------------------------------------------------------------
// 1c. router_gemm_f32_nax: Exact FP32 NAX Router GEMM for prefill (B > 32)
// Dispatch: grid = (ceil(E/32), ceil(B/64), 1), tg = (simd_width * 4, 1, 1)
// ----------------------------------------------------------------------------
kernel void router_gemm_f32_nax(
    device const bfloat* X       [[buffer(0)]],
    device float* gate_w         [[buffer(1)]],
    device float* logits         [[buffer(2)]],
    constant RouterGemvParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint nt = (p.E + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 32u);
    if (m0 >= (int32_t)p.B || n0 >= (int32_t)p.E) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 32, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup float smX[64][32];
    auto tX = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(&smX[0][0], extents<int32_t, 32, 64>());
    auto tW = tensor<device float, dextents<int32_t, 2>, tensor_inline>(gate_w, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.E));

    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW.slice(0, n0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint xr = tid >> 1;
    uint xc = (tid & 1u) << 4;
    uint row_g = (uint)m0 + xr;
    bool valid_r = (row_g < p.B);
    uint64_t x_row_off = (uint64_t)row_g * (uint64_t)p.K;

    for (uint k = 0u; k < p.K; k += 32u) {
        uint kc = k + xc;
        if (valid_r && (kc + 16u) <= p.K) {
            ulong2 r0 = *(device const ulong2*)(X + x_row_off + kc);
            ulong2 r1 = *(device const ulong2*)(X + x_row_off + kc + 8u);
            *(threadgroup float4*)&smX[xr][xc]       = float4(as_type<bfloat4>(r0.x));
            *(threadgroup float4*)&smX[xr][xc + 4u]  = float4(as_type<bfloat4>(r0.y));
            *(threadgroup float4*)&smX[xr][xc + 8u]  = float4(as_type<bfloat4>(r1.x));
            *(threadgroup float4*)&smX[xr][xc + 12u] = float4(as_type<bfloat4>(r1.y));
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                smX[xr][xc + j] = (valid_r && (kc + j) < p.K) ? (float)X[x_row_off + kc + j] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mW = tW.slice((int32_t)k, n0);
        op.run(tX, mW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.B && col < (int32_t)p.E) {
                logits[(uint64_t)row * (uint64_t)p.E + (uint64_t)col] = cT[i];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. expert_routing:
// sigmoid(logits * multiplier) + bias, lowest-index tie-break top-K,
// weights = score / (sum + 1e-15) * route_scale.
// Dispatch: grid = (ceil(B / 8), 1, 1), tg = (256, 1, 1) [1 SG per token]
// ----------------------------------------------------------------------------
kernel void expert_routing(
    device const float* logits      [[buffer(0)]],
    device const float* bias        [[buffer(1)]],
    device uint32_t* inds           [[buffer(2)]],
    device float* weights           [[buffer(3)]],
    constant ExpertRoutingParams& p [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint token = tgid * 8u + sg;
    if (token >= p.B) return;

    constexpr int R_MAX = 16;
    constexpr int K_MAX = 16;
    int R = (int)((p.E + 31u) >> 5);
    device const float* row = logits + (uint64_t)token * (uint64_t)p.E;

    float score[R_MAX];
    float biased[R_MAX];
    for (int i = 0; i < R; ++i) {
        uint e = lane + 32u * (uint)i;
        score[i] = 0.0f;
        biased[i] = -INFINITY;
        if (e < p.E) {
            float x = row[e] * p.multiplier;
            score[i] = stable_sigmoid_f32(x);
            biased[i] = score[i] + bias[e];
        }
    }

    float w[K_MAX];
    for (uint k = 0u; k < p.top_k; ++k) {
        float best = -INFINITY;
        int best_e = (int)p.E;
        for (int i = 0; i < R; ++i) {
            int e = (int)(lane + 32u * (uint)i);
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        float top = simd_max(best);
        int winner = simd_min((best == top) ? best_e : (int)p.E);
        float s = 0.0f;
        for (int i = 0; i < R; ++i) {
            if ((int)(lane + 32u * (uint)i) == winner) {
                s = score[i];
                biased[i] = -INFINITY;
            }
        }
        w[k] = simd_sum(s);
        if (lane == 0u) {
            inds[(uint64_t)token * (uint64_t)p.top_k + k] = (uint32_t)winner;
        }
    }

    float total = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        total = w[k] + total;
    }
    if (lane == 0u) {
        for (uint k = 0u; k < p.top_k; ++k) {
            weights[(uint64_t)token * (uint64_t)p.top_k + k] = w[k] / (total + p.eps) * p.route_scale;
        }
    }
}

// ----------------------------------------------------------------------------
// 3. moe_build_expert_buckets:
// Builds CSR expert buckets (expert_offsets [E+1], sorted_routes [B*top_k]).
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_build_expert_buckets(
    device const uint32_t* inds     [[buffer(0)]],
    device uint32_t* expert_offsets [[buffer(1)]],
    device uint32_t* sorted_routes  [[buffer(2)]],
    constant MoeBucketParams& p     [[buffer(3)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_totals[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.num_experts) ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    uint excl = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    if (lane == 0u) {
        sg_totals[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_prefix = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_prefix += sg_totals[s];
    }
    uint off = sg_prefix + excl;

    if (tid < p.num_experts) {
        expert_offsets[tid] = off;
        atomic_store_explicit(&cursors[tid], off, memory_order_relaxed);
    }
    if (tid == 0u) {
        uint total = 0u;
        for (uint s = 0u; s < 8u; ++s) total += sg_totals[s];
        expert_offsets[p.num_experts] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_routes; i += 256u) {
        uint e = inds[i];
        if (e < p.num_experts) {
            uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[dst] = i;
        }
    }
}

// ----------------------------------------------------------------------------
// 4a. moe_ep_gate_up_swiglu_bf16 (EP=2 TierBank Decode / Small-Batch BF16)
// Dispatches over all B*top_k routes; skips routes not owned by this rank
// (where expert_addrs[e].gate_up_addr == 0).
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_ep_gate_up_swiglu_bf16(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* mid                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint tok = route / p.top_k;
    device const bfloat* gate_base = (device const bfloat*)gu_addr;
    device const bfloat* up_base = gate_base + (uint64_t)p.N * (uint64_t)p.K;
    uint64_t row_off = (uint64_t)row * (uint64_t)p.K;
    device const bfloat* gw = gate_base + row_off;
    device const bfloat* uw = up_base + row_off;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float xv[8], gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
        unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
        unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);

        g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
               + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
        u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
               + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        float x = (float)x_tok[k];
        g_acc = fma((float)gw[k], x, g_acc);
        u_acc = fma((float)uw[k], x, u_acc);
    }

    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// ----------------------------------------------------------------------------
// 4b. moe_ep_down_bf16 (EP=2 TierBank Decode / Small-Batch BF16)
// Dispatch: grid = (ceil(N/4), M * top_k, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_ep_down_bf16(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* out                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;

    uint e = inds[route];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    device const bfloat* dw = (device const bfloat*)dn_addr + (uint64_t)row * (uint64_t)p.K;
    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;

    float acc = 0.0f;
    uint k_vec = p.K & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float mv[8], dwv[8];
        unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
        unpack_bf16x8(*(device const ulong2*)(dw + k), dwv);
        acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
             + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
    }
    for (uint k = k_vec + lane; k < p.K; k += 32u) {
        acc = fma((float)dw[k], (float)m_row[k], acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// ----------------------------------------------------------------------------
// 5a. moe_ep_prefill_gate_up_swiglu_bf16 (EP=2 TierBank NAX Tiled MoE Prefill)
// Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_ep_prefill_gate_up_swiglu_bf16(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;

    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    device const bfloat* gate_w = (device const bfloat*)gu_addr;
    device const bfloat* up_w = gate_w + (uint64_t)p.N * (uint64_t)p.K;

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_off = (uint64_t)row_g * (uint64_t)p.K;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] =
                    *(device const ulong2*)(X + (uint64_t)tok_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K)
                                            ? X[(uint64_t)tok_r * (uint64_t)p.K + k + a_c + j]
                                            : (bfloat)0.0f;
                }
            }

            uint k_col = k + (w_h << 4);
            if (valid_w_row && (k_col + 16u) <= p.K) {
                *(threadgroup ulong2*)&smG[w_r][w_h << 4]        = *(device const ulong2*)(gate_w + row_off + k_col);
                *(threadgroup ulong2*)&smG[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(gate_w + row_off + k_col + 8u);
                *(threadgroup ulong2*)&smU[w_r][w_h << 4]        = *(device const ulong2*)(up_w   + row_off + k_col);
                *(threadgroup ulong2*)&smU[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(up_w   + row_off + k_col + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    bool ok = valid_w_row && (k_col + j) < p.K;
                    smG[w_r][(w_h << 4) + j] = ok ? gate_w[row_off + k_col + j] : (bfloat)0.0f;
                    smU[w_r][(w_h << 4) + j] = ok ? up_w[row_off + k_col + j]   : (bfloat)0.0f;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 5b. moe_ep_prefill_down_bf16 (EP=2 TierBank NAX Tiled MoE Prefill)
// Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_ep_prefill_down_bf16(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;

    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 32,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smW[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    device const bfloat* down_w = (device const bfloat*)dn_addr;

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint64_t row_off = (uint64_t)row_g * (uint64_t)p.K;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            sm_rts[tid] = sorted_rts[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] =
                    *(device const ulong2*)(mid + (uint64_t)rt_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K)
                                            ? mid[(uint64_t)rt_r * (uint64_t)p.K + k + a_c + j]
                                            : (bfloat)0.0f;
                }
            }

            uint k_col = k + (w_h << 4);
            if (valid_w_row && (k_col + 16u) <= p.K) {
                *(threadgroup ulong2*)&smW[w_r][w_h << 4]        = *(device const ulong2*)(down_w + row_off + k_col);
                *(threadgroup ulong2*)&smW[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(down_w + row_off + k_col + 8u);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smW[w_r][(w_h << 4) + j] = (valid_w_row && (k_col + j) < p.K)
                                                   ? down_w[row_off + k_col + j]
                                                   : (bfloat)0.0f;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 6. moe_ep_post_expert_norm_combine:
// Applies InputScaledRMSNorm(4096, eps=1e-8) per OWNED expert BEFORE weighting
// by w_k and summing into [B, 4096] BF16 (0.0 if 0 local experts for token b).
// Ready for immediate dual-rail RDMA AllReduceSum([B, 4096])!
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_ep_post_expert_norm_combine(
    device const bfloat* experts           [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const float* weights            [[buffer(2)]],
    device const bfloat* norm_w            [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant PostExpertCombineParams& p    [[buffer(6)]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_position_in_threadgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    constexpr int SG = 32;
    constexpr int K_MAX = 16;
    constexpr int R_MAX = 8;

    threadgroup float buf[K_MAX * SG];

    bool owned[K_MAX];
    for (uint k = 0u; k < p.K; ++k) {
        uint e = inds[(uint64_t)tgid * (uint64_t)p.K + k];
        owned[k] = (exp_ptrs[e].down_addr != 0ull);
    }

    // Fast vectorized path (D == 4096 -> n4 == 1024 -> 1 ushort4 load per thread)
    if ((p.D & 3u) == 0u && p.D <= 4096u) {
        uint n4 = p.D >> 2;
        device const ushort4* nw4 = (device const ushort4*)norm_w;
        float4 wv = (tid < n4) ? float4(as_type<bfloat4>(nw4[tid])) : float4(0.0f);

        float sum_sq[K_MAX];
        for (uint k = 0u; k < p.K; ++k) {
            if (owned[k]) {
                uint64_t base4 = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)n4;
                device const ushort4* exp4 = (device const ushort4*)experts + base4;
                float4 v = (tid < n4) ? float4(bfloat4(float4(as_type<bfloat4>(exp4[tid])) * wv)) : float4(0.0f);
                sum_sq[k] = simd_sum(dot(v, v));
            } else {
                sum_sq[k] = 0.0f;
            }
        }

        if (lane == 0u) {
            for (uint k = 0u; k < p.K; ++k) buf[k * SG + sg] = sum_sq[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < p.K; ++k) sum_sq[k] = simd_sum(buf[k * SG + lane]);

        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.K; ++k) {
            if (!owned[k]) continue;
            float inv = metal::precise::rsqrt(sum_sq[k] / (float)p.D + p.eps);
            float ew = (float)(bfloat)weights[(uint64_t)tgid * (uint64_t)p.K + k];
            uint64_t base4 = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)n4;
            device const ushort4* exp4 = (device const ushort4*)experts + base4;
            if (tid < n4) {
                float4 v = float4(bfloat4(float4(as_type<bfloat4>(exp4[tid])) * wv));
                acc += v * (inv * ew);
            }
        }
        if (tid < n4) {
            device ushort4* out4 = (device ushort4*)out + (uint64_t)tgid * (uint64_t)n4;
            out4[tid] = as_type<ushort4>(bfloat4(acc));
        }
        return;
    }

    // Scalar fallback for general D
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    float w[R_MAX];
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        w[i] = (d < p.D) ? (float)norm_w[d] : 0.0f;
    }

    float sum_sq[K_MAX];
    for (uint k = 0u; k < p.K; ++k) {
        if (owned[k]) {
            uint64_t base = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)p.D;
            float sq = 0.0f;
            for (int i = 0; i < r_cnt; ++i) {
                uint d = tid + (uint)i * TG;
                float xv = (d < p.D) ? (float)experts[base + d] : 0.0f;
                float v = (float)(bfloat)(xv * w[i]);
                sq += v * v;
            }
            sum_sq[k] = simd_sum(sq);
        } else {
            sum_sq[k] = 0.0f;
        }
    }

    if (lane == 0u) {
        for (uint k = 0u; k < p.K; ++k) buf[k * SG + sg] = sum_sq[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < p.K; ++k) sum_sq[k] = simd_sum(buf[k * SG + lane]);

    float acc[R_MAX];
    for (int i = 0; i < r_cnt; ++i) acc[i] = 0.0f;

    for (uint k = 0u; k < p.K; ++k) {
        if (!owned[k]) continue;
        float inv = metal::precise::rsqrt(sum_sq[k] / (float)p.D + p.eps);
        float ew = (float)(bfloat)weights[(uint64_t)tgid * (uint64_t)p.K + k];
        uint64_t base = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)p.D;
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.D) {
                float v = (float)(bfloat)((float)experts[base + d] * w[i]);
                acc[i] += v * inv * ew;
            }
        }
    }

    uint64_t out_base = (uint64_t)tgid * (uint64_t)p.D;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            out[out_base + d] = (bfloat)acc[i];
        }
    }
}

// ============================================================================
// 7. Grouped Multi-Batch BF16 Verify MoE Kernels (B = 2..16 speculative verify)
// Reads each unique active local expert's 96 MiB weights EXACTLY ONCE from DRAM
// across all routes sharing that expert, preserving bit-exact FMA order to 4a/4b!
// ============================================================================

struct MoeVerifyParams {
    uint32_t M;          // batch size B (2..16)
    uint32_t N;          // output cols (gate/up=4096, down=4096)
    uint32_t K;          // input cols  (gate/up=4096, down=4096)
    uint32_t top_k;      // 8
    uint32_t num_active; // count of entries in active_experts[]
    uint32_t _pad;
};

// Dispatch: grid = (ceil(N/4), num_active, 1), tg = (128, 1, 1)
kernel void moe_ep_verify_gate_up_swiglu_bf16(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* mid                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    device const bfloat* gate_base = (device const bfloat*)gu_addr;
    device const bfloat* up_base = gate_base + (uint64_t)p.N * (uint64_t)p.K;
    uint64_t row_off = (uint64_t)row * (uint64_t)p.K;
    device const bfloat* gw = gate_base + row_off;
    device const bfloat* uw = up_base + row_off;
    uint k_vec = p.K & ~7u;

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        if (c_cnt == 1u) {
            uint route = sorted_rts[start + s];
            uint tok = route / p.top_k;
            device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;
            float g_acc = 0.0f;
            float u_acc = 0.0f;
            for (uint k = lane * 8u; k < k_vec; k += 256u) {
                float xv[8], gwv[8], uwv[8];
                unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
                unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
                unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);
                g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
                       + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
                u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
                       + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
            }
            for (uint k = k_vec + lane; k < p.K; k += 32u) {
                float x = (float)x_tok[k];
                g_acc = fma((float)gw[k], x, g_acc);
                u_acc = fma((float)uw[k], x, u_acc);
            }
            float g_val = simd_sum(g_acc);
            float u_val = simd_sum(u_acc);
            if (lane == 0u) {
                float g_bf = (float)(bfloat)g_val;
                float u_bf = (float)(bfloat)u_val;
                mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
            continue;
        }

        uint rts[8];
        uint toks[8];
        float g_acc[8];
        float u_acc[8];
        for (uint r = 0u; r < c_cnt; ++r) {
            uint rt = sorted_rts[start + s + r];
            rts[r] = rt;
            toks[r] = rt / p.top_k;
            g_acc[r] = 0.0f;
            u_acc[r] = 0.0f;
        }
        for (uint k = lane * 8u; k < k_vec; k += 256u) {
            float gwv[8], uwv[8];
            unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
            unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);
            for (uint r = 0u; r < c_cnt; ++r) {
                float xv[8];
                unpack_bf16x8(*(device const ulong2*)(X + (uint64_t)toks[r] * (uint64_t)p.K + k), xv);
                g_acc[r] += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
                          + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
                u_acc[r] += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
                          + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
            }
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            float gv = (float)gw[k];
            float uv = (float)uw[k];
            for (uint r = 0u; r < c_cnt; ++r) {
                float x = (float)X[(uint64_t)toks[r] * (uint64_t)p.K + k];
                g_acc[r] = fma(gv, x, g_acc[r]);
                u_acc[r] = fma(uv, x, u_acc[r]);
            }
        }
        for (uint r = 0u; r < c_cnt; ++r) {
            float g_val = simd_sum(g_acc[r]);
            float u_val = simd_sum(u_acc[r]);
            if (lane == 0u) {
                float g_bf = (float)(bfloat)g_val;
                float u_bf = (float)(bfloat)u_val;
                mid[(uint64_t)rts[r] * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
        }
    }
}

// Dispatch: grid = (ceil(N/4), num_active, 1), tg = (128, 1, 1)
kernel void moe_ep_verify_down_bf16(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    device const bfloat* dw = (device const bfloat*)dn_addr + (uint64_t)row * (uint64_t)p.K;
    uint k_vec = p.K & ~7u;

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        if (c_cnt == 1u) {
            uint route = sorted_rts[start + s];
            device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;
            float acc = 0.0f;
            for (uint k = lane * 8u; k < k_vec; k += 256u) {
                float mv[8], dwv[8];
                unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
                unpack_bf16x8(*(device const ulong2*)(dw + k), dwv);
                acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
                     + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
            }
            for (uint k = k_vec + lane; k < p.K; k += 32u) {
                acc = fma((float)dw[k], (float)m_row[k], acc);
            }
            float sum = simd_sum(acc);
            if (lane == 0u) {
                out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
            }
            continue;
        }

        uint rts[8];
        float acc[8];
        for (uint r = 0u; r < c_cnt; ++r) {
            rts[r] = sorted_rts[start + s + r];
            acc[r] = 0.0f;
        }
        for (uint k = lane * 8u; k < k_vec; k += 256u) {
            float dwv[8];
            unpack_bf16x8(*(device const ulong2*)(dw + k), dwv);
            for (uint r = 0u; r < c_cnt; ++r) {
                float mv[8];
                unpack_bf16x8(*(device const ulong2*)(mid + (uint64_t)rts[r] * (uint64_t)p.K + k), mv);
                acc[r] += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
                        + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
            }
        }
        for (uint k = k_vec + lane; k < p.K; k += 32u) {
            float w = (float)dw[k];
            for (uint r = 0u; r < c_cnt; ++r) {
                acc[r] = fma(w, (float)mid[(uint64_t)rts[r] * (uint64_t)p.K + k], acc[r]);
            }
        }
        for (uint r = 0u; r < c_cnt; ++r) {
            float sum = simd_sum(acc[r]);
            if (lane == 0u) {
                out[(uint64_t)rts[r] * (uint64_t)p.N + row] = (bfloat)sum;
            }
        }
    }
}

// ============================================================================
// 7. Move-37: Bit-Exact Lossless BF16-Zip12 MoE Kernels (12-bit Exponent Packing)
//    100.000% bitwise identical BF16 reconstruction in registers, -25% DRAM BW!
// ============================================================================

constant uint64_t ZIP12_STRIPE_BYTES = 12713984ull;
constant uint64_t ZIP12_EXP4_OFF     = 8388608ull;
constant uint64_t ZIP12_ESCOFFS_OFF  = 12582912ull;
constant uint64_t ZIP12_ESCDATA_OFF  = 12599296ull;

static inline void unpack_zip12_x8_f32(
    device const uchar* stripe_base,
    uint lr,
    uint k,
    uint base_exp,
    uint esc_start,
    uint esc_end,
    thread float out[8]
) {
    uint64_t sm8 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k);
    uint32_t e4  = *(device const uint32_t*)(stripe_base + ZIP12_EXP4_OFF + (uint64_t)lr * 2048ull + (k >> 1));
    uint32_t has_esc = (e4 & (e4 >> 1) & (e4 >> 2) & (e4 >> 3)) & 0x11111111u;
    if (has_esc == 0u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint s_m = (uint)((sm8 >> (j * 8u)) & 0xFFu);
            uint code = (e4 >> (j * 4u)) & 0xFu;
            uint bits = ((s_m & 0x80u) << 8) | ((base_exp + code) << 7) | (s_m & 0x7Fu);
            out[j] = (float)as_type<bfloat>((ushort)bits);
        }
    } else {
        device const uint32_t* esc_data = (device const uint32_t*)(stripe_base + ZIP12_ESCDATA_OFF);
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

static inline void unpack_zip12_x8_bf16_tg(
    device const uchar* stripe_base,
    uint lr,
    uint k,
    uint base_exp,
    uint esc_start,
    uint esc_end,
    threadgroup bfloat* dst
) {
    uint64_t sm8 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k);
    uint32_t e4  = *(device const uint32_t*)(stripe_base + ZIP12_EXP4_OFF + (uint64_t)lr * 2048ull + (k >> 1));
    uint32_t has_esc = (e4 & (e4 >> 1) & (e4 >> 2) & (e4 >> 3)) & 0x11111111u;
    if (has_esc == 0u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            uint s_m = (uint)((sm8 >> (j * 8u)) & 0xFFu);
            uint code = (e4 >> (j * 4u)) & 0xFu;
            uint bits = ((s_m & 0x80u) << 8) | ((base_exp + code) << 7) | (s_m & 0x7Fu);
            dst[j] = as_type<bfloat>((ushort)bits);
        }
    } else {
        device const uint32_t* esc_data = (device const uint32_t*)(stripe_base + ZIP12_ESCDATA_OFF);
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

// 7a. moe_ep_gate_up_swiglu_zip12 (B=1 / ungrouped B<=16)
kernel void moe_ep_gate_up_swiglu_zip12(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* mid                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint e = inds[route];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint tok = route / p.top_k;
    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP12_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP12_STRIPE_BYTES;
    device const uint32_t* g_offs = (device const uint32_t*)(g_stripe + ZIP12_ESCOFFS_OFF);
    device const uint32_t* u_offs = (device const uint32_t*)(u_stripe + ZIP12_ESCOFFS_OFF);
    uint g_base = g_offs[2049];
    uint u_base = u_offs[2049];
    uint g_es0 = g_offs[lr], g_es1 = g_offs[lr + 1u];
    uint u_es0 = u_offs[lr], u_es1 = u_offs[lr + 1u];

    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        float xv[8], gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
        unpack_zip12_x8_f32(g_stripe, lr, k, g_base, g_es0, g_es1, gwv);
        unpack_zip12_x8_f32(u_stripe, lr, k, u_base, u_es0, u_es1, uwv);
        g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
               + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
        u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
               + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
    }
    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// 7b. moe_ep_down_zip12 (B=1 / ungrouped B<=16)
kernel void moe_ep_down_zip12(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* out                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint e = inds[route];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP12_STRIPE_BYTES;
    device const uint32_t* d_offs = (device const uint32_t*)(d_stripe + ZIP12_ESCOFFS_OFF);
    uint d_base = d_offs[2049];
    uint d_es0 = d_offs[lr], d_es1 = d_offs[lr + 1u];

    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        float mv[8], dwv[8];
        unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
        unpack_zip12_x8_f32(d_stripe, lr, k, d_base, d_es0, d_es1, dwv);
        acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
             + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// Zero-spill register-promoted templates for Zip12 verify
template <uint CN>
static inline void verify_gu_zip12_impl(
    device const bfloat* X,
    device const uint32_t* sorted_rts,
    device bfloat* mid,
    device const uchar* g_stripe,
    device const uchar* u_stripe,
    uint lr, uint row, uint start_s, uint N, uint K, uint top_k,
    uint g_base, uint g_es0, uint g_es1,
    uint u_base, uint u_es0, uint u_es1,
    uint lane
) {
    uint rts[CN];
    uint toks[CN];
    float g_acc[CN];
    float u_acc[CN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        uint rt = sorted_rts[start_s + r];
        rts[r] = rt;
        toks[r] = rt / top_k;
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }
    for (uint k = lane * 8u; k < K; k += 256u) {
        float gwv[8], uwv[8];
        unpack_zip12_x8_f32(g_stripe, lr, k, g_base, g_es0, g_es1, gwv);
        unpack_zip12_x8_f32(u_stripe, lr, k, u_base, u_es0, u_es1, uwv);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < CN; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[r] * (uint64_t)K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            g_acc[r] += fma(gwv[0], x0.x, fma(gwv[1], x0.y, fma(gwv[2], x0.z, gwv[3] * x0.w)))
                      + fma(gwv[4], x1.x, fma(gwv[5], x1.y, fma(gwv[6], x1.z, gwv[7] * x1.w)));
            u_acc[r] += fma(uwv[0], x0.x, fma(uwv[1], x0.y, fma(uwv[2], x0.z, uwv[3] * x0.w)))
                      + fma(uwv[4], x1.x, fma(uwv[5], x1.y, fma(uwv[6], x1.z, uwv[7] * x1.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        float g_val = simd_sum(g_acc[r]);
        float u_val = simd_sum(u_acc[r]);
        if (lane == 0u) {
            float g_bf = (float)(bfloat)g_val;
            float u_bf = (float)(bfloat)u_val;
            mid[(uint64_t)rts[r] * (uint64_t)N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
        }
    }
}

template <uint CN>
static inline void verify_dn_zip12_impl(
    device const bfloat* mid,
    device const uint32_t* sorted_rts,
    device bfloat* out,
    device const uchar* d_stripe,
    uint lr, uint row, uint start_s, uint N, uint K,
    uint d_base, uint d_es0, uint d_es1,
    uint lane
) {
    uint rts[CN];
    float acc[CN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        rts[r] = sorted_rts[start_s + r];
        acc[r] = 0.0f;
    }
    for (uint k = lane * 8u; k < K; k += 256u) {
        float dwv[8];
        unpack_zip12_x8_f32(d_stripe, lr, k, d_base, d_es0, d_es1, dwv);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < CN; ++r) {
            ulong2 mr = *(device const ulong2*)(mid + (uint64_t)rts[r] * (uint64_t)K + k);
            float4 m0 = float4(as_type<bfloat4>(mr.x));
            float4 m1 = float4(as_type<bfloat4>(mr.y));
            acc[r] += fma(dwv[0], m0.x, fma(dwv[1], m0.y, fma(dwv[2], m0.z, dwv[3] * m0.w)))
                    + fma(dwv[4], m1.x, fma(dwv[5], m1.y, fma(dwv[6], m1.z, dwv[7] * m1.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            out[(uint64_t)rts[r] * (uint64_t)N + row] = (bfloat)sum;
        }
    }
}

// 7c. moe_ep_verify_gate_up_swiglu_zip12 (Grouped B=2..16 speculative verify)
kernel void moe_ep_verify_gate_up_swiglu_zip12(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* mid                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP12_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP12_STRIPE_BYTES;
    device const uint32_t* g_offs = (device const uint32_t*)(g_stripe + ZIP12_ESCOFFS_OFF);
    device const uint32_t* u_offs = (device const uint32_t*)(u_stripe + ZIP12_ESCOFFS_OFF);
    uint g_base = g_offs[2049];
    uint u_base = u_offs[2049];
    uint g_es0 = g_offs[lr], g_es1 = g_offs[lr + 1u];
    uint u_es0 = u_offs[lr], u_es1 = u_offs[lr + 1u];

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        uint ss = start + s;
        switch (c_cnt) {
            case 1u: verify_gu_zip12_impl<1u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            case 2u: verify_gu_zip12_impl<2u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            case 3u: verify_gu_zip12_impl<3u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            case 4u: verify_gu_zip12_impl<4u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            case 5u: verify_gu_zip12_impl<5u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            case 6u: verify_gu_zip12_impl<6u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            case 7u: verify_gu_zip12_impl<7u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
            default: verify_gu_zip12_impl<8u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_es0, g_es1, u_base, u_es0, u_es1, lane); break;
        }
    }
}

// 7d. moe_ep_verify_down_zip12 (Grouped B=2..16 speculative verify)
kernel void moe_ep_verify_down_zip12(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP12_STRIPE_BYTES;
    device const uint32_t* d_offs = (device const uint32_t*)(d_stripe + ZIP12_ESCOFFS_OFF);
    uint d_base = d_offs[2049];
    uint d_es0 = d_offs[lr], d_es1 = d_offs[lr + 1u];

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        uint ss = start + s;
        switch (c_cnt) {
            case 1u: verify_dn_zip12_impl<1u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            case 2u: verify_dn_zip12_impl<2u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            case 3u: verify_dn_zip12_impl<3u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            case 4u: verify_dn_zip12_impl<4u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            case 5u: verify_dn_zip12_impl<5u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            case 6u: verify_dn_zip12_impl<6u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            case 7u: verify_dn_zip12_impl<7u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
            default: verify_dn_zip12_impl<8u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_es0, d_es1, lane); break;
        }
    }
}

// 7e. moe_ep_prefill_gate_up_swiglu_zip12 (NAX Tiled MoE Prefill B>16)
kernel void moe_ep_prefill_gate_up_swiglu_zip12(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint stripe = row_g >> 11;
    uint lr = row_g & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP12_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP12_STRIPE_BYTES;
    uint g_base = 107u, u_base = 107u, g_es0 = 0u, g_es1 = 0u, u_es0 = 0u, u_es1 = 0u;
    if (valid_w_row) {
        device const uint32_t* g_offs = (device const uint32_t*)(g_stripe + ZIP12_ESCOFFS_OFF);
        device const uint32_t* u_offs = (device const uint32_t*)(u_stripe + ZIP12_ESCOFFS_OFF);
        g_base = g_offs[2049]; u_base = u_offs[2049];
        g_es0 = g_offs[lr]; g_es1 = g_offs[lr + 1u];
        u_es0 = u_offs[lr]; u_es1 = u_offs[lr + 1u];
    }

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint tok_r = (a_r < cnt) ? (sm_rts[a_r] / p.top_k) : 0u;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? X[(uint64_t)tok_r * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            if (valid_w_row && (k_col + 16u) <= p.K) {
                unpack_zip12_x8_bf16_tg(g_stripe, lr, k_col,      g_base, g_es0, g_es1, &smG[w_r][w_h << 4]);
                unpack_zip12_x8_bf16_tg(g_stripe, lr, k_col + 8u, g_base, g_es0, g_es1, &smG[w_r][(w_h << 4) + 8u]);
                unpack_zip12_x8_bf16_tg(u_stripe, lr, k_col,      u_base, u_es0, u_es1, &smU[w_r][w_h << 4]);
                unpack_zip12_x8_bf16_tg(u_stripe, lr, k_col + 8u, u_base, u_es0, u_es1, &smU[w_r][(w_h << 4) + 8u]);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smG[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                    smU[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 7f. moe_ep_prefill_down_zip12 (NAX Tiled MoE Prefill B>16)
kernel void moe_ep_prefill_down_zip12(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smW[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    bool valid_w_row = (row_g < p.N);
    uint stripe = row_g >> 11;
    uint lr = row_g & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP12_STRIPE_BYTES;
    uint d_base = 107u, d_es0 = 0u, d_es1 = 0u;
    if (valid_w_row) {
        device const uint32_t* d_offs = (device const uint32_t*)(d_stripe + ZIP12_ESCOFFS_OFF);
        d_base = d_offs[2049];
        d_es0 = d_offs[lr]; d_es1 = d_offs[lr + 1u];
    }

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(mid + (uint64_t)rt_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? mid[(uint64_t)rt_r * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            if (valid_w_row && (k_col + 16u) <= p.K) {
                unpack_zip12_x8_bf16_tg(d_stripe, lr, k_col,      d_base, d_es0, d_es1, &smW[w_r][w_h << 4]);
                unpack_zip12_x8_bf16_tg(d_stripe, lr, k_col + 8u, d_base, d_es0, d_es1, &smW[w_r][(w_h << 4) + 8u]);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    smW[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. Move-37 v2: Bit-Exact Lossless BF16-Zip10 MoE Kernels (10.94-bit Packing)
//    3-tier 2b+2b+2b+8b popcount-indexed exponent coding via simd_prefix_exclusive_sum.
//    65.625 MiB/expert (1.463x lossless!), 100.000% bit-exact BF16 reconstruction!
// ============================================================================

constant uint64_t ZIP10_STRIPE_BYTES = 11468800ull;
constant uint64_t ZIP10_EXP2_OFF     = 8388608ull;
constant uint64_t ZIP10_META_OFF     = 10485760ull;
constant uint64_t ZIP10_POOL_OFF     = 10518528ull;

constant uint ZIP10_META_SEC_BASE = 0u;
constant uint ZIP10_META_TER_BASE = 2050u;
constant uint ZIP10_META_ESC_BASE = 4100u;
constant uint ZIP10_META_TER_BOFF = 6150u;
constant uint ZIP10_META_ESC_BOFF = 6151u;
constant uint ZIP10_META_LUT_BASE = 6152u;

static inline uint zip10_load_bits24(device const uchar* buf, uint idx) {
    uint b = idx >> 2;
    uint sh = (idx & 3u) << 1;
    uint raw = (uint)buf[b] | ((uint)buf[b + 1u] << 8) | ((uint)buf[b + 2u] << 16);
    return raw >> sh;
}

static inline uint zip10_read_2bit(device const uchar* buf, uint idx) {
    return (uint)((buf[idx >> 2] >> ((idx & 3u) << 1)) & 3u);
}

static inline void unpack_zip10_x8_f32(
    device const uchar* stripe_base,
    uint lr,
    uint k,
    thread const uint lut[9],
    device const uchar* sec_ptr,
    device const uchar* ter_ptr,
    device const uchar* esc_ptr,
    thread uint& sec_cur,
    thread uint& ter_cur,
    thread uint& esc_cur,
    thread float out[8]
) {
    uint64_t sm8 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k);
    uint e2 = (uint)*(device const ushort*)(stripe_base + ZIP10_EXP2_OFF + (uint64_t)lr * 1024ull + (k >> 2));

    uint m1 = (e2 & (e2 >> 1)) & 0x5555u;
    uint c1 = popcount(m1);
    uint l_sec = sec_cur + simd_prefix_exclusive_sum(c1);
    sec_cur = simd_broadcast(l_sec + c1, 31);

    uint sec_bits = (c1 != 0u) ? zip10_load_bits24(sec_ptr, l_sec) : 0u;
    uint sec_saved = sec_bits;
    uint c2 = 0u;
    if (c1 != 0u) {
        uint tmp = sec_bits;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            if (i < c1) {
                c2 += ((tmp & 3u) == 3u) ? 1u : 0u;
                tmp >>= 2;
            }
        }
    }
    uint l_ter = ter_cur + simd_prefix_exclusive_sum(c2);
    ter_cur = simd_broadcast(l_ter + c2, 31);

    uint ter_bits = (c2 != 0u) ? zip10_load_bits24(ter_ptr, l_ter) : 0u;
    uint ter_saved = ter_bits;
    uint c3 = 0u;
    if (c2 != 0u) {
        uint tmp = ter_bits;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            if (i < c2) {
                c3 += ((tmp & 3u) == 3u) ? 1u : 0u;
                tmp >>= 2;
            }
        }
    }
    uint l_esc = esc_cur + simd_prefix_exclusive_sum(c3);
    esc_cur = simd_broadcast(l_esc + c3, 31);

    uint e_idx = l_esc;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
        uint p = (e2 >> (j * 2u)) & 3u;
        uint exp_val;
        if (p != 3u) {
            exp_val = lut[p];
        } else {
            uint sc = sec_saved & 3u;
            sec_saved >>= 2;
            if (sc != 3u) {
                exp_val = lut[3u + sc];
            } else {
                uint tc = ter_saved & 3u;
                ter_saved >>= 2;
                if (tc != 3u) {
                    exp_val = lut[6u + tc];
                } else {
                    exp_val = (uint)esc_ptr[e_idx++];
                }
            }
        }
        uint s_m = (uint)((sm8 >> (j * 8u)) & 0xFFu);
        uint bits = ((s_m & 0x80u) << 8) | (exp_val << 7) | (s_m & 0x7Fu);
        out[j] = (float)as_type<bfloat>((ushort)bits);
    }
}

static inline void unpack_zip10_x16_bf16_tg(
    device const uchar* stripe_base,
    uint lr,
    uint k_col,
    uint w_h,
    thread const uint lut[9],
    device const uchar* sec_ptr,
    device const uchar* ter_ptr,
    device const uchar* esc_ptr,
    thread uint& sec_cur,
    thread uint& ter_cur,
    thread uint& esc_cur,
    threadgroup bfloat* dst
) {
    uint64_t sm8_0 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k_col);
    uint64_t sm8_1 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k_col + 8u);
    uint32_t e2 = *(device const uint32_t*)(stripe_base + ZIP10_EXP2_OFF + (uint64_t)lr * 1024ull + (k_col >> 2));

    uint m1 = (e2 & (e2 >> 1)) & 0x55555555u;
    uint c1 = popcount(m1);
    uint peer_c1 = simd_shuffle_xor(c1, 1);
    uint s_idx = sec_cur + (w_h == 1u ? peer_c1 : 0u);
    sec_cur += c1 + peer_c1;

    uint c2 = 0u;
    for (uint i = 0u; i < c1; ++i) {
        if (zip10_read_2bit(sec_ptr, s_idx + i) == 3u) c2 += 1u;
    }
    uint peer_c2 = simd_shuffle_xor(c2, 1);
    uint t_idx = ter_cur + (w_h == 1u ? peer_c2 : 0u);
    ter_cur += c2 + peer_c2;

    uint c3 = 0u;
    for (uint i = 0u; i < c2; ++i) {
        if (zip10_read_2bit(ter_ptr, t_idx + i) == 3u) c3 += 1u;
    }
    uint peer_c3 = simd_shuffle_xor(c3, 1);
    uint e_idx = esc_cur + (w_h == 1u ? peer_c3 : 0u);
    esc_cur += c3 + peer_c3;

    uint sc_i = s_idx;
    uint tc_i = t_idx;
    uint ec_i = e_idx;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
        uint p = (e2 >> (j * 2u)) & 3u;
        uint exp_val;
        if (p != 3u) {
            exp_val = lut[p];
        } else {
            uint sc = zip10_read_2bit(sec_ptr, sc_i++);
            if (sc != 3u) {
                exp_val = lut[3u + sc];
            } else {
                uint tc = zip10_read_2bit(ter_ptr, tc_i++);
                if (tc != 3u) {
                    exp_val = lut[6u + tc];
                } else {
                    exp_val = (uint)esc_ptr[ec_i++];
                }
            }
        }
        uint s_m = (j < 8u)
            ? (uint)((sm8_0 >> (j * 8u)) & 0xFFu)
            : (uint)((sm8_1 >> ((j - 8u) * 8u)) & 0xFFu);
        uint bits = ((s_m & 0x80u) << 8) | (exp_val << 7) | (s_m & 0x7Fu);
        dst[j] = as_type<bfloat>((ushort)bits);
    }
}

// 8a. moe_ep_gate_up_swiglu_zip10 (B=1 / ungrouped B<=16)
kernel void moe_ep_gate_up_swiglu_zip10(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* mid                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint e = inds[route];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint tok = route / p.top_k;
    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP10_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP10_STRIPE_BYTES;
    device const uint32_t* g_meta = (device const uint32_t*)(g_stripe + ZIP10_META_OFF);
    device const uint32_t* u_meta = (device const uint32_t*)(u_stripe + ZIP10_META_OFF);

    uint g_lut[9], u_lut[9];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 9u; ++i) {
        g_lut[i] = g_meta[ZIP10_META_LUT_BASE + i];
        u_lut[i] = u_meta[ZIP10_META_LUT_BASE + i];
    }
    device const uchar* g_sec_p = g_stripe + ZIP10_POOL_OFF;
    device const uchar* g_ter_p = g_sec_p + g_meta[ZIP10_META_TER_BOFF];
    device const uchar* g_esc_p = g_sec_p + g_meta[ZIP10_META_ESC_BOFF];
    device const uchar* u_sec_p = u_stripe + ZIP10_POOL_OFF;
    device const uchar* u_ter_p = u_sec_p + u_meta[ZIP10_META_TER_BOFF];
    device const uchar* u_esc_p = u_sec_p + u_meta[ZIP10_META_ESC_BOFF];

    uint g_sec_c = g_meta[ZIP10_META_SEC_BASE + lr];
    uint g_ter_c = g_meta[ZIP10_META_TER_BASE + lr];
    uint g_esc_c = g_meta[ZIP10_META_ESC_BASE + lr];
    uint u_sec_c = u_meta[ZIP10_META_SEC_BASE + lr];
    uint u_ter_c = u_meta[ZIP10_META_TER_BASE + lr];
    uint u_esc_c = u_meta[ZIP10_META_ESC_BASE + lr];

    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
        uint k = k_base + lane * 8u;
        float xv[8], gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
        unpack_zip10_x8_f32(g_stripe, lr, k, g_lut, g_sec_p, g_ter_p, g_esc_p, g_sec_c, g_ter_c, g_esc_c, gwv);
        unpack_zip10_x8_f32(u_stripe, lr, k, u_lut, u_sec_p, u_ter_p, u_esc_p, u_sec_c, u_ter_c, u_esc_c, uwv);
        g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
               + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
        u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
               + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
    }
    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// 8b. moe_ep_down_zip10 (B=1 / ungrouped B<=16)
kernel void moe_ep_down_zip10(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* out                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint e = inds[route];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP10_STRIPE_BYTES;
    device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP10_META_OFF);

    uint d_lut[9];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 9u; ++i) d_lut[i] = d_meta[ZIP10_META_LUT_BASE + i];
    device const uchar* d_sec_p = d_stripe + ZIP10_POOL_OFF;
    device const uchar* d_ter_p = d_sec_p + d_meta[ZIP10_META_TER_BOFF];
    device const uchar* d_esc_p = d_sec_p + d_meta[ZIP10_META_ESC_BOFF];

    uint d_sec_c = d_meta[ZIP10_META_SEC_BASE + lr];
    uint d_ter_c = d_meta[ZIP10_META_TER_BASE + lr];
    uint d_esc_c = d_meta[ZIP10_META_ESC_BASE + lr];

    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;
    float acc = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
        uint k = k_base + lane * 8u;
        float mv[8], dwv[8];
        unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
        unpack_zip10_x8_f32(d_stripe, lr, k, d_lut, d_sec_p, d_ter_p, d_esc_p, d_sec_c, d_ter_c, d_esc_c, dwv);
        acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
             + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// 8c. moe_ep_verify_gate_up_swiglu_zip10 (Grouped B=2..16 speculative verify)
kernel void moe_ep_verify_gate_up_swiglu_zip10(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* mid                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP10_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP10_STRIPE_BYTES;
    device const uint32_t* g_meta = (device const uint32_t*)(g_stripe + ZIP10_META_OFF);
    device const uint32_t* u_meta = (device const uint32_t*)(u_stripe + ZIP10_META_OFF);

    uint g_lut[9], u_lut[9];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 9u; ++i) {
        g_lut[i] = g_meta[ZIP10_META_LUT_BASE + i];
        u_lut[i] = u_meta[ZIP10_META_LUT_BASE + i];
    }
    device const uchar* g_sec_p = g_stripe + ZIP10_POOL_OFF;
    device const uchar* g_ter_p = g_sec_p + g_meta[ZIP10_META_TER_BOFF];
    device const uchar* g_esc_p = g_sec_p + g_meta[ZIP10_META_ESC_BOFF];
    device const uchar* u_sec_p = u_stripe + ZIP10_POOL_OFF;
    device const uchar* u_ter_p = u_sec_p + u_meta[ZIP10_META_TER_BOFF];
    device const uchar* u_esc_p = u_sec_p + u_meta[ZIP10_META_ESC_BOFF];

    uint g_sec0 = g_meta[ZIP10_META_SEC_BASE + lr];
    uint g_ter0 = g_meta[ZIP10_META_TER_BASE + lr];
    uint g_esc0 = g_meta[ZIP10_META_ESC_BASE + lr];
    uint u_sec0 = u_meta[ZIP10_META_SEC_BASE + lr];
    uint u_ter0 = u_meta[ZIP10_META_TER_BASE + lr];
    uint u_esc0 = u_meta[ZIP10_META_ESC_BASE + lr];

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        uint rts[8];
        uint toks[8];
        float g_acc[8];
        float u_acc[8];
        for (uint r = 0u; r < c_cnt; ++r) {
            uint rt = sorted_rts[start + s + r];
            rts[r] = rt;
            toks[r] = rt / p.top_k;
            g_acc[r] = 0.0f;
            u_acc[r] = 0.0f;
        }
        uint g_sec_c = g_sec0, g_ter_c = g_ter0, g_esc_c = g_esc0;
        uint u_sec_c = u_sec0, u_ter_c = u_ter0, u_esc_c = u_esc0;
        for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
            uint k = k_base + lane * 8u;
            float gwv[8], uwv[8];
            unpack_zip10_x8_f32(g_stripe, lr, k, g_lut, g_sec_p, g_ter_p, g_esc_p, g_sec_c, g_ter_c, g_esc_c, gwv);
            unpack_zip10_x8_f32(u_stripe, lr, k, u_lut, u_sec_p, u_ter_p, u_esc_p, u_sec_c, u_ter_c, u_esc_c, uwv);
            for (uint r = 0u; r < c_cnt; ++r) {
                float xv[8];
                unpack_bf16x8(*(device const ulong2*)(X + (uint64_t)toks[r] * (uint64_t)p.K + k), xv);
                g_acc[r] += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
                          + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
                u_acc[r] += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
                          + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
            }
        }
        for (uint r = 0u; r < c_cnt; ++r) {
            float g_val = simd_sum(g_acc[r]);
            float u_val = simd_sum(u_acc[r]);
            if (lane == 0u) {
                float g_bf = (float)(bfloat)g_val;
                float u_bf = (float)(bfloat)u_val;
                mid[(uint64_t)rts[r] * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
            }
        }
    }
}

// 8d. moe_ep_verify_down_zip10 (Grouped B=2..16 speculative verify)
kernel void moe_ep_verify_down_zip10(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP10_STRIPE_BYTES;
    device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP10_META_OFF);

    uint d_lut[9];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 9u; ++i) d_lut[i] = d_meta[ZIP10_META_LUT_BASE + i];
    device const uchar* d_sec_p = d_stripe + ZIP10_POOL_OFF;
    device const uchar* d_ter_p = d_sec_p + d_meta[ZIP10_META_TER_BOFF];
    device const uchar* d_esc_p = d_sec_p + d_meta[ZIP10_META_ESC_BOFF];

    uint d_sec0 = d_meta[ZIP10_META_SEC_BASE + lr];
    uint d_ter0 = d_meta[ZIP10_META_TER_BASE + lr];
    uint d_esc0 = d_meta[ZIP10_META_ESC_BASE + lr];

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        uint rts[8];
        float acc[8];
        for (uint r = 0u; r < c_cnt; ++r) {
            rts[r] = sorted_rts[start + s + r];
            acc[r] = 0.0f;
        }
        uint d_sec_c = d_sec0, d_ter_c = d_ter0, d_esc_c = d_esc0;
        for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
            uint k = k_base + lane * 8u;
            float dwv[8];
            unpack_zip10_x8_f32(d_stripe, lr, k, d_lut, d_sec_p, d_ter_p, d_esc_p, d_sec_c, d_ter_c, d_esc_c, dwv);
            for (uint r = 0u; r < c_cnt; ++r) {
                float mv[8];
                unpack_bf16x8(*(device const ulong2*)(mid + (uint64_t)rts[r] * (uint64_t)p.K + k), mv);
                acc[r] += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
                        + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
            }
        }
        for (uint r = 0u; r < c_cnt; ++r) {
            float sum = simd_sum(acc[r]);
            if (lane == 0u) {
                out[(uint64_t)rts[r] * (uint64_t)p.N + row] = (bfloat)sum;
            }
        }
    }
}

// 8e. moe_ep_prefill_gate_up_swiglu_zip10 (NAX Tiled MoE Prefill B>16)
kernel void moe_ep_prefill_gate_up_swiglu_zip10(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP10_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP10_STRIPE_BYTES;
    device const uint32_t* g_meta = (device const uint32_t*)(g_stripe + ZIP10_META_OFF);
    device const uint32_t* u_meta = (device const uint32_t*)(u_stripe + ZIP10_META_OFF);

    uint g_lut[9], u_lut[9];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 9u; ++i) {
        g_lut[i] = g_meta[ZIP10_META_LUT_BASE + i];
        u_lut[i] = u_meta[ZIP10_META_LUT_BASE + i];
    }
    device const uchar* g_sec_p = g_stripe + ZIP10_POOL_OFF;
    device const uchar* g_ter_p = g_sec_p + g_meta[ZIP10_META_TER_BOFF];
    device const uchar* g_esc_p = g_sec_p + g_meta[ZIP10_META_ESC_BOFF];
    device const uchar* u_sec_p = u_stripe + ZIP10_POOL_OFF;
    device const uchar* u_ter_p = u_sec_p + u_meta[ZIP10_META_TER_BOFF];
    device const uchar* u_esc_p = u_sec_p + u_meta[ZIP10_META_ESC_BOFF];

    uint g_sec0 = g_meta[ZIP10_META_SEC_BASE + lr];
    uint g_ter0 = g_meta[ZIP10_META_TER_BASE + lr];
    uint g_esc0 = g_meta[ZIP10_META_ESC_BASE + lr];
    uint u_sec0 = u_meta[ZIP10_META_SEC_BASE + lr];
    uint u_ter0 = u_meta[ZIP10_META_TER_BASE + lr];
    uint u_esc0 = u_meta[ZIP10_META_ESC_BASE + lr];

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint g_sec_c = g_sec0, g_ter_c = g_ter0, g_esc_c = g_esc0;
        uint u_sec_c = u_sec0, u_ter_c = u_ter0, u_esc_c = u_esc0;

        uint tok_r = (a_r < cnt) ? (sm_rts[a_r] / p.top_k) : 0u;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? X[(uint64_t)tok_r * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            unpack_zip10_x16_bf16_tg(g_stripe, lr, k_col, w_h, g_lut, g_sec_p, g_ter_p, g_esc_p, g_sec_c, g_ter_c, g_esc_c, &smG[w_r][w_h << 4]);
            unpack_zip10_x16_bf16_tg(u_stripe, lr, k_col, w_h, u_lut, u_sec_p, u_ter_p, u_esc_p, u_sec_c, u_ter_c, u_esc_c, &smU[w_r][w_h << 4]);
            if (!valid_w_row) {
                for (uint j = 0u; j < 16u; ++j) {
                    smG[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                    smU[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 8f. moe_ep_prefill_down_zip10 (NAX Tiled MoE Prefill B>16)
kernel void moe_ep_prefill_down_zip10(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smW[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP10_STRIPE_BYTES;
    device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP10_META_OFF);

    uint d_lut[9];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 9u; ++i) d_lut[i] = d_meta[ZIP10_META_LUT_BASE + i];
    device const uchar* d_sec_p = d_stripe + ZIP10_POOL_OFF;
    device const uchar* d_ter_p = d_sec_p + d_meta[ZIP10_META_TER_BOFF];
    device const uchar* d_esc_p = d_sec_p + d_meta[ZIP10_META_ESC_BOFF];

    uint d_sec0 = d_meta[ZIP10_META_SEC_BASE + lr];
    uint d_ter0 = d_meta[ZIP10_META_TER_BASE + lr];
    uint d_esc0 = d_meta[ZIP10_META_ESC_BASE + lr];

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint d_sec_c = d_sec0, d_ter_c = d_ter0, d_esc_c = d_esc0;
        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(mid + (uint64_t)rt_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? mid[(uint64_t)rt_r * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            unpack_zip10_x16_bf16_tg(d_stripe, lr, k_col, w_h, d_lut, d_sec_p, d_ter_p, d_esc_p, d_sec_c, d_ter_c, d_esc_c, &smW[w_r][w_h << 4]);
            if (!valid_w_row) {
                for (uint j = 0u; j < 16u; ++j) smW[w_r][(w_h << 4) + j] = (bfloat)0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 9. Move-37 v3: Bit-Exact Lossless BF16-Zip11 MoE Kernels (Planar 3-bit + 1B Esc)
//    67.875 MiB/expert (1.414x lossless!), ZERO register spill, 1 prefix sum,
//    83% zero-escape branchless fast path, 100.000% bit-exact BF16!
// ============================================================================

constant uint64_t ZIP11_STRIPE_BYTES = 12058624ull;
constant uint64_t ZIP11_EXP3_OFF     = 8388608ull;
constant uint64_t ZIP11_META_OFF     = 11534336ull;
constant uint64_t ZIP11_ESC_OFF      = 11550720ull;

static inline void unpack_zip11_x8_f32(
    device const uchar* stripe_base,
    uint lr,
    uint k,
    uint base_exp,
    device const uchar* esc_ptr,
    thread uint& esc_cur,
    thread float out[8]
) {
    uint64_t sm8 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k);
    uint step = k >> 8;
    uint sub = (k >> 3) & 31u;
    device const uchar* sp = stripe_base + ZIP11_EXP3_OFF + (uint64_t)(lr * 16u + step) * 96ull;
    uint pb0 = (uint)sp[sub];
    uint pb1 = (uint)sp[32u + sub];
    uint pb2 = (uint)sp[64u + sub];

    uint esc8 = pb0 & pb1 & pb2;
    uint c = popcount(esc8);
    uint l_esc = esc_cur + simd_prefix_exclusive_sum(c);
    esc_cur = simd_broadcast(l_esc + c, 31);

    uint sm_lo = (uint)sm8;
    uint sm_hi = (uint)(sm8 >> 32);
    uint p1 = pb1 << 1;
    uint p2 = pb2 << 2;

    if (esc8 == 0u) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint code = (pb0 & 1u) | (p1 & 2u) | (p2 & 4u);
            pb0 >>= 1; p1 >>= 1; p2 >>= 1;
            uint s_m = sm_lo & 0xFFu; sm_lo >>= 8;
            uint bits = ((s_m & 0x80u) << 8) | ((base_exp + code) << 7) | (s_m & 0x7Fu);
            out[j] = (float)as_type<bfloat>((ushort)bits);
        }
        #pragma clang loop unroll(full)
        for (uint j = 4u; j < 8u; ++j) {
            uint code = (pb0 & 1u) | (p1 & 2u) | (p2 & 4u);
            pb0 >>= 1; p1 >>= 1; p2 >>= 1;
            uint s_m = sm_hi & 0xFFu; sm_hi >>= 8;
            uint bits = ((s_m & 0x80u) << 8) | ((base_exp + code) << 7) | (s_m & 0x7Fu);
            out[j] = (float)as_type<bfloat>((ushort)bits);
        }
    } else {
        uint e_idx = l_esc;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint code = (pb0 & 1u) | (p1 & 2u) | (p2 & 4u);
            pb0 >>= 1; p1 >>= 1; p2 >>= 1;
            uint exp_val = (code == 7u) ? (uint)esc_ptr[e_idx++] : (base_exp + code);
            uint s_m = sm_lo & 0xFFu; sm_lo >>= 8;
            uint bits = ((s_m & 0x80u) << 8) | (exp_val << 7) | (s_m & 0x7Fu);
            out[j] = (float)as_type<bfloat>((ushort)bits);
        }
        #pragma clang loop unroll(full)
        for (uint j = 4u; j < 8u; ++j) {
            uint code = (pb0 & 1u) | (p1 & 2u) | (p2 & 4u);
            pb0 >>= 1; p1 >>= 1; p2 >>= 1;
            uint exp_val = (code == 7u) ? (uint)esc_ptr[e_idx++] : (base_exp + code);
            uint s_m = sm_hi & 0xFFu; sm_hi >>= 8;
            uint bits = ((s_m & 0x80u) << 8) | (exp_val << 7) | (s_m & 0x7Fu);
            out[j] = (float)as_type<bfloat>((ushort)bits);
        }
    }
}

static inline void unpack_zip11_x16_bf16_tg(
    device const uchar* stripe_base,
    uint lr,
    uint k_col,
    uint w_h,
    uint base_exp,
    device const uchar* esc_ptr,
    thread uint& esc_cur,
    threadgroup bfloat* dst
) {
    uint64_t sm8_0 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k_col);
    uint64_t sm8_1 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k_col + 8u);
    uint step = k_col >> 8;
    uint sub = (k_col >> 3) & 31u;
    device const uchar* sp = stripe_base + ZIP11_EXP3_OFF + (uint64_t)(lr * 16u + step) * 96ull;
    uint pb0 = (uint)*(device const ushort*)(sp + sub);
    uint pb1 = (uint)*(device const ushort*)(sp + 32u + sub);
    uint pb2 = (uint)*(device const ushort*)(sp + 64u + sub);

    uint esc16 = pb0 & pb1 & pb2;
    uint c = popcount(esc16);
    uint peer_c = simd_shuffle_xor(c, 1);
    uint e_idx = esc_cur + (w_h == 1u ? peer_c : 0u);
    esc_cur += c + peer_c;

    uint p1 = pb1 << 1;
    uint p2 = pb2 << 2;
    if (esc16 == 0u) {
        uint base_sh = base_exp << 7;
        ushort4 b0, b1, b2, b3;
        uint sm_a = (uint)sm8_0;
        uint sm_b = (uint)(sm8_0 >> 32);
        uint sm_c = (uint)sm8_1;
        uint sm_d = (uint)(sm8_1 >> 32);
        #define Z11_DEC(smv, sh) ((ushort)((((smv >> sh) & 0x80u) << 8) | (base_sh + (((pb0 & 1u) | (p1 & 2u) | (p2 & 4u)) << 7)) | ((smv >> sh) & 0x7Fu))); pb0 >>= 1; p1 >>= 1; p2 >>= 1
        b0.x = Z11_DEC(sm_a, 0u);  b0.y = Z11_DEC(sm_a, 8u);  b0.z = Z11_DEC(sm_a, 16u); b0.w = Z11_DEC(sm_a, 24u);
        b1.x = Z11_DEC(sm_b, 0u);  b1.y = Z11_DEC(sm_b, 8u);  b1.z = Z11_DEC(sm_b, 16u); b1.w = Z11_DEC(sm_b, 24u);
        b2.x = Z11_DEC(sm_c, 0u);  b2.y = Z11_DEC(sm_c, 8u);  b2.z = Z11_DEC(sm_c, 16u); b2.w = Z11_DEC(sm_c, 24u);
        b3.x = Z11_DEC(sm_d, 0u);  b3.y = Z11_DEC(sm_d, 8u);  b3.z = Z11_DEC(sm_d, 16u); b3.w = Z11_DEC(sm_d, 24u);
        #undef Z11_DEC
        *(threadgroup ulong2*)(dst)       = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
        *(threadgroup ulong2*)(dst + 8u)  = ulong2(as_type<ulong>(b2), as_type<ulong>(b3));
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            uint code = (pb0 & 1u) | (p1 & 2u) | (p2 & 4u);
            pb0 >>= 1; p1 >>= 1; p2 >>= 1;
            uint exp_val = (code == 7u) ? (uint)esc_ptr[e_idx++] : (base_exp + code);
            uint s_m = (j < 8u)
                ? (uint)((sm8_0 >> (j * 8u)) & 0xFFu)
                : (uint)((sm8_1 >> ((j - 8u) * 8u)) & 0xFFu);
            uint bits = ((s_m & 0x80u) << 8) | (exp_val << 7) | (s_m & 0x7Fu);
            dst[j] = as_type<bfloat>((ushort)bits);
        }
    }
}

// 9a. moe_ep_gate_up_swiglu_zip11
kernel void moe_ep_gate_up_swiglu_zip11(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* mid                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint e = inds[route];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    uint tok = route / p.top_k;
    if ((gu_addr & 1ull) != 0ull) {
        device const bfloat* gate_base = (device const bfloat*)(gu_addr & ~1ull);
        device const bfloat* up_base = gate_base + (uint64_t)p.N * (uint64_t)p.K;
        uint64_t row_off = (uint64_t)row * (uint64_t)p.K;
        device const bfloat* gw = gate_base + row_off;
        device const bfloat* uw = up_base + row_off;
        device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            float xv[8], gwv[8], uwv[8];
            unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
            unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
            unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);
            g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
                   + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
            u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
                   + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
        }
        float g_val = simd_sum(g_acc), u_val = simd_sum(u_acc);
        if (lane == 0u) {
            mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32((float)(bfloat)g_val) * (float)(bfloat)u_val);
        }
        return;
    }
    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP11_STRIPE_BYTES;
    device const uint32_t* g_meta = (device const uint32_t*)(g_stripe + ZIP11_META_OFF);
    device const uint32_t* u_meta = (device const uint32_t*)(u_stripe + ZIP11_META_OFF);
    uint g_base = g_meta[2049];
    uint u_base = u_meta[2049];
    uint g_esc_c = g_meta[lr];
    uint u_esc_c = u_meta[lr];
    device const uchar* g_esc_p = g_stripe + ZIP11_ESC_OFF;
    device const uchar* u_esc_p = u_stripe + ZIP11_ESC_OFF;

    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
        uint k = k_base + lane * 8u;
        float xv[8], gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(x_tok + k), xv);
        unpack_zip11_x8_f32(g_stripe, lr, k, g_base, g_esc_p, g_esc_c, gwv);
        unpack_zip11_x8_f32(u_stripe, lr, k, u_base, u_esc_p, u_esc_c, uwv);
        g_acc += fma(gwv[0], xv[0], fma(gwv[1], xv[1], fma(gwv[2], xv[2], gwv[3] * xv[3])))
               + fma(gwv[4], xv[4], fma(gwv[5], xv[5], fma(gwv[6], xv[6], gwv[7] * xv[7])));
        u_acc += fma(uwv[0], xv[0], fma(uwv[1], xv[1], fma(uwv[2], xv[2], uwv[3] * xv[3])))
               + fma(uwv[4], xv[4], fma(uwv[5], xv[5], fma(uwv[6], xv[6], uwv[7] * xv[7])));
    }
    float g_val = simd_sum(g_acc);
    float u_val = simd_sum(u_acc);
    if (lane == 0u) {
        float g_bf = (float)(bfloat)g_val;
        float u_bf = (float)(bfloat)u_val;
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
    }
}

// 9b. moe_ep_down_zip11
kernel void moe_ep_down_zip11(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* inds            [[buffer(1)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(2)]],
    device bfloat* out                     [[buffer(3)]],
    constant MoeParams& p                  [[buffer(4)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint e = inds[route];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    if ((dn_addr & 1ull) != 0ull) {
        device const bfloat* dw = (device const bfloat*)(dn_addr & ~1ull) + (uint64_t)row * (uint64_t)p.K;
        device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;
        float acc = 0.0f;
        for (uint k = lane * 8u; k < p.K; k += 256u) {
            float mv[8], dwv[8];
            unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
            unpack_bf16x8(*(device const ulong2*)(dw + k), dwv);
            acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
                 + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
        }
        float sum = simd_sum(acc);
        if (lane == 0u) out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
        return;
    }

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP11_META_OFF);
    uint d_base = d_meta[2049];
    uint d_esc_c = d_meta[lr];
    device const uchar* d_esc_p = d_stripe + ZIP11_ESC_OFF;

    device const bfloat* m_row = mid + (uint64_t)route * (uint64_t)p.K;
    float acc = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
        uint k = k_base + lane * 8u;
        float mv[8], dwv[8];
        unpack_bf16x8(*(device const ulong2*)(m_row + k), mv);
        unpack_zip11_x8_f32(d_stripe, lr, k, d_base, d_esc_p, d_esc_c, dwv);
        acc += fma(dwv[0], mv[0], fma(dwv[1], mv[1], fma(dwv[2], mv[2], dwv[3] * mv[3])))
             + fma(dwv[4], mv[4], fma(dwv[5], mv[5], fma(dwv[6], mv[6], dwv[7] * mv[7])));
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        out[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)sum;
    }
}

// Zero-spill register-promoted templates for Zip11 verify
template <uint CN>
static inline void verify_gu_zip11_impl(
    device const bfloat* X,
    device const uint32_t* sorted_rts,
    device bfloat* mid,
    device const uchar* g_stripe,
    device const uchar* u_stripe,
    uint lr, uint row, uint start_s, uint N, uint K, uint top_k,
    uint g_base, device const uchar* g_esc_p, uint g_esc0,
    uint u_base, device const uchar* u_esc_p, uint u_esc0,
    uint lane
) {
    uint rts[CN];
    uint toks[CN];
    float g_acc[CN];
    float u_acc[CN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        uint rt = sorted_rts[start_s + r];
        rts[r] = rt;
        toks[r] = rt / top_k;
        g_acc[r] = 0.0f;
        u_acc[r] = 0.0f;
    }
    uint g_esc_c = g_esc0;
    uint u_esc_c = u_esc0;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane * 8u;
        float gwv[8], uwv[8];
        unpack_zip11_x8_f32(g_stripe, lr, k, g_base, g_esc_p, g_esc_c, gwv);
        unpack_zip11_x8_f32(u_stripe, lr, k, u_base, u_esc_p, u_esc_c, uwv);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < CN; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[r] * (uint64_t)K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            g_acc[r] += fma(gwv[0], x0.x, fma(gwv[1], x0.y, fma(gwv[2], x0.z, gwv[3] * x0.w)))
                      + fma(gwv[4], x1.x, fma(gwv[5], x1.y, fma(gwv[6], x1.z, gwv[7] * x1.w)));
            u_acc[r] += fma(uwv[0], x0.x, fma(uwv[1], x0.y, fma(uwv[2], x0.z, uwv[3] * x0.w)))
                      + fma(uwv[4], x1.x, fma(uwv[5], x1.y, fma(uwv[6], x1.z, uwv[7] * x1.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        float g_val = simd_sum(g_acc[r]);
        float u_val = simd_sum(u_acc[r]);
        if (lane == 0u) {
            float g_bf = (float)(bfloat)g_val;
            float u_bf = (float)(bfloat)u_val;
            mid[(uint64_t)rts[r] * (uint64_t)N + row] = (bfloat)(silu_f32(g_bf) * u_bf);
        }
    }
}

template <uint CN>
static inline void verify_dn_zip11_impl(
    device const bfloat* mid,
    device const uint32_t* sorted_rts,
    device bfloat* out,
    device const uchar* d_stripe,
    uint lr, uint row, uint start_s, uint N, uint K,
    uint d_base, device const uchar* d_esc_p, uint d_esc0,
    uint lane
) {
    uint rts[CN];
    float acc[CN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        rts[r] = sorted_rts[start_s + r];
        acc[r] = 0.0f;
    }
    uint d_esc_c = d_esc0;
    for (uint k_base = 0u; k_base < K; k_base += 256u) {
        uint k = k_base + lane * 8u;
        float dwv[8];
        unpack_zip11_x8_f32(d_stripe, lr, k, d_base, d_esc_p, d_esc_c, dwv);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < CN; ++r) {
            ulong2 mr = *(device const ulong2*)(mid + (uint64_t)rts[r] * (uint64_t)K + k);
            float4 m0 = float4(as_type<bfloat4>(mr.x));
            float4 m1 = float4(as_type<bfloat4>(mr.y));
            acc[r] += fma(dwv[0], m0.x, fma(dwv[1], m0.y, fma(dwv[2], m0.z, dwv[3] * m0.w)))
                    + fma(dwv[4], m1.x, fma(dwv[5], m1.y, fma(dwv[6], m1.z, dwv[7] * m1.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            out[(uint64_t)rts[r] * (uint64_t)N + row] = (bfloat)sum;
        }
    }
}

template <uint CN>
static inline void verify_gu_raw_impl(
    device const bfloat* X,
    device const uint32_t* sorted_rts,
    device bfloat* mid,
    device const bfloat* gw,
    device const bfloat* uw,
    uint row, uint start_s, uint N, uint K, uint top_k, uint lane
) {
    uint rts[CN], toks[CN];
    float g_acc[CN], u_acc[CN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        uint rt = sorted_rts[start_s + r];
        rts[r] = rt; toks[r] = rt / top_k; g_acc[r] = 0.0f; u_acc[r] = 0.0f;
    }
    for (uint k = lane * 8u; k < K; k += 256u) {
        float gwv[8], uwv[8];
        unpack_bf16x8(*(device const ulong2*)(gw + k), gwv);
        unpack_bf16x8(*(device const ulong2*)(uw + k), uwv);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < CN; ++r) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)toks[r] * (uint64_t)K + k);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            g_acc[r] += fma(gwv[0], x0.x, fma(gwv[1], x0.y, fma(gwv[2], x0.z, gwv[3] * x0.w)))
                      + fma(gwv[4], x1.x, fma(gwv[5], x1.y, fma(gwv[6], x1.z, gwv[7] * x1.w)));
            u_acc[r] += fma(uwv[0], x0.x, fma(uwv[1], x0.y, fma(uwv[2], x0.z, uwv[3] * x0.w)))
                      + fma(uwv[4], x1.x, fma(uwv[5], x1.y, fma(uwv[6], x1.z, uwv[7] * x1.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        float g_val = simd_sum(g_acc[r]), u_val = simd_sum(u_acc[r]);
        if (lane == 0u) mid[(uint64_t)rts[r] * (uint64_t)N + row] = (bfloat)(silu_f32((float)(bfloat)g_val) * (float)(bfloat)u_val);
    }
}

template <uint CN>
static inline void verify_dn_raw_impl(
    device const bfloat* mid,
    device const uint32_t* sorted_rts,
    device bfloat* out,
    device const bfloat* dw,
    uint row, uint start_s, uint N, uint K, uint lane
) {
    uint rts[CN];
    float acc[CN];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) { rts[r] = sorted_rts[start_s + r]; acc[r] = 0.0f; }
    for (uint k = lane * 8u; k < K; k += 256u) {
        float dwv[8];
        unpack_bf16x8(*(device const ulong2*)(dw + k), dwv);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < CN; ++r) {
            ulong2 mr = *(device const ulong2*)(mid + (uint64_t)rts[r] * (uint64_t)K + k);
            float4 m0 = float4(as_type<bfloat4>(mr.x));
            float4 m1 = float4(as_type<bfloat4>(mr.y));
            acc[r] += fma(dwv[0], m0.x, fma(dwv[1], m0.y, fma(dwv[2], m0.z, dwv[3] * m0.w)))
                    + fma(dwv[4], m1.x, fma(dwv[5], m1.y, fma(dwv[6], m1.z, dwv[7] * m1.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < CN; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) out[(uint64_t)rts[r] * (uint64_t)N + row] = (bfloat)sum;
    }
}

// 9c. moe_ep_verify_gate_up_swiglu_zip11 (Grouped B=2..16 speculative verify)
kernel void moe_ep_verify_gate_up_swiglu_zip11(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* mid                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    if ((gu_addr & 1ull) != 0ull) {
        device const bfloat* gate_base = (device const bfloat*)(gu_addr & ~1ull);
        device const bfloat* gw = gate_base + (uint64_t)row * (uint64_t)p.K;
        device const bfloat* uw = gate_base + (uint64_t)(p.N + row) * (uint64_t)p.K;
        for (uint s = 0u; s < total_cnt; s += 8u) {
            uint c_cnt = min(8u, total_cnt - s);
            uint ss = start + s;
            switch (c_cnt) {
                case 1u: verify_gu_raw_impl<1u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                case 2u: verify_gu_raw_impl<2u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                case 3u: verify_gu_raw_impl<3u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                case 4u: verify_gu_raw_impl<4u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                case 5u: verify_gu_raw_impl<5u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                case 6u: verify_gu_raw_impl<6u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                case 7u: verify_gu_raw_impl<7u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
                default: verify_gu_raw_impl<8u>(X, sorted_rts, mid, gw, uw, row, ss, p.N, p.K, p.top_k, lane); break;
            }
        }
        return;
    }

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* g_stripe = (device const uchar*)gu_addr + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)gu_addr + (uint64_t)(stripe + 2u) * ZIP11_STRIPE_BYTES;
    device const uint32_t* g_meta = (device const uint32_t*)(g_stripe + ZIP11_META_OFF);
    device const uint32_t* u_meta = (device const uint32_t*)(u_stripe + ZIP11_META_OFF);
    uint g_base = g_meta[2049];
    uint u_base = u_meta[2049];
    uint g_esc0 = g_meta[lr];
    uint u_esc0 = u_meta[lr];
    device const uchar* g_esc_p = g_stripe + ZIP11_ESC_OFF;
    device const uchar* u_esc_p = u_stripe + ZIP11_ESC_OFF;

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        uint ss = start + s;
        switch (c_cnt) {
            case 1u: verify_gu_zip11_impl<1u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            case 2u: verify_gu_zip11_impl<2u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            case 3u: verify_gu_zip11_impl<3u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            case 4u: verify_gu_zip11_impl<4u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            case 5u: verify_gu_zip11_impl<5u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            case 6u: verify_gu_zip11_impl<6u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            case 7u: verify_gu_zip11_impl<7u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
            default: verify_gu_zip11_impl<8u>(X, sorted_rts, mid, g_stripe, u_stripe, lr, row, ss, p.N, p.K, p.top_k, g_base, g_esc_p, g_esc0, u_base, u_esc_p, u_esc0, lane); break;
        }
    }
}

// 9d. moe_ep_verify_down_zip11 (Grouped B=2..16 speculative verify)
kernel void moe_ep_verify_down_zip11(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const uint32_t* active_experts  [[buffer(3)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(4)]],
    device bfloat* out                     [[buffer(5)]],
    constant MoeVerifyParams& p            [[buffer(6)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint sg                                [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    if (tgid.y >= p.num_active) return;
    uint e = active_experts[tgid.y];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;

    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint total_cnt = end - start;
    if (total_cnt == 0u) return;

    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid.x, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;

    if ((dn_addr & 1ull) != 0ull) {
        device const bfloat* dw = (device const bfloat*)(dn_addr & ~1ull) + (uint64_t)row * (uint64_t)p.K;
        for (uint s = 0u; s < total_cnt; s += 8u) {
            uint c_cnt = min(8u, total_cnt - s);
            uint ss = start + s;
            switch (c_cnt) {
                case 1u: verify_dn_raw_impl<1u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                case 2u: verify_dn_raw_impl<2u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                case 3u: verify_dn_raw_impl<3u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                case 4u: verify_dn_raw_impl<4u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                case 5u: verify_dn_raw_impl<5u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                case 6u: verify_dn_raw_impl<6u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                case 7u: verify_dn_raw_impl<7u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
                default: verify_dn_raw_impl<8u>(mid, sorted_rts, out, dw, row, ss, p.N, p.K, lane); break;
            }
        }
        return;
    }

    uint stripe = row >> 11;
    uint lr = row & 2047u;
    device const uchar* d_stripe = (device const uchar*)dn_addr + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP11_META_OFF);
    uint d_base = d_meta[2049];
    uint d_esc0 = d_meta[lr];
    device const uchar* d_esc_p = d_stripe + ZIP11_ESC_OFF;

    for (uint s = 0u; s < total_cnt; s += 8u) {
        uint c_cnt = min(8u, total_cnt - s);
        uint ss = start + s;
        switch (c_cnt) {
            case 1u: verify_dn_zip11_impl<1u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            case 2u: verify_dn_zip11_impl<2u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            case 3u: verify_dn_zip11_impl<3u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            case 4u: verify_dn_zip11_impl<4u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            case 5u: verify_dn_zip11_impl<5u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            case 6u: verify_dn_zip11_impl<6u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            case 7u: verify_dn_zip11_impl<7u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
            default: verify_dn_zip11_impl<8u>(mid, sorted_rts, out, d_stripe, lr, row, ss, p.N, p.K, d_base, d_esc_p, d_esc0, lane); break;
        }
    }
}

// 9e. moe_ep_prefill_gate_up_swiglu_zip11 (NAX Tiled MoE Prefill B>16)
kernel void moe_ep_prefill_gate_up_swiglu_zip11(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    bool is_raw = (gu_addr & 1ull) != 0ull;
    uint64_t clean_gu = gu_addr & ~1ull;
    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;
    device const bfloat* raw_gate_w = (device const bfloat*)clean_gu;
    device const bfloat* raw_up_w = raw_gate_w + (uint64_t)p.N * (uint64_t)p.K;
    uint64_t raw_row_off = (uint64_t)safe_row * (uint64_t)p.K;
    device const uchar* g_stripe = (device const uchar*)clean_gu + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    device const uchar* u_stripe = (device const uchar*)clean_gu + (uint64_t)(stripe + 2u) * ZIP11_STRIPE_BYTES;
    uint g_base = 114u, u_base = 114u, g_esc0 = 0u, u_esc0 = 0u;
    if (!is_raw) {
        device const uint32_t* g_meta = (device const uint32_t*)(g_stripe + ZIP11_META_OFF);
        device const uint32_t* u_meta = (device const uint32_t*)(u_stripe + ZIP11_META_OFF);
        g_base = g_meta[2049]; u_base = u_meta[2049];
        g_esc0 = g_meta[lr]; u_esc0 = u_meta[lr];
    }
    device const uchar* g_esc_p = g_stripe + ZIP11_ESC_OFF;
    device const uchar* u_esc_p = u_stripe + ZIP11_ESC_OFF;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint g_esc_c = g_esc0;
        uint u_esc_c = u_esc0;
        uint tok_r = (a_r < cnt) ? (sm_rts[a_r] / p.top_k) : 0u;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? X[(uint64_t)tok_r * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            if (is_raw) {
                *(threadgroup ulong2*)&smG[w_r][w_h << 4]        = *(device const ulong2*)(raw_gate_w + raw_row_off + k_col);
                *(threadgroup ulong2*)&smG[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(raw_gate_w + raw_row_off + k_col + 8u);
                *(threadgroup ulong2*)&smU[w_r][w_h << 4]        = *(device const ulong2*)(raw_up_w   + raw_row_off + k_col);
                *(threadgroup ulong2*)&smU[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(raw_up_w   + raw_row_off + k_col + 8u);
            } else {
                unpack_zip11_x16_bf16_tg(g_stripe, lr, k_col, w_h, g_base, g_esc_p, g_esc_c, &smG[w_r][w_h << 4]);
                unpack_zip11_x16_bf16_tg(u_stripe, lr, k_col, w_h, u_base, u_esc_p, u_esc_c, &smU[w_r][w_h << 4]);
            }
            if (!valid_w_row) {
                for (uint j = 0u; j < 16u; ++j) {
                    smG[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                    smU[w_r][(w_h << 4) + j] = (bfloat)0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9f. moe_ep_prefill_down_zip11 (NAX Tiled MoE Prefill B>16)
kernel void moe_ep_prefill_down_zip11(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][32];
    threadgroup bfloat smW[64][32];
    threadgroup uint sm_rts[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    bool is_raw = (dn_addr & 1ull) != 0ull;
    uint64_t clean_dn = dn_addr & ~1ull;
    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;
    device const bfloat* raw_dn_w = (device const bfloat*)clean_dn;
    uint64_t raw_row_off = (uint64_t)safe_row * (uint64_t)p.K;
    device const uchar* d_stripe = (device const uchar*)clean_dn + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    uint d_base = 114u, d_esc0 = 0u;
    if (!is_raw) {
        device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP11_META_OFF);
        d_base = d_meta[2049];
        d_esc0 = d_meta[lr];
    }
    device const uchar* d_esc_p = d_stripe + ZIP11_ESC_OFF;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint d_esc_c = d_esc0;
        uint rt_r = (a_r < cnt) ? sm_rts[a_r] : 0u;
        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r][a_c] = *(device const ulong2*)(mid + (uint64_t)rt_r * (uint64_t)p.K + k + a_c);
            } else {
                for (uint j = 0u; j < 8u; ++j) {
                    smA[a_r][a_c + j] = (a_r < cnt && (k + a_c + j) < p.K) ? mid[(uint64_t)rt_r * (uint64_t)p.K + k + a_c + j] : (bfloat)0.0f;
                }
            }
            uint k_col = k + (w_h << 4);
            if (is_raw) {
                *(threadgroup ulong2*)&smW[w_r][w_h << 4]        = *(device const ulong2*)(raw_dn_w + raw_row_off + k_col);
                *(threadgroup ulong2*)&smW[w_r][(w_h << 4) + 8u] = *(device const ulong2*)(raw_dn_w + raw_row_off + k_col + 8u);
            } else {
                unpack_zip11_x16_bf16_tg(d_stripe, lr, k_col, w_h, d_base, d_esc_p, d_esc_c, &smW[w_r][w_h << 4]);
            }
            if (!valid_w_row) {
                for (uint j = 0u; j < 16u; ++j) smW[w_r][(w_h << 4) + j] = (bfloat)0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4-lane coalesced Zip11 unpack helper for BK=64 (4 adjacent SIMD lanes decode 64 elements of 1 row!)
static inline void unpack_zip11_x16_bf16_tg_q4(
    device const uchar* stripe_base,
    uint lr,
    uint k_col,
    uint w_q,
    uint lane,
    uint base_exp,
    device const uchar* esc_ptr,
    thread uint& esc_cur,
    threadgroup bfloat* dst
) {
    uint64_t sm8_0 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k_col);
    uint64_t sm8_1 = *(device const uint64_t*)(stripe_base + (uint64_t)lr * 4096ull + k_col + 8u);
    uint step = k_col >> 8;
    uint sub = (k_col >> 3) & 31u;
    device const uchar* sp = stripe_base + ZIP11_EXP3_OFF + (uint64_t)(lr * 16u + step) * 96ull;
    uint pb0 = (uint)*(device const ushort*)(sp + sub);
    uint pb1 = (uint)*(device const ushort*)(sp + 32u + sub);
    uint pb2 = (uint)*(device const ushort*)(sp + 64u + sub);

    uint esc16 = pb0 & pb1 & pb2;
    uint c = popcount(esc16);
    uint qbase = lane & ~3u;
    uint c0 = simd_shuffle(c, qbase + 0u);
    uint c1 = simd_shuffle(c, qbase + 1u);
    uint c2 = simd_shuffle(c, qbase + 2u);
    uint c3 = simd_shuffle(c, qbase + 3u);
    uint prefix = (w_q == 0u) ? 0u : (w_q == 1u) ? c0 : (w_q == 2u) ? (c0 + c1) : (c0 + c1 + c2);
    uint e_idx = esc_cur + prefix;
    esc_cur += (c0 + c1 + c2 + c3);

    uint p1 = pb1 << 1;
    uint p2 = pb2 << 2;
    if (esc16 == 0u) {
        uint base_sh = base_exp << 7;
        ushort4 b0, b1, b2, b3;
        uint sm_a = (uint)sm8_0;
        uint sm_b = (uint)(sm8_0 >> 32);
        uint sm_c = (uint)sm8_1;
        uint sm_d = (uint)(sm8_1 >> 32);
        #define Z11_DEC4(smv, sh) ((ushort)((((smv >> sh) & 0x80u) << 8) | (base_sh + (((pb0 & 1u) | (p1 & 2u) | (p2 & 4u)) << 7)) | ((smv >> sh) & 0x7Fu))); pb0 >>= 1; p1 >>= 1; p2 >>= 1
        b0.x = Z11_DEC4(sm_a, 0u);  b0.y = Z11_DEC4(sm_a, 8u);  b0.z = Z11_DEC4(sm_a, 16u); b0.w = Z11_DEC4(sm_a, 24u);
        b1.x = Z11_DEC4(sm_b, 0u);  b1.y = Z11_DEC4(sm_b, 8u);  b1.z = Z11_DEC4(sm_b, 16u); b1.w = Z11_DEC4(sm_b, 24u);
        b2.x = Z11_DEC4(sm_c, 0u);  b2.y = Z11_DEC4(sm_c, 8u);  b2.z = Z11_DEC4(sm_c, 16u); b2.w = Z11_DEC4(sm_c, 24u);
        b3.x = Z11_DEC4(sm_d, 0u);  b3.y = Z11_DEC4(sm_d, 8u);  b3.z = Z11_DEC4(sm_d, 16u); b3.w = Z11_DEC4(sm_d, 24u);
        #undef Z11_DEC4
        *(threadgroup ulong2*)(dst)       = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
        *(threadgroup ulong2*)(dst + 8u)  = ulong2(as_type<ulong>(b2), as_type<ulong>(b3));
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            uint code = (pb0 & 1u) | (p1 & 2u) | (p2 & 4u);
            pb0 >>= 1; p1 >>= 1; p2 >>= 1;
            uint exp_val = (code == 7u) ? (uint)esc_ptr[e_idx++] : (base_exp + code);
            uint s_m = (j < 8u)
                ? (uint)((sm8_0 >> (j * 8u)) & 0xFFu)
                : (uint)((sm8_1 >> ((j - 8u) * 8u)) & 0xFFu);
            uint bits = ((s_m & 0x80u) << 8) | (exp_val << 7) | (s_m & 0x7Fu);
            dst[j] = as_type<bfloat>((ushort)bits);
        }
    }
}

// 9g. Move 37 R4: BM=128 BN=64 BK=32 8-SG Parallel-Unpack Zip11 MoE Prefill Gate+Up+SwiGLU
//     4x weight reuse vs BM=32 + 2x parallel Gate/Up unpacking (threads 0..127 -> smG, 128..255 -> smU)!
//     Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (simd_width * 8, 1, 1) [256 threads]
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_ep_prefill_gate_up_swiglu_zip11_bm128(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(128, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[128][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    threadgroup uint sm_rts[128];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, 128>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 128>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    bool is_raw = (gu_addr & 1ull) != 0ull;
    uint64_t clean_gu = gu_addr & ~1ull;

    // Parallel Gate (tid 0..127) & Up (tid 128..255) unpacking!
    bool is_up = (tid >= 128u);
    uint ltid = tid & 127u;
    uint w_r = ltid >> 1;      // 0..63
    uint w_h = ltid & 1u;      // 0..1 (adjacent lanes in same simdgroup!)
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;

    device const bfloat* raw_w = (device const bfloat*)clean_gu + (is_up ? ((uint64_t)p.N * (uint64_t)p.K) : 0ull);
    uint64_t raw_row_off = (uint64_t)safe_row * (uint64_t)p.K;
    device const uchar* my_stripe = (device const uchar*)clean_gu + (uint64_t)(stripe + (is_up ? 2u : 0u)) * ZIP11_STRIPE_BYTES;
    uint my_base = 114u, my_esc0 = 0u;
    if (!is_raw) {
        device const uint32_t* meta = (device const uint32_t*)(my_stripe + ZIP11_META_OFF);
        my_base = meta[2049];
        my_esc0 = meta[lr];
    }
    device const uchar* my_esc_p = my_stripe + ZIP11_ESC_OFF;
    threadgroup bfloat* my_sm = is_up ? &smU[w_r][w_h << 4] : &smG[w_r][w_h << 4];

    // 256 threads load smA[128][32] in 2 passes of 64 rows x 4 threads/row (8 bfloats/thread = ulong2)
    uint a_r0 = tid >> 2;         // 0..63
    uint a_c  = (tid & 3u) << 3;  // 0, 8, 16, 24

    for (uint base = start; base < end; base += 128u) {
        uint cnt = min(128u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint my_esc_c = my_esc0;
        uint tok_r0 = (a_r0 < cnt) ? (sm_rts[a_r0] / p.top_k) : 0u;
        uint a_r1 = a_r0 + 64u;
        uint tok_r1 = (a_r1 < cnt) ? (sm_rts[a_r1] / p.top_k) : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r0 < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r0][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r0 * (uint64_t)p.K + k + a_c);
            } else {
                *(threadgroup ulong2*)&smA[a_r0][a_c] = ulong2(0ull);
            }
            if (a_r1 < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r1][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r1 * (uint64_t)p.K + k + a_c);
            } else {
                *(threadgroup ulong2*)&smA[a_r1][a_c] = ulong2(0ull);
            }

            uint k_col = k + (w_h << 4);
            if (is_raw) {
                *(threadgroup ulong2*)(my_sm)      = *(device const ulong2*)(raw_w + raw_row_off + k_col);
                *(threadgroup ulong2*)(my_sm + 8u) = *(device const ulong2*)(raw_w + raw_row_off + k_col + 8u);
            } else {
                unpack_zip11_x16_bf16_tg(my_stripe, lr, k_col, w_h, my_base, my_esc_p, my_esc_c, my_sm);
            }
            if (!valid_w_row) {
                *(threadgroup ulong2*)(my_sm)      = ulong2(0ull);
                *(threadgroup ulong2*)(my_sm + 8u) = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9h. Move 37 R4: BM=128 BN=64 BK=64 8-SG Coalesced 4-Lane Zip11 MoE Prefill Down
//     4x weight reuse vs BM=32 + 2x K-loop halving (BK=64) + 100% coalesced 4-lane reads!
//     Dispatch: grid = (ceil(N/64), num_experts, 1), tg = (simd_width * 8, 1, 1) [256 threads]
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_ep_prefill_down_zip11_bm128(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant MoePrefillParams& p           [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    if (start >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[128][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[128];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 128>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    bool is_raw = (dn_addr & 1ull) != 0ull;
    uint64_t clean_dn = dn_addr & ~1ull;
    uint w_r = tid >> 2;      // 0..63
    uint w_q = tid & 3u;      // 0..3 (4 adjacent SIMD lanes on same row!)
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;

    device const bfloat* raw_dn_w = (device const bfloat*)clean_dn;
    uint64_t raw_row_off = (uint64_t)safe_row * (uint64_t)p.K;
    device const uchar* d_stripe = (device const uchar*)clean_dn + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    uint d_base = 114u, d_esc0 = 0u;
    if (!is_raw) {
        device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP11_META_OFF);
        d_base = d_meta[2049];
        d_esc0 = d_meta[lr];
    }
    device const uchar* d_esc_p = d_stripe + ZIP11_ESC_OFF;

    // 256 threads load smA[128][64]: 4 passes of 32 rows x 8 threads/row (8 bfloats/thread = ulong2)
    uint a_r_base = tid >> 3;         // 0..31
    uint a_c      = (tid & 7u) << 3;  // 0, 8, 16, 24, 32, 40, 48, 56

    for (uint base = start; base < end; base += 128u) {
        uint cnt = min(128u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint d_esc_c = d_esc0;
        uint rt_r[4];
        #pragma clang loop unroll(full)
        for (uint ap = 0u; ap < 4u; ++ap) {
            uint rr = a_r_base + ap * 32u;
            rt_r[ap] = (rr < cnt) ? sm_rts[rr] : 0u;
        }

        for (uint k = 0u; k < p.K; k += 64u) {
            #pragma clang loop unroll(full)
            for (uint ap = 0u; ap < 4u; ++ap) {
                uint rr = a_r_base + ap * 32u;
                if (rr < cnt && (k + a_c + 8u) <= p.K) {
                    *(threadgroup ulong2*)&smA[rr][a_c] = *(device const ulong2*)(mid + (uint64_t)rt_r[ap] * (uint64_t)p.K + k + a_c);
                } else {
                    *(threadgroup ulong2*)&smA[rr][a_c] = ulong2(0ull);
                }
            }

            uint k_col = k + (w_q << 4);
            if (is_raw) {
                *(threadgroup ulong2*)&smW[w_r][w_q << 4]        = *(device const ulong2*)(raw_dn_w + raw_row_off + k_col);
                *(threadgroup ulong2*)&smW[w_r][(w_q << 4) + 8u] = *(device const ulong2*)(raw_dn_w + raw_row_off + k_col + 8u);
            } else {
                unpack_zip11_x16_bf16_tg_q4(d_stripe, lr, k_col, w_q, lane, d_base, d_esc_p, d_esc_c, &smW[w_r][w_q << 4]);
            }
            if (!valid_w_row) {
                *(threadgroup ulong2*)&smW[w_r][w_q << 4]        = ulong2(0ull);
                *(threadgroup ulong2*)&smW[w_r][(w_q << 4) + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9i. Move 37 R5 (S1): Compact Active-Expert + M-Sliced + EXACT 16.0 KiB (2x Occupancy!) Zip11 MoE Prefill Gate+Up
//     - Eliminates 97.3% dead TGs on cold waves via active_experts[tgid.y] (grid.y = n_act instead of 256)
//     - Splits hot Zipfian experts across grid.z = m_slices so 7-expert cold waves saturate all 80 GPU cores
//     - Removes sm_rts (512 B) so BM=128 uses EXACTLY 16.00 KiB TG memory (2 concurrent 8-SG TGs/core!)
template <uint BM>
static inline void moe_ep_prefill_gate_up_swiglu_zip11_act_impl(
    device const bfloat* X,
    device const uint32_t* expert_offs,
    device const uint32_t* sorted_rts,
    device const ExpertAddrEntry* exp_ptrs,
    device bfloat* mid,
    device const uint32_t* active_experts,
    constant MoePrefillParams& p,
    uint3 tgid,
    uint tid,
    threadgroup bfloat (*smA)[32],
    threadgroup bfloat (*smG)[32],
    threadgroup bfloat (*smU)[32]
) {
    if (tgid.y >= p.num_experts) return;
    uint e = active_experts[tgid.y];
    uint64_t gu_addr = exp_ptrs[e].gate_up_addr;
    if (gu_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint m_slices = max(1u, p.group_size);
    uint first_base = start + tgid.z * BM;
    if (first_base >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 32, BM>, tensor_inline>(&smA[0][0], extents<int32_t, 32, BM>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 32, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 32, 64>());

    bool is_raw = (gu_addr & 1ull) != 0ull;
    uint64_t clean_gu = gu_addr & ~1ull;

    // Parallel Gate (tid 0..127) & Up (tid 128..255) unpacking
    bool is_up = (tid >= 128u);
    uint ltid = tid & 127u;
    uint w_r = ltid >> 1;      // 0..63
    uint w_h = ltid & 1u;      // 0..1
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;

    device const bfloat* raw_w = (device const bfloat*)clean_gu + (is_up ? ((uint64_t)p.N * (uint64_t)p.K) : 0ull);
    uint64_t raw_row_off = (uint64_t)safe_row * (uint64_t)p.K;
    device const uchar* my_stripe = (device const uchar*)clean_gu + (uint64_t)(stripe + (is_up ? 2u : 0u)) * ZIP11_STRIPE_BYTES;
    uint my_base = 114u, my_esc0 = 0u;
    if (!is_raw) {
        device const uint32_t* meta = (device const uint32_t*)(my_stripe + ZIP11_META_OFF);
        my_base = meta[2049];
        my_esc0 = meta[lr];
    }
    device const uchar* my_esc_p = my_stripe + ZIP11_ESC_OFF;
    threadgroup bfloat* my_sm = is_up ? &smU[w_r][w_h << 4] : &smG[w_r][w_h << 4];

    uint a_r0 = tid >> 2;         // 0..63
    uint a_c  = (tid & 3u) << 3;  // 0, 8, 16, 24

    for (uint base = first_base; base < end; base += m_slices * BM) {
        uint cnt = min(BM, end - base);

        auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }

        uint my_esc_c = my_esc0;
        uint tok_r0 = (a_r0 < cnt) ? (sorted_rts[base + a_r0] / p.top_k) : 0u;
        uint a_r1 = a_r0 + 64u;
        uint tok_r1 = (BM == 128u && a_r1 < cnt) ? (sorted_rts[base + a_r1] / p.top_k) : 0u;

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r0 < cnt && (k + a_c + 8u) <= p.K) {
                *(threadgroup ulong2*)&smA[a_r0][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r0 * (uint64_t)p.K + k + a_c);
            } else {
                *(threadgroup ulong2*)&smA[a_r0][a_c] = ulong2(0ull);
            }
            if (BM == 128u) {
                if (a_r1 < cnt && (k + a_c + 8u) <= p.K) {
                    *(threadgroup ulong2*)&smA[a_r1][a_c] = *(device const ulong2*)(X + (uint64_t)tok_r1 * (uint64_t)p.K + k + a_c);
                } else {
                    *(threadgroup ulong2*)&smA[a_r1][a_c] = ulong2(0ull);
                }
            }

            uint k_col = k + (w_h << 4);
            if (is_raw) {
                *(threadgroup ulong2*)(my_sm)      = *(device const ulong2*)(raw_w + raw_row_off + k_col);
                *(threadgroup ulong2*)(my_sm + 8u) = *(device const ulong2*)(raw_w + raw_row_off + k_col + 8u);
            } else {
                unpack_zip11_x16_bf16_tg(my_stripe, lr, k_col, w_h, my_base, my_esc_p, my_esc_c, my_sm);
            }
            if (!valid_w_row) {
                *(threadgroup ulong2*)(my_sm)      = ulong2(0ull);
                *(threadgroup ulong2*)(my_sm + 8u) = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)cG[i];
                    float u_bf = (float)(bfloat)cU[i];
                    mid[(uint64_t)sorted_rts[base + r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_ep_prefill_gate_up_swiglu_zip11_bm128_act(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    device const uint32_t* active_experts  [[buffer(5)]],
    constant MoePrefillParams& p           [[buffer(6)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[128][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    moe_ep_prefill_gate_up_swiglu_zip11_act_impl<128u>(X, expert_offs, sorted_rts, exp_ptrs, mid, active_experts, p, tgid, tid, smA, smG, smU);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_ep_prefill_gate_up_swiglu_zip11_bm64_act(
    device const bfloat* X                 [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* mid                     [[buffer(4)]],
    device const uint32_t* active_experts  [[buffer(5)]],
    constant MoePrefillParams& p           [[buffer(6)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smA[64][32];
    threadgroup bfloat smG[64][32];
    threadgroup bfloat smU[64][32];
    moe_ep_prefill_gate_up_swiglu_zip11_act_impl<64u>(X, expert_offs, sorted_rts, exp_ptrs, mid, active_experts, p, tgid, tid, smA, smG, smU);
}

// 9j. Move 37 R5 (S1): Compact Active-Expert + M-Sliced + BK=64 4-Lane Coalesced Zip11 MoE Prefill Down
//     - BM=64 uses EXACTLY 16.00 KiB TG memory (2 concurrent 8-SG TGs/core!)
//     - BM=128 uses 24.00 KiB TG memory (2x weight reuse vs BM=64)
template <uint BM>
static inline void moe_ep_prefill_down_zip11_act_impl(
    device const bfloat* mid,
    device const uint32_t* expert_offs,
    device const uint32_t* sorted_rts,
    device const ExpertAddrEntry* exp_ptrs,
    device bfloat* out,
    device const uint32_t* active_experts,
    constant MoePrefillParams& p,
    uint3 tgid,
    uint tid,
    uint lane,
    threadgroup bfloat (*smA)[64],
    threadgroup bfloat (*smW)[64]
) {
    if (tgid.y >= p.num_experts) return;
    uint e = active_experts[tgid.y];
    uint64_t dn_addr = exp_ptrs[e].down_addr;
    if (dn_addr == 0ull) return;
    uint start = expert_offs[e];
    uint end = expert_offs[e + 1u];
    uint m_slices = max(1u, p.group_size);
    uint first_base = start + tgid.z * BM;
    if (first_base >= end) return;

    uint nt = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, nt) * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, BM>, tensor_inline>(&smA[0][0], extents<int32_t, 64, BM>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    bool is_raw = (dn_addr & 1ull) != 0ull;
    uint64_t clean_dn = dn_addr & ~1ull;
    uint w_r = tid >> 2;      // 0..63
    uint w_q = tid & 3u;      // 0..3
    uint row_g = n0 + w_r;
    uint safe_row = min(row_g, p.N - 1u);
    bool valid_w_row = (row_g < p.N);
    uint stripe = safe_row >> 11;
    uint lr = safe_row & 2047u;

    device const bfloat* raw_dn_w = (device const bfloat*)clean_dn;
    uint64_t raw_row_off = (uint64_t)safe_row * (uint64_t)p.K;
    device const uchar* d_stripe = (device const uchar*)clean_dn + (uint64_t)stripe * ZIP11_STRIPE_BYTES;
    uint d_base = 114u, d_esc0 = 0u;
    if (!is_raw) {
        device const uint32_t* d_meta = (device const uint32_t*)(d_stripe + ZIP11_META_OFF);
        d_base = d_meta[2049];
        d_esc0 = d_meta[lr];
    }
    device const uchar* d_esc_p = d_stripe + ZIP11_ESC_OFF;

    uint a_r_base = tid >> 3;         // 0..31
    uint a_c      = (tid & 7u) << 3;  // 0, 8, 16, 24, 32, 40, 48, 56
    constexpr uint A_PASSES = BM / 32u;

    for (uint base = first_base; base < end; base += m_slices * BM) {
        uint cnt = min(BM, end - base);

        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint d_esc_c = d_esc0;
        uint rt_r[A_PASSES];
        #pragma clang loop unroll(full)
        for (uint ap = 0u; ap < A_PASSES; ++ap) {
            uint rr = a_r_base + ap * 32u;
            rt_r[ap] = (rr < cnt) ? sorted_rts[base + rr] : 0u;
        }

        for (uint k = 0u; k < p.K; k += 64u) {
            #pragma clang loop unroll(full)
            for (uint ap = 0u; ap < A_PASSES; ++ap) {
                uint rr = a_r_base + ap * 32u;
                if (rr < cnt && (k + a_c + 8u) <= p.K) {
                    *(threadgroup ulong2*)&smA[rr][a_c] = *(device const ulong2*)(mid + (uint64_t)rt_r[ap] * (uint64_t)p.K + k + a_c);
                } else {
                    *(threadgroup ulong2*)&smA[rr][a_c] = ulong2(0ull);
                }
            }

            uint k_col = k + (w_q << 4);
            if (is_raw) {
                *(threadgroup ulong2*)&smW[w_r][w_q << 4]        = *(device const ulong2*)(raw_dn_w + raw_row_off + k_col);
                *(threadgroup ulong2*)&smW[w_r][(w_q << 4) + 8u] = *(device const ulong2*)(raw_dn_w + raw_row_off + k_col + 8u);
            } else {
                unpack_zip11_x16_bf16_tg_q4(d_stripe, lr, k_col, w_q, lane, d_base, d_esc_p, d_esc_c, &smW[w_r][w_q << 4]);
            }
            if (!valid_w_row) {
                *(threadgroup ulong2*)&smW[w_r][w_q << 4]        = ulong2(0ull);
                *(threadgroup ulong2*)&smW[w_r][(w_q << 4) + 8u] = ulong2(0ull);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    out[(uint64_t)sorted_rts[base + r] * (uint64_t)p.N + col] = (bfloat)cT[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_ep_prefill_down_zip11_bm128_act(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    device const uint32_t* active_experts  [[buffer(5)]],
    constant MoePrefillParams& p           [[buffer(6)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat smA[128][64];
    threadgroup bfloat smW[64][64];
    moe_ep_prefill_down_zip11_act_impl<128u>(mid, expert_offs, sorted_rts, exp_ptrs, out, active_experts, p, tgid, tid, lane, smA, smW);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_ep_prefill_down_zip11_bm64_act(
    device const bfloat* mid               [[buffer(0)]],
    device const uint32_t* expert_offs     [[buffer(1)]],
    device const uint32_t* sorted_rts      [[buffer(2)]],
    device const ExpertAddrEntry* exp_ptrs [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    device const uint32_t* active_experts  [[buffer(5)]],
    constant MoePrefillParams& p           [[buffer(6)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];
    moe_ep_prefill_down_zip11_act_impl<64u>(mid, expert_offs, sorted_rts, exp_ptrs, out, active_experts, p, tgid, tid, lane, smA, smW);
}
