#ifndef MAGNITUDE_RDMA_COMMON_METAL
#define MAGNITUDE_RDMA_COMMON_METAL
#include <metal_stdlib>

using namespace metal;

// ============================================================================
// common.metal — Shared BF16/FP8/KV math, reductions, activations & striping
// ============================================================================

// Exact FP8 E4M3FN decode (immune to FP16 FTZ under -ffast-math):
//   exp == 0: (-1)^s * m * 2^-9
//   exp >  0: (-1)^s * (1 + m/8) * 2^(exp - 7)
inline float fp8_e4m3_to_float(uchar b) {
    uint s = (uint)(b & 0x80u) << 24;
    uint mag = (uint)(b & 0x7Fu);
    uint e = mag >> 3;
    uint m = mag & 0x7u;
    float normal = as_type<float>(s | ((e + 120u) << 23) | (m << 20));
    float sub = as_type<float>(s | as_type<uint>((float)m * (1.0f / 512.0f)));
    return (e == 0u) ? sub : normal;
}

// Exact FP8 E4M3FN encode (clamps to +/-448.0, never emits E4M3FN NaN 0x7F/0xFF)
inline uchar float_to_fp8_e4m3(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = (uchar)((bits >> 24) & 0x80u);
    float ax = fabs(x);
    if (ax >= 448.0f) {
        return (uchar)(sign | 0x7Eu);
    }
    if (ax < (1.0f / 64.0f)) {
        uint q = (uint)rint(ax * 512.0f);
        return (uchar)(sign | (uchar)q);
    }
    uint fb = as_type<uint>(ax);
    int exp = (int)((fb >> 23) & 0xFFu) - 127;
    uint mant23 = fb & 0x7FFFFFu;
    uint mant3 = (mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u)) >> 20;
    if (mant3 == 8u) {
        mant3 = 0u;
        exp += 1;
    }
    int e4 = exp + 7;
    if (e4 > 15 || (e4 == 15 && mant3 > 6u)) {
        e4 = 15;
        mant3 = 6u;
    }
    return (uchar)(sign | (uchar)((e4 << 3) | (int)mant3));
}

// Unpack 8 BF16 elements from a 16-byte ulong2 load into float[8]
inline void unpack_bf16x8(ulong2 raw, thread float* out) {
    bfloat4 lo = as_type<bfloat4>(raw.x);
    bfloat4 hi = as_type<bfloat4>(raw.y);
    out[0] = (float)lo.x;
    out[1] = (float)lo.y;
    out[2] = (float)lo.z;
    out[3] = (float)lo.w;
    out[4] = (float)hi.x;
    out[5] = (float)hi.y;
    out[6] = (float)hi.z;
    out[7] = (float)hi.w;
}

// Unpack 4 BF16 elements from an 8-byte ulong load into float4
inline float4 unpack_bf16x4(ushort4 raw) {
    bfloat4 v = as_type<bfloat4>(raw);
    return float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);
}

// Precise activations (immune to -ffast-math accuracy drift)
inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float stable_sigmoid_f32(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float softcap_f32(float v, float cap) {
    if (cap <= 0.0f) return v;
    float x = clamp(v / cap, -20.0f, 20.0f);
    return metal::precise::tanh(x) * cap;
}

// Threadgroup reduction sum
template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

template <int TG>
inline float block_sum_once(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
    }
    return v;
}

// M5 Ultra multi-die UltraFusion memory-controller striping bijection.
// Spreads consecutive threadgroups across 32 strided bands of [0, num_tiles)
// so both memory dies stay saturated (~990 GB/s vs ~342 GB/s single-die).
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

// KV cache quantization modes
enum : uint {
    KV_MODE_BF16 = 0u,
    KV_MODE_FP8  = 1u,
    KV_MODE_Q4   = 2u
};

// Load one KV head vector (D=64) across 32 SIMD lanes (2 dims/lane: lane & lane+32)
inline void load_kv_head_d64(
    device const uchar* kv_buf,
    device const half2* kv_scales,
    uint64_t head_slot_idx,
    uint kv_mode,
    uint lane,
    thread float& v0,
    thread float& v1
) {
    if (kv_mode == KV_MODE_BF16) {
        device const bfloat* ptr = (device const bfloat*)kv_buf + head_slot_idx * 64ull;
        v0 = (float)ptr[lane];
        v1 = (float)ptr[lane + 32u];
    } else if (kv_mode == KV_MODE_FP8) {
        device const uchar* ptr = kv_buf + head_slot_idx * 64ull;
        v0 = fp8_e4m3_to_float(ptr[lane]);
        v1 = fp8_e4m3_to_float(ptr[lane + 32u]);
    } else {
        device const uchar* ptr = kv_buf + head_slot_idx * 32ull;
        uchar p = ptr[lane];
        half2 sc = kv_scales[head_slot_idx];
        float s = (float)sc.x;
        float b = (float)sc.y;
        v0 = fma(s, (float)(p & 0xFu), b);
        v1 = fma(s, (float)(p >> 4), b);
    }
}

// Store one KV head vector (D=64) across 32 SIMD lanes (2 dims/lane: lane & lane+32)
inline void store_kv_head_d64(
    device uchar* kv_buf,
    device half2* kv_scales,
    uint64_t head_slot_idx,
    uint kv_mode,
    uint lane,
    float v0,
    float v1
) {
    if (kv_mode == KV_MODE_BF16) {
        device bfloat* ptr = (device bfloat*)kv_buf + head_slot_idx * 64ull;
        ptr[lane] = (bfloat)v0;
        ptr[lane + 32u] = (bfloat)v1;
    } else if (kv_mode == KV_MODE_FP8) {
        device uchar* ptr = kv_buf + head_slot_idx * 64ull;
        ptr[lane] = float_to_fp8_e4m3(v0);
        ptr[lane + 32u] = float_to_fp8_e4m3(v1);
    } else {
        float mn = simd_min(min(v0, v1));
        float mx = simd_max(max(v0, v1));
        float range = mx - mn;
        float scale = range * (1.0f / 15.0f);
        float inv_scale = (range > 1e-12f) ? (15.0f / range) : 0.0f;
        uint q0 = (uint)clamp(rint((v0 - mn) * inv_scale), 0.0f, 15.0f);
        uint q1 = (uint)clamp(rint((v1 - mn) * inv_scale), 0.0f, 15.0f);
        device uchar* ptr = kv_buf + head_slot_idx * 32ull;
        ptr[lane] = (uchar)(q0 | (q1 << 4));
        if (lane == 0u) {
            kv_scales[head_slot_idx] = half2((half)scale, (half)mn);
        }
    }
}

// Unified paged global (64-tok page) & per-slot SWA KV head_slot index
inline uint64_t paged_kv_head_slot(
    device const uint32_t* page_table,
    uint slot_id,
    uint pos,
    uint kh,
    uint HK,
    uint kv_capacity,
    uint is_sliding,
    uint max_pages_per_seq
) {
    if (is_sliding != 0u) {
        uint ring_pos = pos % kv_capacity;
        return ((uint64_t)slot_id * (uint64_t)HK + (uint64_t)kh) * (uint64_t)kv_capacity + (uint64_t)ring_pos;
    } else {
        uint phys_page = page_table[(uint64_t)slot_id * (uint64_t)max_pages_per_seq + (uint64_t)(pos >> 6)];
        return ((uint64_t)phys_page * (uint64_t)HK + (uint64_t)kh) * 64ull + (uint64_t)(pos & 63u);
    }
}

#endif // MAGNITUDE_RDMA_COMMON_METAL
