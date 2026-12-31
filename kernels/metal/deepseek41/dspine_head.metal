// Metal 4 / Metal 3.2 SIMD32 mirror of kernels/hip/deepseek41/dspine_head.hip.
// DSpine2 b8 head for seven live slots with deterministic two-pass radix top-K.
#include <metal_stdlib>
using namespace metal;

#include "../common/hix2_metal_common.h"
#include "../common/hix2_metal_reduce.h"

struct D7HeadArgs {
    uint64_t base;
    uint64_t head;
    uint64_t packed;
    uint64_t keys;
    uint64_t ids;
    uint64_t local;
    uint32_t start;
};

namespace {

constant constexpr int kD7D = 5120;
constant constexpr int kD7V = 129280;
constant constexpr int kD7K = 1024;
constant constexpr int kD7M = 7;
constant constexpr int kD7T = 512;

static inline uint16_t d7_key(float x) {
    const uint16_t b = as_type<uint16_t>(half(x));
    return static_cast<uint16_t>(b ^ ((b >> 15) ? 0xFFFFu : 0x8000u));
}

static inline float d7_dot2_f16(uint32_t x_bits, uint32_t w_bits, float acc) {
    const half2 xh = as_type<half2>(x_bits);
    const half2 wh = as_type<half2>(w_bits);
    return fma(float(xh.x), float(wh.x), fma(float(xh.y), float(wh.y), acc));
}

static inline float d7_dot_u4_split_f16(uint4 x, uint4 w, float acc) {
    float s0 = acc;
    float s1 = 0.0f;
    s0 = d7_dot2_f16(x.x, w.x, s0);
    s1 = d7_dot2_f16(x.y, w.y, s1);
    s0 = d7_dot2_f16(x.z, w.z, s0);
    s1 = d7_dot2_f16(x.w, w.w, s1);
    return s0 + s1;
}

template <int BlockThreads>
static inline void d7_block_argmax(
    thread float& best_val,
    thread uint32_t& best_idx,
    uint32_t tid,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx) {
    constexpr int kNumWaves = BlockThreads / 32;
    hix2_metal::kir_metal_wave_argmax_32(best_val, best_idx);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bv = s_val[0];
    uint32_t bi = s_idx[0];
    for (int w = 1; w < kNumWaves; ++w) {
        const float ov = s_val[w];
        const uint32_t oi = s_idx[w];
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    best_val = bv;
    best_idx = bi;
}

} // namespace

kernel void d7_pack(
    constant D7HeadArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const int i = static_cast<int>(bg.x * 256u + tg.x);
    if (i < kD7M * kD7D / 2) {
        device const float* base = reinterpret_cast<device const float*>(a.base);
        device uint32_t* packed = reinterpret_cast<device uint32_t*>(a.packed);
        const float v0 = base[2 * i];
        const float v1 = base[2 * i + 1];
        if (a.local != 0u) {
            device float* local = reinterpret_cast<device float*>(a.local);
            local[2 * i] = v0;
            local[2 * i + 1] = v1;
        }
        const uint32_t x = as_type<uint16_t>(half(v0));
        const uint32_t y = as_type<uint16_t>(half(v1));
        packed[i] = x | (y << 16);
    }
}

kernel void d7_head(
    constant D7HeadArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    threadgroup uint16_t out[kD7M * 8];
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t r = bg.x * 8u + wave;
    device const uint4* x = reinterpret_cast<device const uint4*>(a.packed);
    device const uint4* head = reinterpret_cast<device const uint4*>(a.head);
    device uint16_t* keys = reinterpret_cast<device uint16_t*>(a.keys);

    float sums[kD7M];
    #pragma unroll
    for (int j = 0; j < kD7M; ++j) sums[j] = 0.0f;

    const uint32_t k8 = kD7D / 8;
    for (uint32_t i = lane; i < k8; i += 32u) {
        const uint4 w = head[uint64_t(r) * k8 + i];
        #pragma unroll
        for (int j = 0; j < kD7M; ++j) {
            sums[j] = d7_dot_u4_split_f16(x[uint64_t(j) * k8 + i], w, sums[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < kD7M; ++j) {
        const float s = hix2_metal::kir_metal_wave_sum_f32(sums[j]);
        if (lane == 0u) out[j * 8 + wave] = d7_key(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint32_t(8 * kD7M)) {
        const uint32_t i = tid;
        keys[uint64_t(i / 8u) * kD7V + a.start + bg.x * 8u + (i & 7u)] = out[i];
    }
}

kernel void d7_select(
    constant D7HeadArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg.x;
    const uint32_t slot = bg.x;
    device const uint16_t* keys = reinterpret_cast<device const uint16_t*>(a.keys) + uint64_t(slot) * kD7V;
    device uint32_t* ids = reinterpret_cast<device uint32_t*>(a.ids) + uint64_t(slot) * kD7K;

    if (slot == 0u) {
        threadgroup float vals[kD7T / 32];
        threadgroup uint32_t indices[kD7T / 32];
        uint32_t id = t;
        float best = static_cast<float>(keys[t]);
        for (uint32_t i = t + kD7T; i < uint32_t(kD7V); i += kD7T) {
            const float kv = static_cast<float>(keys[i]);
            if (kv > best) {
                best = kv;
                id = i;
            }
        }
        d7_block_argmax<kD7T>(best, id, t, vals, indices);
        if (t == 0u) ids[0] = id;
        return;
    }

    threadgroup atomic_uint bins[16][257];
    threadgroup uint32_t target;
    threadgroup uint32_t prefix;
    threadgroup uint32_t offsets[kD7T];
    if (t == 0u) {
        target = kD7K;
        prefix = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t wave = t >> 5;
    for (int shift = 8; shift >= 0; shift -= 8) {
        for (uint32_t i = t; i < 4096u; i += kD7T) {
            atomic_store_explicit(&bins[i >> 8][i & 255u], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t pfx_hi = prefix >> 8;
        for (uint32_t i = t; i < uint32_t(kD7V); i += kD7T) {
            const uint32_t k = static_cast<uint32_t>(keys[i]);
            if (shift == 8 || (k >> 8) == pfx_hi) {
                atomic_fetch_add_explicit(&bins[wave][(k >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 256u) {
            uint32_t n = 0u;
            for (int i = 0; i < 16; ++i) {
                n += atomic_load_explicit(&bins[i][t], memory_order_relaxed);
            }
            atomic_store_explicit(&bins[0][t], n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint32_t n = target;
            for (int i = 255; i >= 0; --i) {
                const uint32_t cnt = atomic_load_explicit(&bins[0][i], memory_order_relaxed);
                if (n <= cnt) {
                    prefix |= (static_cast<uint32_t>(i) << shift);
                    target = n;
                    break;
                }
                n -= cnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t pfx = prefix;
    uint32_t count = 0u;
    uint32_t ties = 0u;
    for (uint32_t i = t; i < uint32_t(kD7V); i += kD7T) {
        const uint32_t k = static_cast<uint32_t>(keys[i]);
        count += (k > pfx) ? 1u : 0u;
        ties += (k == pfx) ? 1u : 0u;
    }
    offsets[t] = count + (ties << 11);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t step = 1u; step < uint32_t(kD7T); step <<= 1) {
        const uint32_t n = offsets[t] + ((t >= step) ? offsets[t - step] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        offsets[t] = n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint32_t prior = (t != 0u) ? offsets[t - 1u] : 0u;
    uint32_t gt = prior & 2047u;
    uint32_t eq = static_cast<uint32_t>(kD7K) - target + (prior >> 11);
    for (uint32_t i = t; i < uint32_t(kD7V); i += kD7T) {
        const uint32_t k = static_cast<uint32_t>(keys[i]);
        if (k > pfx) ids[gt++] = i;
        if (k == pfx && eq < uint32_t(kD7K)) ids[eq++] = i;
    }
}
