// HIX2-KIR-METAL: Shared Apple Silicon Metal primitives, ABI bindings & SIMDgroup helpers.
#pragma once

#include <metal_stdlib>
using namespace metal;

#include "common/hix2_common_abi.h"
#include "common/hix2_quant_abi.h"
#include "lfm3/hix2_lfm3_abi.h"
#include "deepseek41/hix2_deepseek41_abi.h"

constant float HIX2_LOG2E = 1.44269504088896340736f;

static inline float hix2_bf16_bits2f(uint16_t b) {
    return as_type<float>(static_cast<uint32_t>(b) << 16);
}

static inline int32_t hix2_dot_i8x4(uint32_t w, uint32_t x, int32_t acc) {
    const char4 vw = as_type<char4>(w);
    const char4 vx = as_type<char4>(x);
    return acc + int32_t(vw.x) * int32_t(vx.x)
               + int32_t(vw.y) * int32_t(vx.y)
               + int32_t(vw.z) * int32_t(vx.z)
               + int32_t(vw.w) * int32_t(vx.w);
}

// Native 16x16->16 multiply + 32-bit accumulate (zero 32x32 int mul emulation; overflow-free for all int8 pairs).
static inline int32_t hix2_dot_i8x4_s16(uint32_t w, uint32_t x, int32_t acc) {
    const short4 prod = short4(as_type<char4>(w)) * short4(as_type<char4>(x));
    return acc + int32_t(prod.x) + int32_t(prod.y) + int32_t(prod.z) + int32_t(prod.w);
}

static inline uint16_t hix2_f2h_bits(float v) {
    return as_type<uint16_t>(half(v));
}

static inline float hix2_h_bits2f(uint16_t b) {
    return float(as_type<half>(b));
}

static inline float hix2_round_f16_f(float v) {
    return float(half(v));
}

static inline uint32_t hix2_pack_h2_bits(float lo, float hi) {
    return as_type<uint32_t>(half2(half(lo), half(hi)));
}

static inline void hix2_unpack_h2_word(uint32_t word, thread float& lo, thread float& hi) {
    const half2 h = as_type<half2>(word);
    lo = float(h.x);
    hi = float(h.y);
}

static inline float hix2_dot2_u32(uint32_t a, uint32_t b, float acc) {
    const half2 ha = as_type<half2>(a);
    const half2 hb = as_type<half2>(b);
    return fma(float(ha.x), float(hb.x), fma(float(ha.y), float(hb.y), acc));
}

static inline float hix2_dot_u4_f16(uint4 a, uint4 b, float s) {
    s = hix2_dot2_u32(a.x, b.x, s);
    s = hix2_dot2_u32(a.y, b.y, s);
    s = hix2_dot2_u32(a.z, b.z, s);
    return hix2_dot2_u32(a.w, b.w, s);
}

static inline float hix2_silu_f32(float x) {
    return x / (1.0f + exp2(-x * HIX2_LOG2E));
}

// Accurate erf(x) in Metal (max error ~1.5e-7, Abramowitz & Stegun 7.1.26).
static inline float hix2_erf_f32(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fabs(x);
    if (ax > 4.2f) return sign;
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * exp(-ax * ax));
}

static inline float hix2_gelu_erf(float x) {
    return 0.5f * x * (1.0f + hix2_erf_f32(x * 0.70710678118654752f));
}

// Block sum over 256 threads (8 SIMDgroups of 32 threads on Apple Silicon).
static inline float hix2_block_sum_256_f32(float v, threadgroup float* s_red, uint32_t tid) {
    v = simd_sum(v);
    const uint32_t wave = tid >> 5;
    if ((tid & 31u) == 0u) s_red[wave] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint32_t i = 0u; i < 8u; ++i) sum += s_red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

static inline void hix2_wave_argmax_32(thread float& bv, thread uint32_t& bi) {
    for (ushort m = 16u; m >= 1u; m >>= 1) {
        const float ov = simd_shuffle_xor(bv, m);
        const uint32_t oi = simd_shuffle_xor(bi, m);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

static inline void hix2_block_argmax_256(
    float bv,
    uint32_t bi,
    uint32_t tid,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx) {
    hix2_wave_argmax_32(bv, bi);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wave] = bv;
        s_idx[wave] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gb = s_val[0];
        uint32_t gi = s_idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float ov = s_val[w];
            const uint32_t oi = s_idx[w];
            if (ov > gb || (ov == gb && oi < gi)) {
                gb = ov;
                gi = oi;
            }
        }
        s_val[0] = gb;
        s_idx[0] = gi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
