// HIX2-KIR-METAL: Shared Apple Silicon Metal primitives, ABI bindings & SIMDgroup helpers.
#pragma once

#include <metal_stdlib>
using namespace metal;

#include "common/hix2_common_abi.h"
#include "common/hix2_quant_abi.h"
#include "lfm3/hix2_lfm3_abi.h"
#include "deepseek41/hix2_deepseek41_abi.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_epilogue.h"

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

static inline uint32_t hix2_metal_alignbit(uint32_t hi, uint32_t lo, uint32_t sh) {
    const uint32_t s = sh & 31u;
    return (s == 0u) ? lo : ((lo >> s) | (hi << (32u - s)));
}

// Runtime 8-byte LUT permute (kept shift-based to avoid register-pressure spikes on
// chained runtime LUTs such as custom w4nl_perm).
static inline uint32_t hix2_metal_v_perm_lut(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t r = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t s = (sel >> (b * 8)) & 7u;
        const uint32_t src = (s < 4u) ? lo : hi;
        const uint32_t sh = (s & 3u) * 8u;
        r |= ((src >> sh) & 0xFFu) << (b * 8);
    }
    return r;
}

// 4-lane packed byte lookup from a constant-space LUT table (16B or 128B cache-resident).
template <size_t N>
static inline uint32_t hix2_metal_lut_u8x4(constant const uint8_t (&tbl)[N], uint32_t idx_packed) {
    return uint32_t(tbl[idx_packed & 0xFFu]) |
           (uint32_t(tbl[(idx_packed >> 8) & 0xFFu]) << 8) |
           (uint32_t(tbl[(idx_packed >> 16) & 0xFFu]) << 16) |
           (uint32_t(tbl[idx_packed >> 24]) << 24);
}

static inline float hix2_silu_f32(float x) {
    return hix2_metal::kir_metal_silu_f32(x);
}

static inline float hix2_erf_f32(float x) {
    return hix2_metal::kir_metal_erf_f32(x);
}

static inline float hix2_gelu_erf(float x) {
    return hix2_metal::kir_metal_gelu_erf_f32(x);
}

// Block sum over 256 threads (8 SIMDgroups of 32 threads on Apple Silicon).
static inline float hix2_block_sum_256_f32(float v, threadgroup float* s_red, uint32_t tid) {
    return hix2_metal::kir_metal_block_sum_f32<256>(v, tid, s_red);
}

static inline void hix2_wave_argmax_32(thread float& bv, thread uint32_t& bi) {
    hix2_metal::kir_metal_wave_argmax_32(bv, bi);
}

static inline void hix2_block_argmax_256(
    float bv,
    uint32_t bi,
    uint32_t tid,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx) {
    hix2_metal::kir_metal_block_argmax<256>(bv, bi, tid, s_val, s_idx);
    if (tid == 0u) {
        s_val[0] = bv;
        s_idx[0] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
