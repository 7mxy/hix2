// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Shared Inkling-2 helpers for Metal 4 / SIMD32 kernels.
// Mirrors kernels/hip/inkling2/hix2_inkling2_attn.h & hix2_common.h (sconv4, KV quant/dequant).
#pragma once

#include "hix2_metal_common.h"
#include "hix2_metal_reduce.h"

#ifndef HIX2_KV_MODE_FP16
#define HIX2_KV_MODE_FP16 0u
#endif
#ifndef HIX2_KV_INT8_HEAD_BYTES
#define HIX2_KV_INT8_HEAD_BYTES 144u
#endif

static inline float ink2_sconv4_eval(
    float x0,
    float h1,
    float h2,
    float h3,
    uint32_t pos,
    device const float* w_ptr,
    device const float* dyn_ptr,
    uint64_t d_off,
    uint32_t channels,
    uint32_t ch,
    uint32_t is_dynamic) {
    const float t1 = (pos >= 1u) ? h1 : 0.0f;
    const float t2 = (pos >= 2u) ? h2 : 0.0f;
    const float t3 = (pos >= 3u) ? h3 : 0.0f;
    if (is_dynamic == 0u) {
        return (x0 * w_ptr[ch * 4u + 3u] + t1 * w_ptr[ch * 4u + 2u] +
                t2 * w_ptr[ch * 4u + 1u] + t3 * w_ptr[ch * 4u + 0u] + x0) * rsqrt(5.0f);
    }
    return (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
            t1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
            t2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
            t3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
}

static inline void ink2_kv_quant_group32_write(
    float val,
    uint32_t grp,
    uint32_t lane,
    uint32_t meta_byte_off,
    device uint8_t* rec) {
    const float lo = simd_min(val);
    const float hi = simd_max(val);
    const float zero = 0.5f * (lo + hi);
    const float scale = fmax((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
    const uint32_t meta_word = hix2_pack_h2_bits(scale, zero);
    float s_q = 0.0f, z_q = 0.0f;
    hix2_unpack_h2_word(meta_word, s_q, z_q);
    int qi = int(rint((val - z_q) / s_q));
    qi = clamp(qi, -127, 127);
    const uint32_t qb = uint32_t(uint8_t(int8_t(qi)));
    const uint32_t base_l = (lane & 7u) * 4u;
    const uint32_t packed4 =
        simd_shuffle(qb, ushort(base_l + 0u)) |
        (simd_shuffle(qb, ushort(base_l + 1u)) << 8) |
        (simd_shuffle(qb, ushort(base_l + 2u)) << 16) |
        (simd_shuffle(qb, ushort(base_l + 3u)) << 24);
    if (lane < 8u) {
        reinterpret_cast<device uint32_t*>(rec + grp * 32u)[lane] = packed4;
    }
    if (lane == 0u) {
        *reinterpret_cast<device uint32_t*>(rec + meta_byte_off + grp * 4u) = meta_word;
    }
}

static inline float ink2_load_kv_elem_f32(
    device const uint8_t* kv_pool,
    uint64_t head_slot,
    uint32_t d,
    bool is_fp16) {
    if (is_fp16) {
        return hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(kv_pool)[head_slot * 128u + d]);
    }
    device const uint8_t* rec = kv_pool + head_slot * HIX2_KV_INT8_HEAD_BYTES;
    const int8_t qi = reinterpret_cast<device const int8_t*>(rec)[d];
    const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + (d >> 5) * 4u);
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    return fma(float(qi), sc, zp);
}

static inline void ink2_unpack_kv_i8_u8(
    device const uint8_t* rec,
    uint32_t grp,
    uint32_t oct_in_grp,
    thread float (&out)[8]) {
    const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    device const int8_t* qp = reinterpret_cast<device const int8_t*>(rec + grp * 32u + oct_in_grp * 8u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i] = fma(float(qp[i]), sc, zp);
    }
}

static inline float ink2_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}
