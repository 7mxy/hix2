// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Shared rotated KV-cache (HI2-KV / HI4-KV) helpers for GQA/MQA
// attention readers (Muse-Glimmer-1.5, LFM3, Qwen4 QSA).
// Mirrors kernels/hip/common/hix2_kir_rkv_gqa.h for Apple Silicon SIMD32 / Metal 3.2 & 4.0.
// Supports all 5 modes: hi2-8b, hi2-6b, hi2-5b (K6/V4), hi2-4b, hi4-kv (exact Q8xK4).
#pragma once

#include "hix2_metal_nax.h"
#include "hix2_metal_rkv.h"

namespace hix2_metal {

constant constexpr float kRkvGqaLn2 = 0.6931471805599453f;
constant constexpr uint32_t kRkvGqaPfBC = 16u;
constant constexpr uint32_t kRkvGqaPfRows = 32u;

static inline uint32_t rkv_gqa_pack_h2(float a, float b) {
    return as_type<uint32_t>(half2(half(a), half(b)));
}

static inline uint32_t rkv_gqa_pack_i8x4(int32_t k0, int32_t k1, int32_t k2, int32_t k3) {
    return (uint32_t(k0) & 0xFFu) |
           ((uint32_t(k1) & 0xFFu) << 8) |
           ((uint32_t(k2) & 0xFFu) << 16) |
           ((uint32_t(k3) & 0xFFu) << 24);
}

static inline uint32_t rkv_gqa_pack_i8x4_from_f(float a, float b, float c, float d, float inv) {
    const int32_t q0 = metal::clamp(int32_t(metal::rint(a * inv)), -127, 127);
    const int32_t q1 = metal::clamp(int32_t(metal::rint(b * inv)), -127, 127);
    const int32_t q2 = metal::clamp(int32_t(metal::rint(c * inv)), -127, 127);
    const int32_t q3 = metal::clamp(int32_t(metal::rint(d * inv)), -127, 127);
    return rkv_gqa_pack_i8x4(q0, q1, q2, q3);
}

static inline float rkv_gqa_group8_absmax_f32(float v0, float v1, float v2, float v3) {
    float am = metal::max(metal::max(metal::abs(v0), metal::abs(v1)),
                          metal::max(metal::abs(v2), metal::abs(v3)));
    am = metal::max(am, metal::simd_shuffle_xor(am, ushort(1u)));
    am = metal::max(am, metal::simd_shuffle_xor(am, ushort(2u)));
    am = metal::max(am, metal::simd_shuffle_xor(am, ushort(4u)));
    return am;
}

static inline bool rkv_gqa_valid_mode(uint32_t kv_mode) {
    return kv_mode == kRkvModeHi2_8b ||
           kv_mode == kRkvModeHi2_6b ||
           kv_mode == kRkvModeHi2_5b ||
           kv_mode == kRkvModeHi2_4b ||
           kv_mode == kRkvModeHi4Kv;
}

static inline uint32_t rkv_gqa_k_mode(uint32_t kv_mode) {
    return (kv_mode == kRkvModeHi2_5b) ? kRkvModeHi2_6b : kv_mode;
}

static inline uint32_t rkv_gqa_v_mode(uint32_t kv_mode) {
    return (kv_mode == kRkvModeHi2_5b) ? kRkvModeHi2_4b : kv_mode;
}

template <uint32_t Bits, uint32_t Dim>
static inline constexpr uint32_t rkv_gqa_rec_bytes() {
    constexpr uint32_t n_groups = Dim >> 5;
    if constexpr (Bits == 8u) return Dim + 2u * n_groups;
    else if constexpr (Bits == 6u) return (Dim >> 1) + (Dim >> 2) + 2u * n_groups;
    else if constexpr (Bits == 5u) return (Dim >> 1) + (Dim >> 3) + 2u * n_groups;
    else return (Dim >> 1) + 2u * n_groups;
}

template <uint32_t HeadDim>
static inline uint64_t rkv_gqa_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = uint64_t(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * HeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

// Bit-identical FWHT-32 for 4 contiguous elements/lane (8 lanes/group, 3 shuffles).
static inline void rkv_fwht32_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t lane) {
    const float a0 = x0 + x1, a1 = x0 - x1;
    const float a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3;
    x2 = a0 - a2; x3 = a1 - a3;

    float p0 = metal::simd_shuffle_xor(x0, ushort(1u));
    float p1 = metal::simd_shuffle_xor(x1, ushort(1u));
    float p2 = metal::simd_shuffle_xor(x2, ushort(1u));
    float p3 = metal::simd_shuffle_xor(x3, ushort(1u));
    const bool s4 = (lane & 1u) != 0u;
    x0 = s4 ? (p0 - x0) : (x0 + p0); x1 = s4 ? (p1 - x1) : (x1 + p1);
    x2 = s4 ? (p2 - x2) : (x2 + p2); x3 = s4 ? (p3 - x3) : (x3 + p3);

    p0 = metal::simd_shuffle_xor(x0, ushort(2u));
    p1 = metal::simd_shuffle_xor(x1, ushort(2u));
    p2 = metal::simd_shuffle_xor(x2, ushort(2u));
    p3 = metal::simd_shuffle_xor(x3, ushort(2u));
    const bool s8 = (lane & 2u) != 0u;
    x0 = s8 ? (p0 - x0) : (x0 + p0); x1 = s8 ? (p1 - x1) : (x1 + p1);
    x2 = s8 ? (p2 - x2) : (x2 + p2); x3 = s8 ? (p3 - x3) : (x3 + p3);

    p0 = metal::simd_shuffle_xor(x0, ushort(4u));
    p1 = metal::simd_shuffle_xor(x1, ushort(4u));
    p2 = metal::simd_shuffle_xor(x2, ushort(4u));
    p3 = metal::simd_shuffle_xor(x3, ushort(4u));
    const bool s16 = (lane & 4u) != 0u;
    x0 = (s16 ? (p0 - x0) : (x0 + p0)) * kRkvInvSqrt32;
    x1 = (s16 ? (p1 - x1) : (x1 + p1)) * kRkvInvSqrt32;
    x2 = (s16 ? (p2 - x2) : (x2 + p2)) * kRkvInvSqrt32;
    x3 = (s16 ? (p3 - x3) : (x3 + p3)) * kRkvInvSqrt32;
}

static inline void rkv_flip_signs_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t g, uint32_t lane) {
    const uint32_t w = rkv_sign_word(g) >> ((lane & 7u) * 4u);
    x0 = as_type<float>(as_type<uint32_t>(x0) ^ (((w >> 0) & 1u) << 31));
    x1 = as_type<float>(as_type<uint32_t>(x1) ^ (((w >> 1) & 1u) << 31));
    x2 = as_type<float>(as_type<uint32_t>(x2) ^ (((w >> 2) & 1u) << 31));
    x3 = as_type<float>(as_type<uint32_t>(x3) ^ (((w >> 3) & 1u) << 31));
}

static inline void rkv_fwht32_fwd_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t g, uint32_t lane) {
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
}

static inline void rkv_fwht32_inv_b4(
    thread float& x0, thread float& x1, thread float& x2, thread float& x3, uint32_t g, uint32_t lane) {
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
}

template <uint32_t Bits, uint32_t Dim>
static inline void rkv_decode_x4_i8_tg(
    threadgroup const uint8_t* rec, uint32_t g, uint32_t t,
    thread uint32_t& out_i8x4, thread float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<threadgroup const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<threadgroup const uint16_t*>(rec + Dim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = Dim >> 1;
    const uint16_t pk = *reinterpret_cast<threadgroup const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff =
        (Bits == 6u) ? (kLoBytes + (Dim >> 2)) :
        (Bits == 5u) ? (kLoBytes + (Dim >> 3)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<threadgroup const uint32_t*>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (int32_t(u0) - 64) : int32_t(u0);
        q1 = (u1 >= 32u) ? (int32_t(u1) - 64) : int32_t(u1);
        q2 = (u2 >= 32u) ? (int32_t(u2) - 64) : int32_t(u2);
        q3 = (u3 >= 32u) ? (int32_t(u3) - 64) : int32_t(u3);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<threadgroup const uint32_t*>(rec + kLoBytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (int32_t(u0) - 32) : int32_t(u0);
        q1 = (u1 >= 16u) ? (int32_t(u1) - 32) : int32_t(u1);
        q2 = (u2 >= 16u) ? (int32_t(u2) - 32) : int32_t(u2);
        q3 = (u3 >= 16u) ? (int32_t(u3) - 32) : int32_t(u3);
    } else {
        q0 = (u0 >= 8u) ? (int32_t(u0) - 16) : int32_t(u0);
        q1 = (u1 >= 8u) ? (int32_t(u1) - 16) : int32_t(u1);
        q2 = (u2 >= 8u) ? (int32_t(u2) - 16) : int32_t(u2);
        q3 = (u3 >= 8u) ? (int32_t(u3) - 16) : int32_t(u3);
    }
    out_i8x4 = rkv_gqa_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<threadgroup const uint16_t*>(rec + kScaleOff)[g]);
}

template <uint32_t Bits, uint32_t Dim>
static inline void rkv_decode_x4_i8_dev(
    device const uint8_t* rec, uint32_t g, uint32_t t,
    thread uint32_t& out_i8x4, thread float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<device const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(rec + Dim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = Dim >> 1;
    const uint16_t pk = *reinterpret_cast<device const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff =
        (Bits == 6u) ? (kLoBytes + (Dim >> 2)) :
        (Bits == 5u) ? (kLoBytes + (Dim >> 3)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<device const uint32_t*>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (int32_t(u0) - 64) : int32_t(u0);
        q1 = (u1 >= 32u) ? (int32_t(u1) - 64) : int32_t(u1);
        q2 = (u2 >= 32u) ? (int32_t(u2) - 64) : int32_t(u2);
        q3 = (u3 >= 32u) ? (int32_t(u3) - 64) : int32_t(u3);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<device const uint32_t*>(rec + kLoBytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (int32_t(u0) - 32) : int32_t(u0);
        q1 = (u1 >= 16u) ? (int32_t(u1) - 32) : int32_t(u1);
        q2 = (u2 >= 16u) ? (int32_t(u2) - 32) : int32_t(u2);
        q3 = (u3 >= 16u) ? (int32_t(u3) - 32) : int32_t(u3);
    } else {
        q0 = (u0 >= 8u) ? (int32_t(u0) - 16) : int32_t(u0);
        q1 = (u1 >= 8u) ? (int32_t(u1) - 16) : int32_t(u1);
        q2 = (u2 >= 8u) ? (int32_t(u2) - 16) : int32_t(u2);
        q3 = (u3 >= 8u) ? (int32_t(u3) - 16) : int32_t(u3);
    }
    out_i8x4 = rkv_gqa_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(rec + kScaleOff)[g]);
}

template <uint32_t Bits>
static inline uint2 rkv_i8x4_to_h2_pair(uint32_t kw, float sc) {
    if constexpr (Bits == 8u) {
        const half4 h = half4(as_type<char4>(kw)) * half(sc);
        return uint2(as_type<uint32_t>(h.xy), as_type<uint32_t>(h.zw));
    }
    const float b_off = 0.5f - 128.0f;
    const uint32_t kwu = kw ^ 0x80808080u;
    const float v0 = (float(kwu & 0xFFu) + b_off) * sc;
    const float v1 = (float((kwu >> 8) & 0xFFu) + b_off) * sc;
    const float v2 = (float((kwu >> 16) & 0xFFu) + b_off) * sc;
    const float v3 = (float(kwu >> 24) + b_off) * sc;
    return uint2(rkv_gqa_pack_h2(v0, v1), rkv_gqa_pack_h2(v2, v3));
}

template <uint32_t Bits>
static inline float4 rkv_i8x4_to_f4(uint32_t kw, float sc) {
    if constexpr (Bits == 8u) {
        return float4(as_type<char4>(kw)) * sc;
    }
    const uint32_t kwu = kw ^ 0x80808080u;
    const float b_off = 0.5f - 128.0f;
    return float4(
        (float(kwu & 0xFFu) + b_off) * sc,
        (float((kwu >> 8) & 0xFFu) + b_off) * sc,
        (float((kwu >> 16) & 0xFFu) + b_off) * sc,
        (float(kwu >> 24) + b_off) * sc);
}

// Fast 32-element in-register FWHT-32 (0 warp shuffles; used by tiled prefill Q/O).
static inline void rkv_fwht32_reg32_butterfly(thread float (&x)[32]) {
    for (uint32_t step = 1u; step < 32u; step <<= 1) {
        for (uint32_t i = 0u; i < 32u; i += (step << 1)) {
            for (uint32_t j = 0u; j < step; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) x[i] *= kRkvInvSqrt32;
}

static inline void rkv_flip_signs_reg32(thread float (&x)[32], uint32_t g) {
    const uint32_t w = rkv_sign_word(g);
    for (uint32_t i = 0u; i < 32u; ++i) {
        x[i] = as_type<float>(as_type<uint32_t>(x[i]) ^ (((w >> i) & 1u) << 31));
    }
}

static inline float4 rkv_unpack_u2_f4(uint2 v) {
    float f0, f1, f2, f3;
    hix2_unpack_h2_word(v.x, f0, f1);
    hix2_unpack_h2_word(v.y, f2, f3);
    return float4(f0, f1, f2, f3);
}

// Pure predicate for self-verifying S4+W32 exact-FP16 side-slot tags (tag == kp + 1u).
static inline bool rkv_prot_slot(
    uint32_t kp,
    device const uint32_t* tags_kh,
    uint32_t sink_rows,
    uint32_t win_cap,
    thread uint32_t& out_slot) {
    if (tags_kh == nullptr) return false;
    const uint32_t want = kp + 1u;
    if (kp < sink_rows) {
        if (tags_kh[kp] == want) {
            out_slot = kp;
            return true;
        }
        return false;
    }
    if (win_cap > 0u) {
        const uint32_t slot = sink_rows + (kp % win_cap);
        if (tags_kh[slot] == want) {
            out_slot = slot;
            return true;
        }
    }
    return false;
}

template <uint32_t Bits, uint32_t Dim>
static inline float rkv_gqa_dot_k_rec_tg(
    threadgroup const uint8_t* k_rec, uint32_t g, uint32_t tl,
    uint2 qp, uint32_t q_i8, float q_sc, float q_bias, bool use_hi4) {
    uint32_t kw = 0u;
    float ksc = 0.0f;
    rkv_decode_x4_i8_tg<Bits, Dim>(k_rec, g, tl, kw, ksc);
    if (use_hi4) {
        const int32_t gd = hix2_dot_i8x4_s16(q_i8, kw, 0);
        return ksc * metal::fma(q_sc, float(gd), q_bias);
    }
    const uint2 kh2 = rkv_i8x4_to_h2_pair<Bits>(kw, ksc);
    float dot = 0.0f;
    dot = hix2_dot2_u32(qp.x, kh2.x, dot);
    return hix2_dot2_u32(qp.y, kh2.y, dot);
}

template <uint32_t Bits, uint32_t Dim>
static inline void rkv_gqa_acc_v_rec_tg(
    threadgroup const uint8_t* v_rec, uint32_t g, uint32_t tl,
    float w, bool use_hi4, thread float (&acc)[4], thread float& zp_acc) {
    uint32_t vw = 0u;
    float vsc = 0.0f;
    rkv_decode_x4_i8_tg<Bits, Dim>(v_rec, g, tl, vw, vsc);
    if (use_hi4) {
        const float w_sc = w * vsc;
        zp_acc = metal::fma(w_sc, -127.5f, zp_acc);
        const uint32_t vwu = vw ^ 0x80808080u;
        acc[0] = metal::fma(w_sc, float(vwu & 0xFFu), acc[0]);
        acc[1] = metal::fma(w_sc, float((vwu >> 8) & 0xFFu), acc[1]);
        acc[2] = metal::fma(w_sc, float((vwu >> 16) & 0xFFu), acc[2]);
        acc[3] = metal::fma(w_sc, float(vwu >> 24), acc[3]);
    } else {
        const float4 vf = rkv_i8x4_to_f4<Bits>(vw, vsc);
        acc[0] = metal::fma(w, vf.x, acc[0]);
        acc[1] = metal::fma(w, vf.y, acc[1]);
        acc[2] = metal::fma(w, vf.z, acc[2]);
        acc[3] = metal::fma(w, vf.w, acc[3]);
    }
}

template <uint32_t KBits, uint32_t VBits, uint32_t Dim>
static inline float rkv_gqa_prot_or_fallback_b4(
    bool hit_prot,
    uint32_t pslot,
    device const uint16_t* side_k,
    device const uint16_t* side_v,
    device const uint8_t* k_rec_fb,
    device const uint8_t* v_rec_fb,
    uint32_t qp_u0,
    uint32_t qp_u1,
    thread const float (&qf)[4],
    uint32_t g,
    uint32_t tl,
    uint32_t lane,
    float attn_scale_l2,
    thread float (&vf_out)[4]) {
    if (hit_prot) {
        const uint64_t soff = uint64_t(pslot) * Dim + lane * 4u;
        const uint2 kp2 = *reinterpret_cast<device const uint2*>(side_k + soff);
        const uint2 vp2 = *reinterpret_cast<device const uint2*>(side_v + soff);
        float dot = 0.0f;
        dot = hix2_dot2_u32(qp_u0, kp2.x, dot);
        dot = hix2_dot2_u32(qp_u1, kp2.y, dot);
        const float4 vf = rkv_unpack_u2_f4(vp2);
        vf_out[0] = vf.x; vf_out[1] = vf.y; vf_out[2] = vf.z; vf_out[3] = vf.w;
        return rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
    }
    uint32_t kw = 0u, vw = 0u;
    float ksc = 0.0f, vsc = 0.0f;
    rkv_decode_x4_i8_dev<KBits, Dim>(k_rec_fb, g, tl, kw, ksc);
    rkv_decode_x4_i8_dev<VBits, Dim>(v_rec_fb, g, tl, vw, vsc);
    const uint2 kh2 = rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
    float qr0 = qf[0], qr1 = qf[1], qr2 = qf[2], qr3 = qf[3];
    rkv_fwht32_fwd_b4(qr0, qr1, qr2, qr3, g, lane);
    float dot = 0.0f;
    dot = hix2_dot2_u32(rkv_gqa_pack_h2(qr0, qr1), kh2.x, dot);
    dot = hix2_dot2_u32(rkv_gqa_pack_h2(qr2, qr3), kh2.y, dot);
    const float4 vf = rkv_i8x4_to_f4<VBits>(vw, vsc);
    vf_out[0] = vf.x; vf_out[1] = vf.y; vf_out[2] = vf.z; vf_out[3] = vf.w;
    rkv_fwht32_inv_b4(vf_out[0], vf_out[1], vf_out[2], vf_out[3], g, lane);
    return rkv_wave_sum_asc_f32(dot) * attn_scale_l2;
}

static inline float rkv_gqa_online_softmax_step(
    float sc_l2,
    thread float& m_l2,
    thread float& l_sum,
    thread float (&acc)[4],
    thread float& zp_acc,
    bool use_hi4) {
    if (sc_l2 > m_l2) {
        const float alpha = (m_l2 > -1.0e29f) ? metal::exp2(m_l2 - sc_l2) : 0.0f;
        l_sum *= alpha;
        acc[0] *= alpha; acc[1] *= alpha; acc[2] *= alpha; acc[3] *= alpha;
        if (use_hi4) zp_acc *= alpha;
        m_l2 = sc_l2;
        return 1.0f;
    }
    return metal::exp2(sc_l2 - m_l2);
}

// Cooperative D=128 split-KV attention core (shared by Muse-Glimmer-1.5 and LFM3).
// - Glimmer: QPerCta=8 (256t, 1 key/wave load)
// - LFM3:    QPerCta=4 (128t, 2 keys/wave load)
// Both write exact (m_nat, l_sum, acc[128]) partials matching *_attn_combine_f16,
// and LFM3 also supports direct_out = (n_splits == 1 && partial_va == 0) with sigmoid(gate).
template <uint32_t KBits, uint32_t VBits, bool UseHi4, uint32_t QPerCta, uint32_t TileK>
struct RkvGqaD128Lds {
    enum : uint32_t {
        kKBytes = rkv_gqa_rec_bytes<KBits, 128u>(),
        kVBytes = rkv_gqa_rec_bytes<VBits, 128u>(),
        kKStride = (kKBytes + 15u) & ~15u,
        kVStride = (kVBytes + 15u) & ~15u,
    };
    uint8_t s_k[2][TileK][kKStride];
    uint8_t s_v[2][TileK][kVStride];
};

// Fast cooperative D=128 tiled prefill (BR=32/gqa, BC=32, 128t = 4 Wave32s).
// Shared by Muse-Glimmer-1.5 and LFM3:
//   - 32 Q-rows live simultaneously (r = tid >> 2, g = tid & 3u, 4 lanes/row -> 2 shuffles/tile)
//   - Pure register 32-elem FWHT-32 on Q (once at start) and O (once at end, zero shuffles)
//   - Half-precision Qs[32][136], Ks[32][136], Vt[128][36], Ps[32][36] (28,288 B < 32 KiB)
//   - Vectorized uint4/half2 dot2 QK^T (8 keys/iter) and PV (32 dims/iter) matching fp16 speed!
constant constexpr uint32_t kRkvGqaPfFastBC = 32u;
constant constexpr uint32_t kRkvGqaPfQKStride = 136u;
constant constexpr uint32_t kRkvGqaPfVtStride = 36u;
constant constexpr uint32_t kRkvGqaPfPStride = 36u;

template <uint32_t KBits, uint32_t VBits, bool IsSplit>
struct alignas(16) RkvGqaPfD128Lds {
    uint16_t Qs[kRkvGqaPfRows * kRkvGqaPfQKStride];   // 8,704 B (8704 % 16 == 0)
    uint16_t Ks[kRkvGqaPfFastBC * kRkvGqaPfQKStride]; // 8,704 B (8704 % 16 == 0)
    uint16_t Vt[128u * kRkvGqaPfVtStride];            // 9,216 B
    uint16_t Ps[kRkvGqaPfRows * kRkvGqaPfPStride];    // 2,304 B
}; // Total = 28,928 B (< 32 KiB Metal limit)

template <uint32_t KBits, uint32_t VBits, bool IsSplit, typename ResolveKvFn, typename StoreOutFn>
static inline void rkv_gqa_prefill_d128_impl(
    device const uint16_t* q_base,
    uint32_t t0,
    uint32_t m_tokens,
    uint32_t n_q,
    uint32_t kv_h,
    uint32_t gqa,
    uint32_t pos_start,
    uint32_t window,
    uint32_t sp,
    uint32_t num_splits,
    float attn_scale_l2,
    uint32_t tid,
    threadgroup RkvGqaPfD128Lds<KBits, VBits, IsSplit>& lds,
    ResolveKvFn resolve_kv_fn,
    StoreOutFn store_out_fn) {
    if (gqa == 0u || gqa > 16u || t0 >= m_tokens) return;
    const uint32_t chunk_br = kRkvGqaPfRows / gqa;
    const uint32_t ntok = (m_tokens - t0 < chunk_br) ? (m_tokens - t0) : chunk_br;
    const uint32_t active_rows = ntok * gqa;

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX 32x32x128 FlashAttention (SG=4, 128t — zero Zig/caller changes across
    // Muse-Glimmer-1.5, LFM3-1.7B, and Qwen4-35B-A3B). Reuses RkvGqaPfD128Lds directly:
    //   tg_q   = Qs (8,192 B / 8,704 B), tg_k = Ks (8,192 B / 8,704 B)
    //   tg_s   = Vt[0..2047] (4,096 B), tg_alpha/m/l = Vt[2048..2239] (384 B)
    //   tg_p   = Ps[0..1023] (2,048 B / 2,304 B)
    //   ofp    = float*(Qs) (16,384 B <= Qs+Ks = 17,408 B contiguous)
    {
        threadgroup half* tg_q = reinterpret_cast<threadgroup half*>(lds.Qs);
        threadgroup half* tg_k = reinterpret_cast<threadgroup half*>(lds.Ks);
        threadgroup float* tg_s = reinterpret_cast<threadgroup float*>(lds.Vt);
        threadgroup half* tg_p = reinterpret_cast<threadgroup half*>(lds.Ps);
        threadgroup float* tg_alpha = reinterpret_cast<threadgroup float*>(lds.Vt + 2048u);
        threadgroup float* tg_m = reinterpret_cast<threadgroup float*>(lds.Vt + 2112u);
        threadgroup float* tg_l = reinterpret_cast<threadgroup float*>(lds.Vt + 2176u);

        const uint32_t row0 = tid >> 2;
        const uint32_t grp0 = tid & 3u;
        threadgroup uint4* qd = reinterpret_cast<threadgroup uint4*>(tg_q + row0 * 128u + grp0 * 32u);
        if (row0 < active_rows) {
            const uint32_t tq = row0 / gqa;
            const uint32_t q_h = kv_h * gqa + (row0 - tq * gqa);
            float qv[32];
            device const uint4* qp = reinterpret_cast<device const uint4*>(
                q_base + (uint64_t(t0 + tq) * n_q + q_h) * 128u + grp0 * 32u);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint4 w = qp[u];
                const half2 h0 = as_type<half2>(w.x), h1 = as_type<half2>(w.y), h2 = as_type<half2>(w.z), h3 = as_type<half2>(w.w);
                qv[u * 8u + 0u] = float(h0.x); qv[u * 8u + 1u] = float(h0.y);
                qv[u * 8u + 2u] = float(h1.x); qv[u * 8u + 3u] = float(h1.y);
                qv[u * 8u + 4u] = float(h2.x); qv[u * 8u + 5u] = float(h2.y);
                qv[u * 8u + 6u] = float(h3.x); qv[u * 8u + 7u] = float(h3.y);
            }
            rkv_flip_signs_reg32(qv, grp0);
            rkv_fwht32_reg32_butterfly(qv);
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                qd[u] = uint4(
                    rkv_gqa_pack_h2(qv[u * 8u + 0u], qv[u * 8u + 1u]),
                    rkv_gqa_pack_h2(qv[u * 8u + 2u], qv[u * 8u + 3u]),
                    rkv_gqa_pack_h2(qv[u * 8u + 4u], qv[u * 8u + 5u]),
                    rkv_gqa_pack_h2(qv[u * 8u + 6u], qv[u * 8u + 7u]));
            }
        } else {
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) qd[u] = uint4(0u);
        }

        const uint32_t first_pos = pos_start + t0;
        const uint32_t kv_hi = pos_start + t0 + ntok;
        const uint32_t kv_lo = (window != 0u && first_pos >= window) ? (first_pos + 1u - window) : 0u;
        const uint32_t total_keys = (kv_hi > kv_lo) ? (kv_hi - kv_lo) : 0u;
        const uint32_t c0 = IsSplit ? (kv_lo + uint32_t((uint64_t(total_keys) * sp) / num_splits)) : kv_lo;
        const uint32_t c1 = IsSplit ? (kv_lo + uint32_t((uint64_t(total_keys) * (sp + 1u)) / num_splits)) : kv_hi;

        constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
            32, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroups<4>> pv_op;
        using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        auto pv_cT = pv_op.template get_destination_cooperative_tensor<TgMat, TgMat, float>();
        constexpr uint16_t PV_CAP = 32u;
        uint8_t pv_lm[PV_CAP];
        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (pv_cT.is_valid_element(i)) {
                pv_cT[i] = 0.0f;
                pv_lm[i] = uint8_t(pv_cT.get_multidimensional_index(i)[1]);
            } else {
                pv_lm[i] = 0u;
            }
        }

        struct RkvKvLoader {
            ResolveKvFn resolve_fn;
            uint32_t c1_lim;
            bool ok_ld;
            device const uint8_t* v_rec;
            uint2 vreg[8];

            inline void resolve_meta(uint32_t, uint32_t, uint32_t) {}

            inline void load_k(uint32_t k0, uint32_t tile_len, uint32_t t, threadgroup half* dst) {
                const uint32_t key_ld = t >> 2;
                const uint32_t grp_ld = t & 3u;
                ok_ld = (key_ld < tile_len) && ((k0 + key_ld) < c1_lim);
                device const uint8_t* k_rec = nullptr;
                v_rec = nullptr;
                threadgroup uint2* kd = reinterpret_cast<threadgroup uint2*>(dst + key_ld * 128u + grp_ld * 32u);
                if (ok_ld) {
                    resolve_fn(k0 + key_ld, k_rec, v_rec);
                    #pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        uint32_t kw = 0u;
                        float ksc = 0.0f;
                        rkv_decode_x4_i8_dev<KBits, 128u>(k_rec, grp_ld, u, kw, ksc);
                        kd[u] = rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) kd[u] = uint2(0u);
                }
            }

            inline void prefetch_v(uint32_t t) {
                const uint32_t grp_ld = t & 3u;
                if (ok_ld) {
                    #pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) {
                        uint32_t vw = 0u;
                        float vsc = 0.0f;
                        rkv_decode_x4_i8_dev<VBits, 128u>(v_rec, grp_ld, u, vw, vsc);
                        vreg[u] = rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t u = 0u; u < 8u; ++u) vreg[u] = uint2(0u);
                }
            }

            inline void store_v(uint32_t t, threadgroup half* dst) {
                const uint32_t key_ld = t >> 2;
                const uint32_t grp_ld = t & 3u;
                threadgroup uint2* vd = reinterpret_cast<threadgroup uint2*>(dst + key_ld * 128u + grp_ld * 32u);
                #pragma unroll
                for (uint32_t u = 0u; u < 8u; ++u) vd[u] = vreg[u];
            }
        } loader{resolve_kv_fn, c1, false, nullptr, {}};

        float m_cur[8], l_cur[8];
        nax_fa_32x32_d128_loop<4u>(
            c0, c1, t0, m_tokens, pos_start, window, gqa, active_rows, attn_scale_l2, tid,
            tg_q, tg_k, tg_s, tg_p, tg_alpha, loader, m_cur, l_cur, pv_cT, pv_lm);

        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        threadgroup float* ofp = reinterpret_cast<threadgroup float*>(lds.Qs);
        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (pv_cT.is_valid_element(i)) {
                auto cd = pv_cT.get_multidimensional_index(i);
                ofp[uint32_t(cd[1]) * 128u + uint32_t(cd[0])] = pv_cT[i];
            }
        }
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t r = wave * 8u + g;
            if (lane == 0u) {
                tg_m[r] = m_cur[g];
                tg_l[r] = l_cur[g];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 < active_rows) {
            threadgroup float* op = ofp + row0 * 128u + grp0 * 32u;
            float ov[32];
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) ov[i] = op[i];
            rkv_fwht32_reg32_butterfly(ov);
            rkv_flip_signs_reg32(ov, grp0);
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) op[i] = ov[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t n_iters = (active_rows + 3u) >> 2;
        for (uint32_t ri = 0u; ri < n_iters; ++ri) {
            const uint32_t rr = ri * 4u + wave;
            if (rr >= active_rows) continue;
            threadgroup const float* op = ofp + rr * 128u + lane * 4u;
            float o4[4] = { op[0], op[1], op[2], op[3] };
            const uint32_t tq = rr / gqa;
            const uint32_t qg = rr - tq * gqa;
            store_out_fn(t0 + tq, kv_h * gqa + qg, lane, tg_m[rr], tg_l[rr], o4);
        }
        return;
    }
#endif

    // 1. Load Q[32][128] once: 1 thread per (row, grp32) -> 0-shuffle in-register FWHT-32.
    {
        const uint32_t row = tid >> 2;
        const uint32_t grp = tid & 3u;
        float qv[32];
        if (row < active_rows) {
            const uint32_t tq = row / gqa;
            const uint32_t qg = row - tq * gqa;
            const uint32_t q_h = kv_h * gqa + qg;
            device const uint4* qp = reinterpret_cast<device const uint4*>(
                q_base + (uint64_t(t0 + tq) * n_q + q_h) * 128u + grp * 32u);
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint4 w = qp[u];
                const half2 h0 = as_type<half2>(w.x);
                const half2 h1 = as_type<half2>(w.y);
                const half2 h2 = as_type<half2>(w.z);
                const half2 h3 = as_type<half2>(w.w);
                qv[u * 8u + 0u] = float(h0.x); qv[u * 8u + 1u] = float(h0.y);
                qv[u * 8u + 2u] = float(h1.x); qv[u * 8u + 3u] = float(h1.y);
                qv[u * 8u + 4u] = float(h2.x); qv[u * 8u + 5u] = float(h2.y);
                qv[u * 8u + 6u] = float(h3.x); qv[u * 8u + 7u] = float(h3.y);
            }
            rkv_flip_signs_reg32(qv, grp);
            rkv_fwht32_reg32_butterfly(qv);
            threadgroup uint4* qd = reinterpret_cast<threadgroup uint4*>(&lds.Qs[row * kRkvGqaPfQKStride + grp * 32u]);
            for (uint32_t u = 0u; u < 4u; ++u) {
                qd[u] = uint4(
                    rkv_gqa_pack_h2(qv[u * 8u + 0u], qv[u * 8u + 1u]),
                    rkv_gqa_pack_h2(qv[u * 8u + 2u], qv[u * 8u + 3u]),
                    rkv_gqa_pack_h2(qv[u * 8u + 4u], qv[u * 8u + 5u]),
                    rkv_gqa_pack_h2(qv[u * 8u + 6u], qv[u * 8u + 7u]));
            }
        } else {
            threadgroup uint4* qd = reinterpret_cast<threadgroup uint4*>(&lds.Qs[row * kRkvGqaPfQKStride + grp * 32u]);
            for (uint32_t u = 0u; u < 4u; ++u) qd[u] = uint4(0u);
        }
    }

    // 4 lanes per query row (exact match with lfm3_block.metal hix2_lfm3_attn_tiled_f16!).
    const uint32_t r = tid >> 2;
    const uint32_t g = tid & 3u;
    const uint32_t tq_r = r / gqa;
    const bool row_ok = (r < active_rows);
    const uint32_t pos = pos_start + t0 + tq_r;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;

    const uint32_t first_pos = pos_start + t0;
    const uint32_t kv_hi = pos_start + t0 + ntok;
    const uint32_t kv_lo = (window != 0u && first_pos >= window) ? (first_pos + 1u - window) : 0u;
    const uint32_t total_keys = (kv_hi > kv_lo) ? (kv_hi - kv_lo) : 0u;
    const uint32_t c0 = IsSplit ? (kv_lo + uint32_t((uint64_t(total_keys) * sp) / num_splits)) : kv_lo;
    const uint32_t c1 = IsSplit ? (kv_lo + uint32_t((uint64_t(total_keys) * (sp + 1u)) / num_splits)) : kv_hi;

    float acc[32];
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kRkvGqaPfFastBC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Cooperative load+dequant of 32 K/V records (128 threads -> 1 (key, grp32) per thread).
        const uint32_t key_ld = tid >> 2;
        const uint32_t grp_ld = tid & 3u;
        const uint32_t kp_ld = tile0 + key_ld;
        if (kp_ld < c1) {
            device const uint8_t* k_rec = nullptr;
            device const uint8_t* v_rec = nullptr;
            resolve_kv_fn(kp_ld, k_rec, v_rec);
            threadgroup uint2* kd = reinterpret_cast<threadgroup uint2*>(&lds.Ks[key_ld * kRkvGqaPfQKStride + grp_ld * 32u]);
            const uint32_t base_c = grp_ld * 32u;
            for (uint32_t t = 0u; t < 8u; ++t) {
                uint32_t kw = 0u, vw = 0u;
                float ksc = 0.0f, vsc = 0.0f;
                rkv_decode_x4_i8_dev<KBits, 128u>(k_rec, grp_ld, t, kw, ksc);
                rkv_decode_x4_i8_dev<VBits, 128u>(v_rec, grp_ld, t, vw, vsc);
                kd[t] = rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                const uint2 vh = rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                const uint32_t c0v = base_c + t * 4u;
                lds.Vt[(c0v + 0u) * kRkvGqaPfVtStride + key_ld] = uint16_t(vh.x & 0xFFFFu);
                lds.Vt[(c0v + 1u) * kRkvGqaPfVtStride + key_ld] = uint16_t(vh.x >> 16);
                lds.Vt[(c0v + 2u) * kRkvGqaPfVtStride + key_ld] = uint16_t(vh.y & 0xFFFFu);
                lds.Vt[(c0v + 3u) * kRkvGqaPfVtStride + key_ld] = uint16_t(vh.y >> 16);
            }
        } else {
            threadgroup uint4* kd4 = reinterpret_cast<threadgroup uint4*>(&lds.Ks[key_ld * kRkvGqaPfQKStride + grp_ld * 32u]);
            for (uint32_t u = 0u; u < 4u; ++u) kd4[u] = uint4(0u);
            const uint32_t base_c = grp_ld * 32u;
            for (uint32_t d = 0u; d < 32u; ++d) lds.Vt[(base_c + d) * kRkvGqaPfVtStride + key_ld] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // QK^T via half2 dot2 over uint4 (8 keys/thread, 16 steps).
        float s[8];
        for (int j = 0; j < 8; ++j) s[j] = 0.0f;
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&lds.Qs[r * kRkvGqaPfQKStride + c * 8u]);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&lds.Ks[(g + 4u * j) * kRkvGqaPfQKStride + c * 8u]);
                s[j] = hix2_dot_u4_f16(qv, kv, s[j]);
            }
        }
        float mx = -INFINITY;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool valid = row_ok && (kp < c1) && (kp <= pos) && (window == 0u || kp >= row_lo);
            s[j] = valid ? (s[j] * attn_scale_l2) : -INFINITY;
            mx = metal::max(mx, s[j]);
        }
        mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(1u)));
        mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(2u)));
        const float m_new = metal::max(m_run, mx);
        const bool live = (m_new != -INFINITY);
        const float corr = (live && m_run != -INFINITY) ? metal::exp2(m_run - m_new) : (live ? 0.0f : 1.0f);
        float lsum = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits((live && s[j] != -INFINITY) ? metal::exp2(s[j] - m_new) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            lds.Ps[r * kRkvGqaPfPStride + g + 4u * j] = ph;
        }
        lsum += metal::simd_shuffle_xor(lsum, ushort(1u));
        lsum += metal::simd_shuffle_xor(lsum, ushort(2u));
        l_run = l_run * corr + lsum;
        m_run = m_new;
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // PV via half2 dot2 (32 dims/thread, 16 half2 pairs).
        for (uint32_t i = 0u; i < kRkvGqaPfFastBC / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<threadgroup const uint32_t*>(&lds.Ps[r * kRkvGqaPfPStride + 2u * i]);
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<threadgroup const uint32_t*>(&lds.Vt[(g + 4u * j) * kRkvGqaPfVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    // Reuse contiguous Qs+Ks (17,408 B >= 32*132*4 = 16,896 B) for FP32 inv FWHT-32.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t j = 0u; j < 32u; ++j) {
        reinterpret_cast<threadgroup float*>(lds.Qs)[r * 132u + g + 4u * j] = acc[j];
    }
    if (g == 0u) {
        reinterpret_cast<threadgroup float*>(lds.Ps)[r * 2u + 0u] = m_run;
        reinterpret_cast<threadgroup float*>(lds.Ps)[r * 2u + 1u] = l_run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint32_t row = tid >> 2;
        const uint32_t grp = tid & 3u;
        if (row < active_rows) {
            threadgroup float* op = reinterpret_cast<threadgroup float*>(lds.Qs) + row * 132u + grp * 32u;
            float ov[32];
            for (uint32_t i = 0u; i < 32u; ++i) ov[i] = op[i];
            rkv_fwht32_reg32_butterfly(ov);
            rkv_flip_signs_reg32(ov, grp);
            for (uint32_t i = 0u; i < 32u; ++i) op[i] = ov[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store via existing store_out_fn(tok, q_h, lane, m_r, l_r, of[4]) contract: 4 rows per iteration, 1 wave/row!
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_iters = (active_rows + 3u) >> 2;
    for (uint32_t ri = 0u; ri < n_iters; ++ri) {
        const uint32_t rr = ri * 4u + wave;
        if (rr >= active_rows) continue;
        threadgroup const float* op = reinterpret_cast<threadgroup const float*>(lds.Qs) + rr * 132u + lane * 4u;
        float o4[4] = { op[0], op[1], op[2], op[3] };
        const float mr = reinterpret_cast<threadgroup const float*>(lds.Ps)[rr * 2u + 0u];
        const float lr = reinterpret_cast<threadgroup const float*>(lds.Ps)[rr * 2u + 1u];
        const uint32_t tq = rr / gqa;
        const uint32_t qg = rr - tq * gqa;
        store_out_fn(t0 + tq, kv_h * gqa + qg, lane, mr, lr, o4);
    }
}

} // namespace hix2_metal
