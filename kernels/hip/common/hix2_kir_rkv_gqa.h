#pragma once

// Shared HIX2-KIR rotated KV-cache (HI2-KV) helpers for GQA/MQA attention readers
// (Mistral-5 DSA, Inkling-2, Qwen4 follow-ups).
// Zero raw arch #ifdefs; RDNA2 native dot8 dispatched via hix2_kir::kTargetArch.has_dot8_i4.

#include "hix2_kir_rkv.h"

namespace hix2_kir {

__device__ __forceinline__ uint32_t rkv_gqa_pack_h2(float a, float b) {
    return static_cast<uint32_t>(hix2_f2h_bits(a)) |
           (static_cast<uint32_t>(hix2_f2h_bits(b)) << 16);
}

__device__ __forceinline__ uint32_t rkv_gqa_pack_i8x4(int32_t k0, int32_t k1, int32_t k2, int32_t k3) {
    return (static_cast<uint32_t>(k0) & 0xFFu) |
           ((static_cast<uint32_t>(k1) & 0xFFu) << 8) |
           ((static_cast<uint32_t>(k2) & 0xFFu) << 16) |
           ((static_cast<uint32_t>(k3) & 0xFFu) << 24);
}

__device__ __forceinline__ bool rkv_gqa_valid_mode(uint32_t kv_mode) {
    return kv_mode == HIX2_KV_MODE_HI2_8B ||
           kv_mode == HIX2_KV_MODE_HI2_6B ||
           kv_mode == HIX2_KV_MODE_HI2_5B ||
           kv_mode == HIX2_KV_MODE_HI2_4B ||
           kv_mode == HIX2_KV_MODE_HI4_KV;
}

__device__ __forceinline__ uint32_t rkv_gqa_k_mode(uint32_t kv_mode) {
    return (kv_mode == HIX2_KV_MODE_HI2_5B) ? HIX2_KV_MODE_HI2_6B : kv_mode;
}

__device__ __forceinline__ uint32_t rkv_gqa_v_mode(uint32_t kv_mode) {
    return (kv_mode == HIX2_KV_MODE_HI2_5B) ? HIX2_KV_MODE_HI2_4B : kv_mode;
}

// Bit-identical FWHT-32 for 4 contiguous elements/lane (8 lanes/group, 3 shuffles).
__device__ __forceinline__ void rkv_fwht32_b4(float& x0, float& x1, float& x2, float& x3, uint32_t lane) {
    float a0 = x0 + x1, a1 = x0 - x1;
    float a2 = x2 + x3, a3 = x2 - x3;
    x0 = a0 + a2; x1 = a1 + a3;
    x2 = a0 - a2; x3 = a1 - a3;

    float p0 = shfl_xor_f32<1>(x0), p1 = shfl_xor_f32<1>(x1);
    float p2 = shfl_xor_f32<1>(x2), p3 = shfl_xor_f32<1>(x3);
    const bool s4 = (lane & 1u) != 0u;
    x0 = s4 ? (p0 - x0) : (x0 + p0); x1 = s4 ? (p1 - x1) : (x1 + p1);
    x2 = s4 ? (p2 - x2) : (x2 + p2); x3 = s4 ? (p3 - x3) : (x3 + p3);

    p0 = shfl_xor_f32<2>(x0); p1 = shfl_xor_f32<2>(x1);
    p2 = shfl_xor_f32<2>(x2); p3 = shfl_xor_f32<2>(x3);
    const bool s8 = (lane & 2u) != 0u;
    x0 = s8 ? (p0 - x0) : (x0 + p0); x1 = s8 ? (p1 - x1) : (x1 + p1);
    x2 = s8 ? (p2 - x2) : (x2 + p2); x3 = s8 ? (p3 - x3) : (x3 + p3);

    p0 = shfl_xor_f32<4>(x0); p1 = shfl_xor_f32<4>(x1);
    p2 = shfl_xor_f32<4>(x2); p3 = shfl_xor_f32<4>(x3);
    const bool s16 = (lane & 4u) != 0u;
    x0 = (s16 ? (p0 - x0) : (x0 + p0)) * kRkvInvSqrt32;
    x1 = (s16 ? (p1 - x1) : (x1 + p1)) * kRkvInvSqrt32;
    x2 = (s16 ? (p2 - x2) : (x2 + p2)) * kRkvInvSqrt32;
    x3 = (s16 ? (p3 - x3) : (x3 + p3)) * kRkvInvSqrt32;
}

__device__ __forceinline__ void rkv_flip_signs_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    const uint32_t w = rkv_sign_word(g) >> ((lane & 7u) * 4u);
    x0 = __uint_as_float(__float_as_uint(x0) ^ (((w >> 0) & 1u) << 31));
    x1 = __uint_as_float(__float_as_uint(x1) ^ (((w >> 1) & 1u) << 31));
    x2 = __uint_as_float(__float_as_uint(x2) ^ (((w >> 2) & 1u) << 31));
    x3 = __uint_as_float(__float_as_uint(x3) ^ (((w >> 3) & 1u) << 31));
}

__device__ __forceinline__ void rkv_fwht32_fwd_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
}

__device__ __forceinline__ void rkv_fwht32_inv_b4(float& x0, float& x1, float& x2, float& x3, uint32_t g, uint32_t lane) {
    rkv_fwht32_b4(x0, x1, x2, x3, lane);
    rkv_flip_signs_b4(x0, x1, x2, x3, g, lane);
}

// Decode 4 contiguous elements (t = lane & 7) in group `g` from an LDS/global HI2-KV record.
template <uint32_t Bits, uint32_t Dim>
__device__ __forceinline__ void rkv_decode_x4_i8_rec(
    const uint8_t* rec, uint32_t g, uint32_t t,
    uint32_t& out_i8x4, float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<const uint32_t*>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + Dim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = Dim >> 1;
    const uint16_t pk = *reinterpret_cast<const uint16_t*>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff =
        (Bits == 6u) ? (kLoBytes + (Dim >> 2)) :
        (Bits == 5u) ? (kLoBytes + (Dim >> 3)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<const uint32_t*>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (static_cast<int32_t>(u0) - 64) : static_cast<int32_t>(u0);
        q1 = (u1 >= 32u) ? (static_cast<int32_t>(u1) - 64) : static_cast<int32_t>(u1);
        q2 = (u2 >= 32u) ? (static_cast<int32_t>(u2) - 64) : static_cast<int32_t>(u2);
        q3 = (u3 >= 32u) ? (static_cast<int32_t>(u3) - 64) : static_cast<int32_t>(u3);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<const uint32_t*>(rec + kLoBytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (static_cast<int32_t>(u0) - 32) : static_cast<int32_t>(u0);
        q1 = (u1 >= 16u) ? (static_cast<int32_t>(u1) - 32) : static_cast<int32_t>(u1);
        q2 = (u2 >= 16u) ? (static_cast<int32_t>(u2) - 32) : static_cast<int32_t>(u2);
        q3 = (u3 >= 16u) ? (static_cast<int32_t>(u3) - 32) : static_cast<int32_t>(u3);
    } else {
        q0 = (u0 >= 8u) ? (static_cast<int32_t>(u0) - 16) : static_cast<int32_t>(u0);
        q1 = (u1 >= 8u) ? (static_cast<int32_t>(u1) - 16) : static_cast<int32_t>(u1);
        q2 = (u2 >= 8u) ? (static_cast<int32_t>(u2) - 16) : static_cast<int32_t>(u2);
        q3 = (u3 >= 8u) ? (static_cast<int32_t>(u3) - 16) : static_cast<int32_t>(u3);
    }
    out_i8x4 = rkv_gqa_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(rec + kScaleOff)[g]);
}

template <uint32_t Bits, uint32_t Dim>
__device__ __forceinline__ void rkv_decode_x4_i8_global(
    G_CPTR(uint8_t) rec, uint32_t g, uint32_t t,
    uint32_t& out_i8x4, float& out_sc) {
    if constexpr (Bits == 8u) {
        out_i8x4 = *reinterpret_cast<G_CPTR(uint32_t)>(rec + g * 32u + t * 4u);
        out_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(rec + Dim)[g]);
        return;
    }
    constexpr uint32_t kLoBytes = Dim >> 1;
    const uint16_t pk = *reinterpret_cast<G_CPTR(uint16_t)>(rec + g * 16u + t * 2u);
    uint32_t u0 = pk & 15u;
    uint32_t u1 = (pk >> 4) & 15u;
    uint32_t u2 = (pk >> 8) & 15u;
    uint32_t u3 = (pk >> 12) & 15u;
    int32_t q0, q1, q2, q3;
    constexpr uint32_t kScaleOff =
        (Bits == 6u) ? (kLoBytes + (Dim >> 2)) :
        (Bits == 5u) ? (kLoBytes + (Dim >> 3)) : kLoBytes;
    if constexpr (Bits == 6u) {
        const uint32_t hw = reinterpret_cast<G_CPTR(uint32_t)>(rec + kLoBytes)[g * 2u + (t >> 2)];
        const uint32_t hi16 = ((t & 1u) != 0u) ? (hw >> 16) : (hw & 0xFFFFu);
        const uint32_t sh = ((t >> 1) & 1u) * 4u;
        u0 |= ((hi16 >> (sh + 0u)) & 3u) << 4;
        u1 |= ((hi16 >> (sh + 2u)) & 3u) << 4;
        u2 |= ((hi16 >> (sh + 8u)) & 3u) << 4;
        u3 |= ((hi16 >> (sh + 10u)) & 3u) << 4;
        q0 = (u0 >= 32u) ? (static_cast<int32_t>(u0) - 64) : static_cast<int32_t>(u0);
        q1 = (u1 >= 32u) ? (static_cast<int32_t>(u1) - 64) : static_cast<int32_t>(u1);
        q2 = (u2 >= 32u) ? (static_cast<int32_t>(u2) - 64) : static_cast<int32_t>(u2);
        q3 = (u3 >= 32u) ? (static_cast<int32_t>(u3) - 64) : static_cast<int32_t>(u3);
    } else if constexpr (Bits == 5u) {
        const uint32_t m4 = (reinterpret_cast<G_CPTR(uint32_t)>(rec + kLoBytes)[g] >> (t * 4u)) & 15u;
        u0 |= ((m4 >> 0) & 1u) << 4;
        u1 |= ((m4 >> 1) & 1u) << 4;
        u2 |= ((m4 >> 2) & 1u) << 4;
        u3 |= ((m4 >> 3) & 1u) << 4;
        q0 = (u0 >= 16u) ? (static_cast<int32_t>(u0) - 32) : static_cast<int32_t>(u0);
        q1 = (u1 >= 16u) ? (static_cast<int32_t>(u1) - 32) : static_cast<int32_t>(u1);
        q2 = (u2 >= 16u) ? (static_cast<int32_t>(u2) - 32) : static_cast<int32_t>(u2);
        q3 = (u3 >= 16u) ? (static_cast<int32_t>(u3) - 32) : static_cast<int32_t>(u3);
    } else {
        q0 = (u0 >= 8u) ? (static_cast<int32_t>(u0) - 16) : static_cast<int32_t>(u0);
        q1 = (u1 >= 8u) ? (static_cast<int32_t>(u1) - 16) : static_cast<int32_t>(u1);
        q2 = (u2 >= 8u) ? (static_cast<int32_t>(u2) - 16) : static_cast<int32_t>(u2);
        q3 = (u3 >= 8u) ? (static_cast<int32_t>(u3) - 16) : static_cast<int32_t>(u3);
    }
    out_i8x4 = rkv_gqa_pack_i8x4(q0, q1, q2, q3);
    out_sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(rec + kScaleOff)[g]);
}

template <uint32_t Bits>
__device__ __forceinline__ uint2 rkv_i8x4_to_h2_pair(uint32_t kw, float sc) {
    constexpr float kBias = (Bits == 8u) ? 0.0f : 0.5f;
    const uint32_t kwu = kw ^ 0x80808080u;
    const float b_off = kBias - 128.0f;
    const float v0 = (static_cast<float>(kwu & 0xFFu) + b_off) * sc;
    const float v1 = (static_cast<float>((kwu >> 8) & 0xFFu) + b_off) * sc;
    const float v2 = (static_cast<float>((kwu >> 16) & 0xFFu) + b_off) * sc;
    const float v3 = (static_cast<float>(kwu >> 24) + b_off) * sc;
    return make_uint2(rkv_gqa_pack_h2(v0, v1), rkv_gqa_pack_h2(v2, v3));
}

// Pure predicate for self-verifying S4+W32 exact-FP16 side-slot tags (tag == kp + 1u).
__device__ __forceinline__ bool rkv_prot_slot(
    uint32_t kp,
    G_CPTR(uint32_t) tags_kh,
    uint32_t sink_rows,
    uint32_t win_cap,
    uint32_t& out_slot) {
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

// Exact Q8 = 16*q_hi + q_lo split (q in [-120, 119], q_lo in [-8, 7], q_hi in [-7, 7])
// paired across lane^1 so even lanes hold 8 packed nibbles matching raw LDS uint32_t K words.
__device__ __forceinline__ void rkv_q8_split_b4(
    float q0, float q1, float q2, float q3, float scale_mul, float mid_bias_k,
    uint32_t& out_q_hi, uint32_t& out_q_lo, float& out_q_sc, float& out_q_bias) {
    float fsum_unused = 0.0f;
    const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fsum_unused));
    out_q_sc = amax * (1.0f / 119.0f) * scale_mul;
    const float inv = (amax > 0.0f) ? (119.0f / amax) : 0.0f;
    const int32_t qi0 = max(-120, min(119, static_cast<int32_t>(rintf(q0 * inv))));
    const int32_t qi1 = max(-120, min(119, static_cast<int32_t>(rintf(q1 * inv))));
    const int32_t qi2 = max(-120, min(119, static_cast<int32_t>(rintf(q2 * inv))));
    const int32_t qi3 = max(-120, min(119, static_cast<int32_t>(rintf(q3 * inv))));
    const int32_t lo0 = ((qi0 + 8) & 15) - 8;
    const int32_t lo1 = ((qi1 + 8) & 15) - 8;
    const int32_t lo2 = ((qi2 + 8) & 15) - 8;
    const int32_t lo3 = ((qi3 + 8) & 15) - 8;
    const int32_t hi0 = (qi0 - lo0) >> 4;
    const int32_t hi1 = (qi1 - lo1) >> 4;
    const int32_t hi2 = (qi2 - lo2) >> 4;
    const int32_t hi3 = (qi3 - lo3) >> 4;
    const uint32_t lo16 = (static_cast<uint32_t>(lo0) & 15u) |
                          ((static_cast<uint32_t>(lo1) & 15u) << 4) |
                          ((static_cast<uint32_t>(lo2) & 15u) << 8) |
                          ((static_cast<uint32_t>(lo3) & 15u) << 12);
    const uint32_t hi16 = (static_cast<uint32_t>(hi0) & 15u) |
                          ((static_cast<uint32_t>(hi1) & 15u) << 4) |
                          ((static_cast<uint32_t>(hi2) & 15u) << 8) |
                          ((static_cast<uint32_t>(hi3) & 15u) << 12);
    out_q_lo = lo16 | (shfl_xor_u32<1>(lo16) << 16);
    out_q_hi = hi16 | (shfl_xor_u32<1>(hi16) << 16);
    const float qb_self = mid_bias_k * ((q0 + q1) + (q2 + q3)) * scale_mul;
    out_q_bias = qb_self + shfl_xor_f32<1>(qb_self);
}

} // namespace hix2_kir
