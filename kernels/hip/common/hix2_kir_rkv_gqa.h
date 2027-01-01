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

// ---------------------------------------------------------------------------
// Shared D=128, BC=32, 128-thread (4 Wave32), half16 FWHT-32, pure-sdot4
// tiled HI2-KV / HI4-KV prefill attention core.
// Generalizes #703 (qwen4_rkv_qsa.hip bm16_p1 algorithm) across GQA D=128
// models (Muse-Glimmer-1.5, LFM3, Inkling-2) with zero per-model duplication.
//   - 2 Q rows/thread (half16=0/1) with DPP row_xor<1> sharing K/V LDS reads
//   - K+V DRAM prefetched together (packed V in regs hides DRAM behind QK^T)
//   - 32 Q-rows/CTA (chunk_br = 32 / gqa, e.g. gqa=4 -> br=8, gqa=3 -> br=10)
//   - Bank-conflict-free padded sK_i8[32][36], sV_i8_t[32][4][8], sP_f32[32][40]
//   - Register-only online softmax (m_mine, l_mine) + DPP row_xor reductions
//   - Half-vector (16-elem + 1 DPP row_xor<1>) FWHT-32 on Q (start) and O (end)
// ---------------------------------------------------------------------------

constexpr uint32_t kRkvGqaPfBC = 32u;
constexpr uint32_t kRkvGqaPfD = 128u;
constexpr uint32_t kRkvGqaPfRows = 32u;
constexpr uint32_t kRkvGqaPfThreads = 128u;
constexpr uint32_t kRkvGqaPfKI8StrideU32 = 36u;
constexpr uint32_t kRkvGqaPfSStride = 40u;

template <int Mask>
__device__ __forceinline__ float rkv_gqa_dpp_row_xor_f32(float v) {
    static_assert(Mask >= 1 && Mask <= 15, "row_xmask requires 1..15");
    return __builtin_bit_cast(
        float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 + Mask, 0xF, 0xF, true));
}

template <int Mask>
__device__ __forceinline__ int32_t rkv_gqa_dpp_row_xor_i32(int32_t v) {
    static_assert(Mask >= 1 && Mask <= 15, "row_xmask requires 1..15");
    return __builtin_amdgcn_update_dpp(0, v, 0x160 + Mask, 0xF, 0xF, true);
}

template <int Mask>
__device__ __forceinline__ uint32_t rkv_gqa_dpp_row_xor_u32(uint32_t v) {
    static_assert(Mask >= 1 && Mask <= 15, "row_xmask requires 1..15");
    return static_cast<uint32_t>(
        __builtin_amdgcn_update_dpp(0, static_cast<int>(v), 0x160 + Mask, 0xF, 0xF, true));
}

template <int Mask>
__device__ __forceinline__ float rkv_gqa_dpp_row_max_f32(float v) {
    return fmaxf(v, rkv_gqa_dpp_row_xor_f32<Mask>(v));
}

__device__ __forceinline__ uint32_t rkv_gqa_pack_i8x4_f16x2(uint32_t h01, uint32_t h23, float inv) {
    using rkv_v2h = _Float16 __attribute__((ext_vector_type(2)));
    const rkv_v2h v01 = __builtin_bit_cast(rkv_v2h, h01);
    const rkv_v2h v23 = __builtin_bit_cast(rkv_v2h, h23);
    const uint32_t u0 = __float_as_uint(fmaf(static_cast<float>(v01[0]), inv, 12582912.0f));
    const uint32_t u1 = __float_as_uint(fmaf(static_cast<float>(v01[1]), inv, 12582912.0f));
    const uint32_t u2 = __float_as_uint(fmaf(static_cast<float>(v23[0]), inv, 12582912.0f));
    const uint32_t u3 = __float_as_uint(fmaf(static_cast<float>(v23[1]), inv, 12582912.0f));
    const uint32_t b01 = __builtin_amdgcn_perm(u1, u0, 0x0400u);
    const uint32_t b23 = __builtin_amdgcn_perm(u3, u2, 0x0400u);
    return __builtin_amdgcn_perm(b23, b01, 0x05040100u);
}

__device__ __forceinline__ void rkv_gqa_fwht32_half16(float x[16], uint32_t half16) {
    #pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; i += 2 * s) {
            #pragma unroll
            for (int j = 0; j < s; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + s];
                x[i + j] = a + b;
                x[i + j + s] = a - b;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float peer = rkv_gqa_dpp_row_xor_f32<1>(x[i]);
        const float y = (half16 == 0u) ? (x[i] + peer) : (peer - x[i]);
        x[i] = y * kRkvInvSqrt32;
    }
}

__device__ __forceinline__ void rkv_gqa_flip_signs_half16(float x[16], uint32_t g, uint32_t half16) {
    const uint32_t w = rkv_sign_word(g) >> (half16 * 16u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        x[i] = __uint_as_float(__float_as_uint(x[i]) ^ (((w >> i) & 1u) << 31));
    }
}

__device__ __forceinline__ void rkv_gqa_fwht32_fwd_half16(float x[16], uint32_t g, uint32_t half16) {
    rkv_gqa_flip_signs_half16(x, g, half16);
    rkv_gqa_fwht32_half16(x, half16);
}

__device__ __forceinline__ void rkv_gqa_fwht32_inv_half16(float x[16], uint32_t g, uint32_t half16) {
    rkv_gqa_fwht32_half16(x, half16);
    rkv_gqa_flip_signs_half16(x, g, half16);
}

template <uint32_t Bits>
__device__ __forceinline__ constexpr uint32_t rkv_gqa_rec_bytes_d128() {
    return (Bits == 8u) ? 136u : (Bits == 6u) ? 104u : (Bits == 5u) ? 88u : 72u;
}

template <uint32_t Bits, bool PlainInt8Per32 = false>
struct RkvGqaPackedG32 {
    uint4 lo;
    uint4 hi;
    uint2 hi6;
    uint16_t sc_h;
    uint32_t meta;
};

template <uint32_t Bits, bool PlainInt8Per32 = false>
__device__ __forceinline__ RkvGqaPackedG32<Bits, PlainInt8Per32> rkv_gqa_load_g32_packed_d128(G_CPTR(uint8_t) rec, uint32_t g) {
    RkvGqaPackedG32<Bits, PlainInt8Per32> p{};
    if constexpr (PlainInt8Per32) {
        G_CPTR(uint4) r4 = reinterpret_cast<G_CPTR(uint4)>(rec + g * 32u);
        p.lo = r4[0];
        p.hi = r4[1];
        p.meta = reinterpret_cast<G_CPTR(uint32_t)>(rec + 128u)[g];
    } else if constexpr (Bits == 8u) {
        G_CPTR(uint4) r4 = reinterpret_cast<G_CPTR(uint4)>(rec + g * 32u);
        p.lo = r4[0];
        p.hi = r4[1];
        p.sc_h = reinterpret_cast<G_CPTR(uint16_t)>(rec + 128u)[g];
    } else if constexpr (Bits == 6u) {
        p.lo = *reinterpret_cast<G_CPTR(uint4)>(rec + g * 16u);
        p.hi6 = *reinterpret_cast<G_CPTR(uint2)>(rec + 64u + g * 8u);
        p.sc_h = reinterpret_cast<G_CPTR(uint16_t)>(rec + 96u)[g];
    } else {
        p.lo = *reinterpret_cast<G_CPTR(uint4)>(rec + g * 16u);
        p.sc_h = reinterpret_cast<G_CPTR(uint16_t)>(rec + 64u)[g];
    }
    return p;
}

template <uint32_t Bits, bool PlainInt8Per32 = false>
__device__ __forceinline__ void rkv_gqa_unpack_g32_i8_d128(
    const RkvGqaPackedG32<Bits, PlainInt8Per32>& p,
    uint4& out0, uint4& out1, uint32_t& out_meta) {
    if constexpr (PlainInt8Per32) {
        out0 = p.lo;
        out1 = p.hi;
        out_meta = p.meta; // packed (f16 sc, f16 zp) for int8_per32
        return;
    }
    if constexpr (Bits == 8u) {
        out0 = p.lo;
        out1 = p.hi;
        out_meta = static_cast<uint32_t>(p.sc_h); // zp = 0 for 8b
        return;
    }
    const uint32_t lw[4] = { p.lo.x, p.lo.y, p.lo.z, p.lo.w };
    uint32_t ow[8];
    if constexpr (Bits == 6u) {
        const uint32_t hw[2] = { p.hi6.x, p.hi6.y };
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t pk = (t & 1u) ? (lw[t >> 1] >> 16) : (lw[t >> 1] & 0xFFFFu);
            const uint32_t hi16 = (t & 1u) ? (hw[t >> 2] >> 16) : (hw[t >> 2] & 0xFFFFu);
            const uint32_t sh = ((t >> 1) & 1u) * 4u;
            const uint32_t u0 = (pk & 15u) | (((hi16 >> (sh + 0u)) & 3u) << 4);
            const uint32_t u1 = ((pk >> 4) & 15u) | (((hi16 >> (sh + 2u)) & 3u) << 4);
            const uint32_t u2 = ((pk >> 8) & 15u) | (((hi16 >> (sh + 8u)) & 3u) << 4);
            const uint32_t u3 = ((pk >> 12) & 15u) | (((hi16 >> (sh + 10u)) & 3u) << 4);
            const uint32_t q0 = (u0 ^ 32u) - 32u;
            const uint32_t q1 = (u1 ^ 32u) - 32u;
            const uint32_t q2 = (u2 ^ 32u) - 32u;
            const uint32_t q3 = (u3 ^ 32u) - 32u;
            ow[t] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        }
    } else {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t pk = (t & 1u) ? (lw[t >> 1] >> 16) : (lw[t >> 1] & 0xFFFFu);
            const uint32_t q0 = ((pk & 15u) ^ 8u) - 8u;
            const uint32_t q1 = (((pk >> 4) & 15u) ^ 8u) - 8u;
            const uint32_t q2 = (((pk >> 8) & 15u) ^ 8u) - 8u;
            const uint32_t q3 = (((pk >> 12) & 15u) ^ 8u) - 8u;
            ow[t] = (q0 & 0xFFu) | ((q1 & 0xFFu) << 8) | ((q2 & 0xFFu) << 16) | ((q3 & 0xFFu) << 24);
        }
    }
    const uint16_t zp_h = hix2_f2h_bits(0.5f * hix2_h_bits2f(p.sc_h));
    out_meta = static_cast<uint32_t>(p.sc_h) | (static_cast<uint32_t>(zp_h) << 16);
    out0 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    out1 = make_uint4(ow[4], ow[5], ow[6], ow[7]);
}

struct alignas(16) RkvGqaPfD128Lds {
    union {
        struct {
            alignas(16) uint32_t sK_i8[kRkvGqaPfBC * kRkvGqaPfKI8StrideU32];
            alignas(16) uint32_t s_k_meta_i8[4][kRkvGqaPfKI8StrideU32];
        };
        struct {
            alignas(16) uint32_t sV_i8_t[32][4][8];
            alignas(16) uint32_t s_v_meta_i8[4][kRkvGqaPfKI8StrideU32];
        };
    } sKV;
    alignas(16) float sP_f32[kRkvGqaPfRows][kRkvGqaPfSStride];
};

// Generic pure-sdot4 BR=32/gqa, BC=32 tiled prefill engine for D=128 GQA HI2-KV/HI4-KV.
// Block size MUST be 128 threads (4 Wave32s). Zero cross-wave barriers in QK^T/softmax/PV.
// Tiled prefill reads rotated quantized KV rows directly (S4+W32 FP16 side-slots are decode-only).
template <
    uint32_t KBits,
    uint32_t VBits,
    bool IsSplit,
    bool HasRelBias,
    bool PlainInt8Per32 = false,
    typename LoadQFn,
    typename ResolveKvFn,
    typename RelBiasFn,
    typename EpilogueFn>
__device__ __forceinline__ void rkv_gqa_prefill_d128_sdot4_impl(
    uint32_t t0,
    uint32_t m_tokens,
    uint32_t pos_start,
    uint32_t window,
    uint32_t gqa,
    uint32_t sp,
    uint32_t num_splits,
    float attn_scale_l2,
    LoadQFn&& load_q_fn,
    ResolveKvFn&& resolve_kv_fn,
    RelBiasFn&& rel_bias_fn,
    EpilogueFn&& epilogue_fn) {
    if (gqa == 0u || gqa > 16u) return;
    const uint32_t chunk_br = kRkvGqaPfRows / gqa;
    if (t0 >= m_tokens) return;
    const uint32_t ntok = (m_tokens - t0 < chunk_br) ? (m_tokens - t0) : chunk_br;
    const uint32_t active_rows = ntok * gqa;

    __shared__ RkvGqaPfD128Lds s_lds;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    // 1. Load Q[ntok][gqa][128] (16 dims/thread), run half16 FWHT-32, quantize to INT8.
    uint32_t tqg_packed = 0u;
    float q_sum_mine = 0.0f;
    float q_sc_mine = 0.0f;
    uint32_t q_i8[2][4];
    {
        uint32_t t_init = tid;
        asm("" : "+v"(t_init));
        const uint32_t slot = t_init >> 3;   // 0..15 -> 32 Q rows
        const uint32_t kg = t_init & 7u;     // 0..7 -> 128 dims (16 dims/lane)
        const uint32_t grp = kg >> 1;        // 0..3 -> FWHT-32 group
        const uint32_t half16 = kg & 1u;     // 0..1 -> half of FWHT-32 group
        float q_sum_tmp[2] = {0.0f, 0.0f};
        float q_sc_tmp[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t rr = slot * 2u + p;
            const uint32_t tq = rr / gqa;
            const uint32_t g = rr - tq * gqa;
            tqg_packed |= ((tq << 4) | g) << (p * 10u);
            float qf[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) qf[i] = 0.0f;
            if (rr < active_rows) {
                load_q_fn(tq, g, kg, grp, half16, rr, qf);
            }
            if constexpr (!PlainInt8Per32) {
                rkv_gqa_fwht32_fwd_half16(qf, grp, half16);
            }
            float qs_16 = 0.0f;
            float q_max_16 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                qs_16 += qf[i];
                q_max_16 = fmaxf(q_max_16, fabsf(qf[i]));
            }
            const float qs = qs_16 + rkv_gqa_dpp_row_xor_f32<1>(qs_16);
            const float q_max = rkv_gqa_dpp_row_max_f32<1>(q_max_16);
            q_sum_tmp[p] = qs;
            q_sc_tmp[p] = q_max * (1.0f / 127.0f);
            const float inv_q = (q_max > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(q_max)) : 0.0f;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                q_i8[p][u] = hix2_pack_i8x4_from_f(
                    qf[u * 4u + 0u], qf[u * 4u + 1u], qf[u * 4u + 2u], qf[u * 4u + 3u], inv_q);
            }
        }
        q_sum_mine = ((half16 == 0u) ? q_sum_tmp[0] : q_sum_tmp[1]) * attn_scale_l2;
        q_sc_mine = ((half16 == 0u) ? q_sc_tmp[0] : q_sc_tmp[1]) * attn_scale_l2;
    }

    float m_mine = -INFINITY;
    float l_mine = 0.0f;
    float o_acc[2][16];
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_acc[p][i] = 0.0f;
    }

    const uint32_t p_first = pos_start + t0;
    const uint32_t lo_all = (window > 0u && p_first >= window) ? (p_first - window + 1u) : 0u;
    const uint32_t hi_all = pos_start + t0 + ntok;
    const uint32_t n_tiles = (hi_all > lo_all) ? ((hi_all - lo_all + kRkvGqaPfBC - 1u) / kRkvGqaPfBC) : 0u;
    const uint32_t tile_lo = IsSplit
        ? static_cast<uint32_t>((static_cast<uint64_t>(sp) * n_tiles) / num_splits)
        : 0u;
    const uint32_t tile_hi = IsSplit
        ? static_cast<uint32_t>((static_cast<uint64_t>(sp + 1u) * n_tiles) / num_splits)
        : n_tiles;

    for (uint32_t ti = tile_lo; ti < tile_hi; ++ti) {
        const uint32_t n0 = lo_all + ti * kRkvGqaPfBC;
        const uint32_t rem = hi_all - n0;
        const uint32_t tile_n = (rem < kRkvGqaPfBC) ? rem : kRkvGqaPfBC;

        // 2. Load K (+ unpack to sK_i8) AND prefetch packed V into registers (1:1 tid -> (key, seg)).
        RkvGqaPackedG32<VBits, PlainInt8Per32> v_pref{};
        bool v_valid = false;
        {
            const uint32_t key = tid >> 2;
            const uint32_t seg = tid & 3u;
            if (key < tile_n) {
                G_CPTR(uint8_t) k_rec = nullptr;
                G_CPTR(uint8_t) v_rec = nullptr;
                resolve_kv_fn(n0 + key, k_rec, v_rec);
                uint4 k0, k1;
                uint32_t km = 0u;
                rkv_gqa_unpack_g32_i8_d128<KBits, PlainInt8Per32>(
                    rkv_gqa_load_g32_packed_d128<KBits, PlainInt8Per32>(k_rec, seg), k0, k1, km);
                v_pref = rkv_gqa_load_g32_packed_d128<VBits, PlainInt8Per32>(v_rec, seg);
                v_valid = true;
                reinterpret_cast<uint4*>(&s_lds.sKV.sK_i8[key * kRkvGqaPfKI8StrideU32 + seg * 8u])[0] = k0;
                reinterpret_cast<uint4*>(&s_lds.sKV.sK_i8[key * kRkvGqaPfKI8StrideU32 + seg * 8u])[1] = k1;
                s_lds.sKV.s_k_meta_i8[seg][key] = km;
            } else {
                reinterpret_cast<uint4*>(&s_lds.sKV.sK_i8[key * kRkvGqaPfKI8StrideU32 + seg * 8u])[0] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(&s_lds.sKV.sK_i8[key * kRkvGqaPfKI8StrideU32 + seg * 8u])[1] = make_uint4(0u, 0u, 0u, 0u);
                s_lds.sKV.s_k_meta_i8[seg][key] = 0u;
            }
        }
        __syncthreads();

        // 3. 2-row pure-sdot4 QK^T -> 2-step DPP butterfly across grp=0..3 (8 keys/thread).
        // Scalar sv0..sv7 avoid v_movreld from dynamic indexing inside the nounroll kb loop.
        float sv0 = -INFINITY, sv1 = -INFINITY, sv2 = -INFINITY, sv3 = -INFINITY;
        float sv4 = -INFINITY, sv5 = -INFINITY, sv6 = -INFINITY, sv7 = -INFINITY;
        {
            uint32_t t_qk = tid;
            asm("" : "+v"(t_qk));
            const uint32_t slot_q = t_qk >> 3;
            const uint32_t kg_q = t_qk & 7u;
            const uint32_t grp_q = kg_q >> 1;
            const uint32_t half16_q = kg_q & 1u;
            const uint32_t rr_q = slot_q * 2u + half16_q;
            const uint32_t tq_mine = (half16_q == 0u)
                ? ((tqg_packed >> 4) & 31u)
                : ((tqg_packed >> 14) & 31u);
            if (slot_q * 2u < active_rows) {
                #pragma nounroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    float d[8];
                    const uint4 km_v0 = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_k_meta_i8[grp_q][kb * 8u + 0u]);
                    const uint4 km_v1 = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_k_meta_i8[grp_q][kb * 8u + 4u]);
                    uint4 kv_cur = reinterpret_cast<const uint4*>(
                        &s_lds.sKV.sK_i8[(kb * 8u) * kRkvGqaPfKI8StrideU32 + grp_q * 8u])[half16_q];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        uint4 kv_next = kv_cur;
                        if (j + 1u < 8u) {
                            kv_next = reinterpret_cast<const uint4*>(
                                &s_lds.sKV.sK_i8[(kb * 8u + j + 1u) * kRkvGqaPfKI8StrideU32 + grp_q * 8u])[half16_q];
                        }
                        int32_t idot0 = kir_dot4_i8(static_cast<int32_t>(q_i8[0][0]), static_cast<int32_t>(kv_cur.x), 0);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(q_i8[0][1]), static_cast<int32_t>(kv_cur.y), idot0);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(q_i8[0][2]), static_cast<int32_t>(kv_cur.z), idot0);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(q_i8[0][3]), static_cast<int32_t>(kv_cur.w), idot0);
                        int32_t idot1 = kir_dot4_i8(static_cast<int32_t>(q_i8[1][0]), static_cast<int32_t>(kv_cur.x), 0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(q_i8[1][1]), static_cast<int32_t>(kv_cur.y), idot1);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(q_i8[1][2]), static_cast<int32_t>(kv_cur.z), idot1);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(q_i8[1][3]), static_cast<int32_t>(kv_cur.w), idot1);
                        const int32_t my_id = (half16_q == 0u) ? idot0 : idot1;
                        const int32_t oth_id = (half16_q == 0u) ? idot1 : idot0;
                        const int32_t idot_grp = my_id + rkv_gqa_dpp_row_xor_i32<1>(oth_id);
                        float k_sc = 0.0f, k_zp = 0.0f;
                        const uint32_t k_meta_w = (j < 4u)
                            ? ((j == 0u) ? km_v0.x : ((j == 1u) ? km_v0.y : ((j == 2u) ? km_v0.z : km_v0.w)))
                            : ((j == 4u) ? km_v1.x : ((j == 5u) ? km_v1.y : ((j == 6u) ? km_v1.z : km_v1.w)));
                        hix2_unpack_h2_word(k_meta_w, k_sc, k_zp);
                        d[j] = fmaf(static_cast<float>(idot_grp) * q_sc_mine, k_sc, q_sum_mine * k_zp);
                        kv_cur = kv_next;
                        if ((j & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                    // Butterfly step 1: grp ^ 2 (lane ^ 4)
                    float h4[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float fa = ((grp_q & 2u) == 0u) ? d[j] : d[j + 4u];
                        const float fb = ((grp_q & 2u) == 0u) ? d[j + 4u] : d[j];
                        h4[j] = fa + rkv_gqa_dpp_row_xor_f32<4>(fb);
                    }
                    // Butterfly step 2: grp ^ 1 (lane ^ 2) -> each grp holds keys [grp*2+0, grp*2+1]
                    float s0, s1;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const float fa = ((grp_q & 1u) == 0u) ? h4[s] : h4[s + 2u];
                        const float fb = ((grp_q & 1u) == 0u) ? h4[s + 2u] : h4[s];
                        float score = fa + rkv_gqa_dpp_row_xor_f32<2>(fb);
                        const uint32_t k_off = kb * 8u + grp_q * 2u + s;
                        if constexpr (HasRelBias) {
                            if (rr_q < active_rows && k_off < tile_n) {
                                score += rel_bias_fn(tq_mine, rr_q, n0 + k_off);
                            }
                        }
                        if (s == 0u) s0 = score;
                        else s1 = score;
                    }
                    if (kb == 0u) { sv0 = s0; sv1 = s1; }
                    else if (kb == 1u) { sv2 = s0; sv3 = s1; }
                    else if (kb == 2u) { sv4 = s0; sv5 = s1; }
                    else { sv6 = s0; sv7 = s1; }
                }
            }
        }

        // 4. Wave-local online softmax in registers -> sP_f32[32][40].
        {
            float sv[8] = {sv0, sv1, sv2, sv3, sv4, sv5, sv6, sv7};
            uint32_t t_sm = tid;
            asm("" : "+v"(t_sm));
            const uint32_t slot_s = t_sm >> 3;
            const uint32_t kg_s = t_sm & 7u;
            const uint32_t grp_s = kg_s >> 1;
            const uint32_t half16_s = kg_s & 1u;
            const uint32_t rr_s = slot_s * 2u + half16_s;
            if (slot_s * 2u < active_rows) {
                const bool active_s = (rr_s < active_rows);
                const uint32_t tq_mine = (half16_s == 0u)
                    ? ((tqg_packed >> 4) & 31u)
                    : ((tqg_packed >> 14) & 31u);
                const uint32_t pos_tq = pos_start + t0 + tq_mine;
                float mx = -INFINITY;
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    #pragma unroll
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t k_off = kb * 8u + grp_s * 2u + s;
                        const uint32_t kp = n0 + k_off;
                        const bool vis = active_s && (k_off < tile_n) && (kp <= pos_tq) &&
                                         (window == 0u || kp + window > pos_tq);
                        const float val = vis ? sv[kb * 2u + s] : -INFINITY;
                        sv[kb * 2u + s] = val;
                        mx = fmaxf(mx, val);
                    }
                }
                mx = rkv_gqa_dpp_row_max_f32<2>(mx);
                mx = rkv_gqa_dpp_row_max_f32<4>(mx);

                float o_scale_mine = 1.0f;
                float pv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (mx > -INFINITY) {
                    const float m_old = m_mine;
                    const float l_old = l_mine;
                    const float m_new = fmaxf(m_old, mx);
                    o_scale_mine = (m_old == -INFINITY) ? 0.0f : hw_exp2_f32(m_old - m_new);
                    float ls = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float pval = (sv[i] == -INFINITY) ? 0.0f : hw_exp2_f32(sv[i] - m_new);
                        pv[i] = pval;
                        ls += pval;
                    }
                    ls += rkv_gqa_dpp_row_xor_f32<2>(ls);
                    ls += rkv_gqa_dpp_row_xor_f32<4>(ls);
                    m_mine = m_new;
                    l_mine = l_old * o_scale_mine + ls;
                }
                const float o_scale_other = rkv_gqa_dpp_row_xor_f32<1>(o_scale_mine);
                const float o_scale0 = (half16_s == 0u) ? o_scale_mine : o_scale_other;
                const float o_scale1 = (half16_s == 0u) ? o_scale_other : o_scale_mine;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o_acc[0][i] *= o_scale0;
                    o_acc[1][i] *= o_scale1;
                }
                if (active_s) {
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        s_lds.sP_f32[rr_s][kb * 8u + grp_s * 2u + 0u] = pv[kb * 2u + 0u];
                        s_lds.sP_f32[rr_s][kb * 8u + grp_s * 2u + 1u] = pv[kb * 2u + 1u];
                    }
                }
            }
        }
        __syncthreads();

        // 5. Unpack prefetched V -> DPP-only transpose into sV_i8_t[32][4][8], store s_v_meta_i8.
        {
            const uint32_t q_grp = tid >> 5;
            const uint32_t lane = tid & 31u;
            const uint32_t sub_k = (lane >> 2) & 7u;
            const uint32_t seg4 = lane & 3u;
            const uint32_t v_key = tid >> 2;
            uint4 v_my0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_my1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t v_meta_val = 0u;
            if (v_valid) {
                rkv_gqa_unpack_g32_i8_d128<VBits, PlainInt8Per32>(v_pref, v_my0, v_my1, v_meta_val);
            }
            const uint32_t vw[8] = {
                v_my0.x, v_my0.y, v_my0.z, v_my0.w,
                v_my1.x, v_my1.y, v_my1.z, v_my1.w,
            };
            const uint32_t d_sub = ((sub_k & 1u) << 1) | ((sub_k >> 1) & 1u);
            const uint32_t kw_idx = (q_grp << 1) | (sub_k >> 2);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t partner1 = rkv_gqa_dpp_row_xor_u32<4>(vw[j]);
                const uint32_t p_a = ((sub_k & 1u) == 0u)
                    ? __builtin_amdgcn_perm(partner1, vw[j], 0x05010400u)
                    : __builtin_amdgcn_perm(vw[j], partner1, 0x07030602u);
                const uint32_t partner2 = rkv_gqa_dpp_row_xor_u32<8>(p_a);
                const uint32_t out_w = ((sub_k & 2u) == 0u)
                    ? __builtin_amdgcn_perm(partner2, p_a, 0x05040100u)
                    : __builtin_amdgcn_perm(p_a, partner2, 0x07060302u);
                s_lds.sKV.sV_i8_t[4u * j + d_sub][seg4][kw_idx] = out_w;
            }
            s_lds.sKV.s_v_meta_i8[seg4][v_key] = v_meta_val;
        }
        __syncthreads();

        // 6. 2-row pure-sdot4 PV.
        {
            uint32_t t_pq = tid;
            asm("" : "+v"(t_pq));
            const uint32_t slot_p = t_pq >> 3;
            const uint32_t kg_p = t_pq & 7u;
            const uint32_t grp_p = kg_p >> 1;
            const uint32_t half16_p = kg_p & 1u;
            const uint32_t rr_p = slot_p * 2u + half16_p;
            if (slot_p * 2u < active_rows) {
                float zp_mine = 0.0f;
                float p_dn_mine = 0.0f;
                uint32_t p0_i8[8];
                if (rr_p < active_rows) {
                    if constexpr (PlainInt8Per32) {
                        // Keep P * V_scale in full FP32 until dynamic INT8 normalization so small
                        // probabilities (e.g. ~4.4e-8) never flush to zero in FP16 before scaling.
                        float zp_a = 0.0f;
                        float zp_b = 0.0f;
                        float max_p = 0.0f;
                        {
                            float4 pv4_cur = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][0u]);
                            uint4 mv4_cur = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_v_meta_i8[grp_p][0u]);
                            #pragma unroll
                            for (uint32_t q = 0u; q < 8u; ++q) {
                                float4 pv4_next = pv4_cur;
                                uint4 mv4_next = mv4_cur;
                                if (q + 1u < 8u) {
                                    pv4_next = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][(q + 1u) * 4u]);
                                    mv4_next = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_v_meta_i8[grp_p][(q + 1u) * 4u]);
                                }
                                float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                                hix2_unpack_h2_word(mv4_cur.x, sc0, zp0);
                                hix2_unpack_h2_word(mv4_cur.y, sc1, zp1);
                                hix2_unpack_h2_word(mv4_cur.z, sc2, zp2);
                                hix2_unpack_h2_word(mv4_cur.w, sc3, zp3);
                                zp_a = fmaf(pv4_cur.x, zp0, zp_a);
                                zp_b = fmaf(pv4_cur.y, zp1, zp_b);
                                zp_a = fmaf(pv4_cur.z, zp2, zp_a);
                                zp_b = fmaf(pv4_cur.w, zp3, zp_b);
                                max_p = fmaxf(max_p, fabsf(pv4_cur.x * sc0));
                                max_p = fmaxf(max_p, fabsf(pv4_cur.y * sc1));
                                max_p = fmaxf(max_p, fabsf(pv4_cur.z * sc2));
                                max_p = fmaxf(max_p, fabsf(pv4_cur.w * sc3));
                                pv4_cur = pv4_next;
                                mv4_cur = mv4_next;
                                asm volatile("" : "+v"(zp_a), "+v"(zp_b), "+v"(max_p));
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                        zp_mine = zp_a + zp_b;
                        if (max_p > 1.0e-30f) {
                            p_dn_mine = max_p * (1.0f / 127.0f);
                            const float inv_p = 126.9999f * __builtin_amdgcn_rcpf(max_p);
                            float4 pv4_cur = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][0u]);
                            uint4 mv4_cur = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_v_meta_i8[grp_p][0u]);
                            #pragma unroll
                            for (uint32_t q = 0u; q < 8u; ++q) {
                                float4 pv4_next = pv4_cur;
                                uint4 mv4_next = mv4_cur;
                                if (q + 1u < 8u) {
                                    pv4_next = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][(q + 1u) * 4u]);
                                    mv4_next = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_v_meta_i8[grp_p][(q + 1u) * 4u]);
                                }
                                float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                                hix2_unpack_h2_word(mv4_cur.x, sc0, zp0);
                                hix2_unpack_h2_word(mv4_cur.y, sc1, zp1);
                                hix2_unpack_h2_word(mv4_cur.z, sc2, zp2);
                                hix2_unpack_h2_word(mv4_cur.w, sc3, zp3);
                                uint32_t pq = hix2_pack_i8x4_from_f(
                                    pv4_cur.x * sc0, pv4_cur.y * sc1, pv4_cur.z * sc2, pv4_cur.w * sc3, inv_p);
                                pv4_cur = pv4_next;
                                mv4_cur = mv4_next;
                                asm volatile("" : "+v"(pq));
                                p0_i8[q] = pq;
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                        }
                    } else {
                        float zp_a = 0.0f;
                        float zp_b = 0.0f;
                        float max_p = 0.0f;
                        uint32_t p_h2[16];
                        #pragma unroll
                        for (uint32_t qp = 0u; qp < 4u; ++qp) {
                            const uint32_t q0 = qp * 2u;
                            const uint32_t q1 = q0 + 1u;
                            const float4 pv4_0 = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][q0 * 4u]);
                            const uint4 mv4_0 = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_v_meta_i8[grp_p][q0 * 4u]);
                            float sc0, zp0, sc1, zp1, sc2, zp2, sc3, zp3;
                            hix2_unpack_h2_word(mv4_0.x, sc0, zp0);
                            hix2_unpack_h2_word(mv4_0.y, sc1, zp1);
                            hix2_unpack_h2_word(mv4_0.z, sc2, zp2);
                            hix2_unpack_h2_word(mv4_0.w, sc3, zp3);
                            zp_a = fmaf(pv4_0.x, zp0, zp_a);
                            zp_a = fmaf(pv4_0.y, zp1, zp_a);
                            zp_a = fmaf(pv4_0.z, zp2, zp_a);
                            zp_a = fmaf(pv4_0.w, zp3, zp_a);
                            const float ps0_0 = pv4_0.x * sc0;
                            const float ps1_0 = pv4_0.y * sc1;
                            const float ps2_0 = pv4_0.z * sc2;
                            const float ps3_0 = pv4_0.w * sc3;
                            max_p = fmaxf(max_p, fabsf(ps0_0));
                            max_p = fmaxf(max_p, fabsf(ps1_0));
                            max_p = fmaxf(max_p, fabsf(ps2_0));
                            max_p = fmaxf(max_p, fabsf(ps3_0));
                            uint32_t w01_0 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps0_0, ps1_0));
                            uint32_t w23_0 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps2_0, ps3_0));
                            asm volatile("" : "+v"(w01_0), "+v"(w23_0), "+v"(max_p), "+v"(zp_a));
                            p_h2[q0 * 2u] = w01_0;
                            p_h2[q0 * 2u + 1u] = w23_0;
                            __builtin_amdgcn_sched_barrier(0);

                            const float4 pv4_1 = *reinterpret_cast<const float4*>(&s_lds.sP_f32[rr_p][q1 * 4u]);
                            const uint4 mv4_1 = *reinterpret_cast<const uint4*>(&s_lds.sKV.s_v_meta_i8[grp_p][q1 * 4u]);
                            hix2_unpack_h2_word(mv4_1.x, sc0, zp0);
                            hix2_unpack_h2_word(mv4_1.y, sc1, zp1);
                            hix2_unpack_h2_word(mv4_1.z, sc2, zp2);
                            hix2_unpack_h2_word(mv4_1.w, sc3, zp3);
                            zp_b = fmaf(pv4_1.x, zp0, zp_b);
                            zp_b = fmaf(pv4_1.y, zp1, zp_b);
                            zp_b = fmaf(pv4_1.z, zp2, zp_b);
                            zp_b = fmaf(pv4_1.w, zp3, zp_b);
                            const float ps0_1 = pv4_1.x * sc0;
                            const float ps1_1 = pv4_1.y * sc1;
                            const float ps2_1 = pv4_1.z * sc2;
                            const float ps3_1 = pv4_1.w * sc3;
                            max_p = fmaxf(max_p, fabsf(ps0_1));
                            max_p = fmaxf(max_p, fabsf(ps1_1));
                            max_p = fmaxf(max_p, fabsf(ps2_1));
                            max_p = fmaxf(max_p, fabsf(ps3_1));
                            uint32_t w01_1 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps0_1, ps1_1));
                            uint32_t w23_1 = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(ps2_1, ps3_1));
                            asm volatile("" : "+v"(w01_1), "+v"(w23_1), "+v"(max_p), "+v"(zp_b));
                            p_h2[q1 * 2u] = w01_1;
                            p_h2[q1 * 2u + 1u] = w23_1;
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        zp_mine = zp_a + zp_b;
                        if (max_p > 1.0e-30f) {
                            p_dn_mine = max_p * (1.0f / 127.0f);
                            const float inv_p = 126.9999f * __builtin_amdgcn_rcpf(max_p);
                            #pragma unroll
                            for (uint32_t q = 0u; q < 8u; ++q) {
                                uint32_t pq = rkv_gqa_pack_i8x4_f16x2(p_h2[q * 2u], p_h2[q * 2u + 1u], inv_p);
                                asm volatile("" : "+v"(pq));
                                p0_i8[q] = pq;
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t q = 0u; q < 8u; ++q) p0_i8[q] = 0u;
                }
                const float zp_other = rkv_gqa_dpp_row_xor_f32<1>(zp_mine);
                const float zp0 = (half16_p == 0u) ? zp_mine : zp_other;
                const float zp1 = (half16_p == 0u) ? zp_other : zp_mine;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o_acc[0][i] += zp0;
                    o_acc[1][i] += zp1;
                }
                const float p_dn_other = rkv_gqa_dpp_row_xor_f32<1>(p_dn_mine);
                const float p0_dn = (half16_p == 0u) ? p_dn_mine : p_dn_other;
                const float p1_dn = (half16_p == 0u) ? p_dn_other : p_dn_mine;
                uint32_t p1_i8[8];
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t ma = p0_i8[q];
                    const uint32_t mb = p0_i8[q + 4u];
                    const uint32_t oa = rkv_gqa_dpp_row_xor_u32<1>(ma);
                    const uint32_t ob = rkv_gqa_dpp_row_xor_u32<1>(mb);
                    p0_i8[q]      = (half16_p == 0u) ? ma : ob;
                    p0_i8[q + 4u] = (half16_p == 0u) ? mb : oa;
                    p1_i8[q]      = (half16_p == 0u) ? oa : mb;
                    p1_i8[q + 4u] = (half16_p == 0u) ? ob : ma;
                }
                if (p0_dn > 0.0f || p1_dn > 0.0f) {
                    const uint32_t q_off = half16_p << 2;
                    const uint32_t d_base = half16_p * 16u;
                    uint4 v0 = *reinterpret_cast<const uint4*>(&s_lds.sKV.sV_i8_t[d_base][grp_p][q_off]);
                    uint4 v1 = *reinterpret_cast<const uint4*>(&s_lds.sKV.sV_i8_t[d_base][grp_p][4u ^ q_off]);
                    #pragma unroll
                    for (uint32_t d_i = 0u; d_i < 16u; ++d_i) {
                        uint4 v0_next = v0;
                        uint4 v1_next = v1;
                        if (d_i + 1u < 16u) {
                            v0_next = *reinterpret_cast<const uint4*>(&s_lds.sKV.sV_i8_t[d_base + d_i + 1u][grp_p][q_off]);
                            v1_next = *reinterpret_cast<const uint4*>(&s_lds.sKV.sV_i8_t[d_base + d_i + 1u][grp_p][4u ^ q_off]);
                        }
                        int32_t idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[0]), static_cast<int32_t>(v0.x), 0);
                        int32_t idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[0]), static_cast<int32_t>(v0.x), 0);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[1]), static_cast<int32_t>(v0.y), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[1]), static_cast<int32_t>(v0.y), idot1);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[2]), static_cast<int32_t>(v0.z), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[2]), static_cast<int32_t>(v0.z), idot1);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[3]), static_cast<int32_t>(v0.w), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[3]), static_cast<int32_t>(v0.w), idot1);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[4]), static_cast<int32_t>(v1.x), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[4]), static_cast<int32_t>(v1.x), idot1);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[5]), static_cast<int32_t>(v1.y), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[5]), static_cast<int32_t>(v1.y), idot1);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[6]), static_cast<int32_t>(v1.z), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[6]), static_cast<int32_t>(v1.z), idot1);
                        idot0 = kir_dot4_i8(static_cast<int32_t>(p0_i8[7]), static_cast<int32_t>(v1.w), idot0);
                        idot1 = kir_dot4_i8(static_cast<int32_t>(p1_i8[7]), static_cast<int32_t>(v1.w), idot1);
                        o_acc[0][d_i] = fmaf(static_cast<float>(idot0), p0_dn, o_acc[0][d_i]);
                        o_acc[1][d_i] = fmaf(static_cast<float>(idot1), p1_dn, o_acc[1][d_i]);
                        v0 = v0_next;
                        v1 = v1_next;
                        if ((d_i & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
        if (ti + 1u < tile_hi) __syncthreads();
    }

    // 7. Half16 inverse FWHT-32 on o_acc[0..1], then model-specific store/split epilogue.
    {
        uint32_t t_ep = tid;
        asm("" : "+v"(t_ep));
        const uint32_t slot_e = t_ep >> 3;
        const uint32_t kg_e = t_ep & 7u;
        const uint32_t grp_e = kg_e >> 1;
        const uint32_t half16_e = kg_e & 1u;
        if (slot_e * 2u < active_rows) {
            const float m_other = rkv_gqa_dpp_row_xor_f32<1>(m_mine);
            const float l_other = rkv_gqa_dpp_row_xor_f32<1>(l_mine);
            const uint32_t d_off_e = kg_e * 16u;
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t rr = slot_e * 2u + p;
                float of[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) of[i] = o_acc[p][i];
                if constexpr (!PlainInt8Per32) {
                    rkv_gqa_fwht32_inv_half16(of, grp_e, half16_e);
                }
                if (rr >= active_rows) continue;
                const uint32_t pk = (tqg_packed >> (p * 10u)) & 1023u;
                const uint32_t tq = pk >> 4;
                const uint32_t g = pk & 15u;
                const float m_r = ((p ^ half16_e) == 0u) ? m_mine : m_other;
                const float l_r = ((p ^ half16_e) == 0u) ? l_mine : l_other;
                epilogue_fn(tq, g, kg_e, d_off_e, m_r, l_r, of);
            }
        }
    }
}

} // namespace hix2_kir
