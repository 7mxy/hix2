#pragma once
// HIX2-KIR unified HI4 codec primitives (pure host/device, no HIP runtime deps).
//
// Canonical HI4 contract: midrise16 (q + 0.5) x sym15 (or opt-in asym16),
// stage-2 E4M3FN scales with group_size in {32, 128}, block-aligned FWHT
// had_block in {32, 64, 128}, pre-FWHT esc_cols (K_out <= 16).
// These helpers are the single reference used by the device kernels.

#include <math.h>
#include <stdint.h>

#include "hix2_arch_spec.h"

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define HIX2_HI4_HD __host__ __device__
#else
#define HIX2_HI4_HD
#endif

namespace hix2_kir {

// E4M3FN -> float. NaN encodings decode to 0.
HIX2_HI4_HD inline float hi4_e4m3_to_f32(unsigned char b) {
    const unsigned int sign = (b >> 7) & 1u;
    const unsigned int exp = (b >> 3) & 0xFu;
    const unsigned int man = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) return 0.0f;
    float v;
    if (exp == 0u) {
        v = static_cast<float>(man) * 0.125f * 0.015625f;  // 2^-6 subnormal
    } else {
        v = (1.0f + static_cast<float>(man) * 0.125f) *
            exp2f(static_cast<float>(static_cast<int>(exp) - 7));
    }
    return sign ? -v : v;
}

// Sign-extended int4 nibble j (0..7) of a packed word.
HIX2_HI4_HD inline int hi4_nibble(unsigned int w, int j) {
    const int q = static_cast<int>((w >> (4 * j)) & 0xFu);
    return q >= 8 ? q - 16 : q;
}

// Sum of the 8 sign-extended int4 codes of a word (zero-point term input).
HIX2_HI4_HD inline int hi4_word_sum(unsigned int w) {
    return hi4_nibble(w, 0) + hi4_nibble(w, 1) + hi4_nibble(w, 2) + hi4_nibble(w, 3) +
           hi4_nibble(w, 4) + hi4_nibble(w, 5) + hi4_nibble(w, 6) + hi4_nibble(w, 7);
}

// Canonical HI4 midrise16 effective weight value: q in [-8, 7] -> q + 0.5.
HIX2_HI4_HD inline float hi4_weight_val(int q) {
    return static_cast<float>(q) + 0.5f;
}

// Dequantized weight reference: s1 * round_e4m3(s2) * (q + 0.5).
HIX2_HI4_HD inline float hi4_dequant(float s1, unsigned char s2, int q) {
    return s1 * hi4_e4m3_to_f32(s2) * hi4_weight_val(q);
}

// Canonical HI4 activation sum bias term stored in half2(sa, sa_sum): 0.5 * sum_a * sa.
HIX2_HI4_HD inline float hi4_sa_sum(float sa, int sum_a) {
    return 0.5f * static_cast<float>(sum_a) * sa;
}

// Canonical HI4 group contribution (without hoisted row scale s1):
//   sum (q_w + 0.5) * (sa * q_a + zp) = sa * acc + sa_sum + zp * (sum_w + 0.5 * G)
// where sa_sum = 0.5 * sa * sum_a.
HIX2_HI4_HD inline float hi4_group_out(
    float s2,
    float sa,
    float sa_sum,
    float zp,
    int sum_w,
    int group,
    int acc,
    bool use_asym_zp) {
    float term = sa * static_cast<float>(acc) + sa_sum;
    if (use_asym_zp) {
        const float sw_eff = static_cast<float>(sum_w) + (0.5f * static_cast<float>(group));
        term += zp * sw_eff;
    }
    return s2 * term;
}

// Pack four signed 8-bit values as little-endian bytes.
HIX2_HI4_HD inline unsigned int hi4_pack_i8x4(int q0, int q1, int q2, int q3) {
    const unsigned int a0 = static_cast<unsigned char>(static_cast<signed char>(q0));
    const unsigned int a1 = static_cast<unsigned char>(static_cast<signed char>(q1));
    const unsigned int a2 = static_cast<unsigned char>(static_cast<signed char>(q2));
    const unsigned int a3 = static_cast<unsigned char>(static_cast<signed char>(q3));
    return a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
}

// Widen the low/high four int4 nibbles of a word to signed int8 x4 words.
HIX2_HI4_HD inline unsigned int hi4_widen_i4_lo(unsigned int w) {
    return hi4_pack_i8x4(hi4_nibble(w, 0), hi4_nibble(w, 1),
                         hi4_nibble(w, 2), hi4_nibble(w, 3));
}
HIX2_HI4_HD inline unsigned int hi4_widen_i4_hi(unsigned int w) {
    return hi4_pack_i8x4(hi4_nibble(w, 4), hi4_nibble(w, 5),
                         hi4_nibble(w, 6), hi4_nibble(w, 7));
}

template <bool HasDot8>
HIX2_HI4_HD inline int hi4_dot8_impl(unsigned int a, unsigned int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (HasDot8) {
        return __builtin_amdgcn_sdot8(a, b, c, false);
    }
#endif
    int acc = c;
    for (int j = 0; j < 8; ++j) acc += hi4_nibble(a, j) * hi4_nibble(b, j);
    return acc;
}

// int4 x int4 -> int32 dot of 8 packed lanes.
// Dispatches via hix2_kir::kTargetArch.has_dot8_i4 (dependent template keeps
// unsupported builtins uninstantiated on targets lacking v_dot8_i32_i4).
HIX2_HI4_HD inline int hi4_dot8(unsigned int a, unsigned int b, int c) {
    return hi4_dot8_impl<kTargetArch.has_dot8_i4>(a, b, c);
}

template <bool HasDot4, bool UseSudot4>
HIX2_HI4_HD inline int hi4_dot4_i8_impl(unsigned int a, unsigned int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (HasDot4) {
        if constexpr (UseSudot4) {
            return __builtin_amdgcn_sudot4(
                true, static_cast<int>(a), true, static_cast<int>(b), c, false);
        } else {
            return __builtin_amdgcn_sdot4(a, b, c, false);
        }
    }
#endif
    int acc = c;
    for (int j = 0; j < 4; ++j) {
        const int av = static_cast<signed char>((a >> (8 * j)) & 0xFFu);
        const int bv = static_cast<signed char>((b >> (8 * j)) & 0xFFu);
        acc += av * bv;
    }
    return acc;
}

// int8 x int8 -> int32 dot of 4 packed lanes.
// Dispatches via hix2_kir::kTargetArch.has_dot4_i8 / has_wmma_i8:
//   - RDNA1.5/RDNA2 (gfx1011/1012/103x): __builtin_amdgcn_sdot4
//   - RDNA3+ (gfx11xx/12xx):             __builtin_amdgcn_sudot4 (v_dot4_i32_iu8)
//   - gfx1010 / host:                    exact integer reference
HIX2_HI4_HD inline int hi4_dot4_i8(unsigned int a, unsigned int b, int c) {
    return hi4_dot4_i8_impl<kTargetArch.has_dot4_i8, kTargetArch.has_wmma_i8>(a, b, c);
}

} // namespace hix2_kir
