#pragma once
// HIX2-KIR unified HI4 fused 2-kernel runtime helpers.
//
// Canonical HI4 contract (single version):
//   - midrise16: stored weight nibble q in [-8, 7] represents q + 0.5
//   - sym15 default: activation q_a in [-7, 7], half2(sa, 0.5 * sum_a * sa)
//   - use_asym_zp opt-in (FC2/down_proj): zp * (sum_w + 0.5 * G)
//   - had_block in {32, 64, 128}, group_size in {32, 128}, K_out in 0..16
#include "hix2_kir_quant.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"
#include "hix2_rdna.h"

namespace hix2_kir {

struct Hix2Hi4ActPrepArgs {
    uint64_t x_va;          // const __half[M, K] (16B aligned)
    uint64_t rot_signs_va;  // const int8_t[K] (+/-1), or 0 => no sign flip
    uint64_t esc_cols_va;   // const int32_t[K_out] strictly ascending, or 0
    uint64_t aq_va;         // uint32_t[M, K/8] packed LE signed int4 out (16B aligned)
    uint64_t sa_sum_va;     // uint32_t (half2)[M, K/G] = (sa, 0.5*sum_a*sa) out
    uint64_t zp_va;         // __half[M, K/G] opt-in asym zero point out (or 0)
    uint64_t x_out_va;      // __half[M, K_out] pre-FWHT outlier values out (or 0)
    uint32_t M;
    uint32_t K;             // multiple of 256
    uint32_t had_block;     // 32, 64, or 128
    uint32_t group_size;    // 32 or 128
    uint32_t k_out;         // 0..16
    uint32_t flags;         // HIX2_HI4_FLAG_MIDRISE16 | ASYM_ZP
};
static_assert(sizeof(Hix2Hi4ActPrepArgs) == 80, "Hix2Hi4ActPrepArgs size");

struct Hix2Hi4GemmArgs {
    uint64_t aq_va;         // const uint32_t[M, K/8] (16B aligned)
    uint64_t sa_sum_va;     // const uint32_t (half2)[M, K/G] = (sa, 0.5*sum_a*sa)
    uint64_t zp_va;         // const __half[M, K/G] opt-in asym zp (or 0)
    uint64_t wq_va;         // const uint32_t[N, K/8] (16B aligned)
    uint64_t s1_va;         // const __half[N] per-row fp16 scale
    uint64_t s2_va;         // const uint8_t[N, K/G] per-(row, g) E4M3FN scale
    uint64_t sumq_va;       // const int32_t[N, K/G] sum of signed int4 codes (for ASYM_ZP)
    uint64_t x_out_va;      // const __half[M, K_out] pre-FWHT outliers (or 0)
    uint64_t esc_cw8_va;    // const int8_t[N, K_out] outlier weights (or 0)
    uint64_t esc_cs_va;     // const __half[K_out] outlier scales (or 0)
    uint64_t out_va;        // __half or float [M, out_stride]
    uint32_t M;
    uint32_t N;
    uint32_t K;             // multiple of 128
    uint32_t out_stride;
    uint32_t k_out;         // 0..16
    uint32_t flags;         // HIX2_HI4_FLAG_MIDRISE16 | ASYM_ZP | OUT_F32
};
static_assert(sizeof(Hix2Hi4GemmArgs) == 112, "Hix2Hi4GemmArgs size");

// Zero-LDS Wave32 orthonormal Sylvester FWHT over 8 elements/lane (256 elems/wave).
// Supports had_block in {32, 64, 128} cleanly via kTargetArch shfl_xor primitives.
__device__ __forceinline__ void hi4_fwht8_wave32(float (&v)[8], uint32_t had_block) {
    // 3 in-lane butterfly stages -> H_8
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float a = v[2 * s], b = v[2 * s + 1];
        v[2 * s] = a + b;
        v[2 * s + 1] = a - b;
    }
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int base = 4 * s;
        const float a0 = v[base + 0], b0 = v[base + 2];
        const float a1 = v[base + 1], b1 = v[base + 3];
        v[base + 0] = a0 + b0; v[base + 2] = a0 - b0;
        v[base + 1] = a1 + b1; v[base + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b;
        v[i + 4] = a - b;
    }

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    // Cross-lane stages: xor 1 (->16), xor 2 (->32), optional xor 4 (->64), optional xor 8 (->128).
    {
        const float sgn = ((lane & 1u) != 0u) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = shfl_xor_f32<1>(v[i]);
            v[i] = p + sgn * v[i];
        }
    }
    {
        const float sgn = ((lane & 2u) != 0u) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = shfl_xor_f32<2>(v[i]);
            v[i] = p + sgn * v[i];
        }
    }
    if (had_block >= 64u) {
        const float sgn = ((lane & 4u) != 0u) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = shfl_xor_f32<4>(v[i]);
            v[i] = p + sgn * v[i];
        }
    }
    if (had_block >= 128u) {
        const float sgn = ((lane & 8u) != 0u) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = shfl_xor_f32<8>(v[i]);
            v[i] = p + sgn * v[i];
        }
    }

    const float norm = (had_block == 32u) ? 0.17677669529663689f :
                       (had_block == 64u) ? 0.125f :
                                            0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= norm;
}

__device__ __forceinline__ uint32_t hi4_pack_half2(float lo, float hi) {
    const uint32_t a = static_cast<uint32_t>(hix2_f2h_bits(lo));
    const uint32_t b = static_cast<uint32_t>(hix2_f2h_bits(hi));
    return a | (b << 16);
}

using hi4_i32x2 = int __attribute__((ext_vector_type(2)));
using hi4_i32x8 = int __attribute__((ext_vector_type(8)));

template <bool HasWmmaI4>
__device__ __forceinline__ hi4_i32x8 hi4_wmma_i32_s4_impl(
    hi4_i32x2 a, hi4_i32x2 b, hi4_i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (HasWmmaI4) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
    }
#endif
    (void)a;
    (void)b;
    return c;
}

__device__ __forceinline__ hi4_i32x8 hi4_wmma_i32_s4(
    hi4_i32x2 a, hi4_i32x2 b, hi4_i32x8 c) {
    return hi4_wmma_i32_s4_impl<kTargetArch.has_wmma_i4>(a, b, c);
}

__device__ __forceinline__ int hi4_wmma_row(int lane, int i) {
    return (i << 1) | (lane >> 4);
}

} // namespace hix2_kir
