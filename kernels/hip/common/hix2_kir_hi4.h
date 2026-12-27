#pragma once
// HIX2-KIR HI4 prefill tile.
//
// LDS-staged W4A4 GEMM: BM=64 tokens x BN=128 rows per block, 256 threads.
// wave = 8-token group, lane = one of 32 row lanes. Each thread owns 8 tokens x
// 4 rows (lane, lane+32, lane+64, lane+96) and keeps 32 dot8 accumulators.
// Each K chunk stages int4 weight/activation words and the g32 scale, sum and
// asymmetric activation terms in shared memory; the inner loop is dot8 only.
#include "hix2_kir_quant.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"
#include "hix2_rdna.h"

namespace hix2_kir {

// ---------------------------------------------------------------------------
// HI4 v2 Fused 2-Kernel Runtime Wire Contract (matches BlivionIaG/hi2#176)
//   - midrise16: stored weight nibble q in [-8, 7] represents q + 0.5
//   - sym15 default: activation q_a in [-7, 7], half2(sa, 0.5 * sum_a * sa)
//   - use_asym_zp opt-in (FC2/down_proj): zp * (sum_w + (midrise16 ? 0.5*G : 0))
//   - had_block in {32, 64, 128}, group_size in {32, 128}, K_out in {0, 4, 8, 16}
// ---------------------------------------------------------------------------
static constexpr uint32_t HIX2_HI4V2_FLAG_MIDRISE16 = (1u << 0);
static constexpr uint32_t HIX2_HI4V2_FLAG_ASYM_ZP   = (1u << 1);
static constexpr uint32_t HIX2_HI4V2_FLAG_OUT_F32   = (1u << 2);

struct Hix2Hi4V2ActPrepArgs {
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
    uint32_t k_out;         // 0, 4, 8, or 16
    uint32_t flags;         // HIX2_HI4V2_FLAG_MIDRISE16 | ASYM_ZP
};
static_assert(sizeof(Hix2Hi4V2ActPrepArgs) == 80, "Hix2Hi4V2ActPrepArgs size");

struct Hix2Hi4V2GemmArgs {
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
    uint32_t k_out;         // 0, 4, 8, or 16
    uint32_t flags;         // HIX2_HI4V2_FLAG_MIDRISE16 | ASYM_ZP | OUT_F32
};
static_assert(sizeof(Hix2Hi4V2GemmArgs) == 112, "Hix2Hi4V2GemmArgs size");

// Zero-LDS Wave32 orthonormal Sylvester FWHT over 8 elements/lane (256 elems/wave).
// Supports had_block in {32, 64, 128} cleanly via kTargetArch shfl_xor primitives.
__device__ __forceinline__ void hi4_v2_fwht8_wave32(float (&v)[8], uint32_t had_block) {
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

__device__ __forceinline__ uint32_t hi4_v2_pack_half2(float lo, float hi) {
    const uint32_t a = static_cast<uint32_t>(hix2_f2h_bits(lo));
    const uint32_t b = static_cast<uint32_t>(hix2_f2h_bits(hi));
    return a | (b << 16);
}

using hi4_v2_i32x2 = int __attribute__((ext_vector_type(2)));
using hi4_v2_i32x8 = int __attribute__((ext_vector_type(8)));

template <bool HasWmmaI4>
__device__ __forceinline__ hi4_v2_i32x8 hi4_v2_wmma_i32_s4_impl(
    hi4_v2_i32x2 a, hi4_v2_i32x2 b, hi4_v2_i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (HasWmmaI4) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, false);
    }
#endif
    (void)a;
    (void)b;
    return c;
}

__device__ __forceinline__ hi4_v2_i32x8 hi4_v2_wmma_i32_s4(
    hi4_v2_i32x2 a, hi4_v2_i32x2 b, hi4_v2_i32x8 c) {
    return hi4_v2_wmma_i32_s4_impl<kTargetArch.has_wmma_i4>(a, b, c);
}

__device__ __forceinline__ int hi4_v2_wmma_row(int lane, int i) {
    return (i << 1) | (lane >> 4);
}

__device__ __forceinline__ void kir_hi4_gemm_bm64(const Hix2Hi4GemvArgs& p) {
    if (p.group != 32u) return;
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t CH = 16u;   // words per K chunk (=4 g32 groups)
    constexpr uint32_t CG = 4u;    // groups per chunk
    constexpr uint32_t WPAD = 17u;
    constexpr uint32_t APAD = 17u;
    __shared__ uint32_t sw[BN * WPAD];
    __shared__ uint32_t sa[BM * APAD];
    __shared__ float sws[BN * CG];
    __shared__ int ssq[BN * CG];
    __shared__ float sas[BM * CG];
    __shared__ float szp[BM * CG];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t tok0 = static_cast<uint32_t>(blockIdx.y) * BM;
    const uint32_t row0 = static_cast<uint32_t>(blockIdx.x) * BN;
    if (tok0 >= p.m_tokens) return;
    const uint32_t groups = p.k_cols / 32u;
    const uint32_t k_words = p.k_cols >> 3;
    G_CPTR(uint32_t) wq = (G_CPTR(uint32_t))p.wq_va;
    G_CPTR(uint32_t) aq = (G_CPTR(uint32_t))p.aq_va;
    G_CPTR(uint16_t) s1 = (G_CPTR(uint16_t))p.s1_va;
    G_CPTR(unsigned char) s2 = (G_CPTR(unsigned char))p.s2_va;
    G_CPTR(int) sumq = (G_CPTR(int))p.sumq_va;
    G_CPTR(float) sa_g = (G_CPTR(float))p.sa_va;
    G_CPTR(float) zp_g = (G_CPTR(float))p.zp_va;

    float acc[8][4];
    #pragma unroll
    for (uint32_t t = 0; t < 8u; ++t)
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) acc[t][i] = 0.0f;

    for (uint32_t k0 = 0; k0 < k_words; k0 += CH) {
        for (uint32_t idx = tid; idx < BN * CH; idx += 256u) {
            const uint32_t lr = idx / CH;
            const uint32_t cw = idx - lr * CH;
            const uint32_t row = row0 + lr;
            uint32_t v = 0u;
            if (row < p.n_rows && k0 + cw < k_words) v = wq[row * k_words + k0 + cw];
            sw[lr * WPAD + cw] = v;
        }
        for (uint32_t idx = tid; idx < BM * CH; idx += 256u) {
            const uint32_t lt = idx / CH;
            const uint32_t cw = idx - lt * CH;
            const uint32_t tok = tok0 + lt;
            uint32_t v = 0u;
            if (tok < p.m_tokens && k0 + cw < k_words) v = aq[tok * k_words + k0 + cw];
            sa[lt * APAD + cw] = v;
        }
        for (uint32_t idx = tid; idx < BN * CG; idx += 256u) {
            const uint32_t lr = idx / CG;
            const uint32_t gg = idx - lr * CG;
            const uint32_t row = row0 + lr;
            const uint32_t g = k0 / 4u + gg;
            float ws = 0.0f;
            int sq = 0;
            if (row < p.n_rows && g < groups) {
                ws = hix2_h_bits2f(s1[row]) * hi4_e4m3_to_f32(s2[row * groups + g]);
                sq = sumq[row * groups + g];
            }
            sws[lr * CG + gg] = ws;
            ssq[lr * CG + gg] = sq;
        }
        for (uint32_t idx = tid; idx < BM * CG; idx += 256u) {
            const uint32_t lt = idx / CG;
            const uint32_t gg = idx - lt * CG;
            const uint32_t tok = tok0 + lt;
            const uint32_t g = k0 / 4u + gg;
            float as = 0.0f, az = 0.0f;
            if (tok < p.m_tokens && g < groups) {
                as = sa_g[tok * groups + g];
                az = zp_g[tok * groups + g];
            }
            sas[lt * CG + gg] = as;
            szp[lt * CG + gg] = az;
        }
        __syncthreads();

        const uint32_t ng = (k_words - k0 >= CH) ? CG : ((k_words - k0) / 4u);
        for (uint32_t gl = 0; gl < ng; ++gl) {
            const uint32_t aw = gl * 4u;
            float as[8], az[8];
            #pragma unroll
            for (uint32_t t = 0; t < 8u; ++t) {
                const uint32_t lt = wave * 8u + t;
                as[t] = sas[lt * CG + gl];
                az[t] = szp[lt * CG + gl];
            }
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t lr = lane + i * 32u;
                if (row0 + lr >= p.n_rows) continue;
                const uint32_t wb = lr * WPAD + aw;
                const u32x4 wv = u32x4{sw[wb], sw[wb + 1u], sw[wb + 2u], sw[wb + 3u]};
                const float ws = sws[lr * CG + gl];
                const float sq = static_cast<float>(ssq[lr * CG + gl]);
                #pragma unroll
                for (uint32_t t = 0; t < 8u; ++t) {
                    const uint32_t ab = (wave * 8u + t) * APAD + aw;
                    int d = 0;
                    d = hi4_dot8(sa[ab], wv[0], d);
                    d = hi4_dot8(sa[ab + 1u], wv[1], d);
                    d = hi4_dot8(sa[ab + 2u], wv[2], d);
                    d = hi4_dot8(sa[ab + 3u], wv[3], d);
                    acc[t][i] = fmaf(ws * as[t], static_cast<float>(d), acc[t][i] + ws * az[t] * sq);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t t = 0; t < 8u; ++t) {
        const uint32_t tok = tok0 + wave * 8u + t;
        if (tok >= p.m_tokens) continue;
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t row = row0 + lane + i * 32u;
            if (row >= p.n_rows) continue;
            const uint64_t off = static_cast<uint64_t>(tok) * p.ldo + row;
            if (p.out_f32 != 0u) ((G_PTR(float))p.out_va)[off] = acc[t][i];
            else ((G_PTR(uint16_t))p.out_va)[off] = hix2_f2h_bits(acc[t][i]);
        }
    }
}

} // namespace hix2_kir
