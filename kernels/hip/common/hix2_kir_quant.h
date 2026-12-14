#pragma once
// HIX2-KIR Quantized Decoder Templates
//
// HI4 v0: W4A4 uniform int4 lanes, g32 E4M3 stage-2, per-row fp16 stage-1,
// asymmetric per-token int4 activations, signed-Hadamard-128 rotation.
// Decoded by `v_dot8_i32_i4` (RDNA2 only; see targets.json has_dot8_i4).
//
// Wire contract: v62-study/docs/specs/hi4-v0.md §3, §5, §7, §13.
//   wq[r, k/8]      int32  8 packed int4 codes per word (little-endian nibble)
//   s1[r]           f16    stage-1 per-row scale
//   s2[r, k/32]     e4m3   stage-2 per-32-group scale
//   sumq[r, k/32]   int32  sum of the 32 sign-extended codes (zero-point term)
//   aq[m, k/8]      int32  packed int4 activations
//   sa[m, k/32]     f32    per-token/per-group activation scale
//   zp[m, k/32]     int32  per-token/per-group activation zero point
//   y[m, r] = sum_g s1[r] * s2[r,g] * (sa[m,g] * dot8(w_g, a_g) + zp[m,g] * sumq[r,g])

#include "hix2_hi4_codec.h"
#include "hix2_kir_sched.h"

namespace hix2_kir {

// ---------------------------------------------------------------------------
// HI4 GEMM: 32 tokens x (ROWS_PER_WARP * WAVES) rows per block, one token per
// lane. Weight words are warp-broadcast per row (32-token reuse); no LDS.
// ---------------------------------------------------------------------------

struct KirHi4GemmArgs {
    uint64_t wq_va;    // int32 [n_rows, k/8]
    uint64_t s1_va;    // f16   [n_rows]
    uint64_t s2_va;    // e4m3  [n_rows, k/32]
    uint64_t sumq_va;  // int32 [n_rows, k/32]
    uint64_t aq_va;    // int32 [m_tokens, k/8]
    uint64_t sa_va;    // f32   [m_tokens, k/32]
    uint64_t zp_va;    // int32 [m_tokens, k/32]
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldo;
    uint32_t out_f32;
    uint32_t pad;
};

// sumq[r, g] = sum of the 32 int4 codes of weight group g (loader prep).
struct Hix2Hi4PrepSumsArgs {
    uint64_t wq_va;    // int32 [n_rows, k_cols/8]
    uint64_t sumq_va;  // int32 [n_rows, k_cols/32] out
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(Hix2Hi4PrepSumsArgs) == 32, "Hix2Hi4PrepSumsArgs size");

// Signed-Hadamard-128 + per-token/group asymmetric int4 activation quant.
struct Hix2Hi4ActQuantArgs {
    uint64_t x_va;      // f16 [m_tokens, k_cols]
    uint64_t signs_va;  // int8 [k_cols/128, 128] (+1/-1), or 0 for no rotation
    uint64_t aq_va;     // int32 [m_tokens, k_cols/8]
    uint64_t sa_va;     // f32 [m_tokens, k_cols/32]
    uint64_t zp_va;     // int32 [m_tokens, k_cols/32]
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t n_blocks;  // k_cols / 128
    uint32_t pad;
};
static_assert(sizeof(Hix2Hi4ActQuantArgs) == 56, "Hix2Hi4ActQuantArgs size");

template <int WAVES = 8, int ROWS_PER_WARP = 4>
__device__ __forceinline__ void kir_hi4_gemm_run(const KirHi4GemmArgs& p) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const int m0 = static_cast<int>(blockIdx.y) * 32;
    const int n0 = static_cast<int>(blockIdx.x) * (ROWS_PER_WARP * WAVES);
    const int m = m0 + static_cast<int>(lane);
    if (m >= static_cast<int>(p.m_tokens)) return;
    if (n0 >= static_cast<int>(p.n_rows)) return;

    const int groups = static_cast<int>(p.k_cols) >> 5;
    const int k_words = static_cast<int>(p.k_cols) >> 3;
    G_CPTR(unsigned int) aq = reinterpret_cast<G_CPTR(unsigned int)>(p.aq_va);
    G_CPTR(float) sa = reinterpret_cast<G_CPTR(float)>(p.sa_va);
    G_CPTR(int) zp = reinterpret_cast<G_CPTR(int)>(p.zp_va);
    G_CPTR(unsigned int) wq = reinterpret_cast<G_CPTR(unsigned int)>(p.wq_va);
    G_CPTR(uint16_t) s1 = reinterpret_cast<G_CPTR(uint16_t)>(p.s1_va);
    G_CPTR(unsigned char) s2 = reinterpret_cast<G_CPTR(unsigned char)>(p.s2_va);
    G_CPTR(int) sumq = reinterpret_cast<G_CPTR(int)>(p.sumq_va);

    int rows[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP];
    float r_s1[ROWS_PER_WARP];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        rows[i] = n0 + static_cast<int>(wave) * ROWS_PER_WARP + i;
        acc[i] = 0.0f;
        r_s1[i] = rows[i] < static_cast<int>(p.n_rows)
                      ? hix2_h_bits2f(s1[static_cast<uint64_t>(rows[i])])
                      : 0.0f;
    }

    const uint64_t a_base = static_cast<uint64_t>(m) * static_cast<uint64_t>(k_words);
    const uint64_t g_base = static_cast<uint64_t>(m) * static_cast<uint64_t>(groups);
    for (int g = 0; g < groups; ++g) {
        const unsigned int a0 = aq[a_base + 4 * g + 0];
        const unsigned int a1 = aq[a_base + 4 * g + 1];
        const unsigned int a2 = aq[a_base + 4 * g + 2];
        const unsigned int a3 = aq[a_base + 4 * g + 3];
        const float a_s = sa[g_base + g];
        const int a_zp = zp[g_base + g];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; ++i) {
            if (rows[i] >= static_cast<int>(p.n_rows)) continue;
            const uint64_t w_base =
                static_cast<uint64_t>(rows[i]) * static_cast<uint64_t>(k_words) + 4 * g;
            int d = 0;
#if defined(__HIP_DEVICE_COMPILE__)
            d = hi4_dot8(a0, wq[w_base + 0], d);
            d = hi4_dot8(a1, wq[w_base + 1], d);
            d = hi4_dot8(a2, wq[w_base + 2], d);
            d = hi4_dot8(a3, wq[w_base + 3], d);
#else
            d = hi4_dot8(a0, wq[w_base + 0], d);
            d = hi4_dot8(a1, wq[w_base + 1], d);
            d = hi4_dot8(a2, wq[w_base + 2], d);
            d = hi4_dot8(a3, wq[w_base + 3], d);
#endif
            const uint64_t sg = static_cast<uint64_t>(rows[i]) * static_cast<uint64_t>(groups) + g;
            acc[i] += hi4_group_out(
                r_s1[i], hi4_e4m3_to_f32(s2[sg]), a_s, a_zp, sumq[sg], d);
        }
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        if (rows[i] >= static_cast<int>(p.n_rows)) continue;
        const uint64_t off = static_cast<uint64_t>(m) * p.ldo + rows[i];
        if (p.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(p.out_va)[off] = acc[i];
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(acc[i]);
        }
    }
}

} // namespace hix2_kir

#if defined(__HIPCC__)
extern "C" __global__ void hix2_hi4_gemm(hix2_kir::KirHi4GemmArgs);
extern "C" __global__ void hix2_hi4_prep_sums(hix2_kir::Hix2Hi4PrepSumsArgs);
extern "C" __global__ void hix2_hi4_act_quant(hix2_kir::Hix2Hi4ActQuantArgs);
#endif
