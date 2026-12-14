#pragma once
// HIX2-KIR Quantized Decoder Templates
//
// HI4 v0: W4A4 uniform int4 lanes, stage-2 E4M3 groups of g in {16, 32},
// per-row fp16 stage-1, asymmetric per-token int4 activations (activation
// groups = weight group size), signed-Hadamard-128 rotation.
// Decoded by `v_dot8_i32_i4` (RDNA2 only; see targets.json has_dot8_i4).
//
// Wire contract: v62-study/docs/specs/hi4-v0.md §3, §5, §7, §13.
//   wq[r, k/8]          int32  8 packed int4 codes per word (little-endian nibble)
//   s1[r]               f16    stage-1 per-row scale
//   s2[r, k/g]          e4m3   stage-2 per-group scale
//   sumq[r, k/g]        int32  sum of the g sign-extended codes (zero-point term)
//   aq[m, k/8]          int32  packed int4 activations
//   sa[m, k/g]          f32    per-token/per-group activation scale
//   zp[m, k/g]          f32    per-token/per-group activation grid offset
//   y[m, r] = sum_g s1[r] * s2[r,g] * (sa[m,g] * dot8(w_g, a_g) + zp[m,g] * sumq[r,g])
//
// Optional A8 escapes (§7):
//   esc_cols[E_c]       int32  rotated column indices
//   esc_x[m, E_c]       f16    unquantized rotated activation columns
//   esc_w8[r, E_c]      int8   escaped column codes (zero on escaped rows)
//   esc_scale[E_c]      f16    per-column scales
//   esc_rows[E_r]       int32  escaped row indices
//   esc_row_w8[E_r, K]  int8   A8 row codes (full row)
//   esc_row_sumq[E_r, K/g] int32 sum of the g int8 codes per group

#include "hix2_hi4_codec.h"
#include "hix2_kir_sched.h"

namespace hix2_kir {

// ---------------------------------------------------------------------------
// HI4 GEMM: 32 tokens x (ROWS_PER_WARP * WAVES) rows per block, one token per
// lane. Weight words are warp-broadcast per row (32-token reuse); no LDS.
// ---------------------------------------------------------------------------

struct KirHi4GemmArgs {
    uint64_t wq_va;     // int32 [n_rows, k/8]
    uint64_t s1_va;     // f16   [n_rows]
    uint64_t s2_va;     // e4m3  [n_rows, k/group]
    uint64_t sumq_va;   // int32 [n_rows, k/group]
    uint64_t aq_va;     // int32 [m_tokens, k/8]
    uint64_t sa_va;     // f32   [m_tokens, k/group]
    uint64_t zp_va;     // f32 [m_tokens, k/group]
    uint64_t out_va;
    uint64_t esc_x_va;     // f16 [m_tokens, n_esc_cols], or 0
    uint64_t esc_w8_va;    // int8 [n_rows, n_esc_cols], or 0
    uint64_t esc_scale_va; // f16 [n_esc_cols], or 0
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldo;
    uint32_t out_f32;
    uint32_t group;        // 16 or 32
    uint32_t n_esc_cols;
    uint32_t pad;
};
static_assert(sizeof(KirHi4GemmArgs) == 120, "KirHi4GemmArgs size");

// sumq[r, g] = sum of the group int4 codes of weight group g (loader prep).
// W4A4 decode GEMV: one warp per output row, weight row loaded once and
// reused across all m_tokens (m_tokens <= 8).
struct Hix2Hi4GemvArgs {
    uint64_t wq_va;
    uint64_t s1_va;
    uint64_t s2_va;
    uint64_t sumq_va;
    uint64_t aq_va;
    uint64_t sa_va;
    uint64_t zp_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldo;
    uint32_t group;
    uint32_t out_f32;
    uint32_t pad0;
    uint32_t pad1;
};

struct Hix2Hi4PrepSumsArgs {
    uint64_t wq_va;    // int32 [n_rows, k_cols/8]
    uint64_t sumq_va;  // int32 [n_rows, k_cols/group] out
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t group;    // 16 or 32
    uint32_t pad1;
};
static_assert(sizeof(Hix2Hi4PrepSumsArgs) == 32, "Hix2Hi4PrepSumsArgs size");

// Signed-Hadamard-128 + per-token/group asymmetric int4 activation quant,
// optional runtime QAD (9-pair scale/zp search) and escaped-column capture.
struct Hix2Hi4ActQuantArgs {
    uint64_t x_va;      // f16 [m_tokens, k_cols]
    uint64_t signs_va;  // int8 [k_cols/128, 128] (+1/-1), or 0 for no rotation
    uint64_t aq_va;     // int32 [m_tokens, k_cols/8]
    uint64_t sa_va;     // f32 [m_tokens, k_cols/group]
    uint64_t zp_va;     // f32 [m_tokens, k_cols/group]
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t n_blocks;  // k_cols / 128
    uint32_t group;     // 16 or 32
    uint32_t qad;       // 0 = plain (sa0, zp0), 1 = 9-pair QAD search
    uint32_t n_esc_cols;
    uint32_t pad0;
    uint32_t pad1;
    uint64_t esc_cols_va; // int32 [n_esc_cols] sorted rotated column indices, or 0
    uint64_t esc_x_va;    // f16 [m_tokens, n_esc_cols] out, or 0
};
static_assert(sizeof(Hix2Hi4ActQuantArgs) == 88, "Hix2Hi4ActQuantArgs size");

// A8 escaped-row GEMM. Writes (overwrites) rows esc_rows[e] of the output.
struct Hix2Hi4EscRowsGemmArgs {
    uint64_t esc_rows_va;  // int32 [n_esc_rows]
    uint64_t esc_w8_va;    // int8  [n_esc_rows, k_cols]
    uint64_t esc_sumq_va;  // int32 [n_esc_rows, k_cols/group]
    uint64_t s1_va;        // f16   [n_rows]
    uint64_t s2_va;        // e4m3  [n_rows, k_cols/group]
    uint64_t aq_va;        // int32 [m_tokens, k_cols/8]
    uint64_t sa_va;        // f32   [m_tokens, k_cols/group]
    uint64_t zp_va;        // f32 [m_tokens, k_cols/group]
    uint64_t out_va;       // same layout as the main GEMM output
    uint32_t m_tokens;
    uint32_t n_esc_rows;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldo;
    uint32_t out_f32;
    uint32_t group;
    uint32_t pad;
};
static_assert(sizeof(Hix2Hi4EscRowsGemmArgs) == 104, "Hix2Hi4EscRowsGemmArgs size");

// sum of int8 codes per group for escaped rows (loader prep).
struct Hix2Hi4PrepEscSumsArgs {
    uint64_t esc_w8_va;    // int8  [n_esc_rows, k_cols]
    uint64_t esc_sumq_va;  // int32 [n_esc_rows, k_cols/group] out
    uint32_t n_esc_rows;
    uint32_t k_cols;
    uint32_t group;
    uint32_t pad;
};
static_assert(sizeof(Hix2Hi4PrepEscSumsArgs) == 32, "Hix2Hi4PrepEscSumsArgs size");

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

    const int group = static_cast<int>(p.group);
    const int gw = group >> 3;  // packed weight/activation words per group
    const int groups = static_cast<int>(p.k_cols) / group;
    const int k_words = static_cast<int>(p.k_cols) >> 3;
    G_CPTR(unsigned int) aq = reinterpret_cast<G_CPTR(unsigned int)>(p.aq_va);
    G_CPTR(float) sa = reinterpret_cast<G_CPTR(float)>(p.sa_va);
    G_CPTR(float) zp = reinterpret_cast<G_CPTR(float)>(p.zp_va);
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
        const uint64_t ab = a_base + static_cast<uint64_t>(g) * static_cast<uint64_t>(gw);
        const unsigned int a0 = aq[ab + 0];
        const unsigned int a1 = aq[ab + 1];
        const unsigned int a2 = gw == 4 ? aq[ab + 2] : 0u;
        const unsigned int a3 = gw == 4 ? aq[ab + 3] : 0u;
        const float a_s = sa[g_base + g];
        const float a_zp = zp[g_base + g];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; ++i) {
            if (rows[i] >= static_cast<int>(p.n_rows)) continue;
            const uint64_t w_base =
                static_cast<uint64_t>(rows[i]) * static_cast<uint64_t>(k_words) +
                static_cast<uint64_t>(g) * static_cast<uint64_t>(gw);
            int d = 0;
            d = hi4_dot8(a0, wq[w_base + 0], d);
            d = hi4_dot8(a1, wq[w_base + 1], d);
            if (gw == 4) {
                d = hi4_dot8(a2, wq[w_base + 2], d);
                d = hi4_dot8(a3, wq[w_base + 3], d);
            }
            const uint64_t sg = static_cast<uint64_t>(rows[i]) * static_cast<uint64_t>(groups) + g;
            acc[i] += hi4_group_out(
                r_s1[i], hi4_e4m3_to_f32(s2[sg]), a_s, a_zp, sumq[sg], d);
        }
    }

    if (p.n_esc_cols != 0u && p.esc_x_va != 0ull && p.esc_w8_va != 0ull &&
        p.esc_scale_va != 0ull) {
        G_CPTR(uint16_t) ex = reinterpret_cast<G_CPTR(uint16_t)>(p.esc_x_va);
        G_CPTR(signed char) ew = reinterpret_cast<G_CPTR(signed char)>(p.esc_w8_va);
        G_CPTR(uint16_t) es = reinterpret_cast<G_CPTR(uint16_t)>(p.esc_scale_va);
        const uint64_t xb = static_cast<uint64_t>(m) * static_cast<uint64_t>(p.n_esc_cols);
        for (uint32_t e = 0; e < p.n_esc_cols; ++e) {
            const float xv = hix2_h_bits2f(ex[xb + e]) * hix2_h_bits2f(es[e]);
            #pragma unroll
            for (int i = 0; i < ROWS_PER_WARP; ++i) {
                if (rows[i] >= static_cast<int>(p.n_rows)) continue;
                const uint64_t wi =
                    static_cast<uint64_t>(rows[i]) * static_cast<uint64_t>(p.n_esc_cols) + e;
                acc[i] += xv * static_cast<float>(static_cast<int>(ew[wi]));
            }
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

template <int WAVES = 8, int ROWS_PER_WARP = 4>
__device__ __forceinline__ void kir_hi4_esc_rows_gemm_run(const Hix2Hi4EscRowsGemmArgs& p) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const int m = static_cast<int>(blockIdx.y) * 32 + static_cast<int>(lane);
    const int n0 = static_cast<int>(blockIdx.x) * (ROWS_PER_WARP * WAVES);
    if (m >= static_cast<int>(p.m_tokens)) return;
    if (n0 >= static_cast<int>(p.n_esc_rows)) return;

    const int group = static_cast<int>(p.group);
    const int gw = group >> 3;           // int4 activation words per group
    const int w8_words = group >> 2;     // int8 weight words per group
    const int groups = static_cast<int>(p.k_cols) / group;
    const int k_words = static_cast<int>(p.k_cols) >> 3;
    G_CPTR(int) esc_rows = reinterpret_cast<G_CPTR(int)>(p.esc_rows_va);
    G_CPTR(unsigned int) ew = reinterpret_cast<G_CPTR(unsigned int)>(p.esc_w8_va);
    G_CPTR(int) esumq = reinterpret_cast<G_CPTR(int)>(p.esc_sumq_va);
    G_CPTR(uint16_t) s1 = reinterpret_cast<G_CPTR(uint16_t)>(p.s1_va);
    G_CPTR(unsigned char) s2 = reinterpret_cast<G_CPTR(unsigned char)>(p.s2_va);
    G_CPTR(unsigned int) aq = reinterpret_cast<G_CPTR(unsigned int)>(p.aq_va);
    G_CPTR(float) sa = reinterpret_cast<G_CPTR(float)>(p.sa_va);
    G_CPTR(float) zp = reinterpret_cast<G_CPTR(float)>(p.zp_va);

    int row_orig[ROWS_PER_WARP];
    float acc[ROWS_PER_WARP];
    float r_s1[ROWS_PER_WARP];
    #pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        const int e = n0 + static_cast<int>(wave) * ROWS_PER_WARP + i;
        row_orig[i] = (e < static_cast<int>(p.n_esc_rows)) ? esc_rows[e] : -1;
        acc[i] = 0.0f;
        r_s1[i] = row_orig[i] >= 0 ? hix2_h_bits2f(s1[static_cast<uint64_t>(row_orig[i])]) : 0.0f;
    }

    const uint64_t a_base = static_cast<uint64_t>(m) * static_cast<uint64_t>(k_words);
    const uint64_t g_base = static_cast<uint64_t>(m) * static_cast<uint64_t>(groups);
    for (int g = 0; g < groups; ++g) {
        const float a_s = sa[g_base + g];
        const float a_zp = zp[g_base + g];
        #pragma unroll
        for (int i = 0; i < ROWS_PER_WARP; ++i) {
            if (row_orig[i] < 0) continue;
            const int e = n0 + static_cast<int>(wave) * ROWS_PER_WARP + i;
            const uint64_t wb = static_cast<uint64_t>(e) * static_cast<uint64_t>(p.k_cols >> 2) +
                                static_cast<uint64_t>(g) * static_cast<uint64_t>(w8_words);
            const uint64_t ab = a_base + static_cast<uint64_t>(g) * static_cast<uint64_t>(gw);
            int d = 0;
            for (int j = 0; j < gw; ++j) {
                const unsigned int aw = aq[ab + static_cast<uint64_t>(j)];
                d = hi4_dot4_i8(hi4_widen_i4_lo(aw), ew[wb + 2 * j + 0], d);
                d = hi4_dot4_i8(hi4_widen_i4_hi(aw), ew[wb + 2 * j + 1], d);
            }
            const int sq = esumq[static_cast<uint64_t>(e) * static_cast<uint64_t>(groups) + g];
            const uint64_t sg = static_cast<uint64_t>(row_orig[i]) * static_cast<uint64_t>(groups) + g;
            acc[i] += hi4_group_out(
                r_s1[i], hi4_e4m3_to_f32(s2[sg]), a_s, a_zp, sq, d);
        }
    }

    #pragma unroll
    for (int i = 0; i < ROWS_PER_WARP; ++i) {
        if (row_orig[i] < 0) continue;
        const uint64_t off = static_cast<uint64_t>(m) * p.ldo + static_cast<uint64_t>(row_orig[i]);
        if (p.out_f32 != 0u) {
            reinterpret_cast<G_PTR(float)>(p.out_va)[off] = acc[i];
        } else {
            reinterpret_cast<G_PTR(uint16_t)>(p.out_va)[off] = hix2_f2h_bits(acc[i]);
        }
    }
}

} // namespace hix2_kir

#if defined(__HIPCC__)
extern "C" __global__ void hix2_hi4_gemv(hix2_kir::Hix2Hi4GemvArgs);
extern "C" __global__ void hix2_hi4_gemm_rows(hix2_kir::Hix2Hi4GemvArgs);
extern "C" __global__ void hix2_hi4_gemm(hix2_kir::KirHi4GemmArgs);
extern "C" __global__ void hix2_hi4_gemm_kir(hix2_kir::Hix2Hi4GemvArgs);
extern "C" __global__ void hix2_hi4_prep_sums(hix2_kir::Hix2Hi4PrepSumsArgs);
extern "C" __global__ void hix2_hi4_act_quant(hix2_kir::Hix2Hi4ActQuantArgs);
extern "C" __global__ void hix2_hi4_esc_rows_gemm(hix2_kir::Hix2Hi4EscRowsGemmArgs);
extern "C" __global__ void hix2_hi4_prep_esc_sums(hix2_kir::Hix2Hi4PrepEscSumsArgs);
#endif
