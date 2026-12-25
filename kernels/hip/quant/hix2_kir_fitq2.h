#pragma once
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   FITQ 2.0 (Fewest-Instruction Trellis Quantization) format, codebooks,
//   and normative C99/Zig reference decoder by Morrowmake
//   (https://github.com/Morrowmake/fitq, FORMAT.md CC-BY-4.0, tools Apache-2.0).
//
// HIX2-KIR Header-Only FITQ 2.0 Quantized Kernels:
//   - All 15 packed codecs (fq0p5..fq6 across v16_lin, v16_tern, u4_v8, q2_v8,
//     q2, q3, q4) + row-major v2_plain8
//   - Input-major tile order [k_tiles, r_tiles, W]
//   - Per-128-column activation quantization (blk128: out_sc[m, k_blk], out_sum[m, k_blk])
//   - Signed Hadamard input rotation up to rot_in = 16384 in <= 16 KiB LDS
//   - FP32 s_row * FP32 unit epilogue; Split-K partial plane per kb128 block
//   - Strictly Wave32, zero-LDS GEMV decode, RDNA1/2 sdot4 + RDNA3 WMMA_i8 GEMM.

#include "hix2_kir_fitq.h"
#include "../common/hix2_kir_reduce.h"

namespace hix2_kir {

enum class Fitq2Fam : uint8_t {
    V16_LIN = 0,
    V16_TERN = 1,
    U4_V8 = 2,
    Q2_V8 = 3,
    Q2 = 4,
    Q3 = 5,
    Q4 = 6,
    PLAIN8 = 7,
};

template <uint32_t CodeId>
struct Fitq2CodeMeta;

template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ0P5> {
    static constexpr uint32_t V = 16u, W = 4u, Wc = 4u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::V16_LIN;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -384.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ0P75> {
    static constexpr uint32_t V = 16u, W = 6u, Wc = 6u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::V16_TERN;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -256.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1> {
    static constexpr uint32_t V = 8u, W = 8u, Wc = 8u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::U4_V8;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -1920.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P25> {
    static constexpr uint32_t V = 8u, W = 10u, Wc = 10u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2_V8;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P5> {
    static constexpr uint32_t V = 8u, W = 12u, Wc = 12u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2_V8;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P75> {
    static constexpr uint32_t V = 4u, W = 14u, Wc = 14u, kS = 7u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ2> {
    static constexpr uint32_t V = 4u, W = 16u, Wc = 16u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -5760.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ2P5> {
    static constexpr uint32_t V = 4u, W = 20u, Wc = 20u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -5760.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ3> {
    static constexpr uint32_t V = 4u, W = 24u, Wc = 16u, kS = 8u, L = 32u, fBits = 1u, sc = 1u, delta = 8u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -4864.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ3P5> {
    static constexpr uint32_t V = 4u, W = 28u, Wc = 12u, kS = 6u, L = 24u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -5376.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ4> {
    static constexpr uint32_t V = 4u, W = 32u, Wc = 16u, kS = 8u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -7296.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ4P5> {
    static constexpr uint32_t V = 4u, W = 36u, Wc = 20u, kS = 10u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -7296.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ5> {
    static constexpr uint32_t V = 4u, W = 40u, Wc = 16u, kS = 8u, L = 32u, fBits = 3u, sc = 4u, delta = 7u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = (32768.0f - 29312.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ5P5> {
    static constexpr uint32_t V = 4u, W = 44u, Wc = 12u, kS = 6u, L = 24u, fBits = 4u, sc = 3u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = (32768.0f - 24960.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ6> {
    static constexpr uint32_t V = 4u, W = 48u, Wc = 16u, kS = 8u, L = 32u, fBits = 4u, sc = 3u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q4;
    static constexpr bool isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = (32768.0f - 30720.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_V2_PLAIN8> {
    static constexpr uint32_t V = 0u, W = 0u, Wc = 0u, kS = 0u, L = 0u, fBits = 0u, sc = 0u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::PLAIN8;
    static constexpr bool isPlain8 = true, needsXor80 = true;
    static constexpr float kShiftC = 0.0f;
};

template <uint32_t CodeId>
__device__ __forceinline__ float fitq2_desc_unit(G_CPTR(Hix2FitqDesc) desc) {
    if constexpr (Fitq2CodeMeta<CodeId>::isPlain8) {
        return 1.0f;
    } else {
        return __builtin_bit_cast(float, desc->pad[0]);
    }
}

struct Fitq2LanePlan {
    uint32_t p0;
    uint32_t p1;
};

template <uint32_t CodeId>
__device__ __forceinline__ Fitq2LanePlan fitq2_make_lane_plan(uint32_t r, uint32_t half_base) {
    using M = Fitq2CodeMeta<CodeId>;
    Fitq2LanePlan plan{0u, 0u};
    if constexpr (M::isPlain8) {
        return plan;
    } else if constexpr (M::V == 4u && M::Wc == 16u && M::kS == 8u && M::L == 32u) {
        plan.p0 = half_base | ((r + 15u) & 15u);
    } else if constexpr (M::V == 16u) {
        const uint32_t e = (r + 1u) * M::kS;
        const uint32_t w = (e - 1u) >> 5;
        const uint32_t pw = (w + M::Wc - 1u) % M::Wc;
        const uint32_t rsh = 32u * (w + 1u) - e;
        plan.p0 = (half_base | pw) | ((half_base | w) << 8) | (rsh << 16);
    } else if constexpr (M::V == 8u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t e = (2u * r + s + 1u) * M::kS;
            const uint32_t w = (e - 1u) >> 5;
            const uint32_t pw = (w + M::Wc - 1u) % M::Wc;
            const uint32_t rsh = 32u * (w + 1u) - e;
            plan.p0 |= ((half_base | pw) << (s * 16u)) | ((half_base | w) << (s * 16u + 8u));
            plan.p1 |= rsh << (s * 8u);
        }
    } else {
        const uint32_t w_min = ((4u * r + 1u) * M::kS - 1u) >> 5;
        const uint32_t j0 = (w_min + M::Wc - 1u) % M::Wc;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t jk = (j0 + k >= M::Wc) ? (j0 + k - M::Wc) : (j0 + k);
            const uint32_t lk = half_base | (jk & 15u);
            const uint32_t hi = (jk >= 16u) ? 1u : 0u;
            plan.p0 |= (lk | (hi << 5)) << (6u * k);
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t e = (4u * r + p + 1u) * M::kS;
            const uint32_t w = (e - 1u) >> 5;
            if (p > 0u && w != w_min) {
                plan.p0 |= 1u << (17u + p);
            }
            plan.p1 |= (32u * (w + 1u) - e) << (8u * p);
        }
    }
    return plan;
}

// Cooperative 16-lane decode of one 16x16 FITQ 2.0 input-major tile (or row-major v2_plain8 strip).
template <uint32_t CodeId, bool RAW_U8, bool UseSlc>
__device__ __forceinline__ void fitq2_decode_tile_row(
    G_CPTR(uint32_t) qdata_u32,
    uint32_t tile_r,
    uint32_t n_rt_16,
    uint32_t kt,
    uint32_t k_cols,
    uint32_t r,
    uint32_t half_base,
    const Fitq2LanePlan& plan,
    uint32_t (&q)[4]) {
    using M = Fitq2CodeMeta<CodeId>;
    if constexpr (M::isPlain8) {
        const uint64_t row = static_cast<uint64_t>(tile_r) * 16u + r;
        const uint64_t w_off = (row * k_cols >> 2) + static_cast<uint64_t>(kt) * 4u;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(qdata_u32 + w_off + p);
            q[p] = RAW_U8 ? w : (w ^ 0x80808080u);
        }
        return;
    }

    G_CPTR(uint32_t) tile_ptr = qdata_u32 + (static_cast<uint64_t>(kt) * n_rt_16 + tile_r) * M::W;
    const uint32_t wc0 = (r < M::Wc) ? hix2_load_u32_slc<UseSlc>(tile_ptr + r) : 0u;
    uint32_t wc1 = 0u;
    if constexpr (M::Wc > 16u) {
        if (r < (M::Wc - 16u)) {
            wc1 = hix2_load_u32_slc<UseSlc>(tile_ptr + 16u + r);
        }
    }

    if constexpr (M::V == 16u) {
        const uint32_t pw = fitq_shfl(wc0, plan.p0 & 0x1Fu);
        const uint32_t cw = fitq_shfl(wc0, (plan.p0 >> 8) & 0x1Fu);
        const uint32_t x = __builtin_amdgcn_alignbit(pw, cw, plan.p0 >> 16);
        const uint32_t a = x * kFitqCoarseK0[r & 3u];
        const uint32_t src = (M::fam == Fitq2Fam::V16_TERN) ? (a - ((a >> 1) & 0x55555555u)) : a;
        #pragma unroll
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            q[qi] = M::sc * ((src >> (2u * qi)) & 0x03030303u);
        }
        return;
    } else if constexpr (M::V == 8u) {
        const uint32_t phase0 = (r & 1u) << 1;
        const uint32_t k0_0 = kFitqCoarseK0[phase0 & 3u];
        const uint32_t k1_0 = kFitqCoarseK1[phase0 & 3u];
        const uint32_t k0_1 = kFitqCoarseK0[(phase0 + 1u) & 3u];
        const uint32_t k1_1 = kFitqCoarseK1[(phase0 + 1u) & 3u];
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t pw = fitq_shfl(wc0, (plan.p0 >> (s * 16u)) & 0x1Fu);
            const uint32_t cw = fitq_shfl(wc0, (plan.p0 >> (s * 16u + 8u)) & 0x1Fu);
            const uint32_t x = __builtin_amdgcn_alignbit(pw, cw, (plan.p1 >> (s * 8u)) & 0xFFu);
            const uint32_t a = x * ((s == 0u) ? k0_0 : k0_1);
            if constexpr (M::fam == Fitq2Fam::U4_V8) {
                q[2u * s + 0u] = M::sc * (a & 0x0F0F0F0Fu);
                q[2u * s + 1u] = M::sc * ((a >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint32_t b = x * ((s == 0u) ? k1_0 : k1_1);
                q[2u * s + 0u] = M::sc * fitq_nib(a);
                q[2u * s + 1u] = M::sc * fitq_nib(b);
            }
        }
        return;
    } else {
        uint32_t wf_r = 0u, wf_a = 0u, wf_b = 0u, wf_c = 0u;
        if constexpr (M::fBits == 1u) {
            const uint32_t wf_self = (r < 8u) ? hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + r) : 0u;
            wf_a = fitq_shfl(wf_self, half_base | (r >> 1));
        } else if constexpr (M::fBits == 2u) {
            wf_r = hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + r);
        } else if constexpr (M::fBits == 3u) {
            const uint32_t wf0 = hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + r);
            const uint32_t wf1 = (r < 8u) ? hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + 16u + r) : 0u;
            const uint32_t g3 = 3u * (r >> 1);
            wf_a = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 0u);
            wf_b = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 1u);
            wf_c = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 2u);
        } else if constexpr (M::fBits == 4u) {
            wf_a = hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + 2u * r);
            wf_b = hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + 2u * r + 1u);
        }

        uint32_t raw_arr[4];
        if constexpr (M::Wc == 16u && M::kS == 8u && M::L == 32u) {
            const uint32_t wc_prev = fitq_shfl(wc0, plan.p0);
            raw_arr[0] = __builtin_amdgcn_alignbit(wc_prev, wc0, 24);
            raw_arr[1] = __builtin_amdgcn_alignbit(wc_prev, wc0, 16);
            raw_arr[2] = __builtin_amdgcn_alignbit(wc_prev, wc0, 8);
            raw_arr[3] = wc0;
        } else {
            uint32_t w0, w1, w2;
            const uint32_t l0 = plan.p0 & 0x1Fu;
            const uint32_t l1 = (plan.p0 >> 6) & 0x1Fu;
            const uint32_t l2 = (plan.p0 >> 12) & 0x1Fu;
            if constexpr (M::Wc <= 16u) {
                w0 = fitq_shfl(wc0, l0);
                w1 = fitq_shfl(wc0, l1);
                w2 = fitq_shfl(wc0, l2);
            } else {
                const uint32_t a0 = fitq_shfl(wc0, l0);
                const uint32_t b0 = fitq_shfl(wc1, l0);
                w0 = ((plan.p0 & (1u << 5)) != 0u) ? b0 : a0;
                const uint32_t a1 = fitq_shfl(wc0, l1);
                const uint32_t b1 = fitq_shfl(wc1, l1);
                w1 = ((plan.p0 & (1u << 11)) != 0u) ? b1 : a1;
                const uint32_t a2 = fitq_shfl(wc0, l2);
                const uint32_t b2 = fitq_shfl(wc1, l2);
                w2 = ((plan.p0 & (1u << 17)) != 0u) ? b2 : a2;
            }
            raw_arr[0] = __builtin_amdgcn_alignbit(w0, w1, plan.p1 & 0xFFu);
            #pragma unroll
            for (int p = 1; p < 4; ++p) {
                const bool step = ((plan.p0 & (1u << (17 + p))) != 0u);
                const uint32_t pw = step ? w1 : w0;
                const uint32_t cw = step ? w2 : w1;
                raw_arr[p] = __builtin_amdgcn_alignbit(pw, cw, (plan.p1 >> (8 * p)) & 0xFFu);
            }
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = (M::L == 24u) ? (raw_arr[p] & 0x00FFFFFFu) : raw_arr[p];
            uint32_t c;
            if constexpr (M::fam == Fitq2Fam::Q2) {
                c = fitq_coarse_phase<true>(x, p);
            } else if constexpr (M::fam == Fitq2Fam::Q3) {
                c = fitq_coarse_phase<false>(x, p);
            } else {
                const uint32_t a = x * kFitqCoarseK0[p];
                const uint32_t b = x * kFitqCoarseK1[p];
                c = fitq_nib(a) + fitq_nib(b);
            }
            uint32_t f = 0u;
            if constexpr (M::fBits == 1u) {
                const uint32_t sh = ((r & 1u) << 2) | static_cast<uint32_t>(p);
                f = (wf_a >> sh) & 0x01010101u;
            } else if constexpr (M::fBits == 2u) {
                f = (wf_r >> (2 * p)) & 0x03030303u;
            } else if constexpr (M::fBits == 3u) {
                const uint32_t s = ((r & 1u) << 2) | static_cast<uint32_t>(p);
                switch (s) {
                    case 0u: f = wf_a & 0x07070707u; break;
                    case 1u: f = (wf_a >> 3) & 0x07070707u; break;
                    case 2u: f = wf_b & 0x07070707u; break;
                    case 3u: f = (wf_b >> 3) & 0x07070707u; break;
                    case 4u: f = wf_c & 0x07070707u; break;
                    case 5u: f = (wf_c >> 3) & 0x07070707u; break;
                    case 6u: f = ((wf_a >> 6) & 0x03030303u) | ((wf_b >> 4) & 0x04040404u); break;
                    default: f = ((wf_b >> 7) & 0x01010101u) | ((wf_c >> 5) & 0x06060606u); break;
                }
            } else if constexpr (M::fBits == 4u) {
                const uint32_t wsrc = (p < 2) ? wf_a : wf_b;
                f = (p & 1) ? ((wsrc >> 4) & 0x0F0F0F0Fu) : (wsrc & 0x0F0F0F0Fu);
            }
            const uint32_t res = M::sc * c + M::delta * f;
            q[p] = (!RAW_U8 && M::needsXor80) ? (res ^ 0x80808080u) : res;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-128-Column Activation Quantization (Single-Pass <= 4096, 16 KiB LDS <= 16384)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void fitq2_quantize_blk128_wave32(
    float (&v)[4],
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t kb,
    uint32_t col,
    uint32_t k_cols,
    uint32_t lane) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = wave_max_f32<false>(amax);

    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int32_t sum_loc = 0;
    if (col < k_cols) {
        const uint32_t q4 = hix2_pack_i8x4_from_f(v[0], v[1], v[2], v[3], inv);
        out_w[col >> 2] = q4;
        sum_loc = sdot4_i8(static_cast<int32_t>(q4), 0x01010101, 0);
    }
    sum_loc = wave_sum_i32<false>(sum_loc);

    if (lane == 0u) {
        out_sc_row[kb] = sc;
        out_sum_row[kb] = sum_loc;
    }
}

__device__ __forceinline__ void fitq2_lds_quant_blk128_chunk(
    const float* lds_buf,
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t c0,
    uint32_t chunk,
    uint32_t k_cols,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_blk_chunk = (chunk + 127u) >> 7;
    const uint32_t kb0 = c0 >> 7;
    for (uint32_t b = wave; b < n_blk_chunk; b += 8u) {
        const uint32_t loc = b * 128u + lane * 4u;
        const uint32_t col = c0 + loc;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (loc + 3u < chunk) {
            const float4 fv = *reinterpret_cast<const float4*>(lds_buf + loc);
            v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
        }
        fitq2_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb0 + b, col, k_cols, lane);
    }
}

__device__ __forceinline__ float fitq2_load_x_elem(
    G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols) {
    if (col >= k_cols) return 0.0f;
    float v = hix2_h_bits2f(xp[col]);
    if (sig != nullptr) v = fitq_apply_sign_word(v, sig[col >> 5], col);
    return v;
}

__device__ __forceinline__ void fitq2_kronecker_combine_pair(
    float (&acc)[4], const float (&rhs)[4], bool sub) {
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        acc[i] = sub ? (acc[i] - rhs[i]) : (acc[i] + rhs[i]);
    }
}

template <typename Load4096Fn, typename Load4Fn>
__device__ __forceinline__ void fitq2_fwht_quant_blk128_driver(
    Load4096Fn&& load_4096_fn,
    Load4Fn&& load4_fn,
    G_PTR(uint32_t) out_w,
    G_PTR(float) out_sc_row,
    G_PTR(int32_t) out_sum_row,
    uint32_t k_cols,
    uint32_t rot_in,
    bool do_fwht_small,
    uint32_t tid) {
    __shared__ float lds_buf[4096];
    if (rot_in <= 4096u) {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            load_4096_fn(c0, chunk, lds_buf);
            if (do_fwht_small) {
                fitq_lds_fwht_chunk(lds_buf, chunk, rot_in, tid);
            } else {
                __syncthreads();
            }
            fitq2_lds_quant_blk128_chunk(lds_buf, out_w, out_sc_row, out_sum_row, c0, chunk, k_cols, tid);
            __syncthreads();
        }
        return;
    }
    const uint32_t b_sub = rot_in >> 12;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t r0 = 0u; r0 < k_cols; r0 += rot_in) {
        for (uint32_t b = 0u; b < b_sub; ++b) {
            const uint32_t c0 = r0 + b * 4096u;
            for (uint32_t tile = wave; tile < 32u; tile += 8u) {
                const uint32_t loc = tile * 128u + lane * 4u;
                float x0[4], x1[4];
                load4_fn(r0 + loc, lane, x0);
                load4_fn(r0 + 4096u + loc, lane, x1);
                if (b_sub == 2u) {
                    constexpr float inv_s2 = 0.7071067811865475f;
                    fitq2_kronecker_combine_pair(x0, x1, b != 0u);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) lds_buf[loc + i] = x0[i] * inv_s2;
                } else {
                    fitq2_kronecker_combine_pair(x0, x1, (b & 1u) != 0u);
                    load4_fn(r0 + 8192u + loc, lane, x1);
                    fitq2_kronecker_combine_pair(x0, x1, b >= 2u);
                    load4_fn(r0 + 12288u + loc, lane, x1);
                    fitq2_kronecker_combine_pair(x0, x1, (b == 1u || b == 2u));
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) lds_buf[loc + i] = x0[i] * 0.5f;
                }
            }
            fitq_lds_fwht_chunk(lds_buf, 4096u, 4096u, tid);
            fitq2_lds_quant_blk128_chunk(lds_buf, out_w, out_sc_row, out_sum_row, c0, 4096u, k_cols, tid);
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void fitq2_quant_a8_blk128_impl(const Hix2FitqQuantA8Blk128Args& args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t blk_sz = (args.blk_size != 0u) ? args.blk_size : HIX2_FITQ_A8_BLOCK_SIZE;
    (void)blk_sz;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t rot_in = (args.rot_in > 1u) ? args.rot_in : 1u;

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) sig = (rot_in > 1u && args.sign_in_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)
        : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(row) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(row) * k_blk;

    if (rot_in == 1u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (col + 3u < k_cols) {
                const uint2 xv = fitq_load_h4_bits(xp + col);
                hix2_unpack_h2_word(xv.x, v[0], v[1]);
                hix2_unpack_h2_word(xv.y, v[2], v[3]);
            }
            fitq2_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    fitq2_fwht_quant_blk128_driver(
        [&](uint32_t c0, uint32_t chunk, float* lds_buf) {
            for (uint32_t i = tid; i < chunk; i += 256u) {
                lds_buf[i] = fitq2_load_x_elem(xp, sig, c0 + i, k_cols);
            }
        },
        [&](uint32_t col_base, uint32_t, float (&out4)[4]) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                out4[i] = fitq2_load_x_elem(xp, sig, col_base + i, k_cols);
            }
        },
        out_w, out_sc_row, out_sum_row, k_cols, rot_in, true, tid);
}

__device__ __forceinline__ void fitq2_swiglu_load_unrot128_group(
    G_CPTR(uint16_t) gp,
    G_CPTR(uint16_t) up,
    G_CPTR(uint32_t) w13_osig,
    uint32_t w13_rot_out,
    G_CPTR(uint32_t) w2_isig,
    uint32_t w2_rot_in,
    uint32_t k_cols,
    uint32_t col_base,
    uint32_t lane,
    float (&out4)[4]) {
    const uint32_t col = col_base + lane * 4u;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (col + 3u < k_cols) {
        const uint2 gv = fitq_load_h4_bits(gp + col);
        const uint2 uv = fitq_load_h4_bits(up + col);
        hix2_unpack_h2_word(gv.x, g[0], g[1]);
        hix2_unpack_h2_word(gv.y, g[2], g[3]);
        hix2_unpack_h2_word(uv.x, u[0], u[1]);
        hix2_unpack_h2_word(uv.y, u[2], u[3]);
    }
    if (w13_rot_out > 1u) {
        fitq_fwht_block_wave32_regs(g, lane, w13_rot_out);
        fitq_fwht_block_wave32_regs(u, lane, w13_rot_out);
        if (w13_osig != nullptr && col + 3u < k_cols) {
            const uint32_t gs = w13_osig[col >> 5];
            const uint32_t us = w13_osig[(k_cols + col) >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                g[i] = fitq_apply_sign_word(g[i], gs, col + i);
                u[i] = fitq_apply_sign_word(u[i], us, k_cols + col + i);
            }
        }
    }
    const uint32_t isw = (w2_rot_in > 1u && w2_isig != nullptr && col + 3u < k_cols) ? w2_isig[col >> 5] : 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float gv = g[i];
        float v = (gv / (1.0f + expf(-gv))) * u[i];
        if (w2_rot_in > 1u && w2_isig != nullptr) v = fitq_apply_sign_word(v, isw, col + i);
        out4[i] = v;
    }
}

__device__ __forceinline__ void fitq2_swiglu_quant_a8_blk128_impl(const Hix2FitqSwigluQuantA8Args& args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.n_pairs) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);

    int32_t eid = 0;
    if (args.sorted_ids_va != 0ull) {
        eid = fitq_resolve_local_eid(
            reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[p],
            args.expert_mod);
        if (eid < 0) {
            G_PTR(float) sc_ptr = reinterpret_cast<G_PTR(float)>(args.out_sc_va) + static_cast<uint64_t>(p) * k_blk;
            G_PTR(int32_t) sum_ptr = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) + static_cast<uint64_t>(p) * k_blk;
            for (uint32_t kb = tid; kb < k_blk; kb += 256u) {
                sc_ptr[kb] = 0.0f;
                sum_ptr[kb] = 0;
            }
            return;
        }
    }

    uint32_t w13_rot_out = 1u;
    G_CPTR(uint32_t) w13_osig = nullptr;
    if (args.w13_descs_va != 0ull) {
        G_CPTR(Hix2FitqDesc) d13 = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.w13_descs_va) + eid;
        w13_rot_out = (d13->rot_out > 1u) ? d13->rot_out : 1u;
        w13_osig = (d13->out_signs_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(d13->out_signs_va) : nullptr;
    }

    uint32_t w2_rot_in = 1u;
    G_CPTR(uint32_t) w2_isig = nullptr;
    if (args.w2_descs_va != 0ull) {
        G_CPTR(Hix2FitqDesc) d2 = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.w2_descs_va) + eid;
        w2_rot_in = (d2->rot_in > 1u) ? d2->rot_in : 1u;
        w2_isig = (d2->sign_in_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(d2->sign_in_va) : nullptr;
    }

    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(args.gate_up_va) + static_cast<uint64_t>(p) * stride;
    G_CPTR(uint16_t) up = gp + k_cols;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(p) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(p) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(p) * k_blk;

    fitq2_fwht_quant_blk128_driver(
        [&](uint32_t c0, uint32_t chunk, float* lds_buf) {
            fitq_load_swiglu_chunk(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, c0, chunk, lds_buf, tid);
        },
        [&](uint32_t col_base, uint32_t lane, float (&out4)[4]) {
            fitq2_swiglu_load_unrot128_group(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, col_base, lane, out4);
        },
        out_w, out_sc_row, out_sum_row, k_cols, w2_rot_in, (w2_rot_in > 1u), tid);
}

// ---------------------------------------------------------------------------
// GEMV / Grouped GEMV / GEMM (blk128 scaling + input_major [k_tiles, r_tiles, W])
// ---------------------------------------------------------------------------

template <uint32_t CodeId>
__device__ __forceinline__ float fitq2_blk_contrib(
    int32_t dot_i32, float unit, float x_sc, int32_t x_sum) {
    const float corr = static_cast<float>(dot_i32) + Fitq2CodeMeta<CodeId>::kShiftC * static_cast<float>(x_sum);
    return corr * (unit * x_sc);
}

template <uint32_t CtaSk, uint32_t MCount>
__device__ __forceinline__ void fitq2_gemv_cta_epilogue(
    const float (&acc_f32)[MCount],
    G_CPTR(Hix2FitqDesc) desc,
    uint64_t out_va,
    uint32_t out_stride,
    uint32_t out_f32,
    uint32_t m_cnt,
    uint32_t op0,
    uint32_t op_lo,
    uint32_t op_hi,
    bool tile_valid,
    uint32_t col,
    uint32_t sk_part,
    uint32_t half,
    uint32_t lane) {
    const float s_row = (tile_valid && col < out_stride)
        ? reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va)[col]
        : 0.0f;

    if constexpr (CtaSk > 1u) {
        __shared__ float lds_red[MCount][CtaSk - 1u][2][32];
        if (sk_part > 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < MCount; ++m) {
                if (MCount == 1u || m < m_cnt) lds_red[m][sk_part - 1u][half][lane] = acc_f32[m];
            }
        }
        __syncthreads();
        if (sk_part == 0u && tile_valid && col < out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < MCount; ++m) {
                if (MCount == 1u || m < m_cnt) {
                    const uint32_t op = (MCount == 1u)
                        ? op0
                        : ((((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu);
                    float tot = acc_f32[m];
                    #pragma unroll
                    for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                        tot += lds_red[m][s][half][lane];
                    }
                    fitq_store_elem(out_va, static_cast<uint64_t>(op) * out_stride + col, out_f32, tot * s_row);
                }
            }
        }
    } else if (tile_valid && col < out_stride) {
        #pragma unroll
        for (uint32_t m = 0u; m < MCount; ++m) {
            if (MCount == 1u || m < m_cnt) {
                const uint32_t op = (MCount == 1u)
                    ? op0
                    : ((((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu);
                fitq_store_elem(out_va, static_cast<uint64_t>(op) * out_stride + col, out_f32, acc_f32[m] * s_row);
            }
        }
    }
}

template <uint32_t CodeId, bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ float fitq2_gemv_a8_single_body(
    const Hix2FitqGemvA8Args& args,
    uint64_t qdata_va,
    uint32_t r_total,
    uint32_t k_cols,
    float unit,
    uint32_t rt,
    uint32_t xrow,
    uint32_t sk_part,
    uint32_t half,
    uint32_t lane) {
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t n_rt_16 = r_total >> 4;
    const bool tile_valid = (tile_r < n_rt_16);

    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    G_CPTR(uint4) __restrict__ xi_v4 =
        reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * k_tiles;

    using M = Fitq2CodeMeta<CodeId>;
    float acc_f32 = 0.0f;

    if constexpr (M::isPlain8) {
        const uint32_t lane16 = lane & 15u;
        const uint32_t w_row_half = lane >> 4;
        const uint32_t row_base = rt * 64u + half * 32u + w_row_half * 16u;
        G_CPTR(uint4) __restrict__ qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(qdata_va);
        G_CPTR(float) __restrict__ xsc_row =
            reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(xrow) * k_blk;
        float my_f32[16] = {};
        for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
            const uint32_t kt0 = kb * 8u;
            const uint32_t kt_end = ((kt0 + 8u) < k_tiles) ? (kt0 + 8u) : k_tiles;
            const float xsc = xsc_row[kb];
            // Single 16-lane chunk across kt0 .. kt_end-1 (up to 8 tiles).
            if (lane16 < (kt_end - kt0)) {
                const uint32_t kt = kt0 + lane16;
                const uint4 xv = xi_v4[kt];
                #pragma unroll
                for (uint32_t rr = 0u; rr < 16u; ++rr) {
                    const uint32_t r_cur = row_base + rr;
                    if (r_cur < r_total) {
                        const uint4 wv = hix2_load_uint4_slc(
                            qdata_v4 + static_cast<uint64_t>(r_cur) * k_tiles + kt,
                            UseSlc ? 1u : 0u);
                        const uint32_t qw[4] = {
                            wv.x ^ 0x80808080u,
                            wv.y ^ 0x80808080u,
                            wv.z ^ 0x80808080u,
                            wv.w ^ 0x80808080u,
                        };
                        my_f32[rr] += static_cast<float>(fitq_dot16_u4(qw, xv)) * xsc;
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            float s = my_f32[rr];
            s += hix2_shfl_xor_f32<4>(s);
            s += hix2_shfl_xor_f32<2>(s);
            s += hix2_shfl_xor_f32<1>(s);
            s += hix2_shfl_xor_f32<8>(s);
            if (lane16 == rr) acc_f32 = s;
        }
    } else {
        G_CPTR(uint32_t) __restrict__ qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(qdata_va);
        G_CPTR(float) __restrict__ xsc_row =
            reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(xrow) * k_blk;
        G_CPTR(int32_t) __restrict__ xsum_row =
            reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va) + static_cast<uint64_t>(xrow) * k_blk;
        const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);
        if (tile_valid) {
            for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
                const uint32_t kt_begin = kb * 8u;
                const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
                int32_t blk_dot = 0;
                uint32_t kt = kt_begin;
                for (; kt + 1u < kt_end; kt += 2u) {
                    uint32_t q0[4], q1[4];
                    fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q0);
                    fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt + 1u, k_cols, r, half_base, plan, q1);
                    const uint4 xv0 = xi_v4[kt];
                    const uint4 xv1 = xi_v4[kt + 1u];
                    blk_dot += fitq_dot16_u4(q0, xv0);
                    blk_dot += fitq_dot16_u4(q1, xv1);
                }
                if (kt < kt_end) {
                    uint32_t q[4];
                    fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                    blk_dot += fitq_dot16_u4(q, xi_v4[kt]);
                }
                acc_f32 += fitq2_blk_contrib<CodeId>(blk_dot, unit, xsc_row[kb], xsum_row[kb]);
            }
        }
    }
    return acc_f32;
}

template <uint32_t CodeId, uint32_t CtaSk>
__device__ __forceinline__ void fitq2_gemv_a8_impl(const Hix2FitqGemvA8Args& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]);
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % args.expert_mod;
        desc = &desc[eid];
        xrow = hix2_readfirst_u32((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid);
    }
    if (desc->code != CodeId) return;
    const uint32_t r_total = desc->r_total;
    if (rt >= ((r_total + 63u) >> 6)) return;

    const uint64_t qdata_va = desc->qdata_va;
    const uint32_t k_cols = desc->k_cols;
    const float unit = fitq2_desc_unit<CodeId>(desc);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + (lane & 15u);
    const bool tile_valid = (tile_r < (r_total >> 4));

    float acc_f32;
    if (args.use_slc != 0u) {
        acc_f32 = fitq2_gemv_a8_single_body<CodeId, true, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, xrow, sk_part, half, lane);
    } else {
        acc_f32 = fitq2_gemv_a8_single_body<CodeId, false, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, xrow, sk_part, half, lane);
    }

    const float acc_arr[1] = {acc_f32};
    fitq2_gemv_cta_epilogue<CtaSk, 1u>(
        acc_arr, desc, args.out_va, args.out_stride, args.out_f32,
        1u, pid, 0u, 0u, tile_valid, col, sk_part, half, lane);
}

template <uint32_t CodeId, bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void fitq2_gemv_a8_grouped_body(
    const Hix2FitqGemvA8GroupedArgs& args,
    uint64_t qdata_va,
    uint32_t r_total,
    uint32_t k_cols,
    float unit,
    uint32_t rt,
    uint32_t m_cnt,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t sk_part,
    uint32_t half,
    uint32_t lane,
    float (&acc_f32)[8]) {
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t n_rt_16 = r_total >> 4;
    if (tile_r >= n_rt_16) return;

    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    G_CPTR(uint32_t) __restrict__ qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(qdata_va);
    G_CPTR(uint4) __restrict__ xi_base = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);

    for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
        const uint32_t kt_begin = kb * 8u;
        const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
        int32_t blk_dot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
            uint32_t q[4];
            fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    asm volatile("" : "+v"(xr));
                    const uint4 xv = xi_base[static_cast<uint64_t>(xr) * k_tiles + kt];
                    blk_dot[m] += fitq_dot16_u4(q, xv);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        G_CPTR(float) __restrict__ xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(int32_t) __restrict__ xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                asm volatile("" : "+v"(xr));
                const uint64_t blk_off = static_cast<uint64_t>(xr) * k_blk + kb;
                acc_f32[m] += fitq2_blk_contrib<CodeId>(blk_dot[m], unit, xsc_base[blk_off], xsum_base[blk_off]);
            }
        }
    }
}

template <uint32_t CodeId, uint32_t CtaSk>
__device__ __forceinline__ void fitq2_gemv_a8_grouped_impl(const Hix2FitqGemvA8GroupedArgs& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va) + eid;
    if (desc->code != CodeId) return;
    const uint32_t r_total = desc->r_total;
    if (rt >= ((r_total + 63u) >> 6)) return;

    const uint64_t qdata_va = desc->qdata_va;
    const uint32_t k_cols = desc->k_cols;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t m_cnt = hix2_readfirst_u32(grp->count);
    uint32_t op_lo = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[0]);
    uint32_t op_hi = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1]);
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo
        : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[0]);
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi
        : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[1]);
    asm volatile("" : "+v"(op_lo), "+v"(op_hi));

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + (lane & 15u);
    const bool tile_valid = (tile_r < (r_total >> 4));

    float acc_f32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (args.use_slc != 0u) {
        fitq2_gemv_a8_grouped_body<CodeId, true, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, m_cnt, xr_lo, xr_hi, sk_part, half, lane, acc_f32);
    } else {
        fitq2_gemv_a8_grouped_body<CodeId, false, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, m_cnt, xr_lo, xr_hi, sk_part, half, lane, acc_f32);
    }

    fitq2_gemv_cta_epilogue<CtaSk, 8u>(
        acc_f32, desc, args.out_va, args.out_stride, args.out_f32,
        m_cnt, 0u, op_lo, op_hi, tile_valid, col, sk_part, half, lane);
}

template <uint32_t CodeId, bool SplitK, uint32_t BM = 32u>
__device__ __forceinline__ void fitq2_gemm_a8_impl(const Hix2FitqGemmA8Args& args) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "fitq2_gemm_a8_impl requires BM in {16, 32, 64}");
    constexpr uint32_t BN = (BM == 16u) ? 128u : 64u;
    constexpr uint32_t CTA_THREADS = (BM == 64u) ? 256u : 128u;
    const uint32_t split_k = SplitK ? ((args.split_k > 1u) ? args.split_k : 1u) : 1u;
    const uint32_t z = SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u;
    if (SplitK && z >= split_k) return;

    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    if (is_moe) {
        const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
        if (static_cast<uint32_t>(blockIdx.x) >= n_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[blockIdx.x];
        eid = (args.expert_mod > 0u) ? (static_cast<uint32_t>(ci.eid) % args.expert_mod) : 0u;
        start = static_cast<uint32_t>(ci.start);
        count = static_cast<uint32_t>(ci.count);
        if (count == 0u) return;
        if (count > BM) count = BM;
    } else {
        uint32_t bm = static_cast<uint32_t>(blockIdx.x);
        const uint32_t ntm = (BM == 16u) ? ((args.pairs + 15u) >> 4)
            : ((BM == 32u) ? ((args.pairs + 31u) >> 5) : ((args.pairs + 63u) >> 6));
        const uint32_t ntn = static_cast<uint32_t>(gridDim.y);
        kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, rt, ntm, ntn);
        const uint32_t m0 = bm * BM;
        if (m0 >= args.pairs) return;
        start = m0;
        const uint32_t rem = args.pairs - m0;
        count = (rem < BM) ? rem : BM;
    }

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va) + eid;
    if (desc->code != CodeId) return;
    const uint32_t n_rt_cta = (BM == 16u) ? ((desc->r_total + 127u) >> 7) : ((desc->r_total + 63u) >> 6);
    if (rt >= n_rt_cta) return;

    using M = Fitq2CodeMeta<CodeId>;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t kb_begin = SplitK ? ((k_blk * z) / split_k) : 0u;
    const uint32_t kb_end = SplitK ? ((k_blk * (z + 1u)) / split_k) : k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t n_rt_16 = desc->r_total >> 4;

    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);

#if !defined(HIX2_RDNA3)
    if constexpr (BM == 64u) {
        __shared__ __attribute__((aligned(16))) uint32_t s_a[2][16][64];
        __shared__ __attribute__((aligned(16))) uint32_t lds_w[2][16][68];
        __shared__ uint32_t out_pid_lds[64];
        __shared__ uint32_t src_row_lds[64];

        if (tid < 64u) {
            if (tid < count) {
                const uint32_t pid = is_moe
                    ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid]
                    : (start + tid);
                out_pid_lds[tid] = pid;
                src_row_lds[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            } else {
                out_pid_lds[tid] = 0u;
                src_row_lds[tid] = 0u;
            }
        }
        __syncthreads();

        const uint32_t x_tm = tid >> 2;
        const uint32_t x_kw4 = (tid & 3u) * 4u;
        const uint32_t x_sr = src_row_lds[x_tm];

        const uint32_t hw = tid >> 4;
        const uint32_t dec_r = tid & 15u;
        const uint32_t dec_half = tid & 16u;
        const uint32_t tile_loc = hw & 3u;
        const uint32_t kt_loc_thr = hw >> 2;
        const uint32_t dec_tile_r = rt * 4u + tile_loc;
        const bool dec_tile_ok = (dec_tile_r < n_rt_16);
        const uint32_t dec_col_lds = tile_loc * 16u + dec_r;
        const uint32_t dec_kw0 = kt_loc_thr * 4u;
        const Fitq2LanePlan dec_plan = fitq2_make_lane_plan<CodeId>(dec_r, dec_half);

        const uint32_t p8_rr = tid >> 2;
        const uint32_t p8_kw4 = (tid & 3u) * 4u;
        const uint32_t p8_row = rt * 64u + p8_rr;
        const bool p8_row_ok = (p8_row < desc->r_total);

        float facc[8][2] = {};
        const uint32_t m_base_wave = wave * 8u;
        const uint32_t a_m_lane = m_base_wave + (lane & 7u);
        const uint32_t c_col2 = lane * 2u;

        auto stage_stage = [&](uint32_t st, uint32_t kt_base, uint32_t kb_kt_end) __attribute__((always_inline)) {
            const uint32_t n_kt = ((kb_kt_end - kt_base) < 4u) ? (kb_kt_end - kt_base) : 4u;
            const uint32_t n_kw = n_kt * 4u;

            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (x_tm < count && x_kw4 < n_kw) {
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(x_sr) * k_words + static_cast<uint64_t>(kt_base) * 4u + x_kw4);
            }
            s_a[st][x_kw4 + 0u][x_tm] = xv.x;
            s_a[st][x_kw4 + 1u][x_tm] = xv.y;
            s_a[st][x_kw4 + 2u][x_tm] = xv.z;
            s_a[st][x_kw4 + 3u][x_tm] = xv.w;

            if constexpr (M::isPlain8) {
                uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                if (p8_row_ok && p8_kw4 < n_kw) {
                    wv = *reinterpret_cast<G_CPTR(uint4)>(
                        qdata_u32 + static_cast<uint64_t>(p8_row) * k_words + static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                }
                lds_w[st][p8_kw4 + 0u][p8_rr] = wv.x ^ 0x80808080u;
                lds_w[st][p8_kw4 + 1u][p8_rr] = wv.y ^ 0x80808080u;
                lds_w[st][p8_kw4 + 2u][p8_rr] = wv.z ^ 0x80808080u;
                lds_w[st][p8_kw4 + 3u][p8_rr] = wv.w ^ 0x80808080u;
            } else {
                uint32_t q[4] = {0u, 0u, 0u, 0u};
                if (dec_tile_ok && kt_loc_thr < n_kt) {
                    fitq2_decode_tile_row<CodeId, false, false>(
                        qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc_thr, k_cols, dec_r, dec_half, dec_plan, q);
                }
                lds_w[st][dec_kw0 + 0u][dec_col_lds] = q[0];
                lds_w[st][dec_kw0 + 1u][dec_col_lds] = q[1];
                lds_w[st][dec_kw0 + 2u][dec_col_lds] = q[2];
                lds_w[st][dec_kw0 + 3u][dec_col_lds] = q[3];
            }
        };

        for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
            const uint32_t kt_b = kb * 8u;
            const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
            int32_t acc[8][2] = {};
            uint32_t st = 0u;
            if (kt_b < kt_e) {
                stage_stage(0u, kt_b, kt_e);
                __syncthreads();
            }
            #pragma unroll 1
            for (uint32_t kt0 = kt_b; kt0 < kt_e; kt0 += 4u) {
                const uint32_t n_kt_step = ((kt_e - kt0) < 4u) ? (kt_e - kt0) : 4u;
                const uint32_t n_kw_step = n_kt_step * 4u;
                const uint32_t next_kt0 = kt0 + 4u;
                const uint32_t next_st = st ^ 1u;
                if (next_kt0 < kt_e) stage_stage(next_st, next_kt0, kt_e);

                if (n_kw_step == 16u) {
                    #pragma unroll
                    for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                        kir_sdot_8x2_k4(lds_w[st], s_a[st], k4 * 4u, a_m_lane, c_col2, acc);
                    }
                } else {
                    for (uint32_t kw = 0u; kw < n_kw_step; ++kw) {
                        const uint2 bv = *reinterpret_cast<const uint2*>(&lds_w[st][kw][c_col2]);
                        const uint32_t a_w = s_a[st][kw][a_m_lane];
                        #pragma unroll
                        for (int mi = 0; mi < 8; ++mi) {
                            const uint32_t av_r = hix2_readfirst_u32(
                                static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(a_w), mi)));
                            acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_r), acc[mi][0]);
                            acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_r), acc[mi][1]);
                        }
                    }
                }
                if (next_kt0 < kt_e) {
                    __syncthreads();
                    st = next_st;
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 8u; ++mi) {
                const uint32_t m_loc = m_base_wave + mi;
                if (m_loc < count) {
                    const uint64_t blk_off = static_cast<uint64_t>(src_row_lds[m_loc]) * k_blk + kb;
                    const float xsc = xsc_base[blk_off];
                    const int32_t xsm = xsum_base[blk_off];
                    facc[mi][0] += fitq2_blk_contrib<CodeId>(acc[mi][0], unit, xsc, xsm);
                    facc[mi][1] += fitq2_blk_contrib<CodeId>(acc[mi][1], unit, xsc, xsm);
                }
            }
            __syncthreads();
        }

        G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
        const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * args.pairs * desc->r_total) : 0ull;
        const uint32_t row_stride = SplitK ? desc->r_total : args.out_stride;
        const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
        const uint32_t max_col = SplitK
            ? desc->r_total
            : ((args.out_stride < desc->r_total) ? args.out_stride : desc->r_total);

        const uint32_t col0 = rt * 64u + lane * 2u;
        const uint32_t col1 = col0 + 1u;
        const bool store0 = (col0 < max_col);
        const bool store1 = (col1 < max_col);
        const float es0 = (!SplitK && store0) ? eff_sc_ptr[col0] : 1.0f;
        const float es1 = (!SplitK && store1) ? eff_sc_ptr[col1] : 1.0f;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            const uint32_t m_loc = m_base_wave + mi;
            if (m_loc < count) {
                const uint32_t op = out_pid_lds[m_loc];
                const uint64_t row_off = plane_off + static_cast<uint64_t>(op) * row_stride;
                if (store0) fitq_store_elem(args.out_va, row_off + col0, eff_f32, facc[mi][0] * es0);
                if (store1) fitq_store_elem(args.out_va, row_off + col1, eff_f32, facc[mi][1] * es1);
            }
        }
        return;
    }
#endif

    __shared__ __attribute__((aligned(16))) uint32_t x_lds[2][BM][20];
    __shared__ __attribute__((aligned(16))) uint32_t w_p8_lds[M::isPlain8 ? 2 : 1][M::isPlain8 ? BN : 1][M::isPlain8 ? 20 : 1];
    __shared__ uint32_t out_pid_lds[BM];
    __shared__ uint32_t src_row_lds[BM];

    if (tid < BM) {
        if (tid < count) {
            const uint32_t pid = is_moe
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid]
                : (start + tid);
            out_pid_lds[tid] = pid;
            src_row_lds[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
        } else {
            out_pid_lds[tid] = 0u;
            src_row_lds[tid] = 0u;
        }
    }
    __syncthreads();

    const uint32_t wm = (BM == 16u) ? 0u : (wave >> 1);
    const uint32_t wn = (BM == 16u) ? wave : (wave & 1u);
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t m_wave_off = wm * 16u;
    const uint32_t tile_r = (BM == 16u) ? (rt * 8u + wn * 2u + (lane >> 4)) : (rt * 4u + wn * 2u + (lane >> 4));
    const bool tile_valid = (tile_r < n_rt_16);
    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);

#if defined(HIX2_RDNA3)
    float f_lo[8] = {};
    float f_hi[8] = {};
    const uint32_t l16 = lane & 15u;
#else
    float facc[16] = {};
#endif

    auto load_x_stage = [&](uint32_t st, uint32_t kt_base, uint32_t kb_kt_end) {
        const uint32_t n_kt = ((kb_kt_end - kt_base) < 4u) ? (kb_kt_end - kt_base) : 4u;
        const uint32_t n_kw = n_kt * 4u;
        constexpr uint32_t REPS = (BM == 32u) ? 4u : 2u;
        if constexpr (BM == 64u) {
            const uint32_t tm = tid >> 2;
            const uint32_t kw4 = (tid & 3u) * 4u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (tm < count && kw4 < n_kw) {
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(src_row_lds[tm]) * k_words + static_cast<uint64_t>(kt_base) * 4u + kw4);
            }
            *reinterpret_cast<uint4*>(&x_lds[st][tm][kw4]) = xv;
        } else {
            #pragma unroll
            for (uint32_t rep = 0u; rep < REPS; ++rep) {
                const uint32_t idx = tid + rep * 128u;
                const uint32_t tm = idx >> 4;
                const uint32_t kw = idx & 15u;
                if (tm < count && kw < n_kw) {
                    x_lds[st][tm][kw] = xi_base[static_cast<uint64_t>(src_row_lds[tm]) * k_words + static_cast<uint64_t>(kt_base) * 4u + kw];
                } else {
                    x_lds[st][tm][kw] = 0u;
                }
            }
        }
        if constexpr (M::isPlain8) {
            constexpr uint32_t W_UINT4_REPS = (BN * 4u) / CTA_THREADS;
            const uint32_t row0 = rt * BN;
            #pragma unroll
            for (uint32_t rep = 0u; rep < W_UINT4_REPS; ++rep) {
                const uint32_t u4_idx = tid + rep * CTA_THREADS;
                const uint32_t rr = u4_idx >> 2;
                const uint32_t kw4 = (u4_idx & 3u) * 4u;
                uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                if (row0 + rr < desc->r_total && kw4 < n_kw) {
                    wv = *reinterpret_cast<G_CPTR(uint4)>(
                        qdata_u32 + static_cast<uint64_t>(row0 + rr) * k_words + static_cast<uint64_t>(kt_base) * 4u + kw4);
                }
                *reinterpret_cast<uint4*>(&w_p8_lds[st][rr][kw4]) = wv;
            }
        }
    };

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
#if defined(HIX2_RDNA3)
        hix2_i32x8 c_lo = {0, 0, 0, 0, 0, 0, 0, 0};
        hix2_i32x8 c_hi = {0, 0, 0, 0, 0, 0, 0, 0};
#else
        int32_t acc[16] = {};
#endif
        uint32_t st = 0u;
        if (kt_b < kt_e) {
            load_x_stage(0u, kt_b, kt_e);
            __syncthreads();
        }
        for (uint32_t kt0 = kt_b; kt0 < kt_e; kt0 += 4u) {
            const uint32_t n_kt_step = ((kt_e - kt0) < 4u) ? (kt_e - kt0) : 4u;
            const uint32_t next_kt0 = kt0 + 4u;
            const uint32_t next_st = st ^ 1u;
            if (next_kt0 < kt_e) load_x_stage(next_st, next_kt0, kt_e);

            for (uint32_t kt_loc = 0u; kt_loc < n_kt_step; ++kt_loc) {
                uint32_t q[4] = {0u, 0u, 0u, 0u};
                if constexpr (M::isPlain8) {
                    if (tile_valid) {
                        const uint32_t rr_loc = wn * 32u + lane;
                        const uint4 wv = *reinterpret_cast<const uint4*>(&w_p8_lds[st][rr_loc][kt_loc * 4u]);
                        q[0] = wv.x ^ 0x80808080u;
                        q[1] = wv.y ^ 0x80808080u;
                        q[2] = wv.z ^ 0x80808080u;
                        q[3] = wv.w ^ 0x80808080u;
                    }
                } else if (tile_valid) {
                    fitq2_decode_tile_row<CodeId, false, false>(
                        qdata_u32, tile_r, n_rt_16, kt0 + kt_loc, k_cols, r, half_base, plan, q);
                }
#if defined(HIX2_RDNA3)
                hix2_i32x4 b_lo, b_hi;
                hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
                const uint4 av = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + l16][kt_loc * 4u]);
                const hix2_i32x4 a = {static_cast<int>(av.x), static_cast<int>(av.y), static_cast<int>(av.z), static_cast<int>(av.w)};
                c_lo = hix2_wmma_i32_s8(a, b_lo, c_lo);
                c_hi = hix2_wmma_i32_s8(a, b_hi, c_hi);
#else
                #pragma unroll
                for (int tm = 0; tm < 16; ++tm) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + tm][kt_loc * 4u]);
                    acc[tm] += fitq_dot16_u4(q, xv);
                    if ((tm & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                }
#endif
            }
            if (next_kt0 < kt_e) {
                __syncthreads();
                st = next_st;
            }
        }
#if defined(HIX2_RDNA3)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            if (m_loc < count) {
                const uint64_t blk_off = static_cast<uint64_t>(src_row_lds[m_loc]) * k_blk + kb;
                const float xsc = xsc_base[blk_off];
                const int32_t xsm = xsum_base[blk_off];
                f_lo[i] += fitq2_blk_contrib<CodeId>(c_lo[i], unit, xsc, xsm);
                f_hi[i] += fitq2_blk_contrib<CodeId>(c_hi[i], unit, xsc, xsm);
            }
        }
#else
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
            if (m_loc < count) {
                const uint64_t blk_off = static_cast<uint64_t>(src_row_lds[m_loc]) * k_blk + kb;
                facc[tm] += fitq2_blk_contrib<CodeId>(acc[tm], unit, xsc_base[blk_off], xsum_base[blk_off]);
            }
        }
#endif
        __syncthreads();
    }

    G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
    const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * args.pairs * desc->r_total) : 0ull;
    const uint32_t row_stride = SplitK ? desc->r_total : args.out_stride;
    const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
    const uint32_t max_col = SplitK
        ? desc->r_total
        : ((args.out_stride < desc->r_total) ? args.out_stride : desc->r_total);

#if defined(HIX2_RDNA3)
    const uint32_t col_lo = rt * BN + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t col_hi = col_lo + 16u;
    const bool store_lo = (col_lo < max_col);
    const bool store_hi = (col_hi < max_col);
    const float es_lo = (!SplitK && store_lo) ? eff_sc_ptr[col_lo] : 1.0f;
    const float es_hi = (!SplitK && store_hi) ? eff_sc_ptr[col_hi] : 1.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
        if (m_loc < count) {
            const uint32_t op = out_pid_lds[m_loc];
            const uint64_t row_off = plane_off + static_cast<uint64_t>(op) * row_stride;
            if (store_lo) fitq_store_elem(args.out_va, row_off + col_lo, eff_f32, f_lo[i] * es_lo);
            if (store_hi) fitq_store_elem(args.out_va, row_off + col_hi, eff_f32, f_hi[i] * es_hi);
        }
    }
#else
    const uint32_t col = tile_r * 16u + r;
    if (tile_valid && col < max_col) {
        const float es = (!SplitK) ? eff_sc_ptr[col] : 1.0f;
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
            if (m_loc < count) {
                const uint32_t op = out_pid_lds[m_loc];
                const uint64_t out_off = plane_off + static_cast<uint64_t>(op) * row_stride + col;
                fitq_store_elem(args.out_va, out_off, eff_f32, facc[tm] * es);
            }
        }
    }
#endif
}

} // namespace hix2_kir
