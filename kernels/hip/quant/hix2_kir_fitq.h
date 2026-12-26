#pragma once
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Includes or derived from FITQ (Fewest-Instruction Trellis Quantization)
//   by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0:
//     - Binary format specification (FORMAT.md) and conformance test vectors
//       (vectors/): Creative Commons Attribution 4.0 International (CC-BY-4.0),
//       Copyright 2026 Morrowmake.
//     - Codebooks and normative C99 decoder: Apache License 2.0, Copyright 2026
//       Morrowmake (incorporating Apache-2.0 contributions noted in
//       Morrowmake/fitq NOTICE, including mattbelli).
//   Cooperative zero-LDS 16-lane RDNA2 SWAR decode pattern adapted from the
//   Apache-2.0 vLLM RDNA2 FITQ reference (`fitq_rdna2.cu`).
//
// HIX2-KIR Header-Only FITQ Quantized Kernels (t2, t2p5, t3, t3p5, t4, t5, t6, plain8)
//   - Zero-LDS 16-lane cooperative decode -> int8 (RDNA2 sdot4 / RDNA3 wmma_i32_s8)
//   - Epilogue centre-shift fold via per-token int32 x_sum (no per-group scales)
//   - Input/output signed Hadamard rotations (rot_in <= 4096, rot_out <= 128)
//   - Split-K partial plane compatible with kir_splitk_reduce_impl

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v5.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_sched.h"
#include "hix2_wmma.h"

namespace hix2_kir {

template <uint32_t CodeId>
struct FitqCodeMeta;

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T2> {
    static constexpr uint32_t W = 16u, Wc = 16u, kSc = 8u, L = 32u, fBits = 0u;
    static constexpr uint32_t sc = 0u, delta = 0u;
    static constexpr bool isSplit = false, isQ2 = false, isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = 421.0f / 256.0f; // 128 - 32347/256
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T2P5> {
    static constexpr uint32_t W = 20u, Wc = 20u, kSc = 10u, L = 32u, fBits = 0u;
    static constexpr uint32_t sc = 0u, delta = 0u;
    static constexpr bool isSplit = false, isQ2 = false, isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = 421.0f / 256.0f;
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T3> {
    static constexpr uint32_t W = 24u, Wc = 24u, kSc = 12u, L = 32u, fBits = 0u;
    static constexpr uint32_t sc = 0u, delta = 0u;
    static constexpr bool isSplit = false, isQ2 = false, isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = 421.0f / 256.0f;
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T3P5> {
    static constexpr uint32_t W = 28u, Wc = 12u, kSc = 6u, L = 24u, fBits = 2u;
    static constexpr uint32_t sc = 1u, delta = 4u;
    static constexpr bool isSplit = true, isQ2 = true, isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -21.0f; // -(5376/256)
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T4> {
    static constexpr uint32_t W = 32u, Wc = 16u, kSc = 8u, L = 32u, fBits = 2u;
    static constexpr uint32_t sc = 1u, delta = 4u;
    static constexpr bool isSplit = true, isQ2 = false, isPlain8 = false, needsXor80 = false;
    static constexpr float kShiftC = -28.5f; // -(7296/256)
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T5> {
    static constexpr uint32_t W = 40u, Wc = 16u, kSc = 8u, L = 32u, fBits = 3u;
    static constexpr uint32_t sc = 4u, delta = 7u;
    static constexpr bool isSplit = true, isQ2 = false, isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = 13.5f; // 128 - 29312/256
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_T6> {
    static constexpr uint32_t W = 48u, Wc = 16u, kSc = 8u, L = 32u, fBits = 4u;
    static constexpr uint32_t sc = 4u, delta = 3u;
    static constexpr bool isSplit = true, isQ2 = false, isPlain8 = false, needsXor80 = true;
    static constexpr float kShiftC = 15.5f; // 128 - 28800/256
};

template <>
struct FitqCodeMeta<HIX2_FITQ_CODE_PLAIN8> {
    static constexpr uint32_t W = 0u, Wc = 0u, kSc = 0u, L = 0u, fBits = 0u;
    static constexpr uint32_t sc = 0u, delta = 0u;
    static constexpr bool isSplit = false, isQ2 = false, isPlain8 = true, needsXor80 = true;
    static constexpr float kShiftC = 0.0f;
};

__device__ __forceinline__ uint32_t fitq_word_syav_phase(uint32_t x, int p) {
    static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t r1 = x * K[p];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline constexpr uint32_t kFitqCoarseK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kFitqCoarseK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ uint32_t fitq_nib(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_shfl(uint32_t val, uint32_t lane_idx) {
    return static_cast<uint32_t>(__shfl(static_cast<int>(val), static_cast<int>(lane_idx), 32));
}

template <bool IsQ2>
__device__ __forceinline__ uint32_t fitq_coarse_phase(uint32_t x, int p) {
    const uint32_t A = x * kFitqCoarseK0[p];
    if constexpr (IsQ2) {
        return fitq_nib(A);
    } else {
        const uint32_t B = x * kFitqCoarseK1[p];
        return fitq_nib(A) + (B & 0x0F0F0F0Fu);
    }
}

// Compact 20-byte (5 VGPR) Wave32 shuffle plan so the K-loop has zero % Bc.
struct FitqLanePlan {
    uint8_t prev_lane;
    uint8_t j_idx[3];
    uint8_t lane_idx[3];
    uint8_t hi_sel[4];
    uint8_t lo_sel[4];
    uint8_t rshift[4];
    uint8_t _pad;
};

template <uint32_t CodeId>
__device__ __forceinline__ FitqLanePlan fitq_make_lane_plan(uint32_t r, uint32_t half_base) {
    using M = FitqCodeMeta<CodeId>;
    FitqLanePlan plan{};
    if constexpr (M::isPlain8) {
        return plan;
    } else if constexpr (M::Wc == 16u && M::kSc == 8u && M::L == 32u) {
        plan.prev_lane = static_cast<uint8_t>(half_base | ((r + 15u) & 15u));
    } else {
        constexpr uint32_t Bc = 32u * M::Wc;
        const uint32_t j0 = (((4u * r + 1u) * M::kSc + Bc - M::L) % Bc) >> 5;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t jk = (j0 + k >= M::Wc) ? (j0 + k - M::Wc) : (j0 + k);
            plan.j_idx[k] = static_cast<uint8_t>(jk);
            plan.lane_idx[k] = static_cast<uint8_t>(half_base | (jk & 15u));
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t t = 4u * r + p;
            const uint32_t s0 = ((t + 1u) * M::kSc + Bc - M::L) % Bc;
            const uint32_t jp = s0 >> 5;
            const uint32_t off = s0 & 31u;
            const uint32_t diff = (jp >= j0) ? (jp - j0) : (jp + M::Wc - j0);
            plan.hi_sel[p] = static_cast<uint8_t>(diff);
            plan.lo_sel[p] = static_cast<uint8_t>((off == 0u) ? diff : (diff + 1u));
            plan.rshift[p] = static_cast<uint8_t>((off == 0u) ? 0u : (32u - off));
        }
    }
    return plan;
}

__device__ __forceinline__ uint32_t fitq_shfl_wf5(
    uint32_t wf0, uint32_t wf1, uint32_t half_base, uint32_t idx) {
    const uint32_t src = half_base | (idx & 15u);
    const uint32_t a = fitq_shfl(wf0, src);
    const uint32_t b = fitq_shfl(wf1, src);
    return (idx < 16u) ? a : b;
}

// Cooperative 16-lane decode of one 16x16 FITQ tile (or row-major plain8 strip).
// Outputs q[0..3] = 16 bytes for tile row r = lane & 15 (RAW_U8=false yields sdot4 int8).
template <uint32_t CodeId, bool RAW_U8, bool UseSlc>
__device__ __forceinline__ void fitq_decode_tile_row(
    G_CPTR(uint32_t) qdata_u32,
    uint32_t tile_r,
    uint32_t kt,
    uint32_t k_tiles,
    uint32_t k_cols,
    uint32_t r,
    uint32_t half_base,
    const FitqLanePlan& plan,
    uint32_t (&q)[4]) {
    using M = FitqCodeMeta<CodeId>;
    if constexpr (M::isPlain8) {
        const uint64_t row = static_cast<uint64_t>(tile_r) * 16u + r;
        const uint64_t w_off = (row * k_cols >> 2) + static_cast<uint64_t>(kt) * 4u;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(qdata_u32 + w_off + p);
            q[p] = RAW_U8 ? w : (w ^ 0x80808080u);
        }
        return;
    } else {
        G_CPTR(uint32_t) tile_ptr = qdata_u32 + (static_cast<uint64_t>(tile_r) * k_tiles + kt) * M::W;
        const uint32_t wc0 = (r < M::Wc) ? hix2_load_u32_slc<UseSlc>(tile_ptr + r) : 0u;
        uint32_t wc1 = 0u;
        if constexpr (M::Wc > 16u) {
            if (r < (M::Wc - 16u)) {
                wc1 = hix2_load_u32_slc<UseSlc>(tile_ptr + 16u + r);
            }
        }

        uint32_t wf_r = 0u, wf_a = 0u, wf_b = 0u, wf_c = 0u;
        if constexpr (M::fBits == 2u) {
            wf_r = hix2_load_u32_slc<UseSlc>(tile_ptr + M::Wc + r);
        } else if constexpr (M::fBits == 3u) {
            const uint32_t wf0 = hix2_load_u32_slc<UseSlc>(tile_ptr + 16u + r);
            const uint32_t wf1 = (r < 8u) ? hix2_load_u32_slc<UseSlc>(tile_ptr + 32u + r) : 0u;
            const uint32_t g3 = 3u * (r >> 1);
            wf_a = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 0u);
            wf_b = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 1u);
            wf_c = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 2u);
        } else if constexpr (M::fBits == 4u) {
            const uint2 wf2 = *reinterpret_cast<G_CPTR(uint2)>(tile_ptr + M::Wc + 2u * r);
            wf_a = wf2.x;
            wf_b = wf2.y;
        }

        uint32_t raw_arr[4];
        if constexpr (M::Wc == 16u && M::kSc == 8u && M::L == 32u) {
            const uint32_t wc_prev = static_cast<uint32_t>(
                __shfl(static_cast<int>(wc0), static_cast<int>(plan.prev_lane), 32));
            raw_arr[0] = __builtin_amdgcn_alignbit(wc_prev, wc0, 24);
            raw_arr[1] = __builtin_amdgcn_alignbit(wc_prev, wc0, 16);
            raw_arr[2] = __builtin_amdgcn_alignbit(wc_prev, wc0, 8);
            raw_arr[3] = wc0;
        } else {
            uint32_t w0, w1, w2;
            if constexpr (M::Wc <= 16u) {
                w0 = static_cast<uint32_t>(__shfl(static_cast<int>(wc0), static_cast<int>(plan.lane_idx[0]), 32));
                w1 = static_cast<uint32_t>(__shfl(static_cast<int>(wc0), static_cast<int>(plan.lane_idx[1]), 32));
                w2 = static_cast<uint32_t>(__shfl(static_cast<int>(wc0), static_cast<int>(plan.lane_idx[2]), 32));
            } else {
                const uint32_t a0 = static_cast<uint32_t>(__shfl(static_cast<int>(wc0), static_cast<int>(plan.lane_idx[0]), 32));
                const uint32_t b0 = static_cast<uint32_t>(__shfl(static_cast<int>(wc1), static_cast<int>(plan.lane_idx[0]), 32));
                w0 = (plan.j_idx[0] < 16u) ? a0 : b0;
                const uint32_t a1 = static_cast<uint32_t>(__shfl(static_cast<int>(wc0), static_cast<int>(plan.lane_idx[1]), 32));
                const uint32_t b1 = static_cast<uint32_t>(__shfl(static_cast<int>(wc1), static_cast<int>(plan.lane_idx[1]), 32));
                w1 = (plan.j_idx[1] < 16u) ? a1 : b1;
                const uint32_t a2 = static_cast<uint32_t>(__shfl(static_cast<int>(wc0), static_cast<int>(plan.lane_idx[2]), 32));
                const uint32_t b2 = static_cast<uint32_t>(__shfl(static_cast<int>(wc1), static_cast<int>(plan.lane_idx[2]), 32));
                w2 = (plan.j_idx[2] < 16u) ? a2 : b2;
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t hs = plan.hi_sel[p];
                const uint8_t ls = plan.lo_sel[p];
                const uint32_t wh = (hs == 0u) ? w0 : ((hs == 1u) ? w1 : w2);
                const uint32_t wl = (ls == 0u) ? w0 : ((ls == 1u) ? w1 : w2);
                raw_arr[p] = __builtin_amdgcn_alignbit(wh, wl, plan.rshift[p]);
            }
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t raw32 = raw_arr[p];
            const uint32_t state = (M::L == 24u) ? (raw32 >> 8) : raw32;
            uint32_t res;
            if constexpr (!M::isSplit) {
                res = fitq_word_syav_phase(state, p);
            } else {
                const uint32_t c = fitq_coarse_phase<M::isQ2>(state, p);
                uint32_t f = 0u;
                if constexpr (M::fBits == 2u) {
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
                res = M::sc * c + M::delta * f;
            }
            if constexpr (!RAW_U8 && M::needsXor80) {
                q[p] = res ^ 0x80808080u;
            } else {
                q[p] = res;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Rotation & Activation Quantization Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fitq_apply_sign_word(float v, uint32_t word, uint32_t idx) {
    return hix2_xor_sign(v, ((word >> (idx & 31u)) & 1u) << 31);
}

__device__ __forceinline__ uint2 fitq_load_h4_bits(G_CPTR(uint16_t) p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ull) == 0ull) {
        return *reinterpret_cast<G_CPTR(uint2)>(p);
    }
    const uint32_t lo = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
    const uint32_t hi = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void fitq_store_elem(uint64_t out_va, uint64_t off, uint32_t out_f32, float v) {
    if (out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(out_va)[off] = v;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[off] = hix2_f2h_bits(v);
    }
}

// In-register Wave32 Hadamard transform for any power-of-two block rot_b in [1..128].
// Lane `lane` holds elements [4*lane + 0 .. 4*lane + 3] of a 128-element strip.
__device__ __forceinline__ void fitq_fwht_block_wave32_regs(
    float (&a)[4], uint32_t lane, uint32_t rot_b) {
    if (rot_b <= 1u) return;
    if (rot_b == 128u) {
        hix2_fwht128_wave32_regs(a, lane);
        return;
    }
    const float t0 = a[0] + a[1];
    const float t1 = a[0] - a[1];
    const float t2 = a[2] + a[3];
    const float t3 = a[2] - a[3];
    if (rot_b == 2u) {
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        a[0] = t0 * inv_sqrt2;
        a[1] = t1 * inv_sqrt2;
        a[2] = t2 * inv_sqrt2;
        a[3] = t3 * inv_sqrt2;
        return;
    }
    a[0] = t0 + t2;
    a[1] = t1 + t3;
    a[2] = t0 - t2;
    a[3] = t1 - t3;
    if (rot_b >= 8u) hix2_fwht_bfly_step<1>(a, lane);
    if (rot_b >= 16u) hix2_fwht_bfly_step<2>(a, lane);
    if (rot_b >= 32u) hix2_fwht_bfly_step<4>(a, lane);
    if (rot_b >= 64u) hix2_fwht_bfly_step<8>(a, lane);
    const float inv_sqrt = rsqrtf(static_cast<float>(rot_b));
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] *= inv_sqrt;
}

// In-LDS FWHT over chunk_elems (up to 4096) with power-of-two block rot_in in [2..4096].
// Precondition: 256 threads in CTA; rot_in divides chunk_elems.
__device__ __forceinline__ void fitq_lds_fwht_chunk(
    float* lds_buf, uint32_t chunk_elems, uint32_t rot_in, uint32_t tid) {
    __syncthreads();
    const uint32_t max_rot = (rot_in <= chunk_elems) ? rot_in : chunk_elems;
    const uint32_t half_n = chunk_elems >> 1;
    for (uint32_t step = 1u; step < max_rot; step <<= 1u) {
        const uint32_t low_mask = step - 1u;
        for (uint32_t p = tid; p < half_n; p += 256u) {
            const uint32_t j = p & low_mask;
            const uint32_t i0 = ((p & ~low_mask) << 1) | j;
            const uint32_t i1 = i0 | step;
            const float a = lds_buf[i0];
            const float b = lds_buf[i1];
            lds_buf[i0] = a + b;
            lds_buf[i1] = a - b;
        }
        __syncthreads();
    }
    const float inv_sqrt = rsqrtf(static_cast<float>(max_rot));
    for (uint32_t i = tid; i < chunk_elems; i += 256u) {
        lds_buf[i] *= inv_sqrt;
    }
    __syncthreads();
}

template <uint32_t NWaves>
__device__ __forceinline__ float fitq_block_reduce_amax(float v, float* red, uint32_t tid) {
    v = fmaxf(v, hix2_shfl_xor_f32<16>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<8>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<4>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<2>(v));
    v = fmaxf(v, hix2_shfl_xor_f32<1>(v));
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    __syncthreads();
    if (tid == 0u) {
        float m = red[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NWaves; ++w) m = fmaxf(m, red[w]);
        red[0] = m;
    }
    __syncthreads();
    return red[0];
}

template <uint32_t NWaves>
__device__ __forceinline__ int32_t fitq_block_reduce_i32(int32_t v, int32_t* red, uint32_t tid) {
    v += hix2_shfl_xor_i32<16>(v);
    v += hix2_shfl_xor_i32<8>(v);
    v += hix2_shfl_xor_i32<4>(v);
    v += hix2_shfl_xor_i32<2>(v);
    v += hix2_shfl_xor_i32<1>(v);
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    __syncthreads();
    if (tid == 0u) {
        int32_t s = red[0];
        #pragma unroll
        for (uint32_t w = 1u; w < NWaves; ++w) s += red[w];
        red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ int32_t fitq_quantize_lds_chunk(
    const float* lds_buf,
    G_PTR(uint32_t) out_i8_row,
    uint32_t col_off,
    uint32_t chunk_elems,
    float inv_sc,
    uint32_t tid) {
    int32_t s_loc = 0;
    const uint32_t n_words = chunk_elems >> 2;
    const uint32_t word_base = col_off >> 2;
    for (uint32_t w = tid; w < n_words; w += 256u) {
        const uint32_t b = w * 4u;
        const uint32_t q4 = hix2_pack_i8x4_from_f(
            lds_buf[b + 0u], lds_buf[b + 1u], lds_buf[b + 2u], lds_buf[b + 3u], inv_sc);
        out_i8_row[word_base + w] = q4;
        s_loc = sdot4_i8(static_cast<int32_t>(q4), 0x01010101, s_loc);
    }
    return s_loc;
}

__device__ __forceinline__ void fitq_quant_a8_impl(const Hix2FitqQuantA8Args& args) {
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k_cols = args.k_cols;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t rot_in = (args.rot_in > 1u) ? args.rot_in : 1u;
    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) sig = (rot_in > 1u && args.sign_in_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)
        : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * k_cols >> 2);

    __shared__ float lds_buf[4096];
    __shared__ float lds_red_f[8];
    __shared__ int32_t lds_red_i[8];

    float amax_loc = 0.0f;
    if (rot_in == 1u) {
        for (uint32_t c = tid; c < k_cols; c += 256u) {
            amax_loc = fmaxf(amax_loc, fabsf(hix2_h_bits2f(xp[c])));
        }
    } else {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            for (uint32_t i = tid; i < chunk; i += 256u) {
                const uint32_t col = c0 + i;
                float v = hix2_h_bits2f(xp[col]);
                if (sig != nullptr) v = fitq_apply_sign_word(v, sig[col >> 5], col);
                lds_buf[i] = v;
            }
            fitq_lds_fwht_chunk(lds_buf, chunk, rot_in, tid);
            for (uint32_t i = tid; i < chunk; i += 256u) {
                amax_loc = fmaxf(amax_loc, fabsf(lds_buf[i]));
            }
            __syncthreads();
        }
    }

    const float amax = fitq_block_reduce_amax<8u>(amax_loc, lds_red_f, tid);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) reinterpret_cast<G_PTR(float)>(args.out_sc_va)[row] = sc;

    int32_t sum_loc = 0;
    if (rot_in == 1u) {
        const uint32_t n_words = k_cols >> 2;
        for (uint32_t w = tid; w < n_words; w += 256u) {
            const uint2 xv = fitq_load_h4_bits(xp + w * 4u);
            float v0, v1, v2, v3;
            hix2_unpack_h2_word(xv.x, v0, v1);
            hix2_unpack_h2_word(xv.y, v2, v3);
            const uint32_t q4 = hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
            out_w[w] = q4;
            sum_loc = sdot4_i8(static_cast<int32_t>(q4), 0x01010101, sum_loc);
        }
    } else if (k_cols <= 4096u) {
        sum_loc = fitq_quantize_lds_chunk(lds_buf, out_w, 0u, k_cols, inv, tid);
    } else {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            for (uint32_t i = tid; i < chunk; i += 256u) {
                const uint32_t col = c0 + i;
                float v = hix2_h_bits2f(xp[col]);
                if (sig != nullptr) v = fitq_apply_sign_word(v, sig[col >> 5], col);
                lds_buf[i] = v;
            }
            fitq_lds_fwht_chunk(lds_buf, chunk, rot_in, tid);
            sum_loc += fitq_quantize_lds_chunk(lds_buf, out_w, c0, chunk, inv, tid);
            __syncthreads();
        }
    }

    const int32_t row_sum = fitq_block_reduce_i32<8u>(sum_loc, lds_red_i, tid);
    if (tid == 0u) reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va)[row] = row_sum;
}

__device__ __forceinline__ void fitq_load_swiglu_chunk(
    G_CPTR(uint16_t) gp,
    G_CPTR(uint16_t) up,
    G_CPTR(uint32_t) w13_osig,
    uint32_t w13_rot_out,
    G_CPTR(uint32_t) w2_isig,
    uint32_t w2_rot_in,
    uint32_t k_cols,
    uint32_t c0,
    uint32_t chunk,
    float* lds_buf,
    uint32_t tid,
    G_CPTR(uint32_t) up_osig_ovr = nullptr,
    uint32_t up_rot_out_ovr = 0u,
    bool up_separate = false) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_tiles = (chunk + 127u) >> 7;
    const uint32_t eff_up_rot_out = up_separate ? up_rot_out_ovr : w13_rot_out;
    G_CPTR(uint32_t) eff_up_osig = up_separate ? up_osig_ovr : w13_osig;
    const uint32_t up_bit_off = up_separate ? 0u : k_cols;
    for (uint32_t tile = wave; tile < n_tiles; tile += 8u) {
        const uint32_t loc = tile * 128u + lane * 4u;
        const uint32_t col = c0 + loc;
        float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (loc < chunk && col < k_cols) {
            const uint2 gv = fitq_load_h4_bits(gp + col);
            const uint2 uv = fitq_load_h4_bits(up + col);
            hix2_unpack_h2_word(gv.x, g[0], g[1]);
            hix2_unpack_h2_word(gv.y, g[2], g[3]);
            hix2_unpack_h2_word(uv.x, u[0], u[1]);
            hix2_unpack_h2_word(uv.y, u[2], u[3]);
        }
        if (w13_rot_out > 1u) {
            fitq_fwht_block_wave32_regs(g, lane, w13_rot_out);
            if (w13_osig != nullptr && loc < chunk && col < k_cols) {
                const uint32_t gs = w13_osig[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    g[i] = fitq_apply_sign_word(g[i], gs, col + i);
                }
            }
        }
        if (eff_up_rot_out > 1u) {
            fitq_fwht_block_wave32_regs(u, lane, eff_up_rot_out);
            if (eff_up_osig != nullptr && loc < chunk && col < k_cols) {
                const uint32_t ucol = up_bit_off + col;
                const uint32_t us = eff_up_osig[ucol >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    u[i] = fitq_apply_sign_word(u[i], us, ucol + i);
                }
            }
        }
        if (loc < chunk && col < k_cols) {
            const uint32_t isw = (w2_rot_in > 1u && w2_isig != nullptr) ? w2_isig[col >> 5] : 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float gv = g[i];
                const float sig = 1.0f / (1.0f + expf(-gv));
                float v = (gv * sig) * u[i];
                if (w2_rot_in > 1u && w2_isig != nullptr) v = fitq_apply_sign_word(v, isw, col + i);
                lds_buf[loc + i] = v;
            }
        }
    }
}

__device__ __forceinline__ int32_t fitq_resolve_local_eid(int32_t eid_raw, uint32_t packed_expert_mod) {
    if (eid_raw < 0) return -1;
    const uint32_t exp_mod = packed_expert_mod & 0xFFFFu;
    const uint32_t ep_world = (packed_expert_mod >> 16) & 0xFFu;
    const uint32_t ep_rank = (packed_expert_mod >> 24) & 0xFFu;
    const uint32_t eid_u = (exp_mod > 0u)
        ? (static_cast<uint32_t>(eid_raw) % exp_mod)
        : static_cast<uint32_t>(eid_raw);
    if (ep_world > 1u && exp_mod > 0u) {
        if ((eid_u % ep_world) != ep_rank) return -1;
        return static_cast<int32_t>(eid_u / ep_world);
    }
    return static_cast<int32_t>(eid_u);
}

__device__ __forceinline__ void fitq_swiglu_quant_a8_impl(const Hix2FitqSwigluQuantA8Args& args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.n_pairs) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k_cols = args.k_cols;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);

    int32_t eid = 0;
    if (args.sorted_ids_va != 0ull) {
        eid = fitq_resolve_local_eid(
            reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[p],
            args.expert_mod);
        if (eid < 0) {
            if (tid == 0u) {
                reinterpret_cast<G_PTR(float)>(args.out_sc_va)[p] = 0.0f;
                reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va)[p] = 0;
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

    __shared__ float lds_buf[4096];
    __shared__ float lds_red_f[8];
    __shared__ int32_t lds_red_i[8];

    float amax_loc = 0.0f;
    for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
        const uint32_t rem = k_cols - c0;
        const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
        fitq_load_swiglu_chunk(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, c0, chunk, lds_buf, tid);
        if (w2_rot_in > 1u) {
            fitq_lds_fwht_chunk(lds_buf, chunk, w2_rot_in, tid);
        } else {
            __syncthreads();
        }
        for (uint32_t i = tid; i < chunk; i += 256u) {
            amax_loc = fmaxf(amax_loc, fabsf(lds_buf[i]));
        }
        __syncthreads();
    }

    const float amax = fitq_block_reduce_amax<8u>(amax_loc, lds_red_f, tid);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) reinterpret_cast<G_PTR(float)>(args.out_sc_va)[p] = sc;

    int32_t sum_loc = 0;
    if (k_cols <= 4096u) {
        sum_loc = fitq_quantize_lds_chunk(lds_buf, out_w, 0u, k_cols, inv, tid);
    } else {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            fitq_load_swiglu_chunk(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, c0, chunk, lds_buf, tid);
            if (w2_rot_in > 1u) {
                fitq_lds_fwht_chunk(lds_buf, chunk, w2_rot_in, tid);
            } else {
                __syncthreads();
            }
            sum_loc += fitq_quantize_lds_chunk(lds_buf, out_w, c0, chunk, inv, tid);
            __syncthreads();
        }
    }

    const int32_t row_sum = fitq_block_reduce_i32<8u>(sum_loc, lds_red_i, tid);
    if (tid == 0u) reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va)[p] = row_sum;
}

__device__ __forceinline__ void fitq_unrot_out_impl(const Hix2FitqUnrotOutArgs& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.n_rows) return;

    uint32_t rot_out = args.rot_out;
    G_CPTR(uint32_t) osig = (args.out_signs_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(args.out_signs_va) : nullptr;
    if (args.descs_va != 0ull && args.eids_va != 0ull) {
        const int32_t eid = fitq_resolve_local_eid(
            reinterpret_cast<G_CPTR(int32_t)>(args.eids_va)[row],
            args.expert_mod);
        if (eid < 0) return;
        G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va) + eid;
        rot_out = desc->rot_out;
        osig = (desc->out_signs_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(desc->out_signs_va) : nullptr;
    }
    if (rot_out <= 1u) return;

    const uint32_t b128 = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (b128 * 128u >= args.n_cols) return;

    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t row_off = static_cast<uint64_t>(row) * stride;
    const bool valid = (col + 3u < args.n_cols);

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        if (args.is_f32 != 0u) {
            const float4 fv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.y_va) + row_off + col);
            v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
        } else {
            const uint2 hv = fitq_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.y_va) + row_off + col);
            hix2_unpack_h2_word(hv.x, v[0], v[1]);
            hix2_unpack_h2_word(hv.y, v[2], v[3]);
        }
    }

    fitq_fwht_block_wave32_regs(v, lane, rot_out);

    if (valid) {
        if (osig != nullptr) {
            const uint32_t sw = osig[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq_apply_sign_word(v[i], sw, col + i);
        }
        if (args.is_f32 != 0u) {
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.y_va) + row_off + col) =
                make_float4(v[0], v[1], v[2], v[3]);
        } else {
            reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.y_va) + row_off + col)[0] =
                make_uint2(hix2_pack_h2_bits(v[0], v[1]), hix2_pack_h2_bits(v[2], v[3]));
        }
    }
}

__device__ __forceinline__ void fitq_moe_unrot_reduce_impl(const Hix2FitqMoeUnrotReduceArgs& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok = static_cast<uint32_t>(blockIdx.y);
    if (tok >= args.n_tokens) return;

    const uint32_t b128 = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (col + 3u >= args.n_cols) return;

    const uint32_t y_stride = (args.y_stride != 0u) ? args.y_stride : args.n_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    G_CPTR(int32_t) sids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va);
    G_CPTR(int32_t) eids = reinterpret_cast<G_CPTR(int32_t)>(args.eids_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(args.weights_va);
    G_CPTR(Hix2FitqDesc) descs = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.descs_va);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t t_base = static_cast<uint64_t>(tok) * args.top_k;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const int32_t pid = (sids != nullptr) ? sids[t_base + k] : static_cast<int32_t>(t_base + k);
        const int32_t eid = fitq_resolve_local_eid(eids[t_base + k], args.expert_mod);
        if (pid < 0 || eid < 0) continue;
        const float wt = wts[t_base + k];
        const Hix2FitqDesc desc = descs[eid];
        const uint64_t p_off = static_cast<uint64_t>(pid) * y_stride + col;

        float v[4];
        if (args.y_f32 != 0u) {
            const float4 fv = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.y_pairs_va) + p_off);
            v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
        } else {
            const uint2 hv = fitq_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.y_pairs_va) + p_off);
            hix2_unpack_h2_word(hv.x, v[0], v[1]);
            hix2_unpack_h2_word(hv.y, v[2], v[3]);
        }
        if (desc.rot_out > 1u) {
            fitq_fwht_block_wave32_regs(v, lane, desc.rot_out);
            if (desc.out_signs_va != 0ull) {
                const uint32_t sw = reinterpret_cast<G_CPTR(uint32_t)>(desc.out_signs_va)[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq_apply_sign_word(v[i], sw, col + i);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[i] += wt * v[i];
    }

    const uint64_t out_off = static_cast<uint64_t>(tok) * out_stride + col;
    if (args.accum != 0u) {
        if (args.out_f32 != 0u) {
            const float4 prev = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(args.out_va) + out_off);
            acc[0] += prev.x; acc[1] += prev.y; acc[2] += prev.z; acc[3] += prev.w;
        } else {
            const uint2 prev = fitq_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.out_va) + out_off);
            float p0, p1, p2, p3;
            hix2_unpack_h2_word(prev.x, p0, p1);
            hix2_unpack_h2_word(prev.y, p2, p3);
            acc[0] += p0; acc[1] += p1; acc[2] += p2; acc[3] += p3;
        }
    }
    if (args.out_f32 != 0u) {
        *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + out_off) =
            make_float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
        reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + out_off)[0] =
            make_uint2(hix2_pack_h2_bits(acc[0], acc[1]), hix2_pack_h2_bits(acc[2], acc[3]));
    }
}

// ---------------------------------------------------------------------------
// GEMV / Grouped GEMV / GEMM (Shared Decode + sdot4 / RDNA3 WMMA)
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t fitq_dot16_u4(const uint32_t (&q)[4], uint4 xv) {
    int32_t d = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xv.x), 0);
    d = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xv.y), d);
    d = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xv.z), d);
    d = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xv.w), d);
    return d;
}

template <uint32_t CodeId>
__device__ __forceinline__ float fitq_epilogue_val(
    int32_t dot_i32, float eff_sc, float x_sc, int32_t x_sum) {
    const float corr = static_cast<float>(dot_i32) + FitqCodeMeta<CodeId>::kShiftC * static_cast<float>(x_sum);
    return corr * (eff_sc * x_sc);
}

template <uint32_t CodeId, bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void fitq_gemv_a8_single_body(
    const Hix2FitqGemvA8Args& args,
    G_CPTR(Hix2FitqDesc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const bool tile_valid = (tile_r < n_rt_16);

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    G_CPTR(uint4) xi_v4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * k_tiles;

    using M = FitqCodeMeta<CodeId>;
    int32_t acc = 0;

    if constexpr (M::isPlain8) {
        // Row-major uint8 weights: read coalesced 256B chunks (16 lanes x uint4 along K) per row
        // instead of striding adjacent lanes across different rows.
        const uint32_t lane16 = lane & 15u;
        const uint32_t w_row_half = lane >> 4;
        const uint32_t row_base = rt * 64u + half * 32u + w_row_half * 16u;
        G_CPTR(uint4) qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(desc->qdata_va);
        const uint32_t n_rows = desc->r_total;
        int32_t p8_acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t kt0 = sk_part * 16u; kt0 < k_tiles; kt0 += CtaSk * 16u) {
            const uint32_t kt = kt0 + lane16;
            const uint4 xv = (kt < k_tiles) ? static_cast<uint4>(xi_v4[kt]) : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t rr = 0u; rr < 16u; ++rr) {
                const uint32_t r_cur = row_base + rr;
                if (r_cur < n_rows && kt < k_tiles) {
                    const uint4 wv = hix2_load_uint4_slc(
                        qdata_v4 + static_cast<uint64_t>(r_cur) * k_tiles + kt,
                        UseSlc ? 1u : 0u);
                    const uint32_t qw[4] = {
                        wv.x ^ 0x80808080u,
                        wv.y ^ 0x80808080u,
                        wv.z ^ 0x80808080u,
                        wv.w ^ 0x80808080u,
                    };
                    p8_acc[rr] += fitq_dot16_u4(qw, xv);
                }
            }
        }
        int32_t my_acc = 0;
        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            int32_t s = p8_acc[rr];
            s += hix2_shfl_xor_i32<8>(s);
            s += hix2_shfl_xor_i32<4>(s);
            s += hix2_shfl_xor_i32<2>(s);
            s += hix2_shfl_xor_i32<1>(s);
            if (lane16 == rr) my_acc = s;
        }
        acc = my_acc;
    } else {
        const FitqLanePlan plan = fitq_make_lane_plan<CodeId>(r, half_base);
        if (tile_valid) {
            uint32_t kt = sk_part;
            for (; kt + CtaSk < k_tiles; kt += 2u * CtaSk) {
                uint32_t q0[4], q1[4];
                fitq_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, kt, k_tiles, k_cols, r, half_base, plan, q0);
                fitq_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, kt + CtaSk, k_tiles, k_cols, r, half_base, plan, q1);
                acc += fitq_dot16_u4(q0, xi_v4[kt]);
                acc += fitq_dot16_u4(q1, xi_v4[kt + CtaSk]);
            }
            if (kt < k_tiles) {
                uint32_t q[4];
                fitq_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, kt, k_tiles, k_cols, r, half_base, plan, q);
                acc += fitq_dot16_u4(q, xi_v4[kt]);
            }
        }
    }

    const float eff_sc = (tile_valid && col < args.out_stride)
        ? reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va)[col]
        : 0.0f;
    const float x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[xrow];
    const int32_t x_sum = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[xrow];

    if constexpr (CtaSk > 1u) {
        __shared__ int32_t lds_red[CtaSk - 1u][2][32];
        if (sk_part > 0u) lds_red[sk_part - 1u][half][lane] = acc;
        __syncthreads();
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            int32_t tot = acc;
            #pragma unroll
            for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                tot += lds_red[s][half][lane];
            }
            const float val = fitq_epilogue_val<CodeId>(tot, eff_sc, x_sc, x_sum);
            fitq_store_elem(args.out_va, static_cast<uint64_t>(pid) * args.out_stride + col, args.out_f32, val);
        }
    } else if (tile_valid && col < args.out_stride) {
        const float val = fitq_epilogue_val<CodeId>(acc, eff_sc, x_sc, x_sum);
        fitq_store_elem(args.out_va, static_cast<uint64_t>(pid) * args.out_stride + col, args.out_f32, val);
    }
}

template <uint32_t CodeId, uint32_t CtaSk>
__device__ __forceinline__ void fitq_gemv_a8_impl(const Hix2FitqGemvA8Args& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const int32_t raw_eid = static_cast<int32_t>(
            hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid]));
        const int32_t eid = fitq_resolve_local_eid(raw_eid, args.expert_mod);
        if (eid < 0) return;
        desc = &desc[static_cast<uint32_t>(eid)];
        xrow = hix2_readfirst_u32((args.x_src_div > 1u) ? (pid / args.x_src_div) : pid);
    }
    if (desc->code != CodeId) return;
    if (rt >= ((desc->r_total + 63u) >> 6)) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (args.use_slc != 0u) {
        fitq_gemv_a8_single_body<CodeId, true, CtaSk>(args, desc, rt, pid, xrow, wave, lane);
    } else {
        fitq_gemv_a8_single_body<CodeId, false, CtaSk>(args, desc, rt, pid, xrow, wave, lane);
    }
}

template <uint32_t CodeId, bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void fitq_gemv_a8_grouped_body(
    const Hix2FitqGemvA8GroupedArgs& args,
    G_CPTR(Hix2FitqDesc) desc,
    uint32_t rt,
    uint32_t m_cnt,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const bool tile_valid = (tile_r < n_rt_16);

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    G_CPTR(uint4) xi_base = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);

    const FitqLanePlan plan = fitq_make_lane_plan<CodeId>(r, half_base);
    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (tile_valid) {
        for (uint32_t kt = sk_part; kt < k_tiles; kt += CtaSk) {
            uint32_t q[4];
            fitq_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, kt, k_tiles, k_cols, r, half_base, plan, q);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    asm volatile("" : "+v"(xr));
                    acc[m] += fitq_dot16_u4(q, xi_base[static_cast<uint64_t>(xr) * k_tiles + kt]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    const float eff_sc = (tile_valid && col < args.out_stride)
        ? reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va)[col]
        : 0.0f;
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);

    if constexpr (CtaSk > 1u) {
        __shared__ int32_t lds_red[8][CtaSk - 1u][2][32];
        if (sk_part > 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) lds_red[m][sk_part - 1u][half][lane] = acc[m];
            }
        }
        __syncthreads();
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    int32_t tot = acc[m];
                    #pragma unroll
                    for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                        tot += lds_red[m][s][half][lane];
                    }
                    const float val = fitq_epilogue_val<CodeId>(
                        tot, eff_sc, xsc_base[xr], xsum_base[xr]);
                    fitq_store_elem(args.out_va, static_cast<uint64_t>(op) * args.out_stride + col, args.out_f32, val);
                }
            }
        }
    } else if (tile_valid && col < args.out_stride) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                const float val = fitq_epilogue_val<CodeId>(acc[m], eff_sc, xsc_base[xr], xsum_base[xr]);
                fitq_store_elem(args.out_va, static_cast<uint64_t>(op) * args.out_stride + col, args.out_f32, val);
            }
        }
    }
}

template <uint32_t CodeId, uint32_t CtaSk>
__device__ __forceinline__ void fitq_gemv_a8_grouped_impl(const Hix2FitqGemvA8GroupedArgs& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va) + eid;
    if (desc->code != CodeId) return;
    if (rt >= ((desc->r_total + 63u) >> 6)) return;

    const uint32_t m_cnt = hix2_readfirst_u32(grp->count);
    const uint32_t op_lo = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[0]);
    const uint32_t op_hi = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1]);
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo
        : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[0]);
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi
        : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[1]);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (args.use_slc != 0u) {
        fitq_gemv_a8_grouped_body<CodeId, true, CtaSk>(args, desc, rt, m_cnt, xr_lo, xr_hi, op_lo, op_hi, wave, lane);
    } else {
        fitq_gemv_a8_grouped_body<CodeId, false, CtaSk>(args, desc, rt, m_cnt, xr_lo, xr_hi, op_lo, op_hi, wave, lane);
    }
}

template <uint32_t CodeId, bool SplitK, uint32_t BM = 32u>
__device__ __forceinline__ void fitq_gemm_a8_impl(const Hix2FitqGemmA8Args& args) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "fitq_gemm_a8_impl requires BM in {16, 32, 64}");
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

    using M = FitqCodeMeta<CodeId>;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

#if !defined(HIX2_RDNA3)
    if constexpr (BM == 64u) {
        __shared__ __attribute__((aligned(16))) uint32_t s_a[2][16][64];
        __shared__ __attribute__((aligned(16))) uint32_t lds_w[2][16][68];
        __shared__ float x_sc_lds[64];
        __shared__ int32_t x_sum_lds[64];
        __shared__ uint32_t out_pid_lds[64];
        __shared__ uint32_t src_row_lds[64];

        if (tid < 64u) {
            if (tid < count) {
                const uint32_t pid = is_moe
                    ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid]
                    : (start + tid);
                const uint32_t sr = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                out_pid_lds[tid] = pid;
                src_row_lds[tid] = sr;
                x_sc_lds[tid] = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[sr];
                x_sum_lds[tid] = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[sr];
            } else {
                out_pid_lds[tid] = 0u;
                src_row_lds[tid] = 0u;
                x_sc_lds[tid] = 0.0f;
                x_sum_lds[tid] = 0;
            }
        }
        __syncthreads();

        const uint32_t k_cols = desc->k_cols;
        const uint32_t k_words = k_cols >> 2;
        const uint32_t k_tiles = k_cols >> 4;
        const uint32_t kt_begin = SplitK ? ((k_tiles * z) / split_k) : 0u;
        const uint32_t kt_end = SplitK ? ((k_tiles * (z + 1u)) / split_k) : k_tiles;

        G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
        G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);

        // X stage coordinates: 64 M-rows x 16 K-words = 256 uint4s (1 per thread).
        const uint32_t x_tm = tid >> 2;
        const uint32_t x_kw4 = (tid & 3u) * 4u;
        const uint32_t x_sr = src_row_lds[x_tm];

        // W decode/load coordinates: 16 half-warps x 16 lanes decode 4 N-tiles x 4 K-tiles in parallel.
        const uint32_t hw = tid >> 4;
        const uint32_t dec_r = tid & 15u;
        const uint32_t dec_half = tid & 16u;
        const uint32_t tile_loc = hw & 3u;
        const uint32_t kt_loc_thr = hw >> 2;
        const uint32_t n_rt_16 = desc->r_total >> 4;
        const uint32_t dec_tile_r = rt * 4u + tile_loc;
        const bool dec_tile_ok = (dec_tile_r < n_rt_16);
        const uint32_t dec_col_lds = tile_loc * 16u + dec_r;
        const uint32_t dec_kw0 = kt_loc_thr * 4u;
        const FitqLanePlan dec_plan = fitq_make_lane_plan<CodeId>(dec_r, dec_half);

        // Plain8 coalesced global uint4 coordinates: 64 N-rows x 16 K-words = 256 uint4s.
        const uint32_t p8_rr = tid >> 2;
        const uint32_t p8_kw4 = (tid & 3u) * 4u;
        const uint32_t p8_row = rt * 64u + p8_rr;
        const bool p8_row_ok = (p8_row < desc->r_total);

        int32_t acc[8][2] = {
            {0, 0}, {0, 0}, {0, 0}, {0, 0},
            {0, 0}, {0, 0}, {0, 0}, {0, 0},
        };

        auto stage_stage = [&](uint32_t st, uint32_t kt_base) __attribute__((always_inline)) {
            const uint32_t n_kt = ((kt_end - kt_base) < 4u) ? (kt_end - kt_base) : 4u;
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
                    fitq_decode_tile_row<CodeId, false, false>(
                        qdata_u32, dec_tile_r, kt_base + kt_loc_thr, k_tiles, k_cols, dec_r, dec_half, dec_plan, q);
                }
                lds_w[st][dec_kw0 + 0u][dec_col_lds] = q[0];
                lds_w[st][dec_kw0 + 1u][dec_col_lds] = q[1];
                lds_w[st][dec_kw0 + 2u][dec_col_lds] = q[2];
                lds_w[st][dec_kw0 + 3u][dec_col_lds] = q[3];
            }
        };

        uint32_t st = 0u;
        if (kt_begin < kt_end) {
            stage_stage(0u, kt_begin);
            __syncthreads();
        }
        const uint32_t m_base_wave = wave * 8u;
        const uint32_t a_m_lane = m_base_wave + (lane & 7u);
        const uint32_t c_col2 = lane * 2u;

        #pragma unroll 1
        for (uint32_t kt0 = kt_begin; kt0 < kt_end; kt0 += 4u) {
            const uint32_t n_kt_step = ((kt_end - kt0) < 4u) ? (kt_end - kt0) : 4u;
            const uint32_t n_kw_step = n_kt_step * 4u;
            const uint32_t next_kt0 = kt0 + 4u;
            const uint32_t next_st = st ^ 1u;
            if (next_kt0 < kt_end) {
                stage_stage(next_st, next_kt0);
            }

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

            if (next_kt0 < kt_end) {
                __syncthreads();
                st = next_st;
            }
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
                if constexpr (SplitK) {
                    const float sh = (z == 0u) ? (FitqCodeMeta<CodeId>::kShiftC * static_cast<float>(x_sum_lds[m_loc])) : 0.0f;
                    if (store0) fitq_store_elem(args.out_va, row_off + col0, 1u, static_cast<float>(acc[mi][0]) + sh);
                    if (store1) fitq_store_elem(args.out_va, row_off + col1, 1u, static_cast<float>(acc[mi][1]) + sh);
                } else {
                    const float xm = x_sc_lds[m_loc];
                    const int32_t xs = x_sum_lds[m_loc];
                    if (store0) fitq_store_elem(args.out_va, row_off + col0, eff_f32, fitq_epilogue_val<CodeId>(acc[mi][0], es0, xm, xs));
                    if (store1) fitq_store_elem(args.out_va, row_off + col1, eff_f32, fitq_epilogue_val<CodeId>(acc[mi][1], es1, xm, xs));
                }
            }
        }
        return;
    }
#endif

    __shared__ __attribute__((aligned(16))) uint32_t x_lds[2][BM][20];
    __shared__ __attribute__((aligned(16))) uint32_t w_p8_lds[M::isPlain8 ? 2 : 1][M::isPlain8 ? BN : 1][M::isPlain8 ? 20 : 1];
    __shared__ float x_sc_lds[BM];
    __shared__ int32_t x_sum_lds[BM];
    __shared__ uint32_t out_pid_lds[BM];
    __shared__ uint32_t src_row_lds[BM];

    if (tid < BM) {
        if (tid < count) {
            const uint32_t pid = is_moe
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid]
                : (start + tid);
            const uint32_t sr = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            out_pid_lds[tid] = pid;
            src_row_lds[tid] = sr;
            x_sc_lds[tid] = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[sr];
            x_sum_lds[tid] = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[sr];
        } else {
            out_pid_lds[tid] = 0u;
            src_row_lds[tid] = 0u;
            x_sc_lds[tid] = 0.0f;
            x_sum_lds[tid] = 0;
        }
    }
    __syncthreads();

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t kt_begin = SplitK ? ((k_tiles * z) / split_k) : 0u;
    const uint32_t kt_end = SplitK ? ((k_tiles * (z + 1u)) / split_k) : k_tiles;

    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);

    const uint32_t wm = (BM == 16u) ? 0u : (wave >> 1);
    const uint32_t wn = (BM == 16u) ? wave : (wave & 1u);
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t m_wave_off = wm * 16u;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t tile_r = (BM == 16u) ? (rt * 8u + wn * 2u + (lane >> 4)) : (rt * 4u + wn * 2u + (lane >> 4));
    const bool tile_valid = (tile_r < n_rt_16);
    const FitqLanePlan plan = fitq_make_lane_plan<CodeId>(r, half_base);

#if defined(HIX2_RDNA3)
    hix2_i32x8 c_lo = {0, 0, 0, 0, 0, 0, 0, 0};
    hix2_i32x8 c_hi = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t l16 = lane & 15u;
#else
    int32_t acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#endif

    auto load_x_stage = [&](uint32_t st, uint32_t kt_base) {
        const uint32_t n_kt = ((kt_end - kt_base) < 4u) ? (kt_end - kt_base) : 4u;
        const uint32_t n_kw = n_kt * 4u;
        constexpr uint32_t REPS = (BM == 32u) ? 4u : 2u; // BM16:128*2=256w, BM32:128*4=512w, BM64:256*4->use uint4 or REPS=4
        if constexpr (BM == 64u) {
            // 256 threads x 1 uint4 each = 1024 words = 64 rows x 16 words
            const uint32_t tm = tid >> 2;
            const uint32_t kw4 = (tid & 3u) * 4u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (tm < count && kw4 < n_kw) {
                const uint32_t sr = src_row_lds[tm];
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(sr) * k_words + static_cast<uint64_t>(kt_base) * 4u + kw4);
            }
            *reinterpret_cast<uint4*>(&x_lds[st][tm][kw4]) = xv;
        } else {
            #pragma unroll
            for (uint32_t rep = 0u; rep < REPS; ++rep) {
                const uint32_t idx = tid + rep * 128u;
                const uint32_t tm = idx >> 4;
                const uint32_t kw = idx & 15u;
                if (tm < count && kw < n_kw) {
                    const uint32_t sr = src_row_lds[tm];
                    x_lds[st][tm][kw] = xi_base[static_cast<uint64_t>(sr) * k_words + static_cast<uint64_t>(kt_base) * 4u + kw];
                } else {
                    x_lds[st][tm][kw] = 0u;
                }
            }
        }
        if constexpr (M::isPlain8) {
            // Coalesced uint4 loads of BN rows x 16 words along K into w_p8_lds
            constexpr uint32_t W_UINT4_REPS = (BN * 4u) / CTA_THREADS; // BM16:512/128=4, BM32:256/128=2, BM64:256/256=1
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

    uint32_t st = 0u;
    if (kt_begin < kt_end) {
        load_x_stage(0u, kt_begin);
        __syncthreads();
    }
    const uint32_t plain8_rr_base = (BM == 16u) ? (wn * 32u + (lane & 31u)) : (wn * 32u + (lane & 31u));
    (void)plain8_rr_base;
    for (uint32_t kt0 = kt_begin; kt0 < kt_end; kt0 += 4u) {
        const uint32_t n_kt_step = ((kt_end - kt0) < 4u) ? (kt_end - kt0) : 4u;
        const uint32_t next_kt0 = kt0 + 4u;
        const uint32_t next_st = st ^ 1u;
        if (next_kt0 < kt_end) {
            load_x_stage(next_st, next_kt0);
        }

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
                fitq_decode_tile_row<CodeId, false, false>(
                    qdata_u32, tile_r, kt0 + kt_loc, k_tiles, k_cols, r, half_base, plan, q);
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
        if (next_kt0 < kt_end) {
            __syncthreads();
            st = next_st;
        }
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
            if constexpr (SplitK) {
                const float sh = (z == 0u) ? (FitqCodeMeta<CodeId>::kShiftC * static_cast<float>(x_sum_lds[m_loc])) : 0.0f;
                if (store_lo) fitq_store_elem(args.out_va, row_off + col_lo, 1u, static_cast<float>(c_lo[i]) + sh);
                if (store_hi) fitq_store_elem(args.out_va, row_off + col_hi, 1u, static_cast<float>(c_hi[i]) + sh);
            } else {
                const float xm = x_sc_lds[m_loc];
                const int32_t xs = x_sum_lds[m_loc];
                if (store_lo) fitq_store_elem(args.out_va, row_off + col_lo, eff_f32, fitq_epilogue_val<CodeId>(c_lo[i], es_lo, xm, xs));
                if (store_hi) fitq_store_elem(args.out_va, row_off + col_hi, eff_f32, fitq_epilogue_val<CodeId>(c_hi[i], es_hi, xm, xs));
            }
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
                if constexpr (SplitK) {
                    const float sh = (z == 0u) ? (FitqCodeMeta<CodeId>::kShiftC * static_cast<float>(x_sum_lds[m_loc])) : 0.0f;
                    fitq_store_elem(args.out_va, out_off, 1u, static_cast<float>(acc[tm]) + sh);
                } else {
                    const float val = fitq_epilogue_val<CodeId>(acc[tm], es, x_sc_lds[m_loc], x_sum_lds[m_loc]);
                    fitq_store_elem(args.out_va, out_off, eff_f32, val);
                }
            }
        }
    }
#endif
}

} // namespace hix2_kir
