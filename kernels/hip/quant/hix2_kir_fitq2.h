#pragma once
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Includes or derived from FITQ (Fewest-Instruction Trellis Quantization)
//   v1.x and v2.0 by Morrowmake (https://github.com/Morrowmake/fitq),
//   Apache-2.0 / CC-BY-4.0:
//     - Binary format specification (FORMAT.md) and conformance test vectors
//       (vectors/): Creative Commons Attribution 4.0 International (CC-BY-4.0),
//       Copyright 2026 Morrowmake.
//     - Codebooks and normative C99/Zig reference decoders: Apache License 2.0,
//       Copyright 2026 Morrowmake (incorporating Apache-2.0 contributions noted
//       in Morrowmake/fitq NOTICE, including mattbelli).
//   Cooperative zero-LDS 16-lane RDNA2 SWAR decode pattern adapted from the
//   Apache-2.0 vLLM RDNA2 FITQ reference (`fitq_rdna2.cu`).
//
// HIX2-KIR Unified Header-Only FITQ (v1 + v2) Quantized Kernels:
//   - FITQ 1.x codecs (t2, t2p5, t3, t3p5, t4, t5, t6, plain8) — output-major
//     tile order [r_tiles, k_tiles, W], per-token activation quantization
//     (rot_in <= 4096, rot_out <= 128), eff_scale = s_row * unit
//   - FITQ 2.0 codecs (fq0p5..fq6 across v16_lin, v16_tern, u4_v8, q2_v8,
//     q2, q3, q4 + row-major v2_plain8) — input-major tile order
//     [k_tiles, r_tiles, W], per-128-column activation quantization (blk128),
//     signed Hadamard input rotation up to rot_in = 16384 in <= 16 KiB LDS
//   - Strictly Wave32, zero-LDS GEMV decode, RDNA1/2 sdot4 + RDNA3 WMMA_i8 GEMM
//   - Split-K partial plane compatible with kir_splitk_reduce_impl.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v5.h"
#include "hix2_kir_act_quant.h"
#include "hix2_kir_codec_policy.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_sched.h"
#include "hix2_wmma.h"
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
    SYAV = 8,
};

template <uint32_t CodeId>
struct Fitq2CodeMeta;

// FITQ 1.x codecs (output-major tile order [r_tiles, k_tiles, W], except row-major plain8)
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T2> {
    static constexpr uint32_t V = 4u, W = 16u, Wc = 16u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::SYAV;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = false;
    static constexpr float kShiftC = 421.0f / 256.0f; // 128 - 32347/256
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T2P5> {
    static constexpr uint32_t V = 4u, W = 20u, Wc = 20u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::SYAV;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = false;
    static constexpr float kShiftC = 421.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T3> {
    static constexpr uint32_t V = 4u, W = 24u, Wc = 24u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::SYAV;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = false;
    static constexpr float kShiftC = 421.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T3P5> {
    static constexpr uint32_t V = 4u, W = 28u, Wc = 12u, kS = 6u, L = 24u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = false;
    static constexpr float kShiftC = -21.0f; // -(5376/256)
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T4> {
    static constexpr uint32_t V = 4u, W = 32u, Wc = 16u, kS = 8u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = false;
    static constexpr float kShiftC = -28.5f; // -(7296/256)
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T5> {
    static constexpr uint32_t V = 4u, W = 40u, Wc = 16u, kS = 8u, L = 32u, fBits = 3u, sc = 4u, delta = 7u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = false;
    static constexpr float kShiftC = 13.5f; // 128 - 29312/256
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_T6> {
    static constexpr uint32_t V = 4u, W = 48u, Wc = 16u, kS = 8u, L = 32u, fBits = 4u, sc = 4u, delta = 3u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = false;
    static constexpr float kShiftC = 15.5f; // 128 - 28800/256
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_PLAIN8> {
    static constexpr uint32_t V = 0u, W = 0u, Wc = 0u, kS = 0u, L = 0u, fBits = 0u, sc = 0u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::PLAIN8;
    static constexpr bool isPlain8 = true, needsXor80 = true, isInputMajor = false;
    static constexpr float kShiftC = 0.0f;
};

// FITQ 2.0 codecs (input-major tile order [k_tiles, r_tiles, W], except row-major v2_plain8)
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ0P5> {
    static constexpr uint32_t V = 16u, W = 4u, Wc = 4u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::V16_LIN;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -384.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ0P75> {
    static constexpr uint32_t V = 16u, W = 6u, Wc = 6u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::V16_TERN;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -256.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1> {
    static constexpr uint32_t V = 8u, W = 8u, Wc = 8u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::U4_V8;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -1920.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P25> {
    static constexpr uint32_t V = 8u, W = 10u, Wc = 10u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2_V8;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P5> {
    static constexpr uint32_t V = 8u, W = 12u, Wc = 12u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2_V8;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P75> {
    static constexpr uint32_t V = 4u, W = 14u, Wc = 14u, kS = 7u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ2> {
    static constexpr uint32_t V = 4u, W = 16u, Wc = 16u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -5760.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ2P5> {
    static constexpr uint32_t V = 4u, W = 20u, Wc = 20u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -5760.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ3> {
    static constexpr uint32_t V = 4u, W = 24u, Wc = 16u, kS = 8u, L = 32u, fBits = 1u, sc = 1u, delta = 8u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -4864.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ3P5> {
    static constexpr uint32_t V = 4u, W = 28u, Wc = 12u, kS = 6u, L = 24u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -5376.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ4> {
    static constexpr uint32_t V = 4u, W = 32u, Wc = 16u, kS = 8u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -7296.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ4P5> {
    static constexpr uint32_t V = 4u, W = 36u, Wc = 20u, kS = 10u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = -7296.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ5> {
    static constexpr uint32_t V = 4u, W = 40u, Wc = 16u, kS = 8u, L = 32u, fBits = 3u, sc = 4u, delta = 7u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = true;
    static constexpr float kShiftC = (32768.0f - 29312.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ5P5> {
    static constexpr uint32_t V = 4u, W = 44u, Wc = 12u, kS = 6u, L = 24u, fBits = 4u, sc = 3u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = true;
    static constexpr float kShiftC = (32768.0f - 24960.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ6> {
    static constexpr uint32_t V = 4u, W = 48u, Wc = 16u, kS = 8u, L = 32u, fBits = 4u, sc = 3u, delta = 4u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q4;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = true;
    static constexpr float kShiftC = (32768.0f - 30720.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_V2_PLAIN8> {
    static constexpr uint32_t V = 0u, W = 0u, Wc = 0u, kS = 0u, L = 0u, fBits = 0u, sc = 0u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::PLAIN8;
    static constexpr bool isPlain8 = true, needsXor80 = true, isInputMajor = true;
    static constexpr float kShiftC = 0.0f;
};

inline constexpr uint32_t kFitq2V4LoId = 0x100u;
inline constexpr uint32_t kFitq2V4HiId = 0x101u;

template <> struct Fitq2CodeMeta<kFitq2V4LoId> {
    static constexpr uint32_t V = 4u, W = 0u, Wc = 0u, kS = 0u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constexpr bool isPlain8 = false, needsXor80 = false, isInputMajor = true;
    static constexpr float kShiftC = 0.0f;
};

template <> struct Fitq2CodeMeta<kFitq2V4HiId> {
    static constexpr uint32_t V = 4u, W = 0u, Wc = 0u, kS = 0u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constexpr Fitq2Fam fam = Fitq2Fam::Q4;
    static constexpr bool isPlain8 = false, needsXor80 = true, isInputMajor = true;
    static constexpr float kShiftC = 0.0f;
};

// Shared FITQ 1.x / 2.0 SWAR multipliers and Wave32 shuffle primitives.
inline constexpr uint32_t kFitqCoarseK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
inline constexpr uint32_t kFitqCoarseK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

__device__ __forceinline__ uint32_t fitq_word_syav_phase(uint32_t x, int p) {
    static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t r1 = x * K[p];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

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

__device__ __forceinline__ uint32_t fitq_shfl_wf5(
    uint32_t wf0, uint32_t wf1, uint32_t half_base, uint32_t idx) {
    const uint32_t src = half_base | (idx & 15u);
    const uint32_t a = fitq_shfl(wf0, src);
    const uint32_t b = fitq_shfl(wf1, src);
    return (idx < 16u) ? a : b;
}

__device__ __forceinline__ void fitq_store_elem(uint64_t out_va, uint64_t off, uint32_t out_f32, float v) {
    kir_quant_store_elem(out_va, off, out_f32, v);
}

__device__ __forceinline__ int32_t fitq_resolve_local_eid(int32_t eid_raw, uint32_t packed_expert_mod) {
    return kir_resolve_local_eid(eid_raw, packed_expert_mod);
}

__device__ __forceinline__ int32_t fitq_dot16_u4(const uint32_t (&q)[4], uint4 xv) {
    return kir_dot16_u4(q, xv);
}

template <uint32_t CodeId>
__device__ __forceinline__ constexpr bool fitq2_is_v4_template() {
    return CodeId == kFitq2V4LoId || CodeId == kFitq2V4HiId;
}

template <uint32_t CodeId>
__device__ __forceinline__ bool fitq2_matches_code(uint32_t code) {
    if constexpr (CodeId == kFitq2V4LoId) {
        return code >= HIX2_FITQ_CODE_FQ1P75 && code <= HIX2_FITQ_CODE_FQ4P5;
    } else if constexpr (CodeId == kFitq2V4HiId) {
        return code >= HIX2_FITQ_CODE_FQ5 && code <= HIX2_FITQ_CODE_FQ6;
    } else {
        return code == CodeId;
    }
}

struct Fitq2V4Dyn {
    uint32_t meta;
    float kShiftC;

    __device__ __forceinline__ uint32_t w() const { return meta & 0xFFu; }
    __device__ __forceinline__ uint32_t wc() const { return (meta >> 8) & 0xFFu; }
    __device__ __forceinline__ uint32_t ks() const { return wc() >> 1; }
    __device__ __forceinline__ uint32_t fbits() const { return (meta >> 16) & 0xFu; }
    __device__ __forceinline__ bool is_aligned16() const { return wc() == 16u; }
    __device__ __forceinline__ bool is_l24() const { return wc() == 12u; }
    __device__ __forceinline__ bool is_q3_or_q4() const { return ((meta >> 20) & 1u) != 0u; }
    __device__ __forceinline__ bool is_q4() const { return ((meta >> 21) & 1u) != 0u; }
};

template <uint32_t CodeId>
__device__ __forceinline__ Fitq2V4Dyn fitq2_make_v4_dyn(uint32_t code) {
    Fitq2V4Dyn d{0u, 0.0f};
    if constexpr (CodeId == kFitq2V4LoId) {
        const uint32_t idx = code - HIX2_FITQ_CODE_FQ1P75;
        const uint32_t W = (idx == 0u) ? 14u : (12u + 4u * idx);
        const uint32_t Wc = (idx == 4u) ? 12u : (((idx == 2u) || (idx == 6u)) ? 20u : ((idx == 0u) ? 14u : 16u));
        const uint32_t fBits = (idx >= 4u) ? 2u : ((idx == 3u) ? 1u : 0u);
        const uint32_t q3 = ((0x019u >> idx) & 1u) ? 0u : 1u;
        int32_t sh2 = -57;
        switch (idx) {
            case 0u: sh2 = -30; break;
            case 1u: case 2u: sh2 = -45; break;
            case 3u: sh2 = -38; break;
            case 4u: sh2 = -42; break;
            default: sh2 = -57; break;
        }
        d.meta = W | (Wc << 8) | (fBits << 16) | (q3 << 20);
        d.kShiftC = static_cast<float>(sh2) * 0.5f;
    } else if constexpr (CodeId == kFitq2V4HiId) {
        const uint32_t idx = code - HIX2_FITQ_CODE_FQ5;
        const uint32_t W = 40u + 4u * idx;
        const uint32_t Wc = (idx == 1u) ? 12u : 16u;
        const uint32_t fBits = (idx == 0u) ? 3u : 4u;
        const uint32_t q4 = (idx == 2u) ? 1u : 0u;
        const int32_t sh2 = (idx == 0u) ? 27 : ((idx == 1u) ? 61 : 16);
        d.meta = W | (Wc << 8) | (fBits << 16) | (1u << 20) | (q4 << 21);
        d.kShiftC = static_cast<float>(sh2) * 0.5f;
    }
    return d;
}

using fitq2_u32x2 = uint32_t __attribute__((ext_vector_type(2)));

template <bool UseSlc, bool RuntimeSlc = false>
__device__ __forceinline__ uint32_t fitq2_load_u32_slc_ex(
    G_CPTR(uint32_t) __restrict__ p, uint32_t use_slc_rt) {
    if constexpr (RuntimeSlc) {
        if (__builtin_expect(use_slc_rt != 0u, 0)) {
            asm volatile("");
            uint32_t v = __builtin_nontemporal_load(p);
            asm volatile("" : "+v"(v));
            return v;
        }
        return *p;
    } else if constexpr (UseSlc) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool UseSlc, bool RuntimeSlc = false>
__device__ __forceinline__ uint2 fitq2_load_u2_slc_ex(
    G_CPTR(uint32_t) __restrict__ p, uint32_t use_slc_rt) {
    if constexpr (RuntimeSlc) {
        if (__builtin_expect(use_slc_rt != 0u, 0)) {
            const fitq2_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(fitq2_u32x2)>(p));
            uint32_t x = v[0];
            uint32_t y = v[1];
            asm volatile("" : "+v"(x), "+v"(y));
            return make_uint2(x, y);
        }
        return *reinterpret_cast<G_CPTR(uint2)>(p);
    } else if constexpr (UseSlc) {
        const fitq2_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(fitq2_u32x2)>(p));
        return make_uint2(v[0], v[1]);
    }
    return *reinterpret_cast<G_CPTR(uint2)>(p);
}

__device__ __forceinline__ uint32_t fitq2_load_u32_slc_rt(G_CPTR(uint32_t) __restrict__ p, uint32_t use_slc) {
    return fitq2_load_u32_slc_ex<false, true>(p, use_slc);
}

__device__ __forceinline__ uint2 fitq2_load_u2_slc_rt(G_CPTR(uint32_t) __restrict__ p, uint32_t use_slc) {
    return fitq2_load_u2_slc_ex<false, true>(p, use_slc);
}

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

__device__ __forceinline__ Fitq2LanePlan fitq2_make_lane_plan_v4_general(
    uint32_t r, uint32_t half_base, uint32_t Wc, uint32_t kS) {
    Fitq2LanePlan plan{0u, 0u};
    const uint32_t w_min = ((4u * r + 1u) * kS - 1u) >> 5;
    const uint32_t j0_raw = w_min + Wc - 1u;
    const uint32_t j0 = (j0_raw >= Wc) ? (j0_raw - Wc) : j0_raw;
    #pragma unroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t jk = (j0 + k >= Wc) ? (j0 + k - Wc) : (j0 + k);
        const uint32_t lk = half_base | (jk & 15u);
        const uint32_t hi = (jk >= 16u) ? 1u : 0u;
        plan.p0 |= (lk | (hi << 5)) << (6u * k);
    }
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t e = (4u * r + p + 1u) * kS;
        const uint32_t w = (e - 1u) >> 5;
        if (p > 0u && w != w_min) {
            plan.p0 |= 1u << (17u + p);
        }
        plan.p1 |= (32u * (w + 1u) - e) << (8u * p);
    }
    return plan;
}

__device__ __forceinline__ Fitq2LanePlan fitq2_make_lane_plan_v4(
    uint32_t r, uint32_t half_base, const Fitq2V4Dyn& dyn) {
    if (dyn.is_aligned16()) {
        return {half_base | ((r + 15u) & 15u), 0u};
    }
    return fitq2_make_lane_plan_v4_general(r, half_base, dyn.wc(), dyn.ks());
}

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
        return fitq2_make_lane_plan_v4_general(r, half_base, M::Wc, M::kS);
    }
    return plan;
}

__device__ __forceinline__ void fitq2_v4_extract_coarse_aligned16(
    uint32_t wc0, const Fitq2LanePlan& plan, uint32_t (&raw_arr)[4]) {
    const uint32_t wc_prev = fitq_shfl(wc0, plan.p0);
    raw_arr[0] = __builtin_amdgcn_alignbit(wc_prev, wc0, 24);
    raw_arr[1] = __builtin_amdgcn_alignbit(wc_prev, wc0, 16);
    raw_arr[2] = __builtin_amdgcn_alignbit(wc_prev, wc0, 8);
    raw_arr[3] = wc0;
}

template <bool WcGt16>
__device__ __forceinline__ void fitq2_v4_extract_coarse_general(
    uint32_t wc0, uint32_t wc1, const Fitq2LanePlan& plan, uint32_t (&raw_arr)[4]) {
    uint32_t w0, w1, w2;
    const uint32_t l0 = plan.p0 & 0x1Fu;
    const uint32_t l1 = (plan.p0 >> 6) & 0x1Fu;
    const uint32_t l2 = (plan.p0 >> 12) & 0x1Fu;
    if constexpr (!WcGt16) {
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

template <uint32_t P>
__device__ __forceinline__ uint32_t fitq2_v4_fine_f3_t(
    uint32_t wf_a, uint32_t wf_b, uint32_t wf_c, bool r_odd) {
    if constexpr (P == 0u) {
        return (r_odd ? wf_c : wf_a) & 0x07070707u;
    } else if constexpr (P == 1u) {
        return ((r_odd ? wf_c : wf_a) >> 3) & 0x07070707u;
    } else if constexpr (P == 2u) {
        const uint32_t even_v = wf_b & 0x07070707u;
        const uint32_t odd_v = ((wf_a >> 6) & 0x03030303u) | ((wf_b >> 4) & 0x04040404u);
        return r_odd ? odd_v : even_v;
    } else {
        const uint32_t even_v = (wf_b >> 3) & 0x07070707u;
        const uint32_t odd_v = ((wf_b >> 7) & 0x01010101u) | ((wf_c >> 5) & 0x06060606u);
        return r_odd ? odd_v : even_v;
    }
}

__device__ __forceinline__ uint32_t fitq2_v4_fine_f3(
    uint32_t wf_a, uint32_t wf_b, uint32_t wf_c, uint32_t r, uint32_t p) {
    const bool r_odd = ((r & 1u) != 0u);
    if (p == 0u) return fitq2_v4_fine_f3_t<0u>(wf_a, wf_b, wf_c, r_odd);
    if (p == 1u) return fitq2_v4_fine_f3_t<1u>(wf_a, wf_b, wf_c, r_odd);
    if (p == 2u) return fitq2_v4_fine_f3_t<2u>(wf_a, wf_b, wf_c, r_odd);
    return fitq2_v4_fine_f3_t<3u>(wf_a, wf_b, wf_c, r_odd);
}

// One lane's packed input before KIR unpacks a V4 low tile.
struct Fitq2LoWords {
    uint32_t coarse0;
    uint32_t coarse1;
    uint32_t fine;
};
template <uint32_t SpecCode = kFitq2V4LoId>
__device__ __forceinline__ Fitq2LoWords fitq2_next_lo(
    G_CPTR(uint32_t) tile, uint32_t r, const Fitq2V4Dyn& dyn) {
    Fitq2LoWords words = {};
    if constexpr (SpecCode == HIX2_FITQ_CODE_FQ3) {
        words.coarse0 = fitq2_load_u32_slc_ex<false, false>(tile + r, 0u);
        if (r < 8u) words.fine = fitq2_load_u32_slc_ex<false, false>(tile + 16u + r, 0u);
    } else if constexpr (SpecCode == HIX2_FITQ_CODE_FQ4) {
        words.coarse0 = fitq2_load_u32_slc_ex<false, false>(tile + r, 0u);
        words.fine = fitq2_load_u32_slc_ex<false, false>(tile + 16u + r, 0u);
    } else {
        const uint32_t wc = dyn.wc();
        if (r < wc) words.coarse0 = fitq2_load_u32_slc_ex<false, false>(tile + r, 0u);
        if (r + 16u < wc) words.coarse1 = fitq2_load_u32_slc_ex<false, false>(tile + 16u + r, 0u);
        if (dyn.fbits() == 2u || (dyn.fbits() == 1u && r < 8u))
            words.fine = fitq2_load_u32_slc_ex<false, false>(tile + wc + r, 0u);
    }
    return words;
}

template <uint32_t SpecCode>
__device__ __forceinline__ void fitq2_decode_v4_lo_a16_preloaded(
    uint32_t wc0, uint32_t wf_self, uint32_t r, uint32_t half_base,
    const Fitq2LanePlan& plan, uint32_t (&q)[4]) {
    static_assert(SpecCode == HIX2_FITQ_CODE_FQ3 || SpecCode == HIX2_FITQ_CODE_FQ4);
    uint32_t raw_arr[4];
    fitq2_v4_extract_coarse_aligned16(wc0, plan, raw_arr);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t x = raw_arr[p];
        const uint32_t a = x * kFitqCoarseK0[p];
        if constexpr (SpecCode == HIX2_FITQ_CODE_FQ4) {
            const uint32_t b = x * kFitqCoarseK1[p];
            q[p] = fitq_nib(a) + (b & 0x0F0F0F0Fu);
        } else {
            q[p] = fitq_nib(a);
        }
    }
    if constexpr (SpecCode == HIX2_FITQ_CODE_FQ3) {
        const uint32_t wf_a = fitq_shfl(wf_self, half_base | (r >> 1));
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t sh = ((r & 1u) << 2) | static_cast<uint32_t>(p);
            q[p] += 8u * ((wf_a >> sh) & 0x01010101u);
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            q[p] += 4u * ((wf_self >> (2 * p)) & 0x03030303u);
        }
    }
}

template <uint32_t CodeId, bool UseSlc = false, bool RuntimeSlc = false, bool HoistFineLoads = false, bool Preloaded = false>
__device__ __forceinline__ void fitq2_decode_tile_row_v4(
    G_CPTR(uint32_t) qdata_u32,
    uint32_t tile_r,
    uint32_t n_rt_16,
    uint32_t kt,
    uint32_t r,
    uint32_t half_base,
    const Fitq2LanePlan& plan,
    const Fitq2V4Dyn& dyn,
    uint32_t use_slc,
    uint32_t (&q)[4], Fitq2LoWords loaded = {}) {
    const uint32_t W = dyn.w();
    const uint32_t Wc = dyn.wc();
    const uint32_t fb = dyn.fbits();
    G_CPTR(uint32_t) tile_ptr = qdata_u32 + (static_cast<uint64_t>(kt) * n_rt_16 + tile_r) * W;

    const uint32_t wc0 = Preloaded ? loaded.coarse0 : (r < Wc) ? fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + r, use_slc) : 0u;
    uint32_t wc1 = Preloaded ? loaded.coarse1 : 0u;
    if constexpr (!Preloaded && CodeId != kFitq2V4HiId) {
        if (Wc > 16u && r < (Wc - 16u)) {
            wc1 = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + 16u + r, use_slc);
        }
    }

    // When HoistFineLoads is enabled, issue fine-word global loads ahead of coarse ds_bpermute waits.
    uint32_t wf_lo_w = 0u;
    uint32_t wf_hi_0 = 0u;
    uint32_t wf_hi_1 = 0u;
    uint2 wf_hi_2 = make_uint2(0u, 0u);
    if constexpr (Preloaded) {
        static_assert(HoistFineLoads && CodeId == kFitq2V4LoId);
        wf_lo_w = loaded.fine;
    } else if constexpr (HoistFineLoads) {
        if constexpr (CodeId == kFitq2V4LoId) {
            if (fb == 1u) {
                if (r < 8u) wf_lo_w = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + r, use_slc);
            } else if (fb == 2u) {
                wf_lo_w = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + r, use_slc);
            }
        } else {
            if (fb == 3u) {
                wf_hi_0 = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + r, use_slc);
                if (r < 8u) wf_hi_1 = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + 16u + r, use_slc);
            } else {
                wf_hi_2 = fitq2_load_u2_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + 2u * r, use_slc);
            }
        }
    }

    uint32_t raw_arr[4];
    if (dyn.is_aligned16()) {
        fitq2_v4_extract_coarse_aligned16(wc0, plan, raw_arr);
    } else if constexpr (CodeId != kFitq2V4HiId) {
        if (Wc > 16u) {
            fitq2_v4_extract_coarse_general<true>(wc0, wc1, plan, raw_arr);
        } else {
            fitq2_v4_extract_coarse_general<false>(wc0, 0u, plan, raw_arr);
        }
    } else {
        fitq2_v4_extract_coarse_general<false>(wc0, 0u, plan, raw_arr);
    }

    const uint32_t mask_x = dyn.is_l24() ? 0x00FFFFFFu : 0xFFFFFFFFu;
    if constexpr (CodeId == kFitq2V4HiId) {
        const uint32_t b_mask1 = dyn.is_q4() ? 0x0F0F0F0Fu : 0u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = raw_arr[p] & mask_x;
            const uint32_t a = x * kFitqCoarseK0[p];
            const uint32_t b = x * kFitqCoarseK1[p];
            q[p] = fitq_nib(a) + (b & 0x0F0F0F0Fu) + ((b >> 4) & b_mask1);
        }
    } else if (dyn.is_q3_or_q4()) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = raw_arr[p] & mask_x;
            const uint32_t a = x * kFitqCoarseK0[p];
            const uint32_t b = x * kFitqCoarseK1[p];
            q[p] = fitq_nib(a) + (b & 0x0F0F0F0Fu);
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = raw_arr[p] & mask_x;
            q[p] = fitq_nib(x * kFitqCoarseK0[p]);
        }
    }

    if constexpr (CodeId == kFitq2V4LoId) {
        if (fb == 1u) {
            const uint32_t wf_self = HoistFineLoads ? wf_lo_w
                : ((r < 8u) ? fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + r, use_slc) : 0u);
            const uint32_t wf_a = fitq_shfl(wf_self, half_base | (r >> 1));
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t sh = ((r & 1u) << 2) | static_cast<uint32_t>(p);
                q[p] += 8u * ((wf_a >> sh) & 0x01010101u);
            }
        } else if (fb == 2u) {
            const uint32_t wf_r = HoistFineLoads ? wf_lo_w
                : fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + r, use_slc);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                q[p] += 4u * ((wf_r >> (2 * p)) & 0x03030303u);
            }
        }
    } else {
        if (fb == 3u) {
            const uint32_t wf0 = HoistFineLoads ? wf_hi_0
                : fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + r, use_slc);
            const uint32_t wf1 = HoistFineLoads ? wf_hi_1
                : ((r < 8u) ? fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + 16u + r, use_slc) : 0u);
            const uint32_t g3 = 3u * (r >> 1);
            const uint32_t wf_a = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 0u);
            const uint32_t wf_b = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 1u);
            const uint32_t wf_c = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 2u);
            const bool r_odd = ((r & 1u) != 0u);
            q[0] = (4u * q[0] + 7u * fitq2_v4_fine_f3_t<0u>(wf_a, wf_b, wf_c, r_odd)) ^ 0x80808080u;
            q[1] = (4u * q[1] + 7u * fitq2_v4_fine_f3_t<1u>(wf_a, wf_b, wf_c, r_odd)) ^ 0x80808080u;
            q[2] = (4u * q[2] + 7u * fitq2_v4_fine_f3_t<2u>(wf_a, wf_b, wf_c, r_odd)) ^ 0x80808080u;
            q[3] = (4u * q[3] + 7u * fitq2_v4_fine_f3_t<3u>(wf_a, wf_b, wf_c, r_odd)) ^ 0x80808080u;
        } else {
            const uint2 wf2 = HoistFineLoads ? wf_hi_2
                : fitq2_load_u2_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + Wc + 2u * r, use_slc);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t wsrc = (p < 2) ? wf2.x : wf2.y;
                const uint32_t f = (p & 1) ? ((wsrc >> 4) & 0x0F0F0F0Fu) : (wsrc & 0x0F0F0F0Fu);
                q[p] = (3u * q[p] + 4u * f) ^ 0x80808080u;
            }
        }
    }
}

// Cooperative 16-lane decode of one 16x16 FITQ 2.0 input-major tile (or row-major v2_plain8 strip).
template <uint32_t CodeId, bool RAW_U8, bool UseSlc, bool RuntimeSlc = false>
__device__ __forceinline__ void fitq2_decode_tile_row(
    G_CPTR(uint32_t) qdata_u32,
    uint32_t tile_r,
    uint32_t n_rt_16,
    uint32_t kt,
    uint32_t k_cols,
    uint32_t r,
    uint32_t half_base,
    const Fitq2LanePlan& plan,
    uint32_t (&q)[4],
    uint32_t use_slc_rt = 0u) {
    using M = Fitq2CodeMeta<CodeId>;
    if constexpr (M::isPlain8) {
        const uint64_t row = static_cast<uint64_t>(tile_r) * 16u + r;
        const uint64_t w_off = (row * k_cols >> 2) + static_cast<uint64_t>(kt) * 4u;
        const uint32_t slc_flag = RuntimeSlc ? use_slc_rt : (UseSlc ? 1u : 0u);
        const uint4 wv = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(qdata_u32 + w_off), slc_flag);
        q[0] = RAW_U8 ? wv.x : (wv.x ^ 0x80808080u);
        q[1] = RAW_U8 ? wv.y : (wv.y ^ 0x80808080u);
        q[2] = RAW_U8 ? wv.z : (wv.z ^ 0x80808080u);
        q[3] = RAW_U8 ? wv.w : (wv.w ^ 0x80808080u);
        return;
    }

    const uint64_t tile_idx = M::isInputMajor
        ? (static_cast<uint64_t>(kt) * n_rt_16 + tile_r)
        : (static_cast<uint64_t>(tile_r) * (k_cols >> 4) + kt);
    G_CPTR(uint32_t) tile_ptr = qdata_u32 + tile_idx * M::W;
    const uint32_t wc0 = (r < M::Wc) ? fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + r, use_slc_rt) : 0u;
    uint32_t wc1 = 0u;
    if constexpr (M::Wc > 16u) {
        if (r < (M::Wc - 16u)) {
            wc1 = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + 16u + r, use_slc_rt);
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
            const uint32_t wf_self = (r < 8u) ? fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + M::Wc + r, use_slc_rt) : 0u;
            wf_a = fitq_shfl(wf_self, half_base | (r >> 1));
        } else if constexpr (M::fBits == 2u) {
            wf_r = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + M::Wc + r, use_slc_rt);
        } else if constexpr (M::fBits == 3u) {
            const uint32_t wf0 = fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + M::Wc + r, use_slc_rt);
            const uint32_t wf1 = (r < 8u) ? fitq2_load_u32_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + M::Wc + 16u + r, use_slc_rt) : 0u;
            const uint32_t g3 = 3u * (r >> 1);
            wf_a = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 0u);
            wf_b = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 1u);
            wf_c = fitq_shfl_wf5(wf0, wf1, half_base, g3 + 2u);
        } else if constexpr (M::fBits == 4u) {
            const uint2 wf2 = fitq2_load_u2_slc_ex<UseSlc, RuntimeSlc>(tile_ptr + M::Wc + 2u * r, use_slc_rt);
            wf_a = wf2.x;
            wf_b = wf2.y;
        }

        uint32_t raw_arr[4];
        if constexpr (M::Wc == 16u && M::kS == 8u && M::L == 32u) {
            fitq2_v4_extract_coarse_aligned16(wc0, plan, raw_arr);
        } else {
            fitq2_v4_extract_coarse_general<(M::Wc > 16u)>(wc0, wc1, plan, raw_arr);
        }

        const bool r_odd = ((r & 1u) != 0u);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = (M::L == 24u) ? (raw_arr[p] & 0x00FFFFFFu) : raw_arr[p];
            uint32_t c;
            if constexpr (M::fam == Fitq2Fam::SYAV) {
                c = fitq_word_syav_phase(x, p);
            } else if constexpr (M::fam == Fitq2Fam::Q2) {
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
                f = (p == 0) ? fitq2_v4_fine_f3_t<0u>(wf_a, wf_b, wf_c, r_odd)
                    : ((p == 1) ? fitq2_v4_fine_f3_t<1u>(wf_a, wf_b, wf_c, r_odd)
                    : ((p == 2) ? fitq2_v4_fine_f3_t<2u>(wf_a, wf_b, wf_c, r_odd)
                    : fitq2_v4_fine_f3_t<3u>(wf_a, wf_b, wf_c, r_odd)));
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
// FITQ 1.x Per-Token Activation Quantization & Shared Rotation/Reduce Helpers
// ---------------------------------------------------------------------------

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
                if (sig != nullptr) v = hix2_apply_sign_word(v, sig[col >> 5], col);
                lds_buf[i] = v;
            }
            hix2_lds_fwht_chunk(lds_buf, chunk, rot_in, tid);
            for (uint32_t i = tid; i < chunk; i += 256u) {
                amax_loc = fmaxf(amax_loc, fabsf(lds_buf[i]));
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    const float amax = kir_block_reduce_amax<8u>(amax_loc, lds_red_f, tid);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) reinterpret_cast<G_PTR(float)>(args.out_sc_va)[row] = sc;

    int32_t sum_loc = 0;
    if (rot_in == 1u) {
        const uint32_t n_words = k_cols >> 2;
        for (uint32_t w = tid; w < n_words; w += 256u) {
            const uint2 xv = kir_load_h4_bits(xp + w * 4u);
            float v0, v1, v2, v3;
            hix2_unpack_h2_word(xv.x, v0, v1);
            hix2_unpack_h2_word(xv.y, v2, v3);
            const uint32_t q4 = hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
            out_w[w] = q4;
            sum_loc = kir_dot4_i8(q4, 0x01010101u, sum_loc);
        }
    } else if (k_cols <= 4096u) {
        sum_loc = kir_quantize_lds_chunk(lds_buf, out_w, 0u, k_cols, inv, tid);
    } else {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            for (uint32_t i = tid; i < chunk; i += 256u) {
                const uint32_t col = c0 + i;
                float v = hix2_h_bits2f(xp[col]);
                if (sig != nullptr) v = hix2_apply_sign_word(v, sig[col >> 5], col);
                lds_buf[i] = v;
            }
            hix2_lds_fwht_chunk(lds_buf, chunk, rot_in, tid);
            sum_loc += kir_quantize_lds_chunk(lds_buf, out_w, c0, chunk, inv, tid);
            hix2_kir::kir_lds_barrier();
        }
    }

    const int32_t row_sum = kir_block_reduce_i32<8u>(sum_loc, lds_red_i, tid);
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
            const uint2 gv = kir_load_h4_bits(gp + col);
            const uint2 uv = kir_load_h4_bits(up + col);
            hix2_unpack_h2_word(gv.x, g[0], g[1]);
            hix2_unpack_h2_word(gv.y, g[2], g[3]);
            hix2_unpack_h2_word(uv.x, u[0], u[1]);
            hix2_unpack_h2_word(uv.y, u[2], u[3]);
        }
        if (w13_rot_out > 1u) {
            hix2_fwht_block_wave32_regs(g, lane, w13_rot_out);
            if (w13_osig != nullptr && loc < chunk && col < k_cols) {
                const uint32_t gs = w13_osig[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    g[i] = hix2_apply_sign_word(g[i], gs, col + i);
                }
            }
        }
        if (eff_up_rot_out > 1u) {
            hix2_fwht_block_wave32_regs(u, lane, eff_up_rot_out);
            if (eff_up_osig != nullptr && loc < chunk && col < k_cols) {
                const uint32_t ucol = up_bit_off + col;
                const uint32_t us = eff_up_osig[ucol >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    u[i] = hix2_apply_sign_word(u[i], us, ucol + i);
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
                if (w2_rot_in > 1u && w2_isig != nullptr) v = hix2_apply_sign_word(v, isw, col + i);
                lds_buf[loc + i] = v;
            }
        }
    }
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
            hix2_lds_fwht_chunk(lds_buf, chunk, w2_rot_in, tid);
        } else {
            hix2_kir::kir_lds_barrier();
        }
        for (uint32_t i = tid; i < chunk; i += 256u) {
            amax_loc = fmaxf(amax_loc, fabsf(lds_buf[i]));
        }
        hix2_kir::kir_lds_barrier();
    }

    const float amax = kir_block_reduce_amax<8u>(amax_loc, lds_red_f, tid);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) reinterpret_cast<G_PTR(float)>(args.out_sc_va)[p] = sc;

    int32_t sum_loc = 0;
    if (k_cols <= 4096u) {
        sum_loc = kir_quantize_lds_chunk(lds_buf, out_w, 0u, k_cols, inv, tid);
    } else {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            fitq_load_swiglu_chunk(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, c0, chunk, lds_buf, tid);
            if (w2_rot_in > 1u) {
                hix2_lds_fwht_chunk(lds_buf, chunk, w2_rot_in, tid);
            } else {
                hix2_kir::kir_lds_barrier();
            }
            sum_loc += kir_quantize_lds_chunk(lds_buf, out_w, c0, chunk, inv, tid);
            hix2_kir::kir_lds_barrier();
        }
    }

    const int32_t row_sum = kir_block_reduce_i32<8u>(sum_loc, lds_red_i, tid);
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
    kir_unrot_out_128_tile<false, KirSignMode::SignWordPtr>(
        args.y_va, args.y_va, nullptr, row_off + col, col, 0u, 0u, args.is_f32, lane, rot_out, osig, valid);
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
            const uint2 hv = kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.y_pairs_va) + p_off);
            hix2_unpack_h2_word(hv.x, v[0], v[1]);
            hix2_unpack_h2_word(hv.y, v[2], v[3]);
        }
        if (desc.rot_out > 1u) {
            hix2_fwht_block_wave32_regs(v, lane, desc.rot_out);
            if (desc.out_signs_va != 0ull) {
                const uint32_t sw = reinterpret_cast<G_CPTR(uint32_t)>(desc.out_signs_va)[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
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
            const uint2 prev = kir_load_h4_bits(reinterpret_cast<G_CPTR(uint16_t)>(args.out_va) + out_off);
            float p0, p1, p2, p3;
            hix2_unpack_h2_word(prev.x, p0, p1);
            hix2_unpack_h2_word(prev.y, p2, p3);
            acc[0] += p0; acc[1] += p1; acc[2] += p2; acc[3] += p3;
        }
    }
    kir_store_unrot4(args.out_va, out_off, args.out_f32, acc);
}

// ---------------------------------------------------------------------------
// Per-128-Column Activation Quantization (shared drivers in hix2_kir_act_quant.h)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fitq2_load_x_elem(
    G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols) {
    if (col >= k_cols) return 0.0f;
    float v = hix2_h_bits2f(xp[col]);
    if (sig != nullptr) v = hix2_apply_sign_word(v, sig[col >> 5], col);
    return v;
}

__device__ __forceinline__ void fitq2_quant_a8_blk128_impl(const Hix2FitqQuantA8Blk128Args& args) {
    kir_quant_a8_blk128_run(
        args,
        [](G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols, bool apply_sign, float (&v)[4]) {
            kir_load_unpacked_signed4(xp, sig, col, k_cols, apply_sign, v);
        },
        [](G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols) {
            return fitq2_load_x_elem(xp, sig, col, k_cols);
        });
}

template<bool RoundClamped = false>
__device__ __forceinline__ void fitq2_swiglu_load_unrot128_group(
    G_CPTR(uint16_t) gp,
    G_CPTR(uint16_t) up,
    G_CPTR(uint32_t) gate_osig,
    uint32_t gate_rot_out,
    G_CPTR(uint32_t) up_osig,
    uint32_t up_osig_bit_off,
    uint32_t up_rot_out,
    G_CPTR(uint32_t) w2_isig,
    uint32_t w2_rot_in,
    uint32_t k_cols,
    uint32_t col_base,
    uint32_t lane,
    float (&out4)[4],
    float limit = 0.0f) {
    const uint32_t col = col_base + lane * 4u;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (col + 3u < k_cols) {
        const uint2 gv = kir_load_h4_bits(gp + col);
        const uint2 uv = kir_load_h4_bits(up + col);
        hix2_unpack_h2_word(gv.x, g[0], g[1]);
        hix2_unpack_h2_word(gv.y, g[2], g[3]);
        hix2_unpack_h2_word(uv.x, u[0], u[1]);
        hix2_unpack_h2_word(uv.y, u[2], u[3]);
    }
    if (gate_rot_out > 1u) {
        hix2_fwht_block_wave32_regs(g, lane, gate_rot_out);
        if (gate_osig != nullptr && col + 3u < k_cols) {
            const uint32_t gs = gate_osig[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) g[i] = hix2_apply_sign_word(g[i], gs, col + i);
        }
    }
    if (up_rot_out > 1u) {
        hix2_fwht_block_wave32_regs(u, lane, up_rot_out);
        if (up_osig != nullptr && col + 3u < k_cols) {
            const uint32_t ucol = up_osig_bit_off + col;
            const uint32_t us = up_osig[ucol >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) u[i] = hix2_apply_sign_word(u[i], us, ucol + i);
        }
    }
    const uint32_t isw = (w2_rot_in > 1u && w2_isig != nullptr && col + 3u < k_cols) ? w2_isig[col >> 5] : 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float gv = g[i];
        float uv = u[i];
        if constexpr (RoundClamped) {
            if (limit > 0.0f) {
                gv = fminf(gv, limit);
                uv = fminf(fmaxf(uv, -limit), limit);
            }
        }
        float v = (gv / (1.0f + expf(-gv))) * uv;
        if constexpr (RoundClamped) v = hix2_round_f16_f(v);
        if (w2_rot_in > 1u && w2_isig != nullptr) v = hix2_apply_sign_word(v, isw, col + i);
        out4[i] = v;
    }
}

template<bool RoundClamped = false>
__device__ __forceinline__ void fitq2_swiglu_quant_a8_blk128_core(
    uint64_t gate_up_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint64_t out_sum_va,
    uint32_t p,
    uint32_t k_cols,
    uint32_t k_blk,
    uint32_t stride,
    G_CPTR(uint32_t) gate_osig,
    uint32_t gate_rot_out,
    G_CPTR(uint32_t) up_osig,
    uint32_t up_osig_bit_off,
    uint32_t up_rot_out,
    bool up_separate,
    G_CPTR(uint32_t) w2_isig,
    uint32_t w2_rot_in,
    uint32_t tid,
    float limit = 0.0f) {
    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(gate_up_va) + static_cast<uint64_t>(p) * stride;
    G_CPTR(uint16_t) up = gp + k_cols;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(out_i8_va) +
        (static_cast<uint64_t>(p) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(out_sc_va) +
        static_cast<uint64_t>(p) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(out_sum_va) +
        static_cast<uint64_t>(p) * k_blk;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (w2_rot_in == 1u || w2_rot_in == 128u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            fitq2_swiglu_load_unrot128_group<RoundClamped>(
                gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                w2_isig, w2_rot_in, k_cols, kb * 128u, lane, v, limit);
            if (w2_rot_in == 128u) hix2_fwht_block_wave32_regs(v, lane, 128u);
            kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    // The clamped entry point is used with wave-local rotations only.
    if constexpr (RoundClamped) return;

    if (gate_rot_out <= 128u && up_rot_out <= 128u &&
        (w2_rot_in == 256u || w2_rot_in == 512u || w2_rot_in == 1024u) &&
        (k_cols & (w2_rot_in - 1u)) == 0u) {
        kir_fwht_quant_blk128_wave_cross(
            [&](uint32_t col_base, uint32_t lane_idx, float (&out4)[4]) {
                fitq2_swiglu_load_unrot128_group(
                    gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                    w2_isig, w2_rot_in, k_cols, col_base, lane_idx, out4);
            },
            out_w, out_sc_row, out_sum_row, k_cols, k_blk, w2_rot_in, tid);
        return;
    }

    extern __shared__ float dyn_lds[];
    kir_fwht_quant_blk128_driver(
        [&](uint32_t c0, uint32_t chunk, float* lds_buf) {
            fitq_load_swiglu_chunk(
                gp, up, gate_osig, gate_rot_out, w2_isig, w2_rot_in, k_cols, c0, chunk, lds_buf, tid,
                up_osig, up_rot_out, up_separate);
        },
        [&](uint32_t col_base, uint32_t lane_idx, float (&out4)[4]) {
            fitq2_swiglu_load_unrot128_group(
                gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                w2_isig, w2_rot_in, k_cols, col_base, lane_idx, out4);
        },
        dyn_lds, out_w, out_sc_row, out_sum_row, k_cols, w2_rot_in, (w2_rot_in > 1u), tid);
}

template<bool RoundClamped = false>
__device__ __forceinline__ void fitq2_swiglu_quant_a8_blk128_impl(const Hix2FitqSwigluQuantA8Args& args, float limit = 0.0f) {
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

    fitq2_swiglu_quant_a8_blk128_core<RoundClamped>(
        args.gate_up_va, args.out_i8_va, args.out_sc_va, args.out_sum_va,
        p, k_cols, k_blk, stride,
        w13_osig, w13_rot_out, w13_osig, k_cols, w13_rot_out, false,
        w2_isig, w2_rot_in, tid, limit);
}

__device__ __forceinline__ void fitq2_swiglu_quant_a8_blk128_dual_impl(const Hix2FitqSwigluDualQuantA8Args& args) {
    const uint32_t p = static_cast<uint32_t>(blockIdx.x);
    if (p >= args.n_pairs) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);

    uint32_t gate_rot_out = 1u;
    G_CPTR(uint32_t) gate_osig = nullptr;
    if (args.gate_desc_va != 0ull) {
        G_CPTR(Hix2FitqDesc) dg = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.gate_desc_va);
        gate_rot_out = (dg->rot_out > 1u) ? dg->rot_out : 1u;
        gate_osig = (dg->out_signs_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(dg->out_signs_va) : nullptr;
    }

    uint32_t up_rot_out = 1u;
    G_CPTR(uint32_t) up_osig = nullptr;
    if (args.up_desc_va != 0ull) {
        G_CPTR(Hix2FitqDesc) du = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.up_desc_va);
        up_rot_out = (du->rot_out > 1u) ? du->rot_out : 1u;
        up_osig = (du->out_signs_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(du->out_signs_va) : nullptr;
    }

    uint32_t w2_rot_in = 1u;
    G_CPTR(uint32_t) w2_isig = nullptr;
    if (args.w2_desc_va != 0ull) {
        G_CPTR(Hix2FitqDesc) d2 = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.w2_desc_va);
        w2_rot_in = (d2->rot_in > 1u) ? d2->rot_in : 1u;
        w2_isig = (d2->sign_in_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(d2->sign_in_va) : nullptr;
    }

    fitq2_swiglu_quant_a8_blk128_core(
        args.gate_up_va, args.out_i8_va, args.out_sc_va, args.out_sum_va,
        p, k_cols, k_blk, stride,
        gate_osig, gate_rot_out, up_osig, 0u, up_rot_out, true,
        w2_isig, w2_rot_in, tid);
}

// ---------------------------------------------------------------------------
// GEMV / Grouped GEMV / GEMM (blk128 scaling + input_major [k_tiles, r_tiles, W])
// ---------------------------------------------------------------------------

template <uint32_t CodeId>
__device__ __forceinline__ float fitq2_blk_contrib(
    int32_t dot_i32, float unit, float x_sc, int32_t x_sum, float dyn_shift_c = 0.0f) {
    const float shift_c = fitq2_is_v4_template<CodeId>() ? dyn_shift_c : Fitq2CodeMeta<CodeId>::kShiftC;
    const float corr = static_cast<float>(dot_i32) + shift_c * static_cast<float>(x_sum);
    return corr * (unit * x_sc);
}

// ---------------------------------------------------------------------------
// FITQ 1.x GEMV / Grouped GEMV / GEMM (per-token x_sc/x_sum, unified decoder)
// ---------------------------------------------------------------------------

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

    using M = Fitq2CodeMeta<CodeId>;
    int32_t acc = 0;

    if constexpr (M::isPlain8) {
        const uint32_t lane16 = lane & 15u;
        const uint32_t w_row_half = lane >> 4;
        const uint32_t row_base = rt * 64u + half * 32u + w_row_half * 16u;
        G_CPTR(uint4) qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(desc->qdata_va);
        const uint32_t n_rows = desc->r_total;
        int32_t p8_acc[16] = {};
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
        const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);
        if (tile_valid) {
            uint32_t kt = sk_part;
            for (; kt + CtaSk < k_tiles; kt += 2u * CtaSk) {
                uint32_t q0[4], q1[4];
                fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q0);
                fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt + CtaSk, k_cols, r, half_base, plan, q1);
                acc += fitq_dot16_u4(q0, xi_v4[kt]);
                acc += fitq_dot16_u4(q1, xi_v4[kt + CtaSk]);
            }
            if (kt < k_tiles) {
                uint32_t q[4];
                fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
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
        hix2_kir::kir_lds_barrier();
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            int32_t tot = acc;
            #pragma unroll
            for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                tot += lds_red[s][half][lane];
            }
            const float val = fitq2_blk_contrib<CodeId>(tot, eff_sc, x_sc, x_sum);
            fitq_store_elem(args.out_va, static_cast<uint64_t>(pid) * args.out_stride + col, args.out_f32, val);
        }
    } else if (tile_valid && col < args.out_stride) {
        const float val = fitq2_blk_contrib<CodeId>(acc, eff_sc, x_sc, x_sum);
        fitq_store_elem(args.out_va, static_cast<uint64_t>(pid) * args.out_stride + col, args.out_f32, val);
    }
}

template <uint32_t CodeId, uint32_t CtaSk>
__device__ __forceinline__ void fitq_gemv_a8_impl(const Hix2FitqGemvA8Args& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    G_CPTR(Hix2FitqDesc) desc;
    uint32_t xrow;
    uint32_t code;
    if (!kir_fitq_gemv_resolve_desc(
            args, rt, pid, desc, xrow, code,
            [](uint32_t c) { return c == CodeId; })) {
        return;
    }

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

    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);
    int32_t acc[8] = {};

    if (tile_valid) {
        for (uint32_t kt = sk_part; kt < k_tiles; kt += CtaSk) {
            uint32_t q[4];
            fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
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
        hix2_kir::kir_lds_barrier();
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
                    const float val = fitq2_blk_contrib<CodeId>(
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
                const float val = fitq2_blk_contrib<CodeId>(acc[m], eff_sc, xsc_base[xr], xsum_base[xr]);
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
    uint32_t rt = 0u;
    G_CPTR(Hix2FitqDesc) desc;
    uint32_t code;
    if (!kir_fitq_gemm_setup_cta<BM, BN>(
            args, is_moe, eid, start, count, rt, desc, code,
            [](uint32_t c) { return c == CodeId; })) {
        return;
    }

    using M = Fitq2CodeMeta<CodeId>;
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

        kir_fitq_gemm_stage_meta<64u>(
            args, is_moe, tid, start, count, out_pid_lds, src_row_lds, x_sc_lds, x_sum_lds);

        const uint32_t k_cols = desc->k_cols;
        const uint32_t k_words = k_cols >> 2;
        const uint32_t k_tiles = k_cols >> 4;
        const uint32_t kt_begin = SplitK ? ((k_tiles * z) / split_k) : 0u;
        const uint32_t kt_end = SplitK ? ((k_tiles * (z + 1u)) / split_k) : k_tiles;

        G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
        G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);

        const uint32_t x_tm = tid >> 2;
        const uint32_t x_kw4 = (tid & 3u) * 4u;
        const uint32_t x_sr = src_row_lds[x_tm];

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
        const Fitq2LanePlan dec_plan = fitq2_make_lane_plan<CodeId>(dec_r, dec_half);

        const uint32_t p8_rr = tid >> 2;
        const uint32_t p8_kw4 = (tid & 3u) * 4u;
        const uint32_t p8_row = rt * 64u + p8_rr;
        const bool p8_row_ok = (p8_row < desc->r_total);

        int32_t acc[8][2] = {};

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
                    fitq2_decode_tile_row<CodeId, false, false>(
                        qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc_thr, k_cols, dec_r, dec_half, dec_plan, q);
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
            hix2_kir::kir_lds_barrier();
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
                hix2_kir::kir_lds_barrier();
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
                    const float sh = (z == 0u) ? (M::kShiftC * static_cast<float>(x_sum_lds[m_loc])) : 0.0f;
                    if (store0) fitq_store_elem(args.out_va, row_off + col0, 1u, static_cast<float>(acc[mi][0]) + sh);
                    if (store1) fitq_store_elem(args.out_va, row_off + col1, 1u, static_cast<float>(acc[mi][1]) + sh);
                } else {
                    const float xm = x_sc_lds[m_loc];
                    const int32_t xs = x_sum_lds[m_loc];
                    if (store0) fitq_store_elem(args.out_va, row_off + col0, eff_f32, fitq2_blk_contrib<CodeId>(acc[mi][0], es0, xm, xs));
                    if (store1) fitq_store_elem(args.out_va, row_off + col1, eff_f32, fitq2_blk_contrib<CodeId>(acc[mi][1], es1, xm, xs));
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

    kir_fitq_gemm_stage_meta<BM>(
        args, is_moe, tid, start, count, out_pid_lds, src_row_lds, x_sc_lds, x_sum_lds);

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
    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);

#if defined(HIX2_RDNA3)
    hix2_i32x8 c_lo = {0, 0, 0, 0, 0, 0, 0, 0};
    hix2_i32x8 c_hi = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t l16 = lane & 15u;
#else
    int32_t acc[16] = {};
#endif

    auto load_x_stage = [&](uint32_t st, uint32_t kt_base) {
        const uint32_t n_kt = ((kt_end - kt_base) < 4u) ? (kt_end - kt_base) : 4u;
        const uint32_t n_kw = n_kt * 4u;
        constexpr uint32_t REPS = (BM == 32u) ? 4u : 2u;
        if constexpr (BM == 64u) {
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

    uint32_t st = 0u;
    if (kt_begin < kt_end) {
        load_x_stage(0u, kt_begin);
        hix2_kir::kir_lds_barrier();
    }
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
        if (next_kt0 < kt_end) {
            hix2_kir::kir_lds_barrier();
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
                const float sh = (z == 0u) ? (M::kShiftC * static_cast<float>(x_sum_lds[m_loc])) : 0.0f;
                if (store_lo) fitq_store_elem(args.out_va, row_off + col_lo, 1u, static_cast<float>(c_lo[i]) + sh);
                if (store_hi) fitq_store_elem(args.out_va, row_off + col_hi, 1u, static_cast<float>(c_hi[i]) + sh);
            } else {
                const float xm = x_sc_lds[m_loc];
                const int32_t xs = x_sum_lds[m_loc];
                if (store_lo) fitq_store_elem(args.out_va, row_off + col_lo, eff_f32, fitq2_blk_contrib<CodeId>(c_lo[i], es_lo, xm, xs));
                if (store_hi) fitq_store_elem(args.out_va, row_off + col_hi, eff_f32, fitq2_blk_contrib<CodeId>(c_hi[i], es_hi, xm, xs));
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
                    const float sh = (z == 0u) ? (M::kShiftC * static_cast<float>(x_sum_lds[m_loc])) : 0.0f;
                    fitq_store_elem(args.out_va, out_off, 1u, static_cast<float>(acc[tm]) + sh);
                } else {
                    const float val = fitq2_blk_contrib<CodeId>(acc[tm], es, x_sc_lds[m_loc], x_sum_lds[m_loc]);
                    fitq_store_elem(args.out_va, out_off, eff_f32, val);
                }
            }
        }
    }
#endif
}

template <uint32_t CtaSk, uint32_t MCount, bool DenseLinearOp = false, uint32_t RowHalves = 2u>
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

    auto resolve_op = [&](uint32_t m) __attribute__((always_inline)) -> uint32_t {
        if constexpr (DenseLinearOp) {
            uint32_t m_v = m;
            asm volatile("" : "+v"(m_v));
            return op0 + m_v;
        } else if constexpr (MCount == 1u) {
            return op0;
        } else {
            return (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
        }
    };

    if constexpr (CtaSk > 1u) {
        __shared__ float lds_red[MCount][CtaSk - 1u][RowHalves][32];
        if (sk_part > 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < MCount; ++m) {
                if (MCount == 1u || m < m_cnt) lds_red[m][sk_part - 1u][half][lane] = acc_f32[m];
            }
        }
        hix2_kir::kir_lds_barrier();
        if (sk_part == 0u && tile_valid && col < out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < MCount; ++m) {
                if (MCount == 1u || m < m_cnt) {
                    const uint32_t op = resolve_op(m);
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
                const uint32_t op = resolve_op(m);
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
    uint32_t lane,
    const Fitq2V4Dyn& dyn = Fitq2V4Dyn{0u, 0.0f},
    uint32_t use_slc_rt = 0u) {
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
        const uint32_t pair_r = lane16 >> 3;
        const uint32_t kt_sub = lane16 & 7u;
        const uint32_t w_row_half = lane >> 4;
        const uint32_t row_base = rt * 64u + half * 32u + w_row_half * 16u;
        G_CPTR(uint4) __restrict__ qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(qdata_va);
        G_CPTR(float) __restrict__ xsc_row =
            reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(xrow) * k_blk;
        float my_f32[8] = {};
        for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
            const uint32_t kt0 = kb * 8u;
            const uint32_t kt_end = ((kt0 + 8u) < k_tiles) ? (kt0 + 8u) : k_tiles;
            const float xsc = xsc_row[kb];
            if (kt_sub < (kt_end - kt0)) {
                const uint32_t kt = kt0 + kt_sub;
                const uint4 xv = xi_v4[kt];
                #pragma unroll
                for (uint32_t rr_pair = 0u; rr_pair < 8u; ++rr_pair) {
                    const uint32_t r_cur = row_base + rr_pair * 2u + pair_r;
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
                        my_f32[rr_pair] += static_cast<float>(fitq_dot16_u4(qw, xv)) * xsc;
                    }
                }
            }
        }
        const bool want_self = (pair_r == (lane16 & 1u));
        #pragma unroll
        for (uint32_t rr_pair = 0u; rr_pair < 8u; ++rr_pair) {
            float s = my_f32[rr_pair];
            s += hix2_shfl_xor_f32<4>(s);
            s += hix2_shfl_xor_f32<2>(s);
            s += hix2_shfl_xor_f32<1>(s);
            const float other = hix2_shfl_xor_f32<8>(s);
            if ((lane16 >> 1) == rr_pair) acc_f32 = want_self ? s : other;
        }
    } else {
        G_CPTR(uint32_t) __restrict__ qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(qdata_va);
        G_CPTR(float) __restrict__ xsc_row =
            reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(xrow) * k_blk;
        G_CPTR(int32_t) __restrict__ xsum_row =
            reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va) + static_cast<uint64_t>(xrow) * k_blk;
        const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
            ? fitq2_make_lane_plan_v4(r, half_base, dyn)
            : fitq2_make_lane_plan<CodeId>(r, half_base);
        if (tile_valid) {
            for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
                const uint32_t kt_begin = kb * 8u;
                const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
                int32_t blk_dot = 0;
                auto step_kt = [&](uint32_t kt_cur) __attribute__((always_inline)) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId, UseSlc, false, true>(qdata_u32, tile_r, n_rt_16, kt_cur, r, half_base, plan, dyn, use_slc_rt, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false, UseSlc>(qdata_u32, tile_r, n_rt_16, kt_cur, k_cols, r, half_base, plan, q);
                    }
                    blk_dot += fitq_dot16_u4(q, xi_v4[kt_cur]);
                };
                kir_wave32_kt_loop<!(fitq2_is_v4_template<CodeId>() || M::Wc > 16u)>(
                    kt_begin, kt_end, 1u, step_kt);
                acc_f32 += fitq2_blk_contrib<CodeId>(blk_dot, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
            }
        }
    }
    return acc_f32;
}

template <uint32_t CodeId, uint32_t CtaSk>
__device__ __forceinline__ void fitq2_gemv_a8_impl(const Hix2FitqGemvA8Args& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    G_CPTR(Hix2FitqDesc) desc;
    uint32_t xrow;
    uint32_t code;
    if (!kir_fitq_gemv_resolve_desc(
            args, rt, pid, desc, xrow, code,
            [](uint32_t c) { return fitq2_matches_code<CodeId>(c); })) {
        return;
    }
    const uint32_t r_total = desc->r_total;

    const uint64_t qdata_va = desc->qdata_va;
    const uint32_t k_cols = desc->k_cols;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + (lane & 15u);
    const bool tile_valid = (tile_r < (r_total >> 4));

    float acc_f32;
    if (use_slc != 0u) {
        acc_f32 = fitq2_gemv_a8_single_body<CodeId, true, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, xrow, sk_part, half, lane, dyn);
    } else {
        acc_f32 = fitq2_gemv_a8_single_body<CodeId, false, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, xrow, sk_part, half, lane, dyn);
    }

    const float acc_arr[1] = {acc_f32};
    fitq2_gemv_cta_epilogue<CtaSk, 1u>(
        acc_arr, desc, args.out_va, args.out_stride, args.out_f32,
        1u, pid, 0u, 0u, tile_valid, col, sk_part, half, lane);
}

template <uint32_t CodeId, uint32_t MMax, bool UseSlc, bool RuntimeSlc = false, uint32_t CtaSk = 1u>
__device__ __forceinline__ void fitq2_gemv_a8_multi_dense_packed_body(
    const Hix2FitqGemvA8Args& args,
    uint64_t qdata_va,
    uint32_t r_total,
    uint32_t k_cols,
    float unit,
    uint32_t rt,
    uint32_t m_base,
    uint32_t m_cnt,
    uint32_t sk_part,
    uint32_t half,
    uint32_t lane,
    const Fitq2V4Dyn& dyn,
    float (&acc_f32)[MMax],
    uint32_t use_slc_rt = 0u) {
    using M = Fitq2CodeMeta<CodeId>;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = (CtaSk == 8u)
        ? (rt * 2u + (lane >> 4))
        : (rt * 4u + half * 2u + (lane >> 4));
    const uint32_t n_rt_16 = r_total >> 4;
    if (tile_r >= n_rt_16) return;

    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    G_CPTR(uint32_t) __restrict__ qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(qdata_va);
    G_CPTR(uint4) __restrict__ xi_m0 =
        reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_tiles;
    G_CPTR(float) __restrict__ xsc_m0 =
        reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(m_base) * k_blk;
    G_CPTR(int32_t) __restrict__ xsum_m0 =
        reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va) + static_cast<uint64_t>(m_base) * k_blk;
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
        const uint32_t kt_begin = kb * 8u;
        const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
        int32_t blk_dot[MMax] = {};
        auto step_kt = [&](uint32_t kt_cur) __attribute__((always_inline)) {
            uint32_t q[4];
            if constexpr (fitq2_is_v4_template<CodeId>()) {
                fitq2_decode_tile_row_v4<CodeId, UseSlc, RuntimeSlc, (MMax <= 4u)>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, r, half_base, plan, dyn, use_slc_rt, q);
            } else {
                fitq2_decode_tile_row<CodeId, false, UseSlc, RuntimeSlc>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, k_cols, r, half_base, plan, q, use_slc_rt);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MMax; ++m) {
                if (m < m_cnt) {
                    uint32_t m_v = m;
                    asm volatile("" : "+v"(m_v));
                    const uint4 xv = xi_m0[static_cast<uint64_t>(m_v) * k_tiles + kt_cur];
                    blk_dot[m] += fitq_dot16_u4(q, xv);
                }
            }
        };
        if constexpr (MMax > 4u || fitq2_is_v4_template<CodeId>() || M::Wc > 16u) {
            #pragma unroll 1
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                step_kt(kt);
            }
        } else {
            uint32_t kt = kt_begin;
            for (; kt + 1u < kt_end; kt += 2u) {
                step_kt(kt);
                step_kt(kt + 1u);
            }
            if (kt < kt_end) {
                step_kt(kt);
            }
        }
        uint32_t kb_v = kb;
        asm volatile("" : "+v"(kb_v));
        #pragma unroll
        for (uint32_t m = 0u; m < MMax; ++m) {
            if (m < m_cnt) {
                uint32_t m_v = m;
                asm volatile("" : "+v"(m_v));
                const uint64_t blk_off = static_cast<uint64_t>(m_v) * k_blk + kb_v;
                acc_f32[m] += fitq2_blk_contrib<CodeId>(
                    blk_dot[m], unit, xsc_m0[blk_off], xsum_m0[blk_off], dyn.kShiftC);
            }
        }
    }
}

template <uint32_t CodeId, uint32_t MMax, uint32_t CtaSk = 1u>
__device__ __forceinline__ void fitq2_gemv_a8_multi_dense_impl(const Hix2FitqGemvA8Args& args) {
    static_assert(MMax == 4u || MMax == 8u, "fitq2_gemv_a8_multi_dense_impl requires MMax in {4, 8}");
    static_assert(CtaSk == 1u || ((CtaSk == 4u || CtaSk == 8u) && MMax == 4u), "fitq2_gemv_a8_multi_dense_impl supports CtaSk=1 or (CtaSk in {4,8}, MMax=4)");
    if (args.router_ids_va != 0ull) return;
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * MMax;
    if (m_base >= args.m_tokens) return;
    const uint32_t rem = args.m_tokens - m_base;
    const uint32_t m_cnt = (rem < MMax) ? rem : MMax;

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t code = hix2_readfirst_u32(desc->code);
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t r_total = desc->r_total;
    constexpr uint32_t ROW_HALVES = (CtaSk == 8u) ? 1u : 2u;
    if (rt >= ((CtaSk == 8u) ? ((r_total + 31u) >> 5) : ((r_total + 63u) >> 6))) return;

    const uint64_t qdata_va = desc->qdata_va;
    const uint32_t k_cols = desc->k_cols;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sk_part = (CtaSk == 8u) ? wave : ((CtaSk > 1u) ? (wave >> 1) : 0u);
    const uint32_t half = (CtaSk == 8u) ? 0u : (wave & 1u);
    const uint32_t tile_r = (CtaSk == 8u)
        ? (rt * 2u + (lane >> 4))
        : (rt * 4u + half * 2u + (lane >> 4));
    const uint32_t col = tile_r * 16u + (lane & 15u);
    const bool tile_valid = (tile_r < (r_total >> 4));

    float acc_f32[MMax] = {};
    if constexpr (Fitq2CodeMeta<CodeId>::isPlain8) {
        if (tile_valid) {
            const uint32_t k_tiles = k_cols >> 4;
            const uint32_t k_blk = (k_cols + 127u) >> 7;
            const uint32_t lane16 = lane & 15u;
            const uint32_t pair_r = lane16 >> 3;
            const uint32_t kt_sub = lane16 & 7u;
            const uint32_t row_base = tile_r * 16u;
            const bool want_self = (pair_r == (lane16 & 1u));
            G_CPTR(uint4) __restrict__ qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(qdata_va);
            G_CPTR(uint4) __restrict__ xi_m0 =
                reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<uint64_t>(m_base) * k_tiles;
            G_CPTR(float) __restrict__ xsc_m0 =
                reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(m_base) * k_blk;
            for (uint32_t rr_pair = 0u; rr_pair < 8u; ++rr_pair) {
                const uint32_t r_cur = row_base + rr_pair * 2u + pair_r;
                float my_f32[MMax] = {};
                if (r_cur < r_total) {
                    for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
                        const uint32_t kt0 = kb * 8u;
                        const uint32_t kt_end = ((kt0 + 8u) < k_tiles) ? (kt0 + 8u) : k_tiles;
                        if (kt_sub < (kt_end - kt0)) {
                            const uint32_t kt = kt0 + kt_sub;
                            const uint4 wv = hix2_load_uint4_slc(
                                qdata_v4 + static_cast<uint64_t>(r_cur) * k_tiles + kt,
                                use_slc & 2u);
                            const uint32_t qw[4] = {
                                wv.x ^ 0x80808080u,
                                wv.y ^ 0x80808080u,
                                wv.z ^ 0x80808080u,
                                wv.w ^ 0x80808080u,
                            };
                            uint32_t kb_v = kb;
                            asm volatile("" : "+v"(kb_v));
                            #pragma unroll
                            for (uint32_t m = 0u; m < MMax; ++m) {
                                if (m < m_cnt) {
                                    uint32_t m_v = m;
                                    asm volatile("" : "+v"(m_v));
                                    const uint4 xv = xi_m0[static_cast<uint64_t>(m_v) * k_tiles + kt];
                                    const float xsc = xsc_m0[static_cast<uint64_t>(m_v) * k_blk + kb_v];
                                    my_f32[m] += static_cast<float>(fitq_dot16_u4(qw, xv)) * xsc;
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t m = 0u; m < MMax; ++m) {
                    if (m < m_cnt) {
                        float s = my_f32[m];
                        s += hix2_shfl_xor_f32<4>(s);
                        s += hix2_shfl_xor_f32<2>(s);
                        s += hix2_shfl_xor_f32<1>(s);
                        const float other = hix2_shfl_xor_f32<8>(s);
                        if ((lane16 >> 1) == rr_pair) acc_f32[m] = want_self ? s : other;
                    }
                }
            }
        }
    } else {
        const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
        // Keep weights cached in L1/L2/MALL across multi-token rows (bit 1 opts in to non-temporal).
        // Single RuntimeSlc instantiation avoids duplicating the body and inflating VGPR/SGPR counts.
        fitq2_gemv_a8_multi_dense_packed_body<CodeId, MMax, false, true, CtaSk>(
            args, qdata_va, r_total, k_cols, unit, rt, m_base, m_cnt, sk_part, half, lane, dyn, acc_f32, use_slc & 2u);
    }

    fitq2_gemv_cta_epilogue<CtaSk, MMax, true, ROW_HALVES>(
        acc_f32, desc, args.out_va, args.out_stride, args.out_f32,
        m_cnt, m_base, 0u, 0u, tile_valid, col, sk_part, half, lane);
}

template <uint32_t CodeId, uint32_t CtaSk, uint32_t MChunk, bool UseSlc, bool RuntimeSlc = false>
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
    const Fitq2V4Dyn& dyn,
    float* lds_acc,
    float (&acc_f32)[(CtaSk > 1u) ? 1u : MChunk],
    uint32_t use_slc_rt = 0u) {
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = (CtaSk == 8u)
        ? (rt * 2u + (lane >> 4))
        : (rt * 4u + half * 2u + (lane >> 4));
    const uint32_t n_rt_16 = r_total >> 4;
    if (tile_r >= n_rt_16) return;

    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    G_CPTR(uint4) __restrict__ xi_base = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    using M = Fitq2CodeMeta<CodeId>;

    if constexpr (M::isPlain8) {
        const uint32_t lane16 = lane & 15u;
        const uint32_t pair_r = lane16 >> 3;
        const uint32_t kt_sub = lane16 & 7u;
        const uint32_t row_base = tile_r * 16u;
        const bool want_self = (pair_r == (lane16 & 1u));
        G_CPTR(uint4) __restrict__ qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(qdata_va);
        G_CPTR(float) __restrict__ xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        for (uint32_t rr_pair = 0u; rr_pair < 8u; ++rr_pair) {
            const uint32_t r_cur = row_base + rr_pair * 2u + pair_r;
            float my_f32[MChunk] = {};
            if (r_cur < r_total) {
                for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
                    const uint32_t kt0 = kb * 8u;
                    const uint32_t kt_end = ((kt0 + 8u) < k_tiles) ? (kt0 + 8u) : k_tiles;
                    if (kt_sub < (kt_end - kt0)) {
                        const uint32_t kt = kt0 + kt_sub;
                        const uint4 wv = hix2_load_uint4_slc(
                            qdata_v4 + static_cast<uint64_t>(r_cur) * k_tiles + kt,
                            RuntimeSlc ? use_slc_rt : (UseSlc ? 1u : 0u));
                        const uint32_t qw[4] = {
                            wv.x ^ 0x80808080u,
                            wv.y ^ 0x80808080u,
                            wv.z ^ 0x80808080u,
                            wv.w ^ 0x80808080u,
                        };
                        uint32_t kb_v = kb;
                        asm volatile("" : "+v"(kb_v));
                        #pragma unroll
                        for (uint32_t m = 0u; m < MChunk; ++m) {
                            if (m < m_cnt) {
                                const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                const uint4 xv = xi_base[static_cast<uint64_t>(xr) * k_tiles + kt];
                                const float xsc = xsc_base[static_cast<uint64_t>(xr) * k_blk + kb_v];
                                my_f32[m] += static_cast<float>(fitq_dot16_u4(qw, xv)) * xsc;
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MChunk; ++m) {
                if (m < m_cnt) {
                    float s = my_f32[m];
                    s += hix2_shfl_xor_f32<4>(s);
                    s += hix2_shfl_xor_f32<2>(s);
                    s += hix2_shfl_xor_f32<1>(s);
                    const float other = hix2_shfl_xor_f32<8>(s);
                    if ((lane16 >> 1) == rr_pair) {
                        const float res = want_self ? s : other;
                        if constexpr (CtaSk > 1u) {
                            lds_acc[((sk_part * 2u + half) * MChunk + m) * 32u + lane] = res;
                        } else {
                            acc_f32[m] = res;
                        }
                    }
                }
            }
        }
        return;
    }

    G_CPTR(uint32_t) __restrict__ qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(qdata_va);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
        const uint32_t kt_begin = kb * 8u;
        const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
        int32_t blk_dot[MChunk] = {};
        auto step_kt = [&](uint32_t kt_cur) __attribute__((always_inline)) {
            uint32_t q[4];
            if constexpr (fitq2_is_v4_template<CodeId>()) {
                fitq2_decode_tile_row_v4<CodeId, UseSlc, RuntimeSlc, !(CtaSk > 1u && MChunk == 4u)>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, r, half_base, plan, dyn, use_slc_rt, q);
            } else {
                fitq2_decode_tile_row<CodeId, false, UseSlc, RuntimeSlc>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, k_cols, r, half_base, plan, q, use_slc_rt);
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MChunk; ++m) {
                if (m < m_cnt) {
                    const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    const uint4 xv = xi_base[static_cast<uint64_t>(xr) * k_tiles + kt_cur];
                    blk_dot[m] += fitq_dot16_u4(q, xv);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        };
        if constexpr (CtaSk > 1u && MChunk > 4u) {
            #pragma unroll 1
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                step_kt(kt);
            }
        } else {
            kir_wave32_kt_loop<!(MChunk > 4u || CtaSk > 1u || fitq2_is_v4_template<CodeId>() || M::Wc > 16u)>(
                kt_begin, kt_end, 1u, step_kt);
        }
        G_CPTR(float) __restrict__ xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(int32_t) __restrict__ xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);
        uint32_t kb_v = kb;
        asm volatile("" : "+v"(kb_v));
        #pragma unroll
        for (uint32_t m = 0u; m < MChunk; ++m) {
            if (m < m_cnt) {
                const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                const uint64_t blk_off = static_cast<uint64_t>(xr) * k_blk + kb_v;
                const float c = fitq2_blk_contrib<CodeId>(
                    blk_dot[m], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
                if constexpr (CtaSk > 1u) {
                    lds_acc[((sk_part * 2u + half) * MChunk + m) * 32u + lane] += c;
                } else {
                    acc_f32[m] += c;
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

template <uint32_t CodeId, uint32_t CtaSk, uint32_t MMax = 8u>
__device__ __forceinline__ void fitq2_gemv_a8_grouped_impl(const Hix2FitqGemvA8GroupedArgs& args) {
    static_assert(MMax == 4u || MMax == 8u, "fitq2_gemv_a8_grouped_impl requires MMax in {4, 8}");
    constexpr uint32_t MChunk = (MMax > 6u) ? 6u : MMax;
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t m_cnt_raw = hix2_readfirst_u32(grp->count);
    const uint32_t m_cnt = (m_cnt_raw < 8u) ? m_cnt_raw : 8u;
    if (static_cast<int32_t>(eid) < 0 || m_cnt == 0u) return;

    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va) + eid;
    const uint32_t code = hix2_readfirst_u32(desc->code);
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    if (rt >= ((r_total + 63u) >> 6)) return;

    const uint64_t qdata_va = desc->qdata_va;
    const uint32_t k_cols = desc->k_cols;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + (lane & 15u);
    const bool tile_valid = (tile_r < (r_total >> 4));

    __shared__ float lds_acc_buf[(CtaSk > 1u) ? (CtaSk * 2u * MChunk * 32u) : 1u];
    float* lds_acc_ptr = (CtaSk > 1u) ? lds_acc_buf : nullptr;

    constexpr uint32_t kSecondShift = (MChunk == 4u) ? 0u : 16u;
    uint32_t m_off = 0u;
    #pragma unroll 1
    do {
        const uint32_t rem = m_cnt - m_off;
        const uint32_t c_cnt = (rem < MChunk) ? rem : MChunk;

        uint32_t xr_lo = 0u;
        uint32_t xr_hi = 0u;
        if (m_off == 0u) {
            xr_lo = (args.x_is_pid != 0u)
                ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[0])
                : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[0]);
            if constexpr (MChunk > 4u) {
                xr_hi = (args.x_is_pid != 0u)
                    ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1])
                    : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[1]);
            }
        } else {
            const uint32_t raw_hi = (args.x_is_pid != 0u)
                ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1])
                : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->xrow)[1]);
            xr_lo = raw_hi >> kSecondShift;
        }
        if constexpr (MChunk > 4u) {
            asm volatile("" : "+v"(xr_lo), "+v"(xr_hi));
        } else {
            asm volatile("" : "+v"(xr_lo));
        }

        if constexpr (CtaSk > 1u) {
            #pragma unroll
            for (uint32_t m = 0u; m < MChunk; ++m) {
                lds_acc_ptr[((sk_part * 2u + half) * MChunk + m) * 32u + lane] = 0.0f;
            }
        }
        float acc_f32[(CtaSk > 1u) ? 1u : MChunk] = {};

        // Keep grouped weights cached across active expert tokens / sub-waves (bit 1 opts in to non-temporal).
        // Single RuntimeSlc instantiation keeps grouped kernels within <=64 VGPRs (16w/simd on RDNA1/2).
        const uint32_t eff_use_slc = use_slc & 2u;
        fitq2_gemv_a8_grouped_body<CodeId, CtaSk, MChunk, false, true>(
            args, qdata_va, r_total, k_cols, unit, rt, c_cnt, xr_lo, xr_hi, sk_part, half, lane, dyn, lds_acc_ptr, acc_f32, eff_use_slc);

        if constexpr (CtaSk > 1u) {
            hix2_kir::kir_lds_barrier();
            if (sk_part == 0u && tile_valid && col < args.out_stride) {
                const uint32_t op_lo = (m_off == 0u)
                    ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[0])
                    : (hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1]) >> kSecondShift);
                const uint32_t op_hi = (MChunk > 4u && m_off == 0u)
                    ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1])
                    : 0u;
                const float s_row = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va)[col];
                #pragma unroll
                for (uint32_t m = 0u; m < MChunk; ++m) {
                    if (m < c_cnt) {
                        const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                        float tot = 0.0f;
                        #pragma unroll
                        for (uint32_t s = 0u; s < CtaSk; ++s) {
                            tot += lds_acc_ptr[((s * 2u + half) * MChunk + m) * 32u + lane];
                        }
                        fitq_store_elem(args.out_va, static_cast<uint64_t>(op) * args.out_stride + col, args.out_f32, tot * s_row);
                    }
                }
            }
            if (m_off + MChunk < m_cnt) hix2_kir::kir_lds_barrier();
        } else {
            const uint32_t op_lo = (m_off == 0u)
                ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[0])
                : (hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1]) >> kSecondShift);
            const uint32_t op_hi = (MChunk > 4u && m_off == 0u)
                ? hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(grp->out_pid)[1])
                : 0u;
            fitq2_gemv_cta_epilogue<1u, MChunk>(
                acc_f32, desc, args.out_va, args.out_stride, args.out_f32,
                c_cnt, 0u, op_lo, op_hi, tile_valid, col, sk_part, half, lane);
        }

        m_off += MChunk;
    } while (m_off < m_cnt);
}

template <uint32_t LdsKDepth, uint32_t LdsWStride>
__device__ __forceinline__ void fitq2_sdot_4x4_k4(
    const uint32_t (&lds_w)[LdsKDepth][LdsWStride],
    const uint32_t (&s_a)[64][36],
    uint32_t kw0,
    uint32_t m_half_off,
    uint32_t a_m_lane,
    uint32_t c_col4,
    int32_t (&acc)[4][4]) {
    const uint4 av4 = *reinterpret_cast<const uint4*>(&s_a[m_half_off + a_m_lane][kw0]);
    const uint32_t a_words[4] = {av4.x, av4.y, av4.z, av4.w};
    uint4 bv = *reinterpret_cast<const uint4*>(&lds_w[kw0][c_col4]);
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint4 bv_cur = bv;
        if (k + 1u < 4u) {
            bv = *reinterpret_cast<const uint4*>(&lds_w[kw0 + k + 1u][c_col4]);
        }
        const uint32_t a_w = a_words[k];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t av_r = hix2_readfirst_u32(
                static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(a_w), mi)));
            acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv_cur.x), static_cast<int32_t>(av_r), acc[mi][0]);
            acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv_cur.y), static_cast<int32_t>(av_r), acc[mi][1]);
            acc[mi][2] = sdot4_i8(static_cast<int32_t>(bv_cur.z), static_cast<int32_t>(av_r), acc[mi][2]);
            acc[mi][3] = sdot4_i8(static_cast<int32_t>(bv_cur.w), static_cast<int32_t>(av_r), acc[mi][3]);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <uint32_t LdsRows, uint32_t LdsCols>
__device__ __forceinline__ void fitq2_bm64_bn128_unrot128_wave_pass(
    const float (&unrot_lds)[LdsRows][LdsCols],
    const uint32_t (&out_pid_lds)[64],
    uint64_t out_va,
    G_CPTR(uint32_t) osig_ptr,
    uint32_t m_start,
    uint32_t m_hi,
    uint32_t ucol,
    uint32_t row_stride,
    uint32_t eff_f32,
    uint32_t wave,
    uint32_t lane,
    bool uvalid,
    uint32_t usig) {
    for (uint32_t rm = wave; rm < m_hi; rm += 8u) {
        const float4 sv = *reinterpret_cast<const float4*>(&unrot_lds[rm][lane * 4u]);
        float v[4] = {sv.x, sv.y, sv.z, sv.w};
        hix2_fwht_block_wave32_regs(v, lane, 128u);
        if (uvalid) {
            if (osig_ptr != nullptr) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], usig, ucol + i);
            }
            const uint32_t op = out_pid_lds[m_start + rm];
            kir_store_unrot4(out_va, static_cast<uint64_t>(op) * row_stride + ucol, eff_f32, v);
        }
    }
}

template <uint32_t CodeId, bool SplitK, uint32_t BM = 32u, uint32_t BN_OVR = 0u, bool ShareV4Meta = false>
__device__ __forceinline__ void fitq2_gemm_a8_impl(const Hix2FitqGemmA8Args& args) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "fitq2_gemm_a8_impl requires BM in {16, 32, 64}");
    constexpr uint32_t BN = (BN_OVR != 0u) ? BN_OVR : ((BM == 16u) ? 128u : 64u);
    static_assert(BN == 64u || BN == 128u, "fitq2_gemm_a8_impl requires BN in {64, 128}");
    constexpr uint32_t CTA_THREADS = (BM == 64u) ? 256u : 128u;
    const uint32_t split_k = SplitK ? ((args.split_k > 1u) ? args.split_k : 1u) : 1u;
    const uint32_t z = SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u;
    if (SplitK && z >= split_k) return;

    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    uint32_t rt = 0u;
    G_CPTR(Hix2FitqDesc) desc;
    uint32_t code;
    if (!kir_fitq_gemm_setup_cta<BM, BN>(
            args, is_moe, eid, start, count, rt, desc, code,
            [](uint32_t c) { return fitq2_matches_code<CodeId>(c); })) {
        return;
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};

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

#if defined(HIX2_RDNA3)
    if constexpr (BM == 64u && BN == 128u) {
        __shared__ __attribute__((aligned(16))) union {
            struct {
                uint32_t x[64][16];
                uint32_t w[128][16];
            } pipe;
            float unrot[16][132];
        } smem;
        __shared__ uint32_t out_pid_lds[64];
        __shared__ uint32_t src_row_lds[64];
        __shared__ float2 sh_xmeta[64];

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
        hix2_kir::kir_lds_barrier();

        const uint32_t wm = wave >> 2;
        const uint32_t wn = wave & 3u;
        const uint32_t l16 = lane & 15u;
        const uint32_t sw_l16 = l16 & 3u;
        const uint32_t m0_w = wm * 32u + l16;
        const uint32_t m1_w = m0_w + 16u;
        const uint32_t n0_w = wn * 32u + l16;
        const uint32_t n1_w = n0_w + 16u;

        const uint32_t hw = tid >> 4;
        const uint32_t dec_r = tid & 15u;
        const uint32_t dec_half = tid & 16u;
        const uint32_t rtl = hw >> 1;
        const uint32_t ktl0 = hw & 1u;
        const uint32_t w_lds_r = rtl * 16u + dec_r;
        const uint32_t dec_tile_r = rt * 8u + rtl;
        const bool dec_tile_ok = (dec_tile_r < n_rt_16);
        const Fitq2LanePlan dec_plan = (!M::isPlain8)
            ? (fitq2_is_v4_template<CodeId>()
                ? fitq2_make_lane_plan_v4(dec_r, dec_half, dyn)
                : fitq2_make_lane_plan<CodeId>(dec_r, dec_half))
            : Fitq2LanePlan{0u, 0u};

        const uint32_t a_m = tid >> 2;
        const uint32_t a_k = tid & 3u;
        const uint32_t a_sw_off = (a_k ^ (a_m & 3u)) << 2;
        const uint32_t a_sr = (a_m < count) ? src_row_lds[a_m] : 0u;

        const uint32_t p8_rr = tid >> 1;
        const uint32_t p8_kt0 = tid & 1u;
        const uint32_t p8_row = rt * 128u + p8_rr;
        const bool p8_row_ok = (p8_row < desc->r_total);

        const uint32_t my_sr = (tid < count) ? src_row_lds[tid] : 0u;
        const float shift_c = fitq2_is_v4_template<CodeId>() ? dyn.kShiftC : Fitq2CodeMeta<CodeId>::kShiftC;

        float facc00[8] = {};
        float facc01[8] = {};
        float facc10[8] = {};
        float facc11[8] = {};

        for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
            hix2_i32x8 acc[2][2] = {};
            const uint32_t kt_b = kb * 8u;
            const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;

            #pragma unroll 1
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                const uint32_t kt_base = kt_b + kh * 4u;
                if (kt_base >= kt_e) break;
                const uint32_t n_kt = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;

                if (kh > 0u || kb > kb_begin) hix2_kir::kir_lds_barrier();

                if (kh == 0u && tid < 64u) {
                    if (tid < count) {
                        const uint64_t blk_off = static_cast<uint64_t>(my_sr) * k_blk + kb;
                        sh_xmeta[tid] = make_float2(
                            unit * xsc_base[blk_off],
                            shift_c * static_cast<float>(xsum_base[blk_off]));
                    } else {
                        sh_xmeta[tid] = make_float2(0.0f, 0.0f);
                    }
                }

                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (a_m < count && a_k < n_kt) {
                    xv = *reinterpret_cast<G_CPTR(uint4)>(
                        xi_base + static_cast<uint64_t>(a_sr) * k_words + static_cast<uint64_t>(kt_base + a_k) * 4u);
                }

                if constexpr (M::isPlain8) {
                    uint4 wv_arr[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                    #pragma unroll 2
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        const uint32_t kt_loc = pass * 2u + p8_kt0;
                        if (p8_row_ok && kt_loc < n_kt) {
                            wv_arr[pass] = *reinterpret_cast<G_CPTR(uint4)>(
                                qdata_u32 + static_cast<uint64_t>(p8_row) * k_words + static_cast<uint64_t>(kt_base + kt_loc) * 4u);
                        }
                    }
                    *reinterpret_cast<uint4*>(&smem.pipe.x[a_m][a_sw_off]) = xv;
                    #pragma unroll 2
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        const uint32_t kt_loc = pass * 2u + p8_kt0;
                        const uint32_t w_sw_off = (kt_loc ^ (p8_rr & 3u)) << 2;
                        const uint4 wv = wv_arr[pass];
                        *reinterpret_cast<uint4*>(&smem.pipe.w[p8_rr][w_sw_off]) =
                            make_uint4(wv.x ^ 0x80808080u, wv.y ^ 0x80808080u, wv.z ^ 0x80808080u, wv.w ^ 0x80808080u);
                    }
                } else {
                    #pragma unroll 2
                    for (uint32_t pass = 0u; pass < 2u; ++pass) {
                        const uint32_t kt_loc = pass * 2u + ktl0;
                        uint32_t q[4] = {0u, 0u, 0u, 0u};
                        if (dec_tile_ok && kt_loc < n_kt) {
                            if constexpr (fitq2_is_v4_template<CodeId>()) {
                                fitq2_decode_tile_row_v4<CodeId, false, false, true>(
                                    qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc, dec_r, dec_half, dec_plan, dyn, 0u, q);
                            } else {
                                fitq2_decode_tile_row<CodeId, false, false>(
                                    qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc, k_cols, dec_r, dec_half, dec_plan, q);
                            }
                        }
                        const uint32_t w_sw_off = (kt_loc ^ (w_lds_r & 3u)) << 2;
                        *reinterpret_cast<uint4*>(&smem.pipe.w[w_lds_r][w_sw_off]) =
                            make_uint4(q[0], q[1], q[2], q[3]);
                    }
                    *reinterpret_cast<uint4*>(&smem.pipe.x[a_m][a_sw_off]) = xv;
                }

                hix2_kir::kir_lds_barrier();

                {
                    KirSetPrioScope<1> prio_wmma;
                    #pragma nounroll
                    for (uint32_t ks = 0u; ks < n_kt; ++ks) {
                        const uint32_t k_off = (ks ^ sw_l16) << 2;
                        const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.pipe.x[m0_w][k_off]);
                        const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.pipe.x[m1_w][k_off]);
                        const uint4 wv0 = *reinterpret_cast<const uint4*>(&smem.pipe.w[n0_w][k_off]);
                        const uint4 wv1 = *reinterpret_cast<const uint4*>(&smem.pipe.w[n1_w][k_off]);
                        const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                        const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                        const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                        const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                        kir_sched_group<kir_sched_mask::kDsRead, 4, 1>();
                        acc[0][0] = hix2_wmma_i32_s8(a0, b0, acc[0][0]);
                        acc[0][1] = hix2_wmma_i32_s8(a0, b1, acc[0][1]);
                        acc[1][0] = hix2_wmma_i32_s8(a1, b0, acc[1][0]);
                        acc[1][1] = hix2_wmma_i32_s8(a1, b1, acc[1][1]);
                        kir_sched_group<kir_mma_sched_mask(), 4, 1>();
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row_off_l = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                const float2 xm0 = sh_xmeta[wm * 32u + row_off_l];
                const float2 xm1 = sh_xmeta[wm * 32u + 16u + row_off_l];
                facc00[i] += (static_cast<float>(acc[0][0][i]) + xm0.y) * xm0.x;
                facc01[i] += (static_cast<float>(acc[0][1][i]) + xm0.y) * xm0.x;
                facc10[i] += (static_cast<float>(acc[1][0][i]) + xm1.y) * xm1.x;
                facc11[i] += (static_cast<float>(acc[1][1][i]) + xm1.y) * xm1.x;
            }
        }

        G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
        const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * args.pairs * desc->r_total) : 0ull;
        const uint32_t row_stride = SplitK ? desc->r_total : args.out_stride;
        const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
        const uint32_t max_col = SplitK
            ? desc->r_total
            : ((args.out_stride < desc->r_total) ? args.out_stride : desc->r_total);

        const uint32_t wmma_col_l = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
        uint32_t col_sub[2];
        bool store_sub[2];
        float es_sub[2];
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            col_sub[sub] = rt * 128u + (wn * 2u + sub) * 16u + wmma_col_l;
            store_sub[sub] = (col_sub[sub] < max_col);
            es_sub[sub] = (!SplitK && store_sub[sub]) ? eff_sc_ptr[col_sub[sub]] : 1.0f;
        }
        if constexpr (!SplitK) {
            if (((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u) &&
                desc->rot_out == 128u && (desc->r_total & 127u) == 0u && (args.out_stride & 3u) == 0u) {
                __builtin_amdgcn_sched_barrier(0);
                hix2_kir::kir_lds_barrier();
                G_CPTR(uint32_t) osig_ptr = (desc->out_signs_va != 0ull)
                    ? reinterpret_cast<G_CPTR(uint32_t)>(desc->out_signs_va)
                    : nullptr;
                const uint32_t ucol = rt * 128u + lane * 4u;
                const bool uvalid = (ucol + 3u < max_col);
                const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
                const uint32_t uc0 = (wn * 2u + 0u) * 16u + wmma_col_l;
                const uint32_t uc1 = (wn * 2u + 1u) * 16u + wmma_col_l;
                #pragma unroll 1
                for (uint32_t qm = 0u; qm < 4u; ++qm) {
                    const uint32_t m_start = qm * 16u;
                    if (m_start >= count) break;
                    const uint32_t m_hi = ((count - m_start) < 16u) ? (count - m_start) : 16u;
                    if (wm == (qm >> 1)) {
                        if ((qm & 1u) == 0u) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const uint32_t m_loc = wm * 32u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                                if (m_loc < count) {
                                    const uint32_t rm = m_loc - m_start;
                                    smem.unrot[rm][uc0] = store_sub[0] ? (facc00[i] * es_sub[0]) : 0.0f;
                                    smem.unrot[rm][uc1] = store_sub[1] ? (facc01[i] * es_sub[1]) : 0.0f;
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const uint32_t m_loc = wm * 32u + 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                                if (m_loc < count) {
                                    const uint32_t rm = m_loc - m_start;
                                    smem.unrot[rm][uc0] = store_sub[0] ? (facc10[i] * es_sub[0]) : 0.0f;
                                    smem.unrot[rm][uc1] = store_sub[1] ? (facc11[i] * es_sub[1]) : 0.0f;
                                }
                            }
                        }
                    }
                    hix2_kir::kir_lds_barrier();
                    fitq2_bm64_bn128_unrot128_wave_pass(
                        smem.unrot, out_pid_lds, args.out_va, osig_ptr,
                        m_start, m_hi, ucol, row_stride, eff_f32, wave, lane, uvalid, usig);
                    if (m_start + 16u < count) hix2_kir::kir_lds_barrier();
                }
                return;
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row_l = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const uint32_t m_loc0 = wm * 32u + row_l;
            if (m_loc0 < count) {
                const uint64_t row_off0 = plane_off + static_cast<uint64_t>(out_pid_lds[m_loc0]) * row_stride;
                if (store_sub[0]) fitq_store_elem(args.out_va, row_off0 + col_sub[0], eff_f32, facc00[i] * es_sub[0]);
                if (store_sub[1]) fitq_store_elem(args.out_va, row_off0 + col_sub[1], eff_f32, facc01[i] * es_sub[1]);
            }
            const uint32_t m_loc1 = m_loc0 + 16u;
            if (m_loc1 < count) {
                const uint64_t row_off1 = plane_off + static_cast<uint64_t>(out_pid_lds[m_loc1]) * row_stride;
                if (store_sub[0]) fitq_store_elem(args.out_va, row_off1 + col_sub[0], eff_f32, facc10[i] * es_sub[0]);
                if (store_sub[1]) fitq_store_elem(args.out_va, row_off1 + col_sub[1], eff_f32, facc11[i] * es_sub[1]);
            }
        }
        return;
    }
#else
    if constexpr (BM == 64u) {
        constexpr uint32_t kColsPerLane = (BN == 128u) ? 4u : 2u;
        __shared__ uint32_t out_pid_lds[64];
        __shared__ uint32_t src_row_lds[64];
        __shared__ float sh_xsc[64];
        __shared__ int32_t sh_xsum[64];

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
        hix2_kir::kir_lds_barrier();

        const uint32_t x_tm = tid >> 2;
        const uint32_t x_kw4 = (tid & 3u) * 4u;

        const uint32_t hw = tid >> 4;
        const uint32_t dec_r = tid & 15u;
        const uint32_t dec_half = tid & 16u;
        const uint32_t hw_tile_loc = hw & 3u;
        const uint32_t kt_loc_thr = hw >> 2;
        const uint32_t dec_kw0 = kt_loc_thr * 4u;

        const uint32_t p8_rr0 = tid >> 2;
        const uint32_t p8_kw4 = (tid & 3u) * 4u;

        float facc[8][kColsPerLane] = {};
        const uint32_t m_base_wave = wave * 8u;
        const uint32_t c_col_base = lane * kColsPerLane;

        __shared__ __attribute__((aligned(16))) union {
            struct {
                uint32_t s_a[(BN == 128u) ? 64u : 1u][(BN == 128u) ? 36u : 1u];
                uint32_t lds_w[(BN == 128u) ? 32u : 1u][(BN == 128u) ? 128u : 1u];
            } pipe;
            float unrot[(BN == 128u) ? 32u : 1u][(BN == 128u) ? 132u : 1u];
        } smem_bn128;

        if constexpr (BN == 128u) {
            const Fitq2LanePlan dec_plan = (!M::isPlain8)
                ? (fitq2_is_v4_template<CodeId>()
                    ? fitq2_make_lane_plan_v4(dec_r, dec_half, dyn)
                    : fitq2_make_lane_plan<CodeId>(dec_r, dec_half))
                : Fitq2LanePlan{0u, 0u};
            const uint32_t my_sr = (tid < count) ? src_row_lds[tid] : 0u;
            const uint32_t a_m_lane4 = m_base_wave + (lane & 3u);

            // Keep s_a[64][36] in LDS (immune to K$ thrashing under scattered x_src_div=8 MoE),
            // and hoist compile-time FQ3/FQ4 V4-low tile preload + branchless decode outside kb.
            auto run_kb_loop = [&](auto spec_tag) __attribute__((always_inline)) {
                constexpr uint32_t SpecCode = decltype(spec_tag)::value;
                constexpr bool IsSpec = !SplitK && kTargetArch.has_dot4_i8 &&
                    (SpecCode == HIX2_FITQ_CODE_FQ3 || SpecCode == HIX2_FITQ_CODE_FQ4) &&
                    (CodeId == kFitq2V4LoId || CodeId == SpecCode);
                constexpr uint32_t SpecW = (SpecCode == HIX2_FITQ_CODE_FQ4) ? 32u : 24u;
                constexpr float SpecShiftC = (SpecCode == HIX2_FITQ_CODE_FQ4)
                    ? (-7296.0f / 256.0f)
                    : (-4864.0f / 256.0f);
                const float eff_shift_c = IsSpec ? SpecShiftC : dyn.kShiftC;
                const uint32_t W_d = IsSpec ? SpecW : dyn.w();
                const Fitq2LanePlan plan_eff = IsSpec
                    ? fitq2_make_lane_plan<IsSpec ? SpecCode : HIX2_FITQ_CODE_FQ3>(dec_r, dec_half)
                    : dec_plan;

                auto issue_kb_v4lo = [&](uint32_t kb_i, uint4& ox0, uint4& ox1,
                                         Fitq2LoWords& ow00, Fitq2LoWords& ow01,
                                         Fitq2LoWords& ow10, Fitq2LoWords& ow11) __attribute__((always_inline)) {
                    const uint32_t ktb = kb_i * 8u;
                    const uint32_t kte = ((ktb + 8u) < k_tiles) ? (ktb + 8u) : k_tiles;
                    const uint32_t nkw = (kte - ktb) * 4u;
                    const uint32_t t0 = rt * 8u + hw_tile_loc;
                    const uint32_t t1 = t0 + 4u;
                    const uint32_t kt0 = ktb + kt_loc_thr;
                    const uint32_t kt1 = kt0 + 4u;
                    const bool okt0 = (kt0 < kte);
                    const bool okt1 = (kt1 < kte);
                    const bool r0_ok = (t0 < n_rt_16);
                    const bool r1_ok = (t1 < n_rt_16);
                    G_CPTR(uint32_t) p00 = qdata_u32 + (static_cast<uint64_t>(kt0) * n_rt_16 + t0) * W_d;
                    G_CPTR(uint32_t) p01 = p00 + 4u * W_d;
                    G_CPTR(uint32_t) p10 = p00 + static_cast<uint64_t>(4u * n_rt_16) * W_d;
                    G_CPTR(uint32_t) p11 = p10 + 4u * W_d;
                    const uint32_t x_sr = (x_tm < count) ? src_row_lds[x_tm] : 0u;
                    G_CPTR(uint32_t) x_row_p = xi_base + static_cast<uint64_t>(x_sr) * k_words +
                        static_cast<uint64_t>(ktb) * 4u + x_kw4;
                    ox0 = make_uint4(0u, 0u, 0u, 0u);
                    ox1 = make_uint4(0u, 0u, 0u, 0u);
                    if (x_tm < count) {
                        if (x_kw4 < nkw) ox0 = *reinterpret_cast<G_CPTR(uint4)>(x_row_p);
                        if (16u + x_kw4 < nkw) ox1 = *reinterpret_cast<G_CPTR(uint4)>(x_row_p + 16u);
                    }
                    ow00 = {}; ow01 = {}; ow10 = {}; ow11 = {};
                    if (okt0 && r0_ok) ow00 = fitq2_next_lo<SpecCode>(p00, dec_r, dyn);
                    if (okt0 && r1_ok) ow01 = fitq2_next_lo<SpecCode>(p01, dec_r, dyn);
                    if (okt1 && r0_ok) ow10 = fitq2_next_lo<SpecCode>(p10, dec_r, dyn);
                    if (okt1 && r1_ok) ow11 = fitq2_next_lo<SpecCode>(p11, dec_r, dyn);
                };

                auto stage_kb_v4lo = [&](uint32_t kb_i, const uint4& xv0, const uint4& xv1,
                                         const Fitq2LoWords& w00, const Fitq2LoWords& w01,
                                         const Fitq2LoWords& w10, const Fitq2LoWords& w11) __attribute__((always_inline)) {
                    const uint32_t ktb = kb_i * 8u;
                    const uint32_t kte = ((ktb + 8u) < k_tiles) ? (ktb + 8u) : k_tiles;
                    const uint32_t t0 = rt * 8u + hw_tile_loc;
                    const uint32_t t1 = t0 + 4u;
                    const uint32_t kt0 = ktb + kt_loc_thr;
                    const uint32_t kt1 = kt0 + 4u;
                    const bool okt0 = (kt0 < kte);
                    const bool okt1 = (kt1 < kte);
                    const bool r0_ok = (t0 < n_rt_16);
                    const bool r1_ok = (t1 < n_rt_16);
                    *reinterpret_cast<uint4*>(&smem_bn128.pipe.s_a[x_tm][x_kw4]) = xv0;
                    if (ktb + 4u < kte) {
                        *reinterpret_cast<uint4*>(&smem_bn128.pipe.s_a[x_tm][16u + x_kw4]) = xv1;
                    }
                    const uint32_t c0 = hw_tile_loc * 16u + dec_r;
                    const uint32_t c1 = (4u + hw_tile_loc) * 16u + dec_r;
                    uint32_t q[4] = {0u, 0u, 0u, 0u};
                    if constexpr (IsSpec) {
                        if (okt0 && r0_ok) fitq2_decode_v4_lo_a16_preloaded<SpecCode>(w00.coarse0, w00.fine, dec_r, dec_half, plan_eff, q);
                    } else if constexpr (CodeId == kFitq2V4LoId) {
                        if (okt0 && r0_ok) fitq2_decode_tile_row_v4<CodeId, false, false, true, true>(qdata_u32, t0, n_rt_16, kt0, dec_r, dec_half, plan_eff, dyn, 0u, q, w00);
                    }
                    smem_bn128.pipe.lds_w[dec_kw0 + 0u][c0] = q[0];
                    smem_bn128.pipe.lds_w[dec_kw0 + 1u][c0] = q[1];
                    smem_bn128.pipe.lds_w[dec_kw0 + 2u][c0] = q[2];
                    smem_bn128.pipe.lds_w[dec_kw0 + 3u][c0] = q[3];
                    q[0] = q[1] = q[2] = q[3] = 0u;
                    if constexpr (IsSpec) {
                        if (okt0 && r1_ok) fitq2_decode_v4_lo_a16_preloaded<SpecCode>(w01.coarse0, w01.fine, dec_r, dec_half, plan_eff, q);
                    } else if constexpr (CodeId == kFitq2V4LoId) {
                        if (okt0 && r1_ok) fitq2_decode_tile_row_v4<CodeId, false, false, true, true>(qdata_u32, t1, n_rt_16, kt0, dec_r, dec_half, plan_eff, dyn, 0u, q, w01);
                    }
                    smem_bn128.pipe.lds_w[dec_kw0 + 0u][c1] = q[0];
                    smem_bn128.pipe.lds_w[dec_kw0 + 1u][c1] = q[1];
                    smem_bn128.pipe.lds_w[dec_kw0 + 2u][c1] = q[2];
                    smem_bn128.pipe.lds_w[dec_kw0 + 3u][c1] = q[3];
                    if (ktb + 4u < kte) {
                        q[0] = q[1] = q[2] = q[3] = 0u;
                        if constexpr (IsSpec) {
                            if (okt1 && r0_ok) fitq2_decode_v4_lo_a16_preloaded<SpecCode>(w10.coarse0, w10.fine, dec_r, dec_half, plan_eff, q);
                        } else if constexpr (CodeId == kFitq2V4LoId) {
                            if (okt1 && r0_ok) fitq2_decode_tile_row_v4<CodeId, false, false, true, true>(qdata_u32, t0, n_rt_16, kt1, dec_r, dec_half, plan_eff, dyn, 0u, q, w10);
                        }
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 0u][c0] = q[0];
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 1u][c0] = q[1];
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 2u][c0] = q[2];
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 3u][c0] = q[3];
                        q[0] = q[1] = q[2] = q[3] = 0u;
                        if constexpr (IsSpec) {
                            if (okt1 && r1_ok) fitq2_decode_v4_lo_a16_preloaded<SpecCode>(w11.coarse0, w11.fine, dec_r, dec_half, plan_eff, q);
                        } else if constexpr (CodeId == kFitq2V4LoId) {
                            if (okt1 && r1_ok) fitq2_decode_tile_row_v4<CodeId, false, false, true, true>(qdata_u32, t1, n_rt_16, kt1, dec_r, dec_half, plan_eff, dyn, 0u, q, w11);
                        }
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 0u][c1] = q[0];
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 1u][c1] = q[1];
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 2u][c1] = q[2];
                        smem_bn128.pipe.lds_w[16u + dec_kw0 + 3u][c1] = q[3];
                    }
                };

                auto issue_kb_p8 = [&](uint32_t kb_i, uint4& ox0, uint4& ox1,
                                       uint4& ow00, uint4& ow01, uint4& ow10, uint4& ow11) __attribute__((always_inline)) {
                    const uint32_t ktb = kb_i * 8u;
                    const uint32_t kte = ((ktb + 8u) < k_tiles) ? (ktb + 8u) : k_tiles;
                    const uint32_t nkw = (kte - ktb) * 4u;
                    const uint32_t x_sr = (x_tm < count) ? src_row_lds[x_tm] : 0u;
                    G_CPTR(uint32_t) x_row_p = xi_base + static_cast<uint64_t>(x_sr) * k_words +
                        static_cast<uint64_t>(ktb) * 4u + x_kw4;
                    ox0 = make_uint4(0u, 0u, 0u, 0u);
                    ox1 = make_uint4(0u, 0u, 0u, 0u);
                    if (x_tm < count) {
                        if (x_kw4 < nkw) ox0 = *reinterpret_cast<G_CPTR(uint4)>(x_row_p);
                        if (16u + x_kw4 < nkw) ox1 = *reinterpret_cast<G_CPTR(uint4)>(x_row_p + 16u);
                    }
                    const uint32_t r0 = rt * 128u + p8_rr0;
                    const uint32_t r1 = r0 + 64u;
                    const bool ok0 = (r0 < desc->r_total);
                    const bool ok1 = (r1 < desc->r_total);
                    G_CPTR(uint32_t) wp0 = qdata_u32 + static_cast<uint64_t>(r0) * k_words + static_cast<uint64_t>(ktb) * 4u + p8_kw4;
                    G_CPTR(uint32_t) wp1 = qdata_u32 + static_cast<uint64_t>(r1) * k_words + static_cast<uint64_t>(ktb) * 4u + p8_kw4;
                    ow00 = make_uint4(0u, 0u, 0u, 0u); ow01 = make_uint4(0u, 0u, 0u, 0u);
                    ow10 = make_uint4(0u, 0u, 0u, 0u); ow11 = make_uint4(0u, 0u, 0u, 0u);
                    if (p8_kw4 < nkw) {
                        if (ok0) ow00 = *reinterpret_cast<G_CPTR(uint4)>(wp0);
                        if (ok1) ow01 = *reinterpret_cast<G_CPTR(uint4)>(wp1);
                    }
                    if (16u + p8_kw4 < nkw) {
                        if (ok0) ow10 = *reinterpret_cast<G_CPTR(uint4)>(wp0 + 16u);
                        if (ok1) ow11 = *reinterpret_cast<G_CPTR(uint4)>(wp1 + 16u);
                    }
                };

                auto stage_kb_p8 = [&](uint32_t kb_i, const uint4& xv0, const uint4& xv1,
                                       const uint4& w00, const uint4& w01, const uint4& w10, const uint4& w11) __attribute__((always_inline)) {
                    const uint32_t ktb = kb_i * 8u;
                    const uint32_t kte = ((ktb + 8u) < k_tiles) ? (ktb + 8u) : k_tiles;
                    *reinterpret_cast<uint4*>(&smem_bn128.pipe.s_a[x_tm][x_kw4]) = xv0;
                    smem_bn128.pipe.lds_w[p8_kw4 + 0u][p8_rr0] = w00.x ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 1u][p8_rr0] = w00.y ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 2u][p8_rr0] = w00.z ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 3u][p8_rr0] = w00.w ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 0u][p8_rr0 + 64u] = w01.x ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 1u][p8_rr0 + 64u] = w01.y ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 2u][p8_rr0 + 64u] = w01.z ^ 0x80808080u;
                    smem_bn128.pipe.lds_w[p8_kw4 + 3u][p8_rr0 + 64u] = w01.w ^ 0x80808080u;
                    if (ktb + 4u < kte) {
                        *reinterpret_cast<uint4*>(&smem_bn128.pipe.s_a[x_tm][16u + x_kw4]) = xv1;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 0u][p8_rr0] = w10.x ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 1u][p8_rr0] = w10.y ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 2u][p8_rr0] = w10.z ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 3u][p8_rr0] = w10.w ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 0u][p8_rr0 + 64u] = w11.x ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 1u][p8_rr0 + 64u] = w11.y ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 2u][p8_rr0 + 64u] = w11.z ^ 0x80808080u;
                        smem_bn128.pipe.lds_w[16u + p8_kw4 + 3u][p8_rr0 + 64u] = w11.w ^ 0x80808080u;
                    }
                };

                constexpr bool UseSwPipe = !SplitK && kTargetArch.has_dot4_i8 && (CodeId == kFitq2V4LoId || IsSpec || M::isPlain8);
                uint4 pf_x0 = make_uint4(0u, 0u, 0u, 0u), pf_x1 = make_uint4(0u, 0u, 0u, 0u);
                Fitq2LoWords pf_w00 = {}, pf_w01 = {}, pf_w10 = {}, pf_w11 = {};
                uint4 pf_pw00 = make_uint4(0u, 0u, 0u, 0u), pf_pw01 = make_uint4(0u, 0u, 0u, 0u);
                uint4 pf_pw10 = make_uint4(0u, 0u, 0u, 0u), pf_pw11 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (UseSwPipe) {
                    if (kb_begin < kb_end) {
                        if constexpr (M::isPlain8) issue_kb_p8(kb_begin, pf_x0, pf_x1, pf_pw00, pf_pw01, pf_pw10, pf_pw11);
                        else issue_kb_v4lo(kb_begin, pf_x0, pf_x1, pf_w00, pf_w01, pf_w10, pf_w11);
                    }
                }

                for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
                    if (tid < 64u) {
                        if (tid < count) {
                            const uint64_t blk_off = static_cast<uint64_t>(my_sr) * k_blk + kb;
                            sh_xsc[tid] = xsc_base[blk_off];
                            sh_xsum[tid] = xsum_base[blk_off];
                        } else {
                            sh_xsc[tid] = 0.0f;
                            sh_xsum[tid] = 0;
                        }
                    }
                    const uint32_t kt_b = kb * 8u;
                    const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
                    const uint32_t n_kw_kb = (kt_e - kt_b) * 4u;

                    {
                        if constexpr (UseSwPipe) {
                            if constexpr (M::isPlain8) stage_kb_p8(kb, pf_x0, pf_x1, pf_pw00, pf_pw01, pf_pw10, pf_pw11);
                            else stage_kb_v4lo(kb, pf_x0, pf_x1, pf_w00, pf_w01, pf_w10, pf_w11);
                        } else if constexpr (CodeId == kFitq2V4LoId || IsSpec) {
                            uint4 x0, x1; Fitq2LoWords w00, w01, w10, w11;
                            issue_kb_v4lo(kb, x0, x1, w00, w01, w10, w11);
                            stage_kb_v4lo(kb, x0, x1, w00, w01, w10, w11);
                        } else
                        #pragma unroll 1
                        for (uint32_t kh = 0u; kh < 2u; ++kh) {
                            const uint32_t kt_base = kt_b + kh * 4u;
                            if (kt_base >= kt_e) break;
                            const uint32_t n_kt_kh = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;
                            const uint32_t n_kw_kh = n_kt_kh * 4u;
                            const uint32_t kw_off = kh * 16u;

                            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                            if (x_tm < count && x_kw4 < n_kw_kh) {
                                const uint32_t x_sr = src_row_lds[x_tm];
                                xv = *reinterpret_cast<G_CPTR(uint4)>(
                                    xi_base + static_cast<uint64_t>(x_sr) * k_words +
                                    static_cast<uint64_t>(kt_base) * 4u + x_kw4);
                            }
                            *reinterpret_cast<uint4*>(&smem_bn128.pipe.s_a[x_tm][kw_off + x_kw4]) = xv;

                            if constexpr (M::isPlain8) {
                                #pragma unroll
                                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                                    const uint32_t p8_rr = pass * 64u + p8_rr0;
                                    const uint32_t p8_row = rt * 128u + p8_rr;
                                    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                                    if (p8_row < desc->r_total && p8_kw4 < n_kw_kh) {
                                        wv = *reinterpret_cast<G_CPTR(uint4)>(
                                            qdata_u32 + static_cast<uint64_t>(p8_row) * k_words +
                                            static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                                    }
                                    smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 0u][p8_rr] = wv.x ^ 0x80808080u;
                                    smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 1u][p8_rr] = wv.y ^ 0x80808080u;
                                    smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 2u][p8_rr] = wv.z ^ 0x80808080u;
                                    smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 3u][p8_rr] = wv.w ^ 0x80808080u;
                                }
                            } else {
                                #pragma unroll
                                for (uint32_t pass = 0u; pass < 2u; ++pass) {
                                    const uint32_t tile_loc = pass * 4u + hw_tile_loc;
                                    const uint32_t dec_tile_r = rt * 8u + tile_loc;
                                    const uint32_t dec_col_lds = tile_loc * 16u + dec_r;
                                    uint32_t q[4] = {0u, 0u, 0u, 0u};
                                    if (dec_tile_r < n_rt_16 && kt_loc_thr < n_kt_kh) {
                                        if constexpr (fitq2_is_v4_template<CodeId>()) {
                                            fitq2_decode_tile_row_v4<CodeId, false, false, true>(
                                                qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc_thr, dec_r, dec_half, plan_eff, dyn, 0u, q);
                                        } else {
                                            fitq2_decode_tile_row<CodeId, false, false>(
                                                qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc_thr, k_cols, dec_r, dec_half, plan_eff, q);
                                        }
                                    }
                                    smem_bn128.pipe.lds_w[kw_off + dec_kw0 + 0u][dec_col_lds] = q[0];
                                    smem_bn128.pipe.lds_w[kw_off + dec_kw0 + 1u][dec_col_lds] = q[1];
                                    smem_bn128.pipe.lds_w[kw_off + dec_kw0 + 2u][dec_col_lds] = q[2];
                                    smem_bn128.pipe.lds_w[kw_off + dec_kw0 + 3u][dec_col_lds] = q[3];
                                }
                            }
                        }
                        hix2_kir::kir_lds_barrier();
                    }

                    // Issue kb+1 global loads BEFORE sdot4 so HBM/L2 latency overlaps 160 dot4 + 30 ds_read.
                    if constexpr (UseSwPipe) {
                        if (kb + 1u < kb_end) {
                            if constexpr (M::isPlain8) issue_kb_p8(kb + 1u, pf_x0, pf_x1, pf_pw00, pf_pw01, pf_pw10, pf_pw11);
                            else issue_kb_v4lo(kb + 1u, pf_x0, pf_x1, pf_w00, pf_w01, pf_w10, pf_w11);
                        }
                    }

                    auto run_sdot_half = [&](auto mi_half_tag) __attribute__((always_inline)) {
                        constexpr uint32_t MI_H = decltype(mi_half_tag)::value;
                        constexpr uint32_t m_half_off = MI_H * 4u;
                        if (m_base_wave + m_half_off >= count) return;
                        int32_t acc[4][4] = {};
                        if (n_kw_kb == 32u) {
                            #pragma unroll 1
                            for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
                                fitq2_sdot_4x4_k4(
                                    smem_bn128.pipe.lds_w, smem_bn128.pipe.s_a,
                                    k4 * 4u, m_half_off, a_m_lane4, c_col_base, acc);
                            }
                        } else {
                            #pragma unroll 1
                            for (uint32_t kw = 0u; kw < n_kw_kb; ++kw) {
                                const uint32_t a_w = smem_bn128.pipe.s_a[m_half_off + a_m_lane4][kw];
                                const uint4 bv = *reinterpret_cast<const uint4*>(&smem_bn128.pipe.lds_w[kw][c_col_base]);
                                #pragma unroll
                                for (int mi = 0; mi < 4; ++mi) {
                                    const uint32_t av_r = hix2_readfirst_u32(
                                        static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(a_w), mi)));
                                    acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_r), acc[mi][0]);
                                    acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_r), acc[mi][1]);
                                    acc[mi][2] = sdot4_i8(static_cast<int32_t>(bv.z), static_cast<int32_t>(av_r), acc[mi][2]);
                                    acc[mi][3] = sdot4_i8(static_cast<int32_t>(bv.w), static_cast<int32_t>(av_r), acc[mi][3]);
                                }
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 4u; ++mi) {
                            const uint32_t m_loc = m_base_wave + m_half_off + mi;
                            const float xsc = sh_xsc[m_loc];
                            const int32_t xsm = sh_xsum[m_loc];
                            #pragma unroll
                            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                                facc[m_half_off + mi][ci] += fitq2_blk_contrib<CodeId>(acc[mi][ci], unit, xsc, xsm, eff_shift_c);
                            }
                        }
                    };
                    struct MiTag0 { enum : uint32_t { value = 0u }; };
                    struct MiTag1 { enum : uint32_t { value = 1u }; };
                    run_sdot_half(MiTag0{});
                    __builtin_amdgcn_sched_barrier(0);
                    run_sdot_half(MiTag1{});
                    if (kb + 1u < kb_end) hix2_kir::kir_lds_barrier();
                }
            };
            if constexpr (CodeId == kFitq2V4LoId && !SplitK && kTargetArch.has_dot4_i8) {
                struct SpecFq3 { enum : uint32_t { value = HIX2_FITQ_CODE_FQ3 }; };
                struct SpecFq4 { enum : uint32_t { value = HIX2_FITQ_CODE_FQ4 }; };
                struct SpecGen { enum : uint32_t { value = kFitq2V4LoId }; };
                if (code == HIX2_FITQ_CODE_FQ3) {
                    run_kb_loop(SpecFq3{});
                } else if (code == HIX2_FITQ_CODE_FQ4) {
                    run_kb_loop(SpecFq4{});
                } else {
                    run_kb_loop(SpecGen{});
                }
            } else {
                struct SpecNone { enum : uint32_t { value = CodeId }; };
                run_kb_loop(SpecNone{});
            }
        } else {
            const uint32_t a_m_lane = m_base_wave + (lane & 7u);
            __shared__ __attribute__((aligned(16))) uint32_t s_a[2][16][64];
            __shared__ __attribute__((aligned(16))) uint32_t lds_w[2][16][68];

            auto stage_stage = [&](uint32_t st, uint32_t kt_base, uint32_t kb_kt_end) __attribute__((always_inline)) {
                const uint32_t n_kt = ((kb_kt_end - kt_base) < 4u) ? (kb_kt_end - kt_base) : 4u;
                const uint32_t n_kw = n_kt * 4u;

                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (x_tm < count && x_kw4 < n_kw) {
                    const uint32_t x_sr = src_row_lds[x_tm];
                    xv = *reinterpret_cast<G_CPTR(uint4)>(
                        xi_base + static_cast<uint64_t>(x_sr) * k_words + static_cast<uint64_t>(kt_base) * 4u + x_kw4);
                }
                s_a[st][x_kw4 + 0u][x_tm] = xv.x;
                s_a[st][x_kw4 + 1u][x_tm] = xv.y;
                s_a[st][x_kw4 + 2u][x_tm] = xv.z;
                s_a[st][x_kw4 + 3u][x_tm] = xv.w;

                if constexpr (M::isPlain8) {
                    const uint32_t p8_row = rt * 64u + p8_rr0;
                    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                    if (p8_row < desc->r_total && p8_kw4 < n_kw) {
                        wv = *reinterpret_cast<G_CPTR(uint4)>(
                            qdata_u32 + static_cast<uint64_t>(p8_row) * k_words + static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                    }
                    lds_w[st][p8_kw4 + 0u][p8_rr0] = wv.x ^ 0x80808080u;
                    lds_w[st][p8_kw4 + 1u][p8_rr0] = wv.y ^ 0x80808080u;
                    lds_w[st][p8_kw4 + 2u][p8_rr0] = wv.z ^ 0x80808080u;
                    lds_w[st][p8_kw4 + 3u][p8_rr0] = wv.w ^ 0x80808080u;
                } else {
                    const uint32_t dec_tile_r = rt * 4u + hw_tile_loc;
                    const uint32_t dec_col_lds = hw_tile_loc * 16u + dec_r;
                    uint32_t q[4] = {0u, 0u, 0u, 0u};
                    if (dec_tile_r < n_rt_16 && kt_loc_thr < n_kt) {
                        const Fitq2LanePlan dec_plan = fitq2_is_v4_template<CodeId>()
                            ? fitq2_make_lane_plan_v4(dec_r, dec_half, dyn)
                            : fitq2_make_lane_plan<CodeId>(dec_r, dec_half);
                        if constexpr (fitq2_is_v4_template<CodeId>()) {
                            fitq2_decode_tile_row_v4<CodeId, false, false, true>(
                                qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc_thr, dec_r, dec_half, dec_plan, dyn, 0u, q);
                        } else {
                            fitq2_decode_tile_row<CodeId, false, false>(
                                qdata_u32, dec_tile_r, n_rt_16, kt_base + kt_loc_thr, k_cols, dec_r, dec_half, dec_plan, q);
                        }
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
                    hix2_kir::kir_lds_barrier();
                }
                #pragma unroll 1
                for (uint32_t kt0 = kt_b; kt0 < kt_e; kt0 += 4u) {
                    const uint32_t n_kt_step = ((kt_e - kt0) < 4u) ? (kt_e - kt0) : 4u;
                    const uint32_t n_kw_step = n_kt_step * 4u;
                    const uint32_t next_kt0 = kt0 + 4u;
                    const uint32_t next_st = st ^ 1u;
                    if (next_kt0 < kt_e) {
                        stage_stage(next_st, next_kt0, kt_e);
                        __builtin_amdgcn_sched_barrier(0);
                    }

                    if (n_kw_step == 16u) {
                        #pragma unroll
                        for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                            kir_sdot_8x2_k4(lds_w[st], s_a[st], k4 * 4u, a_m_lane, c_col_base, acc);
                        }
                    } else {
                        for (uint32_t kw = 0u; kw < n_kw_step; ++kw) {
                            const uint32_t a_w = s_a[st][kw][a_m_lane];
                            const uint2 bv = *reinterpret_cast<const uint2*>(&lds_w[st][kw][c_col_base]);
                            #pragma unroll
                            for (int mi = 0; mi < 8; ++mi) {
                                const uint32_t av_r = hix2_readfirst_u32(
                                    static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(a_w), mi)));
                                acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_r), acc[mi][0]);
                                acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_r), acc[mi][1]);
                            }
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                    if (next_kt0 < kt_e) {
                        hix2_kir::kir_lds_barrier();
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
                        #pragma unroll
                        for (uint32_t ci = 0u; ci < 2u; ++ci) {
                            facc[mi][ci] += fitq2_blk_contrib<CodeId>(acc[mi][ci], unit, xsc, xsm, dyn.kShiftC);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                if ((kt_e - kt_b) <= 4u && (kb + 1u < kb_end)) hix2_kir::kir_lds_barrier();
            }
        }

        G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
        const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * args.pairs * desc->r_total) : 0ull;
        const uint32_t row_stride = SplitK ? desc->r_total : args.out_stride;
        const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
        const uint32_t max_col = SplitK
            ? desc->r_total
            : ((args.out_stride < desc->r_total) ? args.out_stride : desc->r_total);

        const uint32_t col_base = rt * BN + lane * kColsPerLane;
        float es_c[kColsPerLane];
        bool store_c[kColsPerLane];
        #pragma unroll
        for (uint32_t ci = 0u; ci < kColsPerLane; ++ci) {
            const uint32_t col = col_base + ci;
            store_c[ci] = (col < max_col);
            es_c[ci] = (!SplitK && store_c[ci]) ? eff_sc_ptr[col] : 1.0f;
        }
        if constexpr (!SplitK && BN == 128u) {
            if (((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u) &&
                desc->rot_out == 128u && (desc->r_total & 127u) == 0u && (args.out_stride & 3u) == 0u) {
                __builtin_amdgcn_sched_barrier(0);
                hix2_kir::kir_lds_barrier();
                G_CPTR(uint32_t) osig_ptr = (desc->out_signs_va != 0ull)
                    ? reinterpret_cast<G_CPTR(uint32_t)>(desc->out_signs_va)
                    : nullptr;
                const uint32_t ucol = col_base;
                const bool uvalid = (ucol + 3u < max_col);
                const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
                #pragma unroll 1
                for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
                    const uint32_t m_start = half_m * 32u;
                    if (m_start >= count) break;
                    const uint32_t m_hi = ((count - m_start) < 32u) ? (count - m_start) : 32u;
                    if ((wave >> 2) == half_m) {
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                            const uint32_t m_loc = m_base_wave + mi;
                            if (m_loc < count) {
                                const uint32_t rm = m_loc - m_start;
                                float4 sv;
                                sv.x = store_c[0] ? (facc[mi][0] * es_c[0]) : 0.0f;
                                sv.y = store_c[1] ? (facc[mi][1] * es_c[1]) : 0.0f;
                                sv.z = store_c[2] ? (facc[mi][2] * es_c[2]) : 0.0f;
                                sv.w = store_c[3] ? (facc[mi][3] * es_c[3]) : 0.0f;
                                *reinterpret_cast<float4*>(&smem_bn128.unrot[rm][lane * 4u]) = sv;
                            }
                        }
                    }
                    hix2_kir::kir_lds_barrier();
                    fitq2_bm64_bn128_unrot128_wave_pass(
                        smem_bn128.unrot, out_pid_lds, args.out_va, osig_ptr,
                        m_start, m_hi, ucol, row_stride, eff_f32, wave, lane, uvalid, usig);
                    if (half_m == 0u && count > 32u) hix2_kir::kir_lds_barrier();
                }
                return;
            }
        }
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            const uint32_t m_loc = m_base_wave + mi;
            if (m_loc < count) {
                const uint32_t op = out_pid_lds[m_loc];
                const uint64_t row_off = plane_off + static_cast<uint64_t>(op) * row_stride;
                #pragma unroll
                for (uint32_t ci = 0u; ci < kColsPerLane; ++ci) {
                    if (store_c[ci]) {
                        fitq_store_elem(args.out_va, row_off + col_base + ci, eff_f32, facc[mi][ci] * es_c[ci]);
                    }
                }
            }
        }
        return;
    }
#endif

    // For 16-row V4 tiles, one lane per row fetches the metadata once
    // for all output columns. The first activation barrier publishes it.
    constexpr bool share_meta = ShareV4Meta && BM == 16u && fitq2_is_v4_template<CodeId>() && !SplitK;
    __shared__ float tile_scales[share_meta ? BM : 1];
    __shared__ int32_t tile_sums[share_meta ? BM : 1];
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
    hix2_kir::kir_lds_barrier();

    const uint32_t wm = (BM == 16u) ? 0u : (wave >> 1);
    const uint32_t wn = (BM == 16u) ? wave : (wave & 1u);
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t m_wave_off = wm * 16u;
    const uint32_t tile_r = (BM == 16u) ? (rt * 8u + wn * 2u + (lane >> 4)) : (rt * 4u + wn * 2u + (lane >> 4));
    const bool tile_valid = (tile_r < n_rt_16);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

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
        if constexpr (BM == 64u || share_meta) {
            // Four lanes per row. For BM16 the first two waves cover the tile.
            const uint32_t tm = tid >> 2;
            const uint32_t kw4 = (tid & 3u) * 4u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (tm < count && kw4 < n_kw) {
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(src_row_lds[tm]) * k_words + static_cast<uint64_t>(kt_base) * 4u + kw4);
            }
            if (tm < BM) *reinterpret_cast<uint4*>(&x_lds[st][tm][kw4]) = xv;
        } else {
            #pragma unroll
            for (uint32_t rep = 0u; rep < REPS; ++rep) {
                if constexpr (BM == 16u) {
                    if (rep > 0u && count <= 8u) break;
                }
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
        if constexpr (share_meta) {
            if (tid < count) {
                const uint64_t offset = static_cast<uint64_t>(src_row_lds[tid]) * k_blk + kb;
                tile_scales[tid] = xsc_base[offset];
                tile_sums[tid] = xsum_base[offset];
            }
        }
        uint32_t st = 0u;
        if (kt_b < kt_e) {
            load_x_stage(0u, kt_b, kt_e);
            hix2_kir::kir_lds_barrier();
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
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId, false, false, true>(
                            qdata_u32, tile_r, n_rt_16, kt0 + kt_loc, r, half_base, plan, dyn, 0u, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false, false>(
                            qdata_u32, tile_r, n_rt_16, kt0 + kt_loc, k_cols, r, half_base, plan, q);
                    }
                }
#if defined(HIX2_RDNA3)
                hix2_i32x4 b_lo, b_hi;
                hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
                const uint4 av = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + l16][kt_loc * 4u]);
                const hix2_i32x4 a = {static_cast<int>(av.x), static_cast<int>(av.y), static_cast<int>(av.z), static_cast<int>(av.w)};
                c_lo = hix2_wmma_i32_s8(a, b_lo, c_lo);
                c_hi = hix2_wmma_i32_s8(a, b_hi, c_hi);
#else
                if constexpr (BM == 16u) {
                    if (count <= 8u) {
                        #pragma unroll
                        for (int tm = 0; tm < 8; ++tm) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&x_lds[st][tm][kt_loc * 4u]);
                            acc[tm] += fitq_dot16_u4(q, xv);
                        }
                    } else {
                        #pragma unroll
                        for (int tm = 0; tm < 16; ++tm) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + tm][kt_loc * 4u]);
                            acc[tm] += fitq_dot16_u4(q, xv);
                            if ((tm & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int tm = 0; tm < 16; ++tm) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + tm][kt_loc * 4u]);
                        acc[tm] += fitq_dot16_u4(q, xv);
                        if ((tm & 1) == 1) __builtin_amdgcn_sched_barrier(0);
                    }
                }
#endif
            }
            if (next_kt0 < kt_e) {
                hix2_kir::kir_lds_barrier();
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
                f_lo[i] += fitq2_blk_contrib<CodeId>(c_lo[i], unit, xsc, xsm, dyn.kShiftC);
                f_hi[i] += fitq2_blk_contrib<CodeId>(c_hi[i], unit, xsc, xsm, dyn.kShiftC);
            }
        }
#else
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
            if (m_loc < count) {
                const uint64_t blk_off = static_cast<uint64_t>(src_row_lds[m_loc]) * k_blk + kb;
                const float scale = share_meta ? tile_scales[m_loc] : xsc_base[blk_off];
                const int32_t sum = share_meta ? tile_sums[m_loc] : xsum_base[blk_off];
                facc[tm] += fitq2_blk_contrib<CodeId>(acc[tm], unit, scale, sum, dyn.kShiftC);
            }
        }
#endif
        hix2_kir::kir_lds_barrier();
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

// ---------------------------------------------------------------------------
// Two-Pass FITQ 2.0 Prefill GEMM:
//   Pass 1: fitq2_decode_to_i8_impl<CodeId> — decode input-major tiles once
//           to contiguous signed int8_t[ns, K] (pre-XORed for fq5/fq5p5/fq6).
//   Pass 2: fitq2_i8_gemm_a8_bm64_bn128_impl<SplitK> — pure signed int8xint8
//           64x128 GEMM (zero decode, zero ^0x80 XOR, runtime shift_c/unit).
// ---------------------------------------------------------------------------

template <uint32_t CodeId>
__device__ __forceinline__ void fitq2_decode_to_i8_impl(const Hix2Fitq2DecodeToI8Args& args) {
    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t code = hix2_readfirst_u32(desc->code);
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t ns = hix2_readfirst_u32(args.ns);
    const uint32_t n_kt = hix2_readfirst_u32(args.n_kt);
    if (ns == 0u || n_kt == 0u) return;

    const uint32_t r0 = hix2_readfirst_u32(args.r0);
    const uint32_t n_rt_total = desc->r_total >> 4;
    const uint32_t rt0 = r0 >> 4;
    const uint32_t n_rt_chunk = (ns + 15u) >> 4;
    const uint32_t total_tiles = n_rt_chunk * n_kt;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tile_idx = static_cast<uint32_t>(blockIdx.x) * 16u + (tid >> 4);
    if (tile_idx >= total_tiles) return;

    // Vary kt fastest so 16 half-waves write contiguous 256-byte row segments (eliminates DRAM page thrash).
    const uint32_t rt_loc = tile_idx / n_kt;
    const uint32_t kt = tile_idx - rt_loc * n_kt;
    const uint32_t tile_r = rt0 + rt_loc;
    if (tile_r >= n_rt_total) return;

    const uint32_t r = tid & 15u;
    const uint32_t half_base = tid & 16u;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;

    uint32_t q[4];
    if constexpr (fitq2_is_v4_template<CodeId>()) {
        fitq2_decode_tile_row_v4<CodeId, false, false, true>(
            qdata_u32, tile_r, n_rt_total, kt, r, half_base, plan, dyn, 0u, q);
    } else {
        fitq2_decode_tile_row<CodeId, false, false>(
            qdata_u32, tile_r, n_rt_total, kt, k_cols, r, half_base, plan, q);
    }

    const uint32_t out_row = rt_loc * 16u + r;
    if (out_row < ns) {
        G_PTR(uint4) out_p = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
            static_cast<uint64_t>(out_row) * k_words +
            static_cast<uint64_t>(kt) * 4u);
        *out_p = make_uint4(q[0], q[1], q[2], q[3]);
    }
}

template <bool SplitK>
__device__ __forceinline__ void fitq2_i8_gemm_a8_bm64_bn128_impl(const Hix2Fitq2I8GemmA8Args& args) {
    const uint32_t split_k = SplitK ? ((args.split_k > 1u) ? args.split_k : 1u) : 1u;
    const uint32_t z = SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u;
    if (SplitK && z >= split_k) return;

    const uint32_t m_total = args.M;
    const uint32_t ns = args.ns;
    const uint32_t mt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    const uint32_t start = mt * 64u;
    if (start >= m_total || rt * 128u >= ns) return;
    const uint32_t count = ((m_total - start) < 64u) ? (m_total - start) : 64u;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.K;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t kb_begin = SplitK ? ((k_blk * z) / split_k) : 0u;
    const uint32_t kb_end = SplitK ? ((k_blk * (z + 1u)) / split_k) : k_blk;
    const float unit = args.unit;
    const float shift_c = args.shift_c;
    const uint32_t out_f32 = SplitK ? 1u : ((args.flags & HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32) != 0u ? 1u : 0u);
    const bool do_unrot = !SplitK && ((args.flags & HIX2_FITQ2_I8_GEMM_FLAG_UNROT) != 0u) &&
        ((ns & 127u) == 0u) && ((args.out_stride & 3u) == 0u);

    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(uint32_t) wi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.w_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);
    G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(args.eff_scale_va);

    __shared__ uint32_t out_pid_lds[64];
    if (tid < 64u) out_pid_lds[tid] = start + tid;

    const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * m_total * ns) : 0ull;
    const uint32_t row_stride = SplitK ? ns : args.out_stride;
    const uint32_t max_col = SplitK ? ns : ((args.out_stride < ns) ? args.out_stride : ns);

#if defined(HIX2_RDNA3)
    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint32_t x[2][64][16];
            uint32_t w[2][128][16];
        } pipe;
        float unrot[16][132];
    } smem;
    __shared__ float2 sh_xmeta[64];

    const uint32_t wm = wave >> 2;
    const uint32_t wn = wave & 3u;
    const uint32_t l16 = lane & 15u;
    const uint32_t sw_l16 = l16 & 3u;
    const uint32_t m0_w = wm * 32u + l16;
    const uint32_t m1_w = m0_w + 16u;
    const uint32_t n0_w = wn * 32u + l16;
    const uint32_t n1_w = n0_w + 16u;

    const uint32_t a_m = tid >> 2;
    const uint32_t a_k = tid & 3u;
    const uint32_t a_sw_off = (a_k ^ (a_m & 3u)) << 2;
    const uint32_t a_sr = start + a_m;
    const bool a_m_ok = (a_m < count);

    const uint32_t w_rr = tid >> 1;
    const uint32_t w_kt0 = tid & 1u;
    const uint32_t w_row = rt * 128u + w_rr;
    const bool w_row_ok = (w_row < ns);

    float facc00[8] = {};
    float facc01[8] = {};
    float facc10[8] = {};
    float facc11[8] = {};

    auto stage_load_rdna3 = [&](uint32_t st, uint32_t kt_base, uint32_t n_kt) __attribute__((always_inline)) {
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (a_m_ok && a_k < n_kt) {
            xv = *reinterpret_cast<G_CPTR(uint4)>(
                xi_base + static_cast<uint64_t>(a_sr) * k_words + static_cast<uint64_t>(kt_base + a_k) * 4u);
        }
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
        if (w_row_ok) {
            if (w_kt0 < n_kt) {
                wv0 = *reinterpret_cast<G_CPTR(uint4)>(
                    wi_base + static_cast<uint64_t>(w_row) * k_words + static_cast<uint64_t>(kt_base + w_kt0) * 4u);
            }
            if ((w_kt0 + 2u) < n_kt) {
                wv1 = *reinterpret_cast<G_CPTR(uint4)>(
                    wi_base + static_cast<uint64_t>(w_row) * k_words + static_cast<uint64_t>(kt_base + w_kt0 + 2u) * 4u);
            }
        }
        *reinterpret_cast<uint4*>(&smem.pipe.x[st][a_m][a_sw_off]) = xv;
        const uint32_t w_sw0 = (w_kt0 ^ (w_rr & 3u)) << 2;
        const uint32_t w_sw1 = ((w_kt0 + 2u) ^ (w_rr & 3u)) << 2;
        *reinterpret_cast<uint4*>(&smem.pipe.w[st][w_rr][w_sw0]) = wv0;
        *reinterpret_cast<uint4*>(&smem.pipe.w[st][w_rr][w_sw1]) = wv1;
    };

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        hix2_i32x8 acc[2][2] = {};
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
        if (tid < 64u) {
            if (tid < count) {
                const uint64_t blk_off = static_cast<uint64_t>(start + tid) * k_blk + kb;
                sh_xmeta[tid] = make_float2(unit * xsc_base[blk_off], shift_c * static_cast<float>(xsum_base[blk_off]));
            } else {
                sh_xmeta[tid] = make_float2(0.0f, 0.0f);
            }
        }
        const uint32_t n_kt0 = ((kt_e - kt_b) < 4u) ? (kt_e - kt_b) : 4u;
        if (n_kt0 > 0u) {
            stage_load_rdna3(0u, kt_b, n_kt0);
            hix2_kir::kir_lds_barrier();
        }
        #pragma unroll 1
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t kt_base = kt_b + kh * 4u;
            if (kt_base >= kt_e) break;
            const uint32_t n_kt = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;
            const uint32_t next_base = kt_base + 4u;
            const bool has_next = (kh == 0u && next_base < kt_e);
            if (has_next) {
                stage_load_rdna3(1u, next_base, ((kt_e - next_base) < 4u) ? (kt_e - next_base) : 4u);
            }
            {
                KirSetPrioScope<1> prio_wmma;
                #pragma nounroll
                for (uint32_t ks = 0u; ks < n_kt; ++ks) {
                    const uint32_t k_off = (ks ^ sw_l16) << 2;
                    const uint4 av0 = *reinterpret_cast<const uint4*>(&smem.pipe.x[kh][m0_w][k_off]);
                    const uint4 av1 = *reinterpret_cast<const uint4*>(&smem.pipe.x[kh][m1_w][k_off]);
                    const uint4 wv0 = *reinterpret_cast<const uint4*>(&smem.pipe.w[kh][n0_w][k_off]);
                    const uint4 wv1 = *reinterpret_cast<const uint4*>(&smem.pipe.w[kh][n1_w][k_off]);
                    const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                    const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                    const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                    const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                    kir_sched_group<kir_sched_mask::kDsRead, 4, 1>();
                    acc[0][0] = hix2_wmma_i32_s8(a0, b0, acc[0][0]);
                    acc[0][1] = hix2_wmma_i32_s8(a0, b1, acc[0][1]);
                    acc[1][0] = hix2_wmma_i32_s8(a1, b0, acc[1][0]);
                    acc[1][1] = hix2_wmma_i32_s8(a1, b1, acc[1][1]);
                    kir_sched_group<kir_mma_sched_mask(), 4, 1>();
                }
            }
            if (has_next) hix2_kir::kir_lds_barrier();
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row_off_l = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const float2 xm0 = sh_xmeta[wm * 32u + row_off_l];
            const float2 xm1 = sh_xmeta[wm * 32u + 16u + row_off_l];
            facc00[i] += (static_cast<float>(acc[0][0][i]) + xm0.y) * xm0.x;
            facc01[i] += (static_cast<float>(acc[0][1][i]) + xm0.y) * xm0.x;
            facc10[i] += (static_cast<float>(acc[1][0][i]) + xm1.y) * xm1.x;
            facc11[i] += (static_cast<float>(acc[1][1][i]) + xm1.y) * xm1.x;
        }
        if (kb + 1u < kb_end) hix2_kir::kir_lds_barrier();
    }

    const uint32_t wmma_col_l = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    uint32_t col_sub[2];
    bool store_sub[2];
    float es_sub[2];
    #pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        col_sub[sub] = rt * 128u + (wn * 2u + sub) * 16u + wmma_col_l;
        store_sub[sub] = (col_sub[sub] < max_col);
        es_sub[sub] = (!SplitK && store_sub[sub]) ? eff_sc_ptr[col_sub[sub]] : 1.0f;
    }
    if constexpr (!SplitK) {
        if (do_unrot) {
            __builtin_amdgcn_sched_barrier(0);
            hix2_kir::kir_lds_barrier();
            G_CPTR(uint32_t) osig_ptr = (args.out_signs_va != 0ull)
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.out_signs_va)
                : nullptr;
            const uint32_t ucol = rt * 128u + lane * 4u;
            const bool uvalid = (ucol + 3u < max_col);
            const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
            const uint32_t uc0 = (wn * 2u + 0u) * 16u + wmma_col_l;
            const uint32_t uc1 = (wn * 2u + 1u) * 16u + wmma_col_l;
            #pragma unroll 1
            for (uint32_t qm = 0u; qm < 4u; ++qm) {
                const uint32_t m_start = qm * 16u;
                if (m_start >= count) break;
                const uint32_t m_hi = ((count - m_start) < 16u) ? (count - m_start) : 16u;
                if (wm == (qm >> 1)) {
                    if ((qm & 1u) == 0u) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t m_loc = wm * 32u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            if (m_loc < count) {
                                const uint32_t rm = m_loc - m_start;
                                smem.unrot[rm][uc0] = store_sub[0] ? (facc00[i] * es_sub[0]) : 0.0f;
                                smem.unrot[rm][uc1] = store_sub[1] ? (facc01[i] * es_sub[1]) : 0.0f;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t m_loc = wm * 32u + 16u + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                            if (m_loc < count) {
                                const uint32_t rm = m_loc - m_start;
                                smem.unrot[rm][uc0] = store_sub[0] ? (facc10[i] * es_sub[0]) : 0.0f;
                                smem.unrot[rm][uc1] = store_sub[1] ? (facc11[i] * es_sub[1]) : 0.0f;
                            }
                        }
                    }
                }
                hix2_kir::kir_lds_barrier();
                fitq2_bm64_bn128_unrot128_wave_pass(
                    smem.unrot, out_pid_lds, args.out_va, osig_ptr,
                    m_start, m_hi, ucol, row_stride, out_f32, wave, lane, uvalid, usig);
                if (m_start + 16u < count) hix2_kir::kir_lds_barrier();
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t row_l = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
        const uint32_t m_loc0 = wm * 32u + row_l;
        if (m_loc0 < count) {
            const uint64_t row_off0 = plane_off + static_cast<uint64_t>(start + m_loc0) * row_stride;
            if (store_sub[0]) fitq_store_elem(args.out_va, row_off0 + col_sub[0], out_f32, facc00[i] * es_sub[0]);
            if (store_sub[1]) fitq_store_elem(args.out_va, row_off0 + col_sub[1], out_f32, facc01[i] * es_sub[1]);
        }
        const uint32_t m_loc1 = m_loc0 + 16u;
        if (m_loc1 < count) {
            const uint64_t row_off1 = plane_off + static_cast<uint64_t>(start + m_loc1) * row_stride;
            if (store_sub[0]) fitq_store_elem(args.out_va, row_off1 + col_sub[0], out_f32, facc10[i] * es_sub[0]);
            if (store_sub[1]) fitq_store_elem(args.out_va, row_off1 + col_sub[1], out_f32, facc11[i] * es_sub[1]);
        }
    }
#else
    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint32_t lds_w[32][132];
        } pipe;
        float unrot[32][132];
    } smem_bn128;
    __shared__ float sh_xsc[64];
    __shared__ int32_t sh_xsum[64];

    const uint32_t p8_rr0 = tid >> 2;
    const uint32_t p8_kw4 = (tid & 3u) * 4u;
    const uint32_t m_base_wave = hix2_readfirst_u32(wave * 8u);
    const uint32_t c_col_base = lane * 4u;
    const uint32_t k_words_u = hix2_readfirst_u32(k_words);
    const uint32_t start_u = hix2_readfirst_u32(start);
    const uint32_t count_u = hix2_readfirst_u32(count);
    const uint64_t xi_va = reinterpret_cast<uint64_t>(xi_base);
    const uint64_t xi_base_u = static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(xi_va))) |
                               (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(xi_va >> 32))) << 32);
    using fitq2_c_u4_ptr = const uint4 __attribute__((address_space(4)))*;

    float facc[8][4] = {};
    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        if (tid < 64u) {
            if (tid < count) {
                const uint64_t blk_off = static_cast<uint64_t>(start + tid) * k_blk + kb;
                sh_xsc[tid] = xsc_base[blk_off];
                sh_xsum[tid] = xsum_base[blk_off];
            } else {
                sh_xsc[tid] = 0.0f;
                sh_xsum[tid] = 0;
            }
        }
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
        const uint32_t n_kw_kb = (kt_e - kt_b) * 4u;

        #pragma unroll 1
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t kt_base = kt_b + kh * 4u;
            if (kt_base >= kt_e) break;
            const uint32_t n_kt_kh = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;
            const uint32_t n_kw_kh = n_kt_kh * 4u;
            const uint32_t kw_off = kh * 16u;

            uint4 wv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 wv1 = make_uint4(0u, 0u, 0u, 0u);
            const uint32_t r0_w = rt * 128u + p8_rr0;
            const uint32_t r1_w = r0_w + 64u;
            if (p8_kw4 < n_kw_kh) {
                if (r0_w < ns) {
                    wv0 = *reinterpret_cast<G_CPTR(uint4)>(
                        wi_base + static_cast<uint64_t>(r0_w) * k_words +
                        static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                }
                if (r1_w < ns) {
                    wv1 = *reinterpret_cast<G_CPTR(uint4)>(
                        wi_base + static_cast<uint64_t>(r1_w) * k_words +
                        static_cast<uint64_t>(kt_base) * 4u + p8_kw4);
                }
            }
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 0u][p8_rr0] = wv0.x;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 1u][p8_rr0] = wv0.y;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 2u][p8_rr0] = wv0.z;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 3u][p8_rr0] = wv0.w;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 0u][p8_rr0 + 64u] = wv1.x;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 1u][p8_rr0 + 64u] = wv1.y;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 2u][p8_rr0 + 64u] = wv1.z;
            smem_bn128.pipe.lds_w[kw_off + p8_kw4 + 3u][p8_rr0 + 64u] = wv1.w;
        }
        hix2_kir::kir_lds_barrier();

        auto run_sdot_half = [&](auto mi_half_tag) __attribute__((always_inline)) {
            constexpr uint32_t MI_H = decltype(mi_half_tag)::value;
            constexpr uint32_t m_half_off = MI_H * 4u;
            if (m_base_wave + m_half_off >= count_u) return;
            const uint32_t kw_base_u = hix2_readfirst_u32(kt_b * 4u);
            const uint32_t n_kw_u = hix2_readfirst_u32(n_kw_kb);
            auto sload_a = [&](uint32_t mi, uint32_t kw0) __attribute__((always_inline)) -> uint4 {
                const uint32_t m_loc = m_base_wave + m_half_off + mi;
                if (m_loc >= count_u) return make_uint4(0u, 0u, 0u, 0u);
                const uint64_t off = (static_cast<uint64_t>(start_u + m_loc) * k_words_u + kw_base_u + kw0) * 4ull;
                return *reinterpret_cast<fitq2_c_u4_ptr>(xi_base_u + off);
            };
            int32_t acc[4][4] = {};
            if constexpr (!SplitK && kTargetArch.has_dot4_i8) {
                if (n_kw_u == 32u && (m_base_wave + m_half_off + 3u < count_u)) {
                    #pragma unroll
                    for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
                        const uint32_t kw0 = k4 * 4u;
                        uint4 av[4];
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 4u; ++mi) {
                            const uint64_t off = (static_cast<uint64_t>(start_u + m_base_wave + m_half_off + mi) * k_words_u + kw_base_u + kw0) * 4ull;
                            av[mi] = *reinterpret_cast<fitq2_c_u4_ptr>(xi_base_u + off);
                        }
                        uint4 bv = *reinterpret_cast<const uint4*>(&smem_bn128.pipe.lds_w[kw0][c_col_base]);
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint4 bv_cur = bv;
                            if (k + 1u < 4u) bv = *reinterpret_cast<const uint4*>(&smem_bn128.pipe.lds_w[kw0 + k + 1u][c_col_base]);
                            #pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                                acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv_cur.x), static_cast<int32_t>(av_r), acc[mi][0]);
                                acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv_cur.y), static_cast<int32_t>(av_r), acc[mi][1]);
                                acc[mi][2] = sdot4_i8(static_cast<int32_t>(bv_cur.z), static_cast<int32_t>(av_r), acc[mi][2]);
                                acc[mi][3] = sdot4_i8(static_cast<int32_t>(bv_cur.w), static_cast<int32_t>(av_r), acc[mi][3]);
                            }
                        }
                    }
                    goto done_i8_sdot;
                }
            }
            if (n_kw_u == 32u) {
                #pragma unroll 1
                for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
                    const uint32_t kw0 = k4 * 4u;
                    uint4 av[4];
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) av[mi] = sload_a(mi, kw0);
                    uint4 bv = *reinterpret_cast<const uint4*>(&smem_bn128.pipe.lds_w[kw0][c_col_base]);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint4 bv_cur = bv;
                        if (k + 1u < 4u) {
                            bv = *reinterpret_cast<const uint4*>(&smem_bn128.pipe.lds_w[kw0 + k + 1u][c_col_base]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                            acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv_cur.x), static_cast<int32_t>(av_r), acc[mi][0]);
                            acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv_cur.y), static_cast<int32_t>(av_r), acc[mi][1]);
                            acc[mi][2] = sdot4_i8(static_cast<int32_t>(bv_cur.z), static_cast<int32_t>(av_r), acc[mi][2]);
                            acc[mi][3] = sdot4_i8(static_cast<int32_t>(bv_cur.w), static_cast<int32_t>(av_r), acc[mi][3]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                #pragma unroll 1
                for (uint32_t kw = 0u; kw < n_kw_u; ++kw) {
                    const uint4 bv = *reinterpret_cast<const uint4*>(&smem_bn128.pipe.lds_w[kw][c_col_base]);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        const uint32_t m_loc = m_base_wave + m_half_off + mi;
                        uint32_t av_r = 0u;
                        if (m_loc < count_u) {
                            const uint64_t off = (static_cast<uint64_t>(start_u + m_loc) * k_words_u + kw_base_u + kw) * 4ull;
                            av_r = *reinterpret_cast<const uint32_t __attribute__((address_space(4)))*>(xi_base_u + off);
                        }
                        acc[mi][0] = sdot4_i8(static_cast<int32_t>(bv.x), static_cast<int32_t>(av_r), acc[mi][0]);
                        acc[mi][1] = sdot4_i8(static_cast<int32_t>(bv.y), static_cast<int32_t>(av_r), acc[mi][1]);
                        acc[mi][2] = sdot4_i8(static_cast<int32_t>(bv.z), static_cast<int32_t>(av_r), acc[mi][2]);
                        acc[mi][3] = sdot4_i8(static_cast<int32_t>(bv.w), static_cast<int32_t>(av_r), acc[mi][3]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        done_i8_sdot:
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const uint32_t m_loc = m_base_wave + m_half_off + mi;
                const float us = unit * sh_xsc[m_loc];
                const float sc_corr = shift_c * static_cast<float>(sh_xsum[m_loc]);
                #pragma unroll
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    facc[m_half_off + mi][ci] += (static_cast<float>(acc[mi][ci]) + sc_corr) * us;
                }
            }
        };
        struct MiTag0 { enum : uint32_t { value = 0u }; };
        struct MiTag1 { enum : uint32_t { value = 1u }; };
        run_sdot_half(MiTag0{});
        __builtin_amdgcn_sched_barrier(0);
        run_sdot_half(MiTag1{});
        if (kb + 1u < kb_end) hix2_kir::kir_lds_barrier();
    }

    const uint32_t col_base = rt * 128u + lane * 4u;
    float es_c[4];
    bool store_c[4];
    #pragma unroll
    for (uint32_t ci = 0u; ci < 4u; ++ci) {
        const uint32_t col = col_base + ci;
        store_c[ci] = (col < max_col);
        es_c[ci] = (!SplitK && store_c[ci]) ? eff_sc_ptr[col] : 1.0f;
    }
    if constexpr (!SplitK) {
        if (do_unrot) {
            __builtin_amdgcn_sched_barrier(0);
            hix2_kir::kir_lds_barrier();
            G_CPTR(uint32_t) osig_ptr = (args.out_signs_va != 0ull)
                ? reinterpret_cast<G_CPTR(uint32_t)>(args.out_signs_va)
                : nullptr;
            const bool uvalid = (col_base + 3u < max_col);
            const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[col_base >> 5] : 0u;
            #pragma unroll 1
            for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
                const uint32_t m_start = half_m * 32u;
                if (m_start >= count) break;
                const uint32_t m_hi = ((count - m_start) < 32u) ? (count - m_start) : 32u;
                if ((wave >> 2) == half_m) {
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 8u; ++mi) {
                        const uint32_t m_loc = m_base_wave + mi;
                        if (m_loc < count) {
                            const uint32_t rm = m_loc - m_start;
                            float4 sv;
                            sv.x = store_c[0] ? (facc[mi][0] * es_c[0]) : 0.0f;
                            sv.y = store_c[1] ? (facc[mi][1] * es_c[1]) : 0.0f;
                            sv.z = store_c[2] ? (facc[mi][2] * es_c[2]) : 0.0f;
                            sv.w = store_c[3] ? (facc[mi][3] * es_c[3]) : 0.0f;
                            *reinterpret_cast<float4*>(&smem_bn128.unrot[rm][lane * 4u]) = sv;
                        }
                    }
                }
                hix2_kir::kir_lds_barrier();
                fitq2_bm64_bn128_unrot128_wave_pass(
                    smem_bn128.unrot, out_pid_lds, args.out_va, osig_ptr,
                    m_start, m_hi, col_base, row_stride, out_f32, wave, lane, uvalid, usig);
                if (half_m == 0u && count > 32u) hix2_kir::kir_lds_barrier();
            }
            return;
        }
    }
    #pragma unroll
    for (uint32_t mi = 0u; mi < 8u; ++mi) {
        const uint32_t m_loc = m_base_wave + mi;
        if (m_loc < count) {
            const uint64_t row_off = plane_off + static_cast<uint64_t>(start + m_loc) * row_stride;
            #pragma unroll
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                if (store_c[ci]) {
                    fitq_store_elem(args.out_va, row_off + col_base + ci, out_f32, facc[mi][ci] * es_c[ci]);
                }
            }
        }
    }
#endif
}

// RDNA1/2 sorted MoE FITQ 2.0 V4 kernel: BM=32, BN=64, 8 waves (256 threads), K=32.
// Each wave computes 4x64 using SGPR v_dot4c(s, v) via 1x ds_read_b128 + v_readlane,
// reading lds_w once per kb (<=64 VGPR -> 16 waves/SIMD, 2x occupancy vs bm64_bn128).
template <uint32_t CodeId>
__device__ __forceinline__ void fitq2_gemm_a8_bm32_bn64_v4_impl(const Hix2FitqGemmA8Args& args) {
    if constexpr (!kTargetArch.has_wmma_i8) {
    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u, start = 0u, count = 0u, rt = 0u;
    G_CPTR(Hix2FitqDesc) desc;
    uint32_t code;
    if (!kir_fitq_gemm_setup_cta<32u, 64u>(
            args, is_moe, eid, start, count, rt, desc, code,
            [](uint32_t c) { return fitq2_matches_code<CodeId>(c); })) {
        return;
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_v4_dyn<CodeId>(code)
        : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t n_rt_16 = desc->r_total >> 4;
    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) xsum_base = reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va);

    __shared__ uint32_t out_pid_lds[32];
    __shared__ uint32_t src_row_lds[32];
    __shared__ float sh_xsc[32];
    __shared__ int32_t sh_xsum[32];
    __shared__ __attribute__((aligned(16))) uint32_t lds_w[32][68];

    if (tid < 32u) {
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
    hix2_kir::kir_lds_barrier();

    const uint32_t hw = tid >> 4;
    const uint32_t dec_r = tid & 15u;
    const uint32_t dec_half = tid & 16u;
    const uint32_t hw_tile_loc = hw & 3u;
    const uint32_t kt_loc_thr = hw >> 2;
    const uint32_t dec_kw0 = kt_loc_thr * 4u;
    const uint32_t m_base_wave = wave * 4u;
    const uint32_t c_col_base = lane * 2u;
    const uint32_t m_base_u = hix2_readfirst_u32(m_base_wave);
    const uint32_t count_u = hix2_readfirst_u32(count);
    const uint32_t k_words_u = hix2_readfirst_u32(k_words);
    const uint64_t xi_va = reinterpret_cast<uint64_t>(xi_base);
    const uint64_t xi_base_u = static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(xi_va))) |
                               (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(xi_va >> 32))) << 32);
    using fitq2_c_u4_ptr = const uint4 __attribute__((address_space(4)))*;
    using fitq2_c_u1_ptr = const uint32_t __attribute__((address_space(4)))*;
    uint32_t sr_u[4];
    #pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
        const uint32_t m_loc = m_base_u + mi;
        sr_u[mi] = hix2_readfirst_u32((m_loc < count_u) ? src_row_lds[m_loc] : 0xFFFFFFFFu);
    }
    const Fitq2LanePlan dec_plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(dec_r, dec_half, dyn)
        : fitq2_make_lane_plan<CodeId>(dec_r, dec_half);
    const uint32_t my_sr = (tid < count) ? src_row_lds[tid] : 0u;

    float facc[4][2] = {};
    for (uint32_t kb = 0u; kb < k_blk; ++kb) {
        if (tid < 32u) {
            if (tid < count) {
                const uint64_t blk_off = static_cast<uint64_t>(my_sr) * k_blk + kb;
                sh_xsc[tid] = xsc_base[blk_off];
                sh_xsum[tid] = xsum_base[blk_off];
            } else {
                sh_xsc[tid] = 0.0f;
                sh_xsum[tid] = 0;
            }
        }
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;
        const uint32_t n_kw_kb = (kt_e - kt_b) * 4u;
        int32_t acc[4][2] = {};

        #pragma unroll 1
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t kt_base = kt_b + kh * 4u;
            if (kt_base >= kt_e) break;
            const uint32_t n_kt_kh = ((kt_e - kt_base) < 4u) ? (kt_e - kt_base) : 4u;
            const uint32_t kw_off = kh * 16u;
            const uint32_t dtr = rt * 4u + hw_tile_loc;
            const uint32_t dcl = hw_tile_loc * 16u + dec_r;
            uint32_t q[4] = {0u, 0u, 0u, 0u};
            if (dtr < n_rt_16 && kt_loc_thr < n_kt_kh) {
                if constexpr (fitq2_is_v4_template<CodeId>()) {
                    fitq2_decode_tile_row_v4<CodeId, false, false, true>(
                        qdata_u32, dtr, n_rt_16, kt_base + kt_loc_thr, dec_r, dec_half, dec_plan, dyn, 0u, q);
                } else {
                    fitq2_decode_tile_row<CodeId, false, false>(
                        qdata_u32, dtr, n_rt_16, kt_base + kt_loc_thr, k_cols, dec_r, dec_half, dec_plan, q);
                }
            }
            lds_w[kw_off + dec_kw0 + 0u][dcl] = q[0];
            lds_w[kw_off + dec_kw0 + 1u][dcl] = q[1];
            lds_w[kw_off + dec_kw0 + 2u][dcl] = q[2];
            lds_w[kw_off + dec_kw0 + 3u][dcl] = q[3];
        }
        hix2_kir::kir_lds_barrier();

        if (m_base_u < count_u) {
            const uint32_t kw_base_u = hix2_readfirst_u32(kt_b * 4u);
            const uint32_t n_kw_u = hix2_readfirst_u32(n_kw_kb);
            if (n_kw_u == 32u) {
                #pragma unroll 1
                for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
                    const uint32_t kw0 = k4 * 4u;
                    uint4 av[4];
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 4u; ++mi) {
                        if (sr_u[mi] != 0xFFFFFFFFu) {
                            av[mi] = *reinterpret_cast<fitq2_c_u4_ptr>(
                                xi_base_u + (static_cast<uint64_t>(sr_u[mi]) * k_words_u + kw_base_u + kw0) * 4ull);
                        } else {
                            av[mi] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    uint2 bv = *reinterpret_cast<const uint2*>(&lds_w[kw0][c_col_base]);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint2 bc = bv;
                        if (k + 1u < 4u) {
                            bv = *reinterpret_cast<const uint2*>(&lds_w[kw0 + k + 1u][c_col_base]);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                            acc[mi][0] = sdot4_i8(static_cast<int32_t>(bc.x), static_cast<int32_t>(av_r), acc[mi][0]);
                            acc[mi][1] = sdot4_i8(static_cast<int32_t>(bc.y), static_cast<int32_t>(av_r), acc[mi][1]);
                        }
                    }
                }
            } else {
                #pragma unroll 1
                for (uint32_t kw = 0u; kw < n_kw_u; ++kw) {
                    const uint2 bc = *reinterpret_cast<const uint2*>(&lds_w[kw][c_col_base]);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        uint32_t av_r = 0u;
                        if (sr_u[mi] != 0xFFFFFFFFu) {
                            av_r = *reinterpret_cast<fitq2_c_u1_ptr>(
                                xi_base_u + (static_cast<uint64_t>(sr_u[mi]) * k_words_u + kw_base_u + kw) * 4ull);
                        }
                        acc[mi][0] = sdot4_i8(static_cast<int32_t>(bc.x), static_cast<int32_t>(av_r), acc[mi][0]);
                        acc[mi][1] = sdot4_i8(static_cast<int32_t>(bc.y), static_cast<int32_t>(av_r), acc[mi][1]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const uint32_t m_loc = m_base_wave + mi;
                const float xsc = sh_xsc[m_loc];
                const int32_t xsm = sh_xsum[m_loc];
                facc[mi][0] += fitq2_blk_contrib<CodeId>(acc[mi][0], unit, xsc, xsm, dyn.kShiftC);
                facc[mi][1] += fitq2_blk_contrib<CodeId>(acc[mi][1], unit, xsc, xsm, dyn.kShiftC);
            }
        }
        if (kb + 1u < k_blk) hix2_kir::kir_lds_barrier();
    }

    const uint32_t col_base = rt * 64u + lane * 2u;
    G_CPTR(float) eff_sc_ptr = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
    const uint32_t max_col = (args.out_stride < desc->r_total) ? args.out_stride : desc->r_total;
    const uint32_t eff_f32 = (args.out_f32 != 0u) ? 1u : 0u;
    const bool s0 = (col_base < max_col);
    const bool s1 = (col_base + 1u < max_col);
    const float e0 = s0 ? eff_sc_ptr[col_base] : 1.0f;
    const float e1 = s1 ? eff_sc_ptr[col_base + 1u] : 1.0f;
    #pragma unroll
    for (uint32_t mi = 0u; mi < 4u; ++mi) {
        const uint32_t m_loc = m_base_wave + mi;
        if (m_loc < count) {
            const uint64_t row_off = static_cast<uint64_t>(out_pid_lds[m_loc]) * args.out_stride;
            if (s0) fitq_store_elem(args.out_va, row_off + col_base, eff_f32, facc[mi][0] * e0);
            if (s1) fitq_store_elem(args.out_va, row_off + col_base + 1u, eff_f32, facc[mi][1] * e1);
        }
    }
    } else {
        (void)args;
    }
}

} // namespace hix2_kir
