// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   FITQ 2.0 (Fewest-Instruction Trellis Quantization) format, codebooks,
//   and normative C99/Zig reference decoder by Morrowmake
//   (https://github.com/Morrowmake/fitq, FORMAT.md CC-BY-4.0, tools Apache-2.0).
//
// HIX2-KIR-METAL: FITQ 2.0 Metal 4 / NAX Compute Kernels
// Full parity with `fitq2_quant.hsaco`:
//   - `quant_a8_blk128` + `swiglu_quant_a8_blk128` (rot_in up to 16384)
//   - `unrot_out`, `moe_unrot_reduce`, `splitk_reduce`
//   - All 15 packed codecs (fq0p5..fq6) + v2_plain8 + unified v4_lo/v4_hi (`gemv_a8`,
//     `gemv_a8_cta_sk4`, `gemv_a8_m4`, `gemv_a8_m8`, `gemv_a8_grouped{,_m4}`,
//     `gemv_a8_cta_sk4_grouped{,_m4}`, `gemm_a8{,_splitk,_bm16,_bm16_splitk,_bm64,_bm64_splitk}`,
//     `gemm_a8_bm64_bn128{,_splitk}`).

#include "hix2_metal_common.h"
#include "hix2_metal_fwht.h"
#include "hix2_metal_fitq2_dot.h"
#include "hix2_metal_nax.h"
#include "hix2_metal_reduce.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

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
    static constant constexpr uint32_t V = 16u, W = 4u, Wc = 4u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::V16_LIN;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -384.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ0P75> {
    static constant constexpr uint32_t V = 16u, W = 6u, Wc = 6u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::V16_TERN;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -256.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1> {
    static constant constexpr uint32_t V = 8u, W = 8u, Wc = 8u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::U4_V8;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -1920.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P25> {
    static constant constexpr uint32_t V = 8u, W = 10u, Wc = 10u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q2_V8;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P5> {
    static constant constexpr uint32_t V = 8u, W = 12u, Wc = 12u, kS = 12u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q2_V8;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ1P75> {
    static constant constexpr uint32_t V = 4u, W = 14u, Wc = 14u, kS = 7u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -3840.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ2> {
    static constant constexpr uint32_t V = 4u, W = 16u, Wc = 16u, kS = 8u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -5760.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ2P5> {
    static constant constexpr uint32_t V = 4u, W = 20u, Wc = 20u, kS = 10u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -5760.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ3> {
    static constant constexpr uint32_t V = 4u, W = 24u, Wc = 16u, kS = 8u, L = 32u, fBits = 1u, sc = 1u, delta = 8u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -4864.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ3P5> {
    static constant constexpr uint32_t V = 4u, W = 28u, Wc = 12u, kS = 6u, L = 24u, fBits = 2u, sc = 1u, delta = 4u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q2;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -5376.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ4> {
    static constant constexpr uint32_t V = 4u, W = 32u, Wc = 16u, kS = 8u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -7296.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ4P5> {
    static constant constexpr uint32_t V = 4u, W = 36u, Wc = 20u, kS = 10u, L = 32u, fBits = 2u, sc = 1u, delta = 4u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = -7296.0f / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ5> {
    static constant constexpr uint32_t V = 4u, W = 40u, Wc = 16u, kS = 8u, L = 32u, fBits = 3u, sc = 4u, delta = 7u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = true;
    static constant constexpr float kShiftC = (32768.0f - 29312.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ5P5> {
    static constant constexpr uint32_t V = 4u, W = 44u, Wc = 12u, kS = 6u, L = 24u, fBits = 4u, sc = 3u, delta = 4u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = true;
    static constant constexpr float kShiftC = (32768.0f - 24960.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_FQ6> {
    static constant constexpr uint32_t V = 4u, W = 48u, Wc = 16u, kS = 8u, L = 32u, fBits = 4u, sc = 3u, delta = 4u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q4;
    static constant constexpr bool isPlain8 = false, needsXor80 = true;
    static constant constexpr float kShiftC = (32768.0f - 30720.0f) / 256.0f;
};
template <> struct Fitq2CodeMeta<HIX2_FITQ_CODE_V2_PLAIN8> {
    static constant constexpr uint32_t V = 0u, W = 0u, Wc = 0u, kS = 0u, L = 0u, fBits = 0u, sc = 0u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::PLAIN8;
    static constant constexpr bool isPlain8 = true, needsXor80 = true;
    static constant constexpr float kShiftC = 0.0f;
};

constant constexpr uint32_t kFitq2V4LoId = 0x100u;
constant constexpr uint32_t kFitq2V4HiId = 0x101u;

template <> struct Fitq2CodeMeta<kFitq2V4LoId> {
    static constant constexpr uint32_t V = 4u, W = 0u, Wc = 0u, kS = 0u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q3;
    static constant constexpr bool isPlain8 = false, needsXor80 = false;
    static constant constexpr float kShiftC = 0.0f;
};

template <> struct Fitq2CodeMeta<kFitq2V4HiId> {
    static constant constexpr uint32_t V = 4u, W = 0u, Wc = 0u, kS = 0u, L = 32u, fBits = 0u, sc = 1u, delta = 0u;
    static constant constexpr Fitq2Fam fam = Fitq2Fam::Q4;
    static constant constexpr bool isPlain8 = false, needsXor80 = true;
    static constant constexpr float kShiftC = 0.0f;
};

template <uint32_t CodeId>
static constexpr bool fitq2_is_v4_template() {
    return CodeId == kFitq2V4LoId || CodeId == kFitq2V4HiId;
}

template <uint32_t CodeId>
static inline bool fitq2_matches_code(uint32_t code) {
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

    uint32_t w() const { return meta & 0xFFu; }
    uint32_t wc() const { return (meta >> 8) & 0xFFu; }
    uint32_t ks() const { return wc() >> 1; }
    uint32_t fbits() const { return (meta >> 16) & 0xFu; }
    bool is_aligned16() const { return wc() == 16u; }
    bool is_l24() const { return wc() == 12u; }
    bool is_q3_or_q4() const { return ((meta >> 20) & 1u) != 0u; }
    bool is_q4() const { return ((meta >> 21) & 1u) != 0u; }
};

template <uint32_t CodeId>
static inline Fitq2V4Dyn fitq2_make_v4_dyn(uint32_t code) {
    if constexpr (CodeId == kFitq2V4LoId) {
        const uint32_t idx = code - HIX2_FITQ_CODE_FQ1P75;
        const uint32_t W = (idx == 0u) ? 14u : (12u + 4u * idx);
        const uint32_t Wc = (idx == 4u) ? 12u : (((0x044u >> idx) & 1u) ? 20u : ((idx == 0u) ? 14u : 16u));
        const uint32_t fBits = (idx >= 4u) ? 2u : ((idx == 3u) ? 1u : 0u);
        const uint32_t q3 = ((0x019u >> idx) & 1u) ? 0u : 1u;
        int32_t sh2 = 0;
        switch (idx) {
            case 0u: sh2 = -30; break;
            case 1u: case 2u: sh2 = -45; break;
            case 3u: sh2 = -38; break;
            case 4u: sh2 = -42; break;
            default: sh2 = -57; break;
        }
        Fitq2V4Dyn d;
        d.meta = W | (Wc << 8) | (fBits << 16) | (q3 << 20);
        d.kShiftC = float(sh2) * 0.5f;
        return d;
    } else if constexpr (CodeId == kFitq2V4HiId) {
        const uint32_t idx = code - HIX2_FITQ_CODE_FQ5;
        const uint32_t W = 40u + 4u * idx;
        const uint32_t Wc = (idx == 1u) ? 12u : 16u;
        const uint32_t fBits = (idx == 0u) ? 3u : 4u;
        const uint32_t q4 = (idx == 2u) ? 1u : 0u;
        const int32_t sh2 = (idx == 0u) ? 27 : ((idx == 1u) ? 61 : 16);
        Fitq2V4Dyn d;
        d.meta = W | (Wc << 8) | (fBits << 16) | (1u << 20) | (q4 << 21);
        d.kShiftC = float(sh2) * 0.5f;
        return d;
    } else {
        return Fitq2V4Dyn{0u, 0.0f};
    }
}

static inline uint32_t fitq2_nib(uint32_t u) {
    return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu);
}

static inline float fitq2_apply_sign_word(float v, uint32_t word, uint32_t idx) {
    const uint32_t sbit = ((word >> (idx & 31u)) & 1u) << 31;
    return as_type<float>(as_type<uint32_t>(v) ^ sbit);
}

static inline void fitq2_store_elem(uint64_t out_va, uint64_t off, uint32_t out_f32, float v) {
    if (out_f32 != 0u) {
        reinterpret_cast<device float*>(out_va)[off] = v;
    } else {
        reinterpret_cast<device uint16_t*>(out_va)[off] = hix2_f2h_bits(v);
    }
}

static inline uint2 fitq2_load_h4_bits(device const uint16_t* p) {
    return uint2(
        static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16),
        static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16));
}

static inline void fitq2_load_vec4(uint64_t base_va, uint64_t off, uint32_t is_f32, thread float (&v)[4]) {
    if (is_f32 != 0u) {
        const float4 fv = *reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(base_va) + off);
        v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
    } else {
        const uint2 hv = fitq2_load_h4_bits(reinterpret_cast<device const uint16_t*>(base_va) + off);
        hix2_unpack_h2_word(hv.x, v[0], v[1]);
        hix2_unpack_h2_word(hv.y, v[2], v[3]);
    }
}

static inline void fitq2_store_vec4(uint64_t base_va, uint64_t off, uint32_t is_f32, thread const float (&v)[4]) {
    if (is_f32 != 0u) {
        *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(base_va) + off) =
            float4(v[0], v[1], v[2], v[3]);
    } else {
        reinterpret_cast<device uint2*>(reinterpret_cast<device uint16_t*>(base_va) + off)[0] =
            uint2(hix2_pack_h2_bits(v[0], v[1]), hix2_pack_h2_bits(v[2], v[3]));
    }
}

template <uint32_t CodeId>
static inline float fitq2_desc_unit(device const Hix2FitqDesc* desc) {
    if constexpr (Fitq2CodeMeta<CodeId>::isPlain8) {
        return 1.0f;
    } else {
        return as_type<float>(desc->pad[0]);
    }
}

template <uint32_t CodeId>
static inline float fitq2_blk_contrib(int32_t dot_i32, float unit, float x_sc, int32_t x_sum, float dyn_shift_c = 0.0f) {
    const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn_shift_c : Fitq2CodeMeta<CodeId>::kShiftC;
    const float corr = float(dot_i32) + sh_c * float(x_sum);
    return corr * (unit * x_sc);
}

// Exact float4 FMA path delegated to hix2-kir Metal primitives (hix2_metal_fitq2_dot.h).
template <uint32_t CodeId>
static inline void fitq2_unpack_q_f4(
    thread const uint32_t (&q)[4],
    thread float4& qf0, thread float4& qf1, thread float4& qf2, thread float4& qf3) {
    hix2_metal::kir_metal_fitq2_unpack_q_f4<Fitq2CodeMeta<CodeId>::needsXor80>(q, qf0, qf1, qf2, qf3);
}

static inline float4 fitq2_fma16_u4(float4 qf0, float4 qf1, float4 qf2, float4 qf3, uint4 xv, float4 acc) {
    return hix2_metal::kir_metal_fitq2_fma16_u4(qf0, qf1, qf2, qf3, xv, acc);
}

template <uint32_t CodeId>
static inline float fitq2_blk_contrib_f4(float4 blk_acc, float unit, float x_sc, int32_t x_sum, float dyn_shift_c = 0.0f) {
    const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn_shift_c : Fitq2CodeMeta<CodeId>::kShiftC;
    return hix2_metal::kir_metal_fitq2_blk_contrib_f4(blk_acc, sh_c, unit, x_sc, x_sum);
}

static inline void fitq2_unpack_q_s16(
    thread const uint32_t (&q)[4],
    thread short4& qs0, thread short4& qs1, thread short4& qs2, thread short4& qs3) {
    hix2_metal::kir_metal_fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
}

static inline int32_t fitq2_dot16_s16_u4(short4 qs0, short4 qs1, short4 qs2, short4 qs3, uint4 xv) {
    return hix2_metal::kir_metal_fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xv);
}

template <uint32_t CodeId>
static inline float fitq2_blk_contrib_i32(int32_t dot_i, float unit, float x_sc, int32_t x_sum, float dyn_shift_c = 0.0f) {
    const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn_shift_c : Fitq2CodeMeta<CodeId>::kShiftC;
    return hix2_metal::kir_metal_fitq2_blk_contrib_i32(dot_i, sh_c, unit, x_sc, x_sum);
}

constant constexpr uint32_t kFitq2CoarseK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant constexpr uint32_t kFitq2CoarseK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

struct Fitq2LanePlan {
    uint8_t prev_lane;
    uint8_t j_idx[3];
    uint8_t lane_idx[3];
    uint8_t p_sel[4];
    uint8_t c_sel[4];
    uint8_t rshift[4];
};

static inline Fitq2LanePlan fitq2_make_lane_plan_v4_general(
    uint32_t r, uint32_t half_base, uint32_t Wc, uint32_t kS) {
    Fitq2LanePlan plan{};
    const uint32_t w_min = ((4u * r + 1u) * kS - 1u) >> 5;
    const uint32_t j0_raw = w_min + Wc - 1u;
    const uint32_t j0 = (j0_raw >= Wc) ? (j0_raw - Wc) : j0_raw;
    #pragma unroll
    for (uint32_t k = 0u; k < 3u; ++k) {
        const uint32_t jk = (j0 + k >= Wc) ? (j0 + k - Wc) : (j0 + k);
        plan.j_idx[k] = static_cast<uint8_t>(jk);
        plan.lane_idx[k] = static_cast<uint8_t>(half_base | (jk & 15u));
    }
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t e = (4u * r + p + 1u) * kS;
        const uint32_t w = (e - 1u) >> 5;
        const uint32_t pw = (w + Wc - 1u) % Wc;
        const uint32_t dp = (pw >= j0) ? (pw - j0) : (pw + Wc - j0);
        const uint32_t dc = (w >= j0) ? (w - j0) : (w + Wc - j0);
        plan.p_sel[p] = static_cast<uint8_t>(dp);
        plan.c_sel[p] = static_cast<uint8_t>(dc);
        plan.rshift[p] = static_cast<uint8_t>(32u * (w + 1u) - e);
    }
    return plan;
}

static inline Fitq2LanePlan fitq2_make_lane_plan_v4(uint32_t r, uint32_t half_base, thread const Fitq2V4Dyn& dyn) {
    if (dyn.is_aligned16()) {
        Fitq2LanePlan plan{};
        plan.prev_lane = static_cast<uint8_t>(half_base | ((r + 15u) & 15u));
        return plan;
    }
    return fitq2_make_lane_plan_v4_general(r, half_base, dyn.wc(), dyn.ks());
}

template <uint32_t CodeId>
static inline Fitq2LanePlan fitq2_make_lane_plan(uint32_t r, uint32_t half_base) {
    using M = Fitq2CodeMeta<CodeId>;
    Fitq2LanePlan plan{};
    if constexpr (M::isPlain8) {
        return plan;
    } else if constexpr (M::V == 4u && M::Wc == 16u && M::kS == 8u && M::L == 32u) {
        plan.prev_lane = static_cast<uint8_t>(half_base | ((r + 15u) & 15u));
    } else if constexpr (M::V == 16u) {
        const uint32_t e = (r + 1u) * M::kS;
        const uint32_t w = (e - 1u) >> 5;
        const uint32_t pw = (w + M::Wc - 1u) % M::Wc;
        plan.lane_idx[0] = static_cast<uint8_t>(half_base | pw);
        plan.lane_idx[1] = static_cast<uint8_t>(half_base | w);
        plan.rshift[0] = static_cast<uint8_t>(32u * (w + 1u) - e);
    } else if constexpr (M::V == 8u) {
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t e = (2u * r + s + 1u) * M::kS;
            const uint32_t w = (e - 1u) >> 5;
            const uint32_t pw = (w + M::Wc - 1u) % M::Wc;
            plan.p_sel[s] = static_cast<uint8_t>(half_base | pw);
            plan.c_sel[s] = static_cast<uint8_t>(half_base | w);
            plan.rshift[s] = static_cast<uint8_t>(32u * (w + 1u) - e);
        }
    } else {
        return fitq2_make_lane_plan_v4_general(r, half_base, M::Wc, M::kS);
    }
    return plan;
}

template <uint32_t CodeId, bool RAW_U8>
static inline void fitq2_decode_tile_row(
    device const uint32_t* qdata_u32,
    uint32_t tile_r,
    uint32_t n_rt_16,
    uint32_t kt,
    uint32_t k_cols,
    uint32_t r,
    uint32_t half_base,
    thread const Fitq2LanePlan& plan,
    thread uint32_t (&q)[4]) {
    using M = Fitq2CodeMeta<CodeId>;
    if constexpr (M::isPlain8) {
        const uint64_t row = uint64_t(tile_r) * 16u + r;
        const uint64_t w_off = (row * k_cols >> 2) + uint64_t(kt) * 4u;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t w = qdata_u32[w_off + p];
            q[p] = RAW_U8 ? w : (w ^ 0x80808080u);
        }
        return;
    }

    device const uint32_t* tile_ptr = qdata_u32 + (uint64_t(kt) * n_rt_16 + tile_r) * M::W;

    if constexpr (M::V == 16u) {
        // Direct L1 broadcast reads + 64-bit shift via KIR helper (1.47-1.54x on M5U).
        const uint32_t x = hix2_metal::kir_metal_fitq2_extract_tile_l1(
            tile_ptr, plan.lane_idx[0] & 15u, plan.lane_idx[1] & 15u, plan.rshift[0]);
        const uint32_t a = x * kFitq2CoarseK0[r & 3u];
        const uint32_t src = (M::fam == Fitq2Fam::V16_TERN) ? (a - ((a >> 1) & 0x55555555u)) : a;
        #pragma unroll
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            q[qi] = M::sc * ((src >> (2u * qi)) & 0x03030303u);
        }
        return;
    } else if constexpr (M::V == 8u) {
        const uint32_t phase0 = (r & 1u) << 1;
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t x = hix2_metal::kir_metal_fitq2_extract_tile_l1(
                tile_ptr, plan.p_sel[s] & 15u, plan.c_sel[s] & 15u, plan.rshift[s]);
            const uint32_t a = x * kFitq2CoarseK0[(phase0 + s) & 3u];
            if constexpr (M::fam == Fitq2Fam::U4_V8) {
                q[2u * s + 0u] = M::sc * (a & 0x0F0F0F0Fu);
                q[2u * s + 1u] = M::sc * ((a >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint32_t b = x * kFitq2CoarseK1[(phase0 + s) & 3u];
                q[2u * s + 0u] = M::sc * fitq2_nib(a);
                q[2u * s + 1u] = M::sc * fitq2_nib(b);
            }
        }
        return;
    } else {
        const uint32_t wc0 = (M::V != 4u || (M::Wc == 16u && M::kS == 8u && M::L == 32u))
            ? ((r < M::Wc) ? tile_ptr[r] : 0u)
            : 0u;
        uint32_t wf_r = 0u, wf_a = 0u, wf_b = 0u, wf_c = 0u;
        if constexpr (M::fBits == 1u) {
            wf_a = tile_ptr[M::Wc + (r >> 1)];
        } else if constexpr (M::fBits == 2u) {
            wf_r = tile_ptr[M::Wc + r];
        } else if constexpr (M::fBits == 3u) {
            const uint32_t g3 = 3u * (r >> 1);
            wf_a = tile_ptr[M::Wc + g3 + 0u];
            wf_b = tile_ptr[M::Wc + g3 + 1u];
            wf_c = tile_ptr[M::Wc + g3 + 2u];
        } else if constexpr (M::fBits == 4u) {
            wf_a = tile_ptr[M::Wc + 2u * r + 0u];
            wf_b = tile_ptr[M::Wc + 2u * r + 1u];
        }

        uint32_t raw_arr[4];
        if constexpr (M::Wc == 16u && M::kS == 8u && M::L == 32u) {
            const uint32_t wc_prev = tile_ptr[(r + 15u) & 15u];
            raw_arr[0] = hix2_metal::kir_metal_fitq2_extract_pair64(wc_prev, wc0, 24u);
            raw_arr[1] = hix2_metal::kir_metal_fitq2_extract_pair64(wc_prev, wc0, 16u);
            raw_arr[2] = hix2_metal::kir_metal_fitq2_extract_pair64(wc_prev, wc0, 8u);
            raw_arr[3] = wc0;
        } else if constexpr (M::Wc == 12u && M::kS == 6u && M::L == 24u) {
            const uint32_t rm4 = r & 3u;
            const uint32_t j0 = plan.j_idx[0], j1 = plan.j_idx[1], j2 = plan.j_idx[2];
            const bool ge32 = (rm4 == 0u || rm4 == 3u);
            const uint32_t sh = (rm4 == 0u) ? 8u : ((rm4 == 1u) ? 16u : ((rm4 == 2u) ? 24u : 0u));
            const uint32_t inv_sh = (32u - sh) & 31u;
            const uint32_t a = tile_ptr[ge32 ? j0 : j1];
            const uint32_t b = tile_ptr[ge32 ? j1 : j2];
            const uint32_t c = tile_ptr[j0];
            const uint32_t lo = (sh == 0u) ? b : ((a << inv_sh) | (b >> sh));
            const uint32_t hi = (sh == 0u) ? a : ((c << inv_sh) | (a >> sh));
            raw_arr[0] = (lo >> 18) | (hi << 14);
            raw_arr[1] = (lo >> 12) | (hi << 20);
            raw_arr[2] = (lo >> 6)  | (hi << 26);
            raw_arr[3] = lo;
        } else {
            const uint32_t w0 = tile_ptr[plan.j_idx[0]];
            const uint32_t w1 = tile_ptr[plan.j_idx[1]];
            const uint32_t w2 = tile_ptr[plan.j_idx[2]];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t ps = plan.p_sel[p];
                const uint8_t cs = plan.c_sel[p];
                const uint32_t pw = (ps == 0u) ? w0 : ((ps == 1u) ? w1 : w2);
                const uint32_t cw = (cs == 0u) ? w0 : ((cs == 1u) ? w1 : w2);
                raw_arr[p] = hix2_metal::kir_metal_fitq2_extract_pair64(pw, cw, plan.rshift[p]);
            }
        }

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = (M::L == 24u) ? (raw_arr[p] & 0x00FFFFFFu) : raw_arr[p];
            const uint32_t a = x * kFitq2CoarseK0[p & 3];
            uint32_t c;
            if constexpr (M::fam == Fitq2Fam::Q2) {
                c = fitq2_nib(a);
            } else if constexpr (M::fam == Fitq2Fam::Q3) {
                const uint32_t b = x * kFitq2CoarseK1[p & 3];
                c = fitq2_nib(a) + (b & 0x0F0F0F0Fu);
            } else {
                const uint32_t b = x * kFitq2CoarseK1[p & 3];
                c = fitq2_nib(a) + fitq2_nib(b);
            }
            uint32_t f = 0u;
            if constexpr (M::fBits == 1u) {
                const uint32_t sh = ((r & 1u) << 2) | static_cast<uint32_t>(p);
                f = (wf_a >> sh) & 0x01010101u;
            } else if constexpr (M::fBits == 2u) {
                f = (wf_r >> (2 * p)) & 0x03030303u;
            } else if constexpr (M::fBits == 3u) {
                const uint32_t odd = r & 1u;
                if (p == 0) {
                    f = (odd ? wf_c : wf_a) & 0x07070707u;
                } else if (p == 1) {
                    f = ((odd ? wf_c : wf_a) >> 3) & 0x07070707u;
                } else if (p == 2) {
                    f = odd ? (((wf_a >> 6) & 0x03030303u) | ((wf_b >> 4) & 0x04040404u)) : (wf_b & 0x07070707u);
                } else {
                    f = odd ? (((wf_b >> 7) & 0x01010101u) | ((wf_c >> 5) & 0x06060606u)) : ((wf_b >> 3) & 0x07070707u);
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

template <uint32_t CodeId = kFitq2V4LoId>
static inline void fitq2_decode_tile_row_v4(
    device const uint32_t* qdata_u32,
    uint32_t tile_r,
    uint32_t n_rt_16,
    uint32_t kt,
    uint32_t r,
    uint32_t half_base,
    thread const Fitq2LanePlan& plan,
    thread const Fitq2V4Dyn& dyn,
    thread uint32_t (&q)[4]) {
    const uint32_t W = dyn.w();
    const uint32_t Wc = dyn.wc();
    const uint32_t fb = dyn.fbits();
    device const uint32_t* tile_ptr = qdata_u32 + (uint64_t(kt) * n_rt_16 + tile_r) * W;
    (void)half_base;

    uint32_t raw_arr[4];
    if (dyn.is_aligned16()) {
        const uint32_t wc0 = tile_ptr[r];
        const uint32_t wc_prev = tile_ptr[(r + 15u) & 15u];
        raw_arr[0] = hix2_metal::kir_metal_fitq2_extract_pair64(wc_prev, wc0, 24u);
        raw_arr[1] = hix2_metal::kir_metal_fitq2_extract_pair64(wc_prev, wc0, 16u);
        raw_arr[2] = hix2_metal::kir_metal_fitq2_extract_pair64(wc_prev, wc0, 8u);
        raw_arr[3] = wc0;
    } else {
        const uint32_t w0 = tile_ptr[plan.j_idx[0]];
        const uint32_t w1 = tile_ptr[plan.j_idx[1]];
        const uint32_t w2 = tile_ptr[plan.j_idx[2]];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint8_t ps = plan.p_sel[p];
            const uint8_t cs = plan.c_sel[p];
            const uint32_t pw = (ps == 0u) ? w0 : ((ps == 1u) ? w1 : w2);
            const uint32_t cw = (cs == 0u) ? w0 : ((cs == 1u) ? w1 : w2);
            raw_arr[p] = hix2_metal::kir_metal_fitq2_extract_pair64(pw, cw, plan.rshift[p]);
        }
    }

    const uint32_t mask_x = dyn.is_l24() ? 0x00FFFFFFu : 0xFFFFFFFFu;
    if constexpr (CodeId == kFitq2V4LoId) {
        if (!dyn.is_q3_or_q4()) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t x = raw_arr[p] & mask_x;
                q[p] = fitq2_nib(x * kFitq2CoarseK0[p & 3]);
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t x = raw_arr[p] & mask_x;
                const uint32_t a = x * kFitq2CoarseK0[p & 3];
                const uint32_t b = x * kFitq2CoarseK1[p & 3];
                q[p] = fitq2_nib(a) + (b & 0x0F0F0F0Fu);
            }
        }
    } else {
        const bool is_q4 = dyn.is_q4();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x = raw_arr[p] & mask_x;
            const uint32_t a = x * kFitq2CoarseK0[p & 3];
            const uint32_t b = x * kFitq2CoarseK1[p & 3];
            q[p] = fitq2_nib(a) + (is_q4 ? fitq2_nib(b) : (b & 0x0F0F0F0Fu));
        }
    }

    if constexpr (CodeId == kFitq2V4LoId) {
        if (fb == 0u) return;
        if (fb == 1u) {
            const uint32_t wf_a = tile_ptr[Wc + (r >> 1)];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t sh = ((r & 1u) << 2) | static_cast<uint32_t>(p);
                q[p] += 8u * ((wf_a >> sh) & 0x01010101u);
            }
        } else {
            const uint32_t wf_r = tile_ptr[Wc + r];
            #pragma unroll
            for (int p = 0; p < 4; ++p) q[p] += 4u * ((wf_r >> (2 * p)) & 0x03030303u);
        }
    } else if (fb == 3u) {
        const uint32_t g3 = 3u * (r >> 1);
        const uint32_t wf_a = tile_ptr[Wc + g3 + 0u];
        const uint32_t wf_b = tile_ptr[Wc + g3 + 1u];
        const uint32_t wf_c = tile_ptr[Wc + g3 + 2u];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t s = ((r & 1u) << 2) | static_cast<uint32_t>(p);
            uint32_t f = 0u;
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
            q[p] = (4u * q[p] + 7u * f) ^ 0x80808080u;
        }
    } else {
        const uint32_t wf_a = tile_ptr[Wc + 2u * r + 0u];
        const uint32_t wf_b = tile_ptr[Wc + 2u * r + 1u];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t wsrc = (p < 2) ? wf_a : wf_b;
            const uint32_t f = (p & 1) ? ((wsrc >> 4) & 0x0F0F0F0Fu) : (wsrc & 0x0F0F0F0Fu);
            q[p] = (3u * q[p] + 4u * f) ^ 0x80808080u;
        }
    }
}

// ---------------------------------------------------------------------------
// Shared FWHT + Activation Quantization Helpers
// ---------------------------------------------------------------------------

static inline void fitq2_fwht_block_simd_regs(thread float (&a)[4], uint32_t lane, uint32_t rot_b) {
    hix2_metal::kir_metal_fwht_block_simd_regs(a, lane, rot_b);
}

static inline void fitq2_tg_fwht_chunk(
    threadgroup float* tg_buf, uint32_t chunk_elems, uint32_t rot_in, uint32_t tid) {
    hix2_metal::kir_metal_fwht_tg_norm_inplace<256>(tg_buf, chunk_elems, rot_in, tid);
}

static inline void fitq2_quantize_blk128_simd(
    thread float (&v)[4],
    device uint32_t* out_w,
    device float* out_sc_row,
    device int32_t* out_sum_row,
    uint32_t kb,
    uint32_t col,
    uint32_t k_cols,
    uint32_t lane) {
    float amax = fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3])));
    amax = hix2_metal::kir_metal_wave_max_f32(amax);
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int32_t sum_loc = 0;
    if (col < k_cols) {
        const uint32_t q4 = hix2_metal::kir_metal_pack_i8x4(v[0], v[1], v[2], v[3], inv);
        out_w[col >> 2] = q4;
        sum_loc = hix2_dot_i8x4_s16(q4, 0x01010101u, 0);
    }
    sum_loc = hix2_metal::kir_metal_wave_sum_i32(sum_loc);
    if (lane == 0u) {
        out_sc_row[kb] = sc;
        out_sum_row[kb] = sum_loc;
    }
}

static inline void fitq2_tg_quant_blk128_chunk(
    threadgroup const float* tg_buf,
    device uint32_t* out_w,
    device float* out_sc_row,
    device int32_t* out_sum_row,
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
            const float4 fv = *reinterpret_cast<threadgroup const float4*>(tg_buf + loc);
            v[0] = fv.x; v[1] = fv.y; v[2] = fv.z; v[3] = fv.w;
        }
        fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb0 + b, col, k_cols, lane);
    }
}

static inline float fitq2_kronecker_combine_elem(
    uint32_t b, uint32_t b_sub, float x0, float x1, float x2, float x3) {
    if (b_sub == 2u) {
        constexpr float inv_s2 = 0.7071067811865475f;
        return ((b == 0u) ? (x0 + x1) : (x0 - x1)) * inv_s2;
    }
    const float t0 = x0 + x1;
    const float t1 = x0 - x1;
    const float t2 = x2 + x3;
    const float t3 = x2 - x3;
    const float h = (b == 0u) ? (t0 + t2) : ((b == 1u) ? (t1 + t3) : ((b == 2u) ? (t0 - t2) : (t1 - t3)));
    return h * 0.5f;
}

static inline void fitq2_tg_fwht_quant_finish(
    threadgroup float* tg_buf,
    device uint32_t* out_w,
    device float* out_sc_row,
    device int32_t* out_sum_row,
    uint32_t c0,
    uint32_t chunk,
    uint32_t rot_in,
    bool do_fwht,
    uint32_t k_cols,
    uint32_t tid) {
    if (do_fwht) {
        fitq2_tg_fwht_chunk(tg_buf, chunk, rot_in, tid);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    fitq2_tg_quant_blk128_chunk(tg_buf, out_w, out_sc_row, out_sum_row, c0, chunk, k_cols, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float fitq2_load_x_elem(
    device const uint16_t* xp, device const uint32_t* sig, uint32_t col, uint32_t k_cols) {
    if (col >= k_cols) return 0.0f;
    float v = hix2_h_bits2f(xp[col]);
    if (sig != nullptr) v = fitq2_apply_sign_word(v, sig[col >> 5], col);
    return v;
}

static inline void fitq2_load_unpacked_signed4(
    device const uint16_t* xp,
    device const uint32_t* sig,
    uint32_t col,
    uint32_t k_cols,
    bool apply_sign,
    thread float (&v)[4]) {
    if (col + 3u < k_cols) {
        const uint2 xv = fitq2_load_h4_bits(xp + col);
        hix2_unpack_h2_word(xv.x, v[0], v[1]);
        hix2_unpack_h2_word(xv.y, v[2], v[3]);
        if (apply_sign && sig != nullptr) {
            const uint32_t sw = sig[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col + i);
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = 0.0f;
    }
}

template <typename Load4Fn>
static inline void fitq2_fwht_quant_blk128_simd_cross(
    Load4Fn load4_fn,
    threadgroup float* tg_buf,
    device uint32_t* out_w,
    device float* out_sc_row,
    device int32_t* out_sum_row,
    uint32_t k_cols,
    uint32_t k_blk,
    uint32_t rot_in,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_w = rot_in >> 7;
    const uint32_t g_base = wave & ~(n_w - 1u);
    const uint32_t w_in_g = wave & (n_w - 1u);

    for (uint32_t c0 = 0u; c0 < k_cols; c0 += 1024u) {
        const uint32_t kb = (c0 >> 7) + wave;
        const bool w_active = (kb < k_blk);
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (w_active) {
            load4_fn(c0 + wave * 128u, lane, v);
            fitq2_fwht_block_simd_regs(v, lane, 128u);
            const uint32_t base_loc = wave * 128u + lane * 4u;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) tg_buf[base_loc + i] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (w_active) {
            if (rot_in == 256u) {
                const uint32_t p_loc = (wave ^ 1u) * 128u + lane * 4u;
                const float inv_s2 = 0.7071067811865475f;
                const bool is_hi = (w_in_g != 0u);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float pv = tg_buf[p_loc + i];
                    v[i] = (is_hi ? (pv - v[i]) : (v[i] + pv)) * inv_s2;
                }
            } else {
                float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t j_lim = (rot_in == 512u) ? 4u : 8u;
                const float scale = (rot_in == 512u) ? 0.5f : 0.3535533905932738f;
                for (uint32_t j = 0u; j < j_lim; ++j) {
                    const uint32_t q_loc = (g_base | j) * 128u + lane * 4u;
                    const float sgn = ((popcount(w_in_g & j) & 1u) != 0u) ? -1.0f : 1.0f;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) res[i] += sgn * tg_buf[q_loc + i];
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = res[i] * scale;
            }
            fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb, kb * 128u + lane * 4u, k_cols, lane);
        }
        if (c0 + 1024u < k_cols) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename Load4Fn, typename LoadElemFn>
static inline void fitq2_quant_a8_blk128_run(
    constant Hix2FitqQuantA8Blk128Args& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* tg_buf,
    Load4Fn load4_fn,
    LoadElemFn load_elem_fn) {
    const uint32_t row = tg_id.x;
    if (row >= args.n_rows) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t rot_in = (args.rot_in > 1u) ? args.rot_in : 1u;

    device const uint16_t* xp = reinterpret_cast<device const uint16_t*>(args.x_va) + uint64_t(row) * stride;
    device const uint32_t* sig = (rot_in > 1u && args.sign_in_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(args.sign_in_va)
        : nullptr;
    device uint32_t* out_w = reinterpret_cast<device uint32_t*>(args.out_i8_va) + (uint64_t(row) * k_cols >> 2);
    device float* out_sc_row = reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(row) * k_blk;
    device int32_t* out_sum_row = reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(row) * k_blk;

    if (rot_in <= 128u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4];
            load4_fn(xp, sig, col, k_cols, rot_in > 1u, v);
            fitq2_fwht_block_simd_regs(v, lane, rot_in);
            fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    if ((rot_in == 256u || rot_in == 512u || rot_in == 1024u) && (k_cols & (rot_in - 1u)) == 0u) {
        auto ld = [&](uint32_t col_base, uint32_t ln, thread float (&out4)[4]) {
            load4_fn(xp, sig, col_base + ln * 4u, k_cols, true, out4);
        };
        fitq2_fwht_quant_blk128_simd_cross(ld, tg_buf, out_w, out_sc_row, out_sum_row, k_cols, k_blk, rot_in, tid);
        return;
    }
    if (rot_in <= 4096u) {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            for (uint32_t i = tid; i < chunk; i += 256u) {
                tg_buf[i] = load_elem_fn(xp, sig, c0 + i, k_cols);
            }
            fitq2_tg_fwht_quant_finish(tg_buf, out_w, out_sc_row, out_sum_row, c0, chunk, rot_in, true, k_cols, tid);
        }
    } else {
        const uint32_t b_sub = rot_in >> 12;
        for (uint32_t r0 = 0u; r0 < k_cols; r0 += rot_in) {
            for (uint32_t b = 0u; b < b_sub; ++b) {
                const uint32_t c0 = r0 + b * 4096u;
                for (uint32_t i = tid; i < 4096u; i += 256u) {
                    const float x0 = load_elem_fn(xp, sig, r0 + i, k_cols);
                    const float x1 = load_elem_fn(xp, sig, r0 + 4096u + i, k_cols);
                    const float x2 = (b_sub == 2u) ? 0.0f : load_elem_fn(xp, sig, r0 + 8192u + i, k_cols);
                    const float x3 = (b_sub == 2u) ? 0.0f : load_elem_fn(xp, sig, r0 + 12288u + i, k_cols);
                    tg_buf[i] = fitq2_kronecker_combine_elem(b, b_sub, x0, x1, x2, x3);
                }
                fitq2_tg_fwht_quant_finish(tg_buf, out_w, out_sc_row, out_sum_row, c0, 4096u, 4096u, true, k_cols, tid);
            }
        }
    }
}

kernel void hix2_fitq2_quant_a8_blk128(
    constant Hix2FitqQuantA8Blk128Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_buf[4096];
    fitq2_quant_a8_blk128_run(
        args, tg_id, tid, tg_buf,
        [](device const uint16_t* xp, device const uint32_t* sig, uint32_t col, uint32_t k_cols, bool apply_sign, thread float (&v)[4]) {
            fitq2_load_unpacked_signed4(xp, sig, col, k_cols, apply_sign, v);
        },
        [](device const uint16_t* xp, device const uint32_t* sig, uint32_t col, uint32_t k_cols) {
            return fitq2_load_x_elem(xp, sig, col, k_cols);
        });
}

static inline float fitq2_clamped_relu2_scalar(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    const float z = (clamp_scale > 0.0f) ? (clamp_scale * tanh(v / clamp_scale)) : v;
    return z * z;
}

static inline float fitq2_load_clamped_relu2_elem(
    device const uint16_t* xp, device const uint32_t* sig, uint32_t col, uint32_t k_cols, float clamp_scale) {
    if (col >= k_cols) return 0.0f;
    float v = fitq2_clamped_relu2_scalar(hix2_h_bits2f(xp[col]), clamp_scale);
    if (sig != nullptr) v = fitq2_apply_sign_word(v, sig[col >> 5], col);
    return v;
}

static inline void fitq2_load_clamped_relu2_signed4(
    device const uint16_t* xp,
    device const uint32_t* sig,
    uint32_t col,
    uint32_t k_cols,
    bool apply_sign,
    float clamp_scale,
    thread float (&v)[4]) {
    if (col + 3u < k_cols) {
        const uint2 xv = fitq2_load_h4_bits(xp + col);
        hix2_unpack_h2_word(xv.x, v[0], v[1]);
        hix2_unpack_h2_word(xv.y, v[2], v[3]);
        const uint32_t sw = (apply_sign && sig != nullptr) ? sig[col >> 5] : 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float val = fitq2_clamped_relu2_scalar(v[i], clamp_scale);
            if (apply_sign && sig != nullptr) val = fitq2_apply_sign_word(val, sw, col + i);
            v[i] = val;
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = 0.0f;
    }
}

// Fused Mistral-5 clampedReLU^2 + FITQ 2.0 blk128 activation quant (clamp_scale bit-cast in args._pad).
kernel void hix2_clamped_relu2_fitq2_quant_a8_blk128(
    constant Hix2FitqQuantA8Blk128Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const float clamp_scale = as_type<float>(args._pad);
    threadgroup float tg_buf[4096];
    fitq2_quant_a8_blk128_run(
        args, tg_id, tid, tg_buf,
        [clamp_scale](device const uint16_t* xp, device const uint32_t* sig, uint32_t col, uint32_t k_cols, bool apply_sign, thread float (&v)[4]) {
            fitq2_load_clamped_relu2_signed4(xp, sig, col, k_cols, apply_sign, clamp_scale, v);
        },
        [clamp_scale](device const uint16_t* xp, device const uint32_t* sig, uint32_t col, uint32_t k_cols) {
            return fitq2_load_clamped_relu2_elem(xp, sig, col, k_cols, clamp_scale);
        });
}

static inline int32_t fitq2_resolve_local_eid(int32_t eid_raw, uint32_t packed_expert_mod) {
    if (eid_raw < 0) return -1;
    const uint32_t exp_mod = packed_expert_mod & 0xFFFFu;
    const uint32_t ep_world = (packed_expert_mod >> 16) & 0xFFu;
    const uint32_t ep_rank = (packed_expert_mod >> 24) & 0xFFu;
    const uint32_t eid_u = (exp_mod > 0u) ? (static_cast<uint32_t>(eid_raw) % exp_mod) : static_cast<uint32_t>(eid_raw);
    if (ep_world > 1u && exp_mod > 0u) {
        if ((eid_u % ep_world) != ep_rank) return -1;
        return static_cast<int32_t>(eid_u / ep_world);
    }
    return static_cast<int32_t>(eid_u);
}

template <bool Clamped = false>
static inline void fitq2_swiglu_load_unrot128_group(
    device const uint16_t* gp,
    device const uint16_t* up,
    device const uint32_t* gate_osig,
    uint32_t gate_rot_out,
    device const uint32_t* up_osig,
    uint32_t up_osig_bit_off,
    uint32_t up_rot_out,
    device const uint32_t* w2_isig,
    uint32_t w2_rot_in,
    uint32_t k_cols,
    uint32_t col_base,
    uint32_t lane,
    thread float (&out4)[4],
    float clamp_limit = 0.0f) {
    const uint32_t col = col_base + lane * 4u;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (col + 3u < k_cols) {
        const uint2 gv = fitq2_load_h4_bits(gp + col);
        const uint2 uv = fitq2_load_h4_bits(up + col);
        hix2_unpack_h2_word(gv.x, g[0], g[1]);
        hix2_unpack_h2_word(gv.y, g[2], g[3]);
        hix2_unpack_h2_word(uv.x, u[0], u[1]);
        hix2_unpack_h2_word(uv.y, u[2], u[3]);
    }
    if (gate_rot_out > 1u) {
        fitq2_fwht_block_simd_regs(g, lane, gate_rot_out);
        if (gate_osig != nullptr && col + 3u < k_cols) {
            const uint32_t gs = gate_osig[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) g[i] = fitq2_apply_sign_word(g[i], gs, col + i);
        }
    }
    if (up_rot_out > 1u) {
        fitq2_fwht_block_simd_regs(u, lane, up_rot_out);
        if (up_osig != nullptr && col + 3u < k_cols) {
            const uint32_t ucol = up_osig_bit_off + col;
            const uint32_t us = up_osig[ucol >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) u[i] = fitq2_apply_sign_word(u[i], us, ucol + i);
        }
    }
    const uint32_t isw = (w2_rot_in > 1u && w2_isig != nullptr && col + 3u < k_cols) ? w2_isig[col >> 5] : 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float gi = g[i];
        float ui = u[i];
        if constexpr (Clamped) {
            if (clamp_limit > 0.0f) {
                gi = metal::min(gi, clamp_limit);
                ui = metal::clamp(ui, -clamp_limit, clamp_limit);
            }
        }
        float v = hix2_silu_f32(gi) * ui;
        if constexpr (Clamped) {
            v = hix2_h_bits2f(hix2_f2h_bits(v));
        }
        if (w2_rot_in > 1u && w2_isig != nullptr) v = fitq2_apply_sign_word(v, isw, col + i);
        out4[i] = v;
    }
}

template <bool Clamped = false>
struct Fitq2MetalSwigluLoad4 {
    device const uint16_t* gp;
    device const uint16_t* up;
    device const uint32_t* gate_osig;
    uint32_t gate_rot_out;
    device const uint32_t* up_osig;
    uint32_t up_osig_bit_off;
    uint32_t up_rot_out;
    device const uint32_t* w2_isig;
    uint32_t w2_rot_in;
    uint32_t k_cols;
    float clamp_limit;
    inline void operator()(uint32_t col_base, uint32_t lane, thread float (&out4)[4]) const {
        fitq2_swiglu_load_unrot128_group<Clamped>(
            gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
            w2_isig, w2_rot_in, k_cols, col_base, lane, out4, clamp_limit);
    }
};

template <bool Clamped = false>
static inline void fitq2_swiglu_quant_a8_blk128_core(
    uint64_t gate_up_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint64_t out_sum_va,
    uint32_t p,
    uint32_t k_cols,
    uint32_t k_blk,
    uint32_t stride,
    device const uint32_t* gate_osig,
    uint32_t gate_rot_out,
    device const uint32_t* up_osig,
    uint32_t up_osig_bit_off,
    uint32_t up_rot_out,
    device const uint32_t* w2_isig,
    uint32_t w2_rot_in,
    uint32_t tid,
    threadgroup float* tg_buf,
    float clamp_limit = 0.0f) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(gate_up_va) + uint64_t(p) * stride;
    device const uint16_t* up = gp + k_cols;
    device uint32_t* out_w = reinterpret_cast<device uint32_t*>(out_i8_va) + (uint64_t(p) * k_cols >> 2);
    device float* out_sc_row = reinterpret_cast<device float*>(out_sc_va) + uint64_t(p) * k_blk;
    device int32_t* out_sum_row = reinterpret_cast<device int32_t*>(out_sum_va) + uint64_t(p) * k_blk;

    if (w2_rot_in <= 128u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4];
            fitq2_swiglu_load_unrot128_group<Clamped>(
                gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                w2_isig, w2_rot_in, k_cols, kb * 128u, lane, v, clamp_limit);
            fitq2_fwht_block_simd_regs(v, lane, w2_rot_in);
            fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    if (gate_rot_out <= 128u && up_rot_out <= 128u &&
        (w2_rot_in == 256u || w2_rot_in == 512u || w2_rot_in == 1024u) &&
        (k_cols & (w2_rot_in - 1u)) == 0u) {
        Fitq2MetalSwigluLoad4<Clamped> ld{
            gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
            w2_isig, w2_rot_in, k_cols, clamp_limit,
        };
        fitq2_fwht_quant_blk128_simd_cross(ld, tg_buf, out_w, out_sc_row, out_sum_row, k_cols, k_blk, w2_rot_in, tid);
        return;
    }

    if (w2_rot_in <= 4096u) {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            const uint32_t n_tiles = (chunk + 127u) >> 7;
            for (uint32_t tile = wave; tile < n_tiles; tile += 8u) {
                const uint32_t loc = tile * 128u + lane * 4u;
                const uint32_t col = c0 + loc;
                if (loc < chunk) {
                    float v[4];
                    fitq2_swiglu_load_unrot128_group<Clamped>(
                        gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                        w2_isig, w2_rot_in, k_cols, c0 + tile * 128u, lane, v, clamp_limit);
                    if (col + 3u < k_cols) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) tg_buf[loc + i] = v[i];
                    }
                }
            }
            fitq2_tg_fwht_quant_finish(tg_buf, out_w, out_sc_row, out_sum_row, c0, chunk, w2_rot_in, (w2_rot_in > 1u), k_cols, tid);
        }
    } else {
        const uint32_t b_sub = w2_rot_in >> 12;
        for (uint32_t r0 = 0u; r0 < k_cols; r0 += w2_rot_in) {
            for (uint32_t b = 0u; b < b_sub; ++b) {
                const uint32_t c0 = r0 + b * 4096u;
                for (uint32_t tile = wave; tile < 32u; tile += 8u) {
                    const uint32_t loc = tile * 128u + lane * 4u;
                    float x0[4], x1[4];
                    float x2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float x3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    fitq2_swiglu_load_unrot128_group<Clamped>(
                        gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                        w2_isig, w2_rot_in, k_cols, r0 + tile * 128u, lane, x0, clamp_limit);
                    fitq2_swiglu_load_unrot128_group<Clamped>(
                        gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                        w2_isig, w2_rot_in, k_cols, r0 + 4096u + tile * 128u, lane, x1, clamp_limit);
                    if (b_sub != 2u) {
                        fitq2_swiglu_load_unrot128_group<Clamped>(
                            gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                            w2_isig, w2_rot_in, k_cols, r0 + 8192u + tile * 128u, lane, x2, clamp_limit);
                        fitq2_swiglu_load_unrot128_group<Clamped>(
                            gp, up, gate_osig, gate_rot_out, up_osig, up_osig_bit_off, up_rot_out,
                            w2_isig, w2_rot_in, k_cols, r0 + 12288u + tile * 128u, lane, x3, clamp_limit);
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        tg_buf[loc + i] = fitq2_kronecker_combine_elem(b, b_sub, x0[i], x1[i], x2[i], x3[i]);
                    }
                }
                fitq2_tg_fwht_quant_finish(tg_buf, out_w, out_sc_row, out_sum_row, c0, 4096u, 4096u, true, k_cols, tid);
            }
        }
    }
}

template <bool Clamped>
static inline void fitq2_swiglu_quant_a8_blk128_entry(
    constant Hix2FitqSwigluQuantA8Args& args,
    uint3 tg_id,
    uint tid,
    threadgroup float* tg_buf,
    float clamp_limit) {
    const uint32_t p = tg_id.x;
    if (p >= args.n_pairs) return;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);

    int32_t eid = 0;
    if (args.sorted_ids_va != 0ull) {
        eid = fitq2_resolve_local_eid(
            reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[p], args.expert_mod);
        if (eid < 0) {
            device float* sc_ptr = reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(p) * k_blk;
            device int32_t* sum_ptr = reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(p) * k_blk;
            for (uint32_t kb = tid; kb < k_blk; kb += 256u) {
                sc_ptr[kb] = 0.0f;
                sum_ptr[kb] = 0;
            }
            return;
        }
    }

    uint32_t w13_rot_out = 1u;
    device const uint32_t* w13_osig = nullptr;
    if (args.w13_descs_va != 0ull) {
        device const Hix2FitqDesc* d13 = reinterpret_cast<device const Hix2FitqDesc*>(args.w13_descs_va) + eid;
        w13_rot_out = (d13->rot_out > 1u) ? d13->rot_out : 1u;
        w13_osig = (d13->out_signs_va != 0ull) ? reinterpret_cast<device const uint32_t*>(d13->out_signs_va) : nullptr;
    }

    uint32_t w2_rot_in = 1u;
    device const uint32_t* w2_isig = nullptr;
    if (args.w2_descs_va != 0ull) {
        device const Hix2FitqDesc* d2 = reinterpret_cast<device const Hix2FitqDesc*>(args.w2_descs_va) + eid;
        w2_rot_in = (d2->rot_in > 1u) ? d2->rot_in : 1u;
        w2_isig = (d2->sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(d2->sign_in_va) : nullptr;
    }

    fitq2_swiglu_quant_a8_blk128_core<Clamped>(
        args.gate_up_va, args.out_i8_va, args.out_sc_va, args.out_sum_va,
        p, k_cols, k_blk, stride,
        w13_osig, w13_rot_out, w13_osig, k_cols, w13_rot_out,
        w2_isig, w2_rot_in, tid, tg_buf, clamp_limit);
}

kernel void hix2_fitq2_swiglu_quant_a8_blk128(
    constant Hix2FitqSwigluQuantA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_buf[4096];
    fitq2_swiglu_quant_a8_blk128_entry<false>(args, tg_id, tid, tg_buf, 0.0f);
}

kernel void hix2_fitq2_clamped_swiglu_quant_a8_blk128(
    constant Hix2FitqClampedSwigluQuantA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_buf[4096];
    fitq2_swiglu_quant_a8_blk128_entry<true>(args.swiglu, tg_id, tid, tg_buf, args.limit);
}

kernel void hix2_fitq2_swiglu_quant_a8_blk128_dual(
    constant Hix2FitqSwigluDualQuantA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t p = tg_id.x;
    if (p >= args.n_pairs) return;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);

    uint32_t gate_rot_out = 1u;
    device const uint32_t* gate_osig = nullptr;
    if (args.gate_desc_va != 0ull) {
        device const Hix2FitqDesc* dg = reinterpret_cast<device const Hix2FitqDesc*>(args.gate_desc_va);
        gate_rot_out = (dg->rot_out > 1u) ? dg->rot_out : 1u;
        gate_osig = (dg->out_signs_va != 0ull) ? reinterpret_cast<device const uint32_t*>(dg->out_signs_va) : nullptr;
    }

    uint32_t up_rot_out = 1u;
    device const uint32_t* up_osig = nullptr;
    if (args.up_desc_va != 0ull) {
        device const Hix2FitqDesc* du = reinterpret_cast<device const Hix2FitqDesc*>(args.up_desc_va);
        up_rot_out = (du->rot_out > 1u) ? du->rot_out : 1u;
        up_osig = (du->out_signs_va != 0ull) ? reinterpret_cast<device const uint32_t*>(du->out_signs_va) : nullptr;
    }

    uint32_t w2_rot_in = 1u;
    device const uint32_t* w2_isig = nullptr;
    if (args.w2_desc_va != 0ull) {
        device const Hix2FitqDesc* d2 = reinterpret_cast<device const Hix2FitqDesc*>(args.w2_desc_va);
        w2_rot_in = (d2->rot_in > 1u) ? d2->rot_in : 1u;
        w2_isig = (d2->sign_in_va != 0ull) ? reinterpret_cast<device const uint32_t*>(d2->sign_in_va) : nullptr;
    }

    threadgroup float tg_buf[4096];
    fitq2_swiglu_quant_a8_blk128_core(
        args.gate_up_va, args.out_i8_va, args.out_sc_va, args.out_sum_va,
        p, k_cols, k_blk, stride,
        gate_osig, gate_rot_out, up_osig, 0u, up_rot_out,
        w2_isig, w2_rot_in, tid, tg_buf);
}

// Zero-threadgroup, 128-thread (4-wave) fast path for w2_rot_in <= 128 (matches k_blk=4 exactly).
// Avoids allocating 16 KiB unused TG memory per TG (1.06-1.07x on M5U, bit-exact).
kernel void hix2_fitq2_swiglu_quant_a8_blk128_128t(
    constant Hix2FitqSwigluQuantA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t p = tg_id.x;
    if (p >= args.n_pairs) return;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);
    int32_t eid = 0;
    if (args.sorted_ids_va != 0ull) {
        eid = fitq2_resolve_local_eid(
            reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[p], args.expert_mod);
        if (eid < 0) {
            device float* sc_ptr = reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(p) * k_blk;
            device int32_t* sum_ptr = reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(p) * k_blk;
            for (uint32_t kb = tid; kb < k_blk; kb += 128u) {
                sc_ptr[kb] = 0.0f;
                sum_ptr[kb] = 0;
            }
            return;
        }
    }
    const device Hix2FitqDesc* d13 = (args.w13_descs_va != 0ull)
        ? (reinterpret_cast<device const Hix2FitqDesc*>(args.w13_descs_va) + eid) : nullptr;
    const device Hix2FitqDesc* d2 = (args.w2_descs_va != 0ull)
        ? (reinterpret_cast<device const Hix2FitqDesc*>(args.w2_descs_va) + eid) : nullptr;
    const uint32_t w13_rot_out = (d13 && d13->rot_out > 1u) ? d13->rot_out : 1u;
    const device uint32_t* w13_osig = (d13 && d13->out_signs_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(d13->out_signs_va) : nullptr;
    const uint32_t w2_rot_in = (d2 && d2->rot_in > 1u) ? d2->rot_in : 1u;
    const device uint32_t* w2_isig = (d2 && d2->sign_in_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(d2->sign_in_va) : nullptr;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(args.gate_up_va) + uint64_t(p) * stride;
    device const uint16_t* up = gp + k_cols;
    device uint32_t* out_w = reinterpret_cast<device uint32_t*>(args.out_i8_va) + (uint64_t(p) * k_cols >> 2);
    device float* out_sc_row = reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(p) * k_blk;
    device int32_t* out_sum_row = reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(p) * k_blk;
    for (uint32_t kb = wave; kb < k_blk; kb += 4u) {
        const uint32_t col = kb * 128u + lane * 4u;
        float v[4];
        fitq2_swiglu_load_unrot128_group(
            gp, up, w13_osig, w13_rot_out, w13_osig, k_cols, w13_rot_out,
            w2_isig, w2_rot_in, k_cols, kb * 128u, lane, v);
        fitq2_fwht_block_simd_regs(v, lane, w2_rot_in);
        fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
    }
}

kernel void hix2_fitq2_swiglu_quant_a8_blk128_dual_128t(
    constant Hix2FitqSwigluDualQuantA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t p = tg_id.x;
    if (p >= args.n_pairs) return;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.gate_up_stride != 0u) ? args.gate_up_stride : (2u * k_cols);
    const device Hix2FitqDesc* dg = (args.gate_desc_va != 0ull)
        ? reinterpret_cast<device const Hix2FitqDesc*>(args.gate_desc_va) : nullptr;
    const device Hix2FitqDesc* du = (args.up_desc_va != 0ull)
        ? reinterpret_cast<device const Hix2FitqDesc*>(args.up_desc_va) : nullptr;
    const device Hix2FitqDesc* d2 = (args.w2_desc_va != 0ull)
        ? reinterpret_cast<device const Hix2FitqDesc*>(args.w2_desc_va) : nullptr;
    const uint32_t gate_rot_out = (dg && dg->rot_out > 1u) ? dg->rot_out : 1u;
    const device uint32_t* gate_osig = (dg && dg->out_signs_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(dg->out_signs_va) : nullptr;
    const uint32_t up_rot_out = (du && du->rot_out > 1u) ? du->rot_out : 1u;
    const device uint32_t* up_osig = (du && du->out_signs_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(du->out_signs_va) : nullptr;
    const uint32_t w2_rot_in = (d2 && d2->rot_in > 1u) ? d2->rot_in : 1u;
    const device uint32_t* w2_isig = (d2 && d2->sign_in_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(d2->sign_in_va) : nullptr;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(args.gate_up_va) + uint64_t(p) * stride;
    device const uint16_t* up = gp + k_cols;
    device uint32_t* out_w = reinterpret_cast<device uint32_t*>(args.out_i8_va) + (uint64_t(p) * k_cols >> 2);
    device float* out_sc_row = reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(p) * k_blk;
    device int32_t* out_sum_row = reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(p) * k_blk;
    for (uint32_t kb = wave; kb < k_blk; kb += 4u) {
        const uint32_t col = kb * 128u + lane * 4u;
        float v[4];
        fitq2_swiglu_load_unrot128_group(
            gp, up, gate_osig, gate_rot_out, up_osig, 0u, up_rot_out,
            w2_isig, w2_rot_in, k_cols, kb * 128u, lane, v);
        fitq2_fwht_block_simd_regs(v, lane, w2_rot_in);
        fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
    }
}

kernel void hix2_fitq2_unrot_out(
    constant Hix2FitqUnrotOutArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = tg_id.y;
    if (row >= args.n_rows) return;

    uint32_t rot_out = args.rot_out;
    device const uint32_t* osig = (args.out_signs_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(args.out_signs_va)
        : nullptr;
    if (args.descs_va != 0ull && args.eids_va != 0ull) {
        const int32_t eid = fitq2_resolve_local_eid(
            reinterpret_cast<device const int32_t*>(args.eids_va)[row], args.expert_mod);
        if (eid < 0) return;
        device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va) + eid;
        rot_out = desc->rot_out;
        osig = (desc->out_signs_va != 0ull) ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va) : nullptr;
    }
    if (rot_out <= 1u) return;

    const uint32_t b128 = tg_id.x * 4u + wave;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (b128 * 128u >= args.n_cols) return;

    const uint32_t stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    const uint64_t row_off = uint64_t(row) * stride;
    const bool valid = (col + 3u < args.n_cols);

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) fitq2_load_vec4(args.y_va, row_off + col, args.is_f32, v);

    fitq2_fwht_block_simd_regs(v, lane, rot_out);

    if (valid) {
        if (osig != nullptr) {
            const uint32_t sw = osig[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col + i);
        }
        fitq2_store_vec4(args.y_va, row_off + col, args.is_f32, v);
    }
}

kernel void hix2_fitq2_moe_unrot_reduce(
    constant Hix2FitqMoeUnrotReduceArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tok = tg_id.y;
    if (tok >= args.n_tokens) return;

    const uint32_t b128 = tg_id.x * 4u + wave;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (col + 3u >= args.n_cols) return;

    const uint32_t y_stride = (args.y_stride != 0u) ? args.y_stride : args.n_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : args.n_cols;
    device const int32_t* sids = (args.sorted_ids_va != 0ull)
        ? reinterpret_cast<device const int32_t*>(args.sorted_ids_va)
        : nullptr;
    device const int32_t* eids = reinterpret_cast<device const int32_t*>(args.eids_va);
    device const float* wts = reinterpret_cast<device const float*>(args.weights_va);
    device const Hix2FitqDesc* descs = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t t_base = uint64_t(tok) * args.top_k;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const int32_t pid = (sids != nullptr) ? sids[t_base + k] : static_cast<int32_t>(t_base + k);
        const int32_t eid = fitq2_resolve_local_eid(eids[t_base + k], args.expert_mod);
        if (pid < 0 || eid < 0) continue;
        const float wt = wts[t_base + k];
        const Hix2FitqDesc desc = descs[static_cast<uint32_t>(eid)];
        const uint64_t p_off = uint64_t(pid) * y_stride + col;

        float v[4];
        fitq2_load_vec4(args.y_pairs_va, p_off, args.y_f32, v);
        if (desc.rot_out > 1u) {
            fitq2_fwht_block_simd_regs(v, lane, desc.rot_out);
            if (desc.out_signs_va != 0ull) {
                const uint32_t sw = reinterpret_cast<device const uint32_t*>(desc.out_signs_va)[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col + i);
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[i] += wt * v[i];
    }

    const uint64_t out_off = uint64_t(tok) * out_stride + col;
    if (args.accum != 0u) {
        float prev[4];
        fitq2_load_vec4(args.out_va, out_off, args.out_f32, prev);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) acc[i] += prev[i];
    }
    fitq2_store_vec4(args.out_va, out_off, args.out_f32, acc);
}

kernel void hix2_fitq2_splitk_reduce(
    constant Hix2V5SplitKReduceArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t row = tg_id.x * 256u + tid;
    const uint32_t m = tg_id.y;
    if (row >= args.r_total || m >= args.m_tokens || row >= args.out_stride) return;
    const uint64_t plane_stride = uint64_t(args.m_tokens) * args.r_total;
    const uint64_t elem_off = uint64_t(m) * args.r_total + row;
    device const float* part = reinterpret_cast<device const float*>(args.partial_va);
    float acc = 0.0f;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[uint64_t(z) * plane_stride + elem_off];
    }
    const float rs = (args.row_scale_va != 0ull) ? reinterpret_cast<device const float*>(args.row_scale_va)[row] : 1.0f;
    const float xm = (args.x_sc_va != 0ull) ? reinterpret_cast<device const float*>(args.x_sc_va)[m] : 1.0f;
    fitq2_store_elem(args.out_va, uint64_t(m) * args.out_stride + row, args.out_f32, acc * (rs * xm));
}

kernel void hix2_fitq2_splitk_reduce_unrot(
    constant Hix2FitqSplitKReduceUnrotArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m = tg_id.y;
    if (m >= args.m_tokens) return;

    const uint32_t b128 = tg_id.x * 4u + wave;
    const uint32_t col = b128 * 128u + lane * 4u;
    if (b128 * 128u >= args.r_total) return;

    const bool valid = (col + 3u < args.r_total);
    const uint64_t plane_stride = uint64_t(args.m_tokens) * args.r_total;
    const uint64_t elem_off = uint64_t(m) * args.r_total + col;
    device const float* part = reinterpret_cast<device const float*>(args.partial_va);

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid) {
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            const float4 fv = *reinterpret_cast<device const float4*>(part + uint64_t(z) * plane_stride + elem_off);
            v[0] += fv.x;
            v[1] += fv.y;
            v[2] += fv.z;
            v[3] += fv.w;
        }
        if (args.eff_scale_va != 0ull) {
            const float4 es = *reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(args.eff_scale_va) + col);
            v[0] *= es.x;
            v[1] *= es.y;
            v[2] *= es.z;
            v[3] *= es.w;
        }
    }

    if (args.rot_out > 1u) {
        fitq2_fwht_block_simd_regs(v, lane, args.rot_out);
    }

    if (valid && col + 3u < args.out_stride) {
        if (args.out_signs_va != 0ull) {
            const uint32_t sw = reinterpret_cast<device const uint32_t*>(args.out_signs_va)[col >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col + i);
        }
        fitq2_store_vec4(args.out_va, uint64_t(m) * args.out_stride + col, args.out_f32, v);
    }
}

// ---------------------------------------------------------------------------
// GEMV / Grouped GEMV / GEMM Templates
// ---------------------------------------------------------------------------

template <uint32_t CodeId, uint32_t CtaSk, uint32_t TilesPerTg = 4u, bool FusedUnrot128 = false>
static inline void fitq2_gemv_a8_impl(
    constant Hix2FitqGemvA8Args& args,
    uint32_t rt,
    uint32_t pid,
    uint32_t tid,
    threadgroup float* tg_red) {
    if (pid >= args.m_tokens) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va);
    uint32_t xrow = pid;
    if (!FusedUnrot128 && args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const int32_t eid = fitq2_resolve_local_eid(int32_t(raw_eid), args.expert_mod);
        if (eid < 0) return;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    constexpr uint32_t RowsPerTg = TilesPerTg * 16u;
    constexpr uint32_t WhCount = TilesPerTg / 2u;
    if (rt >= ((desc->r_total + RowsPerTg - 1u) / RowsPerTg)) return;
    if constexpr (CodeId == kFitq2V4LoId && !FusedUnrot128) {
        if (code == HIX2_FITQ_CODE_FQ3P5) { fitq2_gemv_a8_impl<HIX2_FITQ_CODE_FQ3P5, CtaSk, TilesPerTg, false>(args, rt, pid, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ4)   { fitq2_gemv_a8_impl<HIX2_FITQ_CODE_FQ4,   CtaSk, TilesPerTg, false>(args, rt, pid, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ3)   { fitq2_gemv_a8_impl<HIX2_FITQ_CODE_FQ3,   CtaSk, TilesPerTg, false>(args, rt, pid, tid, tg_red); return; }
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t whalf = (WhCount == 1u) ? 0u : (wave & 1u);
    const uint32_t sk_part = (CtaSk > 1u) ? (wave / WhCount) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * TilesPerTg + whalf * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const bool tile_valid = (tile_r < n_rt_16);

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_v4 = reinterpret_cast<device const uint4*>(args.x_i8_va) + uint64_t(xrow) * k_tiles;
    device const float* xsc_row = reinterpret_cast<device const float*>(args.x_sc_va) + uint64_t(xrow) * k_blk;
    device const int32_t* xsum_row = reinterpret_cast<device const int32_t*>(args.x_sum_va) + uint64_t(xrow) * k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);

    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    float acc_f32 = 0.0f;

    if (tile_valid) {
        constexpr bool UseS16 = (!Fitq2CodeMeta<CodeId>::needsXor80 && !Fitq2CodeMeta<CodeId>::isPlain8);
        for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            if constexpr (UseS16) {
                int32_t blk_i = 0;
                for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                    }
                    short4 qs0, qs1, qs2, qs3;
                    fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                    blk_i += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_v4[kt]);
                }
                acc_f32 += fitq2_blk_contrib_i32<CodeId>(blk_i, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
            } else {
                float4 blk_acc = float4(0.0f);
                for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                    }
                    float4 qf0, qf1, qf2, qf3;
                    fitq2_unpack_q_f4<CodeId>(q, qf0, qf1, qf2, qf3);
                    blk_acc = fitq2_fma16_u4(qf0, qf1, qf2, qf3, xi_v4[kt], blk_acc);
                }
                acc_f32 += fitq2_blk_contrib_f4<CodeId>(blk_acc, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
            }
        }
    }

    const float s_row = (tile_valid && col < args.out_stride)
        ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
        : 0.0f;

    if constexpr (CtaSk > 1u) {
        if (sk_part > 0u) hix2_metal::kir_metal_fitq2_splitk_store_tg<CtaSk, WhCount>(tg_red, 0u, sk_part, whalf, lane, acc_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<CtaSk, WhCount>(tg_red, 0u, whalf, lane, acc_f32);
            fitq2_store_elem(args.out_va, uint64_t(pid) * args.out_stride + col, args.out_f32, tot * s_row);
        }
        if constexpr (FusedUnrot128) {
            if (sk_part == 0u) {
                const uint32_t n_b128 = desc->r_total >> 7;
                const uint32_t b128 = rt >> 2;
                const uint32_t col_u = b128 * 128u + lane * 4u;
                const uint64_t off_u = uint64_t(pid) * args.out_stride + col_u;
                hix2_metal::kir_metal_fitq2_atomic_unrot128_wave0(
                    reinterpret_cast<device atomic_uint*>(args.router_ids_va),
                    pid * n_b128 + b128,
                    lane,
                    [&](thread float (&v)[4]) { fitq2_load_vec4(args.out_va, off_u, args.out_f32, v); },
                    [&](thread float (&v)[4]) {
                        if (desc->out_signs_va != 0ull) {
                            const uint32_t sw = reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5];
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col_u + i);
                        }
                    },
                    [&](thread const float (&v)[4]) { fitq2_store_vec4(args.out_va, off_u, args.out_f32, v); });
            }
        }
    } else if (tile_valid && col < args.out_stride) {
        fitq2_store_elem(args.out_va, uint64_t(pid) * args.out_stride + col, args.out_f32, acc_f32 * s_row);
    }
}

template <uint32_t CodeId, uint32_t MMax, uint32_t CtaSk = 1u, uint32_t TilesPerTg = 4u, bool FusedUnrot128 = false>
static inline void fitq2_gemv_a8_multi_dense_impl(
    constant Hix2FitqGemvA8Args& args,
    uint32_t rt,
    uint32_t tid,
    threadgroup float* tg_red) {
    const uint32_t m_tokens = (args.m_tokens < MMax) ? args.m_tokens : MMax;
    if (m_tokens == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va);
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    constexpr uint32_t RowsPerTg = TilesPerTg * 16u;
    constexpr uint32_t WhCount = TilesPerTg / 2u;
    if (rt >= ((desc->r_total + RowsPerTg - 1u) / RowsPerTg)) return;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t whalf = (WhCount == 1u) ? 0u : (wave & 1u);
    const uint32_t sk_part = (CtaSk > 1u) ? (wave / WhCount) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * TilesPerTg + whalf * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const bool tile_valid = (tile_r < n_rt_16);
    if (CtaSk == 1u && !tile_valid) return;

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_base = reinterpret_cast<device const uint4*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    float acc_f32[MMax];
    #pragma unroll
    for (uint32_t m = 0u; m < MMax; ++m) acc_f32[m] = 0.0f;

    if (tile_valid) {
        for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            float4 blk_acc[MMax];
            #pragma unroll
            for (uint32_t m = 0u; m < MMax; ++m) blk_acc[m] = float4(0.0f);
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                if constexpr (fitq2_is_v4_template<CodeId>()) {
                    fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                } else {
                    fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                }
                float4 qf0, qf1, qf2, qf3;
                fitq2_unpack_q_f4<CodeId>(q, qf0, qf1, qf2, qf3);
                #pragma unroll
                for (uint32_t m = 0u; m < MMax; ++m) {
                    if (m < m_tokens) {
                        blk_acc[m] = fitq2_fma16_u4(qf0, qf1, qf2, qf3, xi_base[uint64_t(m) * k_tiles + kt], blk_acc[m]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < MMax; ++m) {
                if (m < m_tokens) {
                    const uint64_t blk_off = uint64_t(m) * k_blk + kb;
                    acc_f32[m] += fitq2_blk_contrib_f4<CodeId>(blk_acc[m], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
                }
            }
        }
    }

    const float s_row = (tile_valid && col < args.out_stride)
        ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
        : 0.0f;
    if constexpr (CtaSk > 1u) {
        if (sk_part > 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < MMax; ++m) {
                if (m < m_tokens) hix2_metal::kir_metal_fitq2_splitk_store_tg<CtaSk, WhCount>(tg_red, m, sk_part, whalf, lane, acc_f32[m]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < MMax; ++m) {
                if (m < m_tokens) {
                    const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<CtaSk, WhCount>(tg_red, m, whalf, lane, acc_f32[m]);
                    fitq2_store_elem(args.out_va, uint64_t(m) * args.out_stride + col, args.out_f32, tot * s_row);
                }
            }
        }
        if constexpr (FusedUnrot128) {
            if (sk_part == 0u) {
                const uint32_t n_b128 = desc->r_total >> 7;
                const uint32_t b128 = rt >> 2;
                const uint32_t col_u = b128 * 128u + lane * 4u;
                const uint32_t sw = (desc->out_signs_va != 0ull)
                    ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5]
                    : 0u;
                #pragma unroll
                for (uint32_t m = 0u; m < MMax; ++m) {
                    if (m < m_tokens) {
                        const uint64_t off_u = uint64_t(m) * args.out_stride + col_u;
                        hix2_metal::kir_metal_fitq2_atomic_unrot128_wave0(
                            reinterpret_cast<device atomic_uint*>(args.router_ids_va),
                            m * n_b128 + b128,
                            lane,
                            [&](thread float (&v)[4]) { fitq2_load_vec4(args.out_va, off_u, args.out_f32, v); },
                            [&](thread float (&v)[4]) {
                                if (desc->out_signs_va != 0ull) {
                                    #pragma unroll
                                    for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col_u + i);
                                }
                            },
                            [&](thread const float (&v)[4]) { fitq2_store_vec4(args.out_va, off_u, args.out_f32, v); });
                    }
                }
            }
        }
    } else if (tile_valid && col < args.out_stride) {
        #pragma unroll
        for (uint32_t m = 0u; m < MMax; ++m) {
            if (m < m_tokens) {
                fitq2_store_elem(args.out_va, uint64_t(m) * args.out_stride + col, args.out_f32, acc_f32[m] * s_row);
            }
        }
    }
}

template <uint32_t CodeId, uint32_t CtaSk, uint32_t MMax, uint32_t TilesPerTg = 4u, uint32_t TgXSlots = 1u>
static inline void fitq2_gemv_a8_grouped_impl(
    constant Hix2FitqGemvA8GroupedArgs& args,
    uint32_t rt,
    uint32_t g_idx,
    uint32_t tid,
    threadgroup float* tg_red,
    threadgroup short4* tg_x = nullptr) {
    const uint32_t n_uniq = reinterpret_cast<device const uint32_t*>(args.num_uniq_va)[0];
    if (g_idx >= n_uniq) return;

    device const Hix2MoeUniqueGroup* grp = reinterpret_cast<device const Hix2MoeUniqueGroup*>(args.groups_va) + g_idx;
    const uint32_t eid = grp->eid;
    const uint32_t m_cnt_raw = grp->count;
    const uint32_t m_cnt = (m_cnt_raw < 8u) ? m_cnt_raw : 8u;
    if (int32_t(eid) < 0 || m_cnt == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    constexpr uint32_t RowsPerTg = TilesPerTg * 16u;
    constexpr uint32_t WhCount = TilesPerTg / 2u;
    if (rt >= ((desc->r_total + RowsPerTg - 1u) / RowsPerTg)) return;
    if constexpr (CodeId == kFitq2V4LoId) {
        if (code == HIX2_FITQ_CODE_FQ3P5) { fitq2_gemv_a8_grouped_impl<HIX2_FITQ_CODE_FQ3P5, CtaSk, MMax, TilesPerTg, TgXSlots>(args, rt, g_idx, tid, tg_red, tg_x); return; }
        if (code == HIX2_FITQ_CODE_FQ4)   { fitq2_gemv_a8_grouped_impl<HIX2_FITQ_CODE_FQ4,   CtaSk, MMax, TilesPerTg, TgXSlots>(args, rt, g_idx, tid, tg_red, tg_x); return; }
        if (code == HIX2_FITQ_CODE_FQ3)   { fitq2_gemv_a8_grouped_impl<HIX2_FITQ_CODE_FQ3,   CtaSk, MMax, TilesPerTg, TgXSlots>(args, rt, g_idx, tid, tg_red, tg_x); return; }
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};

    constexpr uint32_t MChunk = MMax;
    constexpr uint32_t kSecondShift = (MChunk == 4u) ? 0u : 16u;
    const uint32_t op_w0 = reinterpret_cast<device const uint32_t*>(grp->out_pid)[0];
    const uint32_t op_w1 = reinterpret_cast<device const uint32_t*>(grp->out_pid)[1];
    const uint32_t xr_w0 = (args.x_is_pid != 0u) ? op_w0 : reinterpret_cast<device const uint32_t*>(grp->xrow)[0];
    const uint32_t xr_w1 = (args.x_is_pid != 0u) ? op_w1 : reinterpret_cast<device const uint32_t*>(grp->xrow)[1];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t whalf = (WhCount == 1u) ? 0u : (wave & 1u);
    const uint32_t sk_part = (CtaSk > 1u) ? (wave / WhCount) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * TilesPerTg + whalf * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const bool tile_valid = (tile_r < n_rt_16);

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_base = reinterpret_cast<device const uint4*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    const float unit = fitq2_desc_unit<CodeId>(desc);

    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    const float s_row = (tile_valid && col < args.out_stride)
        ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
        : 0.0f;

    // Fast path for singleton groups (~90% of groups at K=3, pairs=32 across 256 experts):
    // skips float4[4] register pressure and per-kt c_cnt branches/bit-extracts.
    if (m_cnt == 1u) {
        const uint32_t xr0 = xr_w0 & 0xFFu;
        const uint32_t op0 = op_w0 & 0xFFu;
        device const uint4* xi_row = xi_base + uint64_t(xr0) * k_tiles;
        device const float* xsc_row = xsc_base + uint64_t(xr0) * k_blk;
        device const int32_t* xsum_row = xsum_base + uint64_t(xr0) * k_blk;
        constexpr bool UseS16 = (!Fitq2CodeMeta<CodeId>::needsXor80 && !Fitq2CodeMeta<CodeId>::isPlain8);
        const bool use_tgx = UseS16 && (tg_x != nullptr) && (k_tiles <= 128u);
        if (use_tgx) {
            if (tid < k_tiles) {
                const uint4 xv = xi_row[tid];
                tg_x[tid * 4u + 0u] = short4(as_type<char4>(xv.x));
                tg_x[tid * 4u + 1u] = short4(as_type<char4>(xv.y));
                tg_x[tid * 4u + 2u] = short4(as_type<char4>(xv.z));
                tg_x[tid * 4u + 3u] = short4(as_type<char4>(xv.w));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float acc0 = 0.0f;
        if (tile_valid) {
            for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
                const uint32_t kt_begin = kb * 8u;
                const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
                if constexpr (UseS16) {
                    int32_t blk_i0 = 0;
                    if (use_tgx) {
                        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                            uint32_t q[4];
                            if constexpr (fitq2_is_v4_template<CodeId>()) {
                                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                            } else {
                                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                            }
                            short4 qs0, qs1, qs2, qs3;
                            fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                            blk_i0 += hix2_metal::kir_metal_fitq2_dot16_s16_tgx(qs0, qs1, qs2, qs3, &tg_x[kt * 4u]);
                        }
                    } else {
                        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                            uint32_t q[4];
                            if constexpr (fitq2_is_v4_template<CodeId>()) {
                                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                            } else {
                                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                            }
                            short4 qs0, qs1, qs2, qs3;
                            fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                            blk_i0 += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_row[kt]);
                        }
                    }
                    acc0 += fitq2_blk_contrib_i32<CodeId>(blk_i0, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
                } else {
                    float4 blk_acc0 = float4(0.0f);
                    for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                        uint32_t q[4];
                        if constexpr (fitq2_is_v4_template<CodeId>()) {
                            fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                        } else {
                            fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                        }
                        float4 qf0, qf1, qf2, qf3;
                        fitq2_unpack_q_f4<CodeId>(q, qf0, qf1, qf2, qf3);
                        blk_acc0 = fitq2_fma16_u4(qf0, qf1, qf2, qf3, xi_row[kt], blk_acc0);
                    }
                    acc0 += fitq2_blk_contrib_f4<CodeId>(blk_acc0, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
                }
            }
        }
        if constexpr (CtaSk > 1u) {
            if (sk_part > 0u) hix2_metal::kir_metal_fitq2_splitk_store_tg<CtaSk, WhCount>(tg_red, 0u, sk_part, whalf, lane, acc0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sk_part == 0u && tile_valid && col < args.out_stride) {
                const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<CtaSk, WhCount>(tg_red, 0u, whalf, lane, acc0);
                fitq2_store_elem(args.out_va, uint64_t(op0) * args.out_stride + col, args.out_f32, tot * s_row);
            }
        } else if (tile_valid && col < args.out_stride) {
            fitq2_store_elem(args.out_va, uint64_t(op0) * args.out_stride + col, args.out_f32, acc0 * s_row);
        }
        return;
    }

    uint32_t m_off = 0u;
    do {
        const uint32_t rem = m_cnt - m_off;
        const uint32_t c_cnt = (rem < MChunk) ? rem : MChunk;
        const uint32_t xr_lo = (m_off == 0u) ? xr_w0 : (xr_w1 >> kSecondShift);
        const uint32_t xr_hi = (MChunk > 4u && m_off == 0u) ? xr_w1 : 0u;
        const uint32_t op_lo = (m_off == 0u) ? op_w0 : (op_w1 >> kSecondShift);
        const uint32_t op_hi = (MChunk > 4u && m_off == 0u) ? op_w1 : 0u;

        float acc_f32[MChunk];
        #pragma unroll
        for (uint32_t m = 0u; m < MChunk; ++m) acc_f32[m] = 0.0f;

        constexpr bool UseS16 = (!Fitq2CodeMeta<CodeId>::needsXor80 && !Fitq2CodeMeta<CodeId>::isPlain8);
        const bool use_tgx_m = UseS16 && (TgXSlots >= 4u) && (tg_x != nullptr) && (k_tiles <= 128u);
        threadgroup half4* tg_x_h = reinterpret_cast<threadgroup half4*>(tg_x);
        if (use_tgx_m) {
            if (tid < k_tiles) {
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (m < c_cnt) {
                        const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                        const uint4 xv = xi_base[uint64_t(xr) * k_tiles + tid];
                        tg_x_h[m * 512u + tid * 4u + 0u] = half4(as_type<char4>(xv.x));
                        tg_x_h[m * 512u + tid * 4u + 1u] = half4(as_type<char4>(xv.y));
                        tg_x_h[m * 512u + tid * 4u + 2u] = half4(as_type<char4>(xv.z));
                        tg_x_h[m * 512u + tid * 4u + 3u] = half4(as_type<char4>(xv.w));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tile_valid) {
            for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
                const uint32_t kt_begin = kb * 8u;
                const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
                if constexpr (UseS16) {
                    if (use_tgx_m) {
                        float bf[MChunk];
                        #pragma unroll
                        for (uint32_t m = 0u; m < MChunk; ++m) bf[m] = 0.0f;
                        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                            uint32_t q[4];
                            if constexpr (fitq2_is_v4_template<CodeId>()) {
                                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                            } else {
                                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                            }
                            const half4 q0 = half4(as_type<uchar4>(q[0]));
                            const half4 q1 = half4(as_type<uchar4>(q[1]));
                            const half4 q2 = half4(as_type<uchar4>(q[2]));
                            const half4 q3 = half4(as_type<uchar4>(q[3]));
                            #pragma unroll
                            for (uint32_t m = 0u; m < MChunk; ++m) {
                                if (m < c_cnt) {
                                    threadgroup const half4* xp = &tg_x_h[m * 512u + kt * 4u];
                                    const half4 ah = fma(q0, xp[0], fma(q1, xp[1], fma(q2, xp[2], q3 * xp[3])));
                                    bf[m] += (float(ah.x) + float(ah.y)) + (float(ah.z) + float(ah.w));
                                }
                            }
                        }
                        const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn.kShiftC : Fitq2CodeMeta<CodeId>::kShiftC;
                        #pragma unroll
                        for (uint32_t m = 0u; m < MChunk; ++m) {
                            if (m < c_cnt) {
                                const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                                acc_f32[m] += (bf[m] + sh_c * float(xsum_base[blk_off])) * (unit * xsc_base[blk_off]);
                            }
                        }
                    } else {
                        int32_t blk_i[MChunk];
                        #pragma unroll
                        for (uint32_t m = 0u; m < MChunk; ++m) blk_i[m] = 0;
                        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                            uint32_t q[4];
                            if constexpr (fitq2_is_v4_template<CodeId>()) {
                                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                            } else {
                                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                            }
                            short4 qs0, qs1, qs2, qs3;
                            fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                            #pragma unroll
                            for (uint32_t m = 0u; m < MChunk; ++m) {
                                if (m < c_cnt) {
                                    const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                    blk_i[m] += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_base[uint64_t(xr) * k_tiles + kt]);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t m = 0u; m < MChunk; ++m) {
                            if (m < c_cnt) {
                                const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                                acc_f32[m] += fitq2_blk_contrib_i32<CodeId>(blk_i[m], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
                            }
                        }
                    }
                } else {
                    float4 blk_acc[MChunk];
                    #pragma unroll
                    for (uint32_t m = 0u; m < MChunk; ++m) blk_acc[m] = float4(0.0f);
                    for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                        uint32_t q[4];
                        if constexpr (fitq2_is_v4_template<CodeId>()) {
                            fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                        } else {
                            fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                        }
                        float4 qf0, qf1, qf2, qf3;
                        fitq2_unpack_q_f4<CodeId>(q, qf0, qf1, qf2, qf3);
                        #pragma unroll
                        for (uint32_t m = 0u; m < MChunk; ++m) {
                            if (m < c_cnt) {
                                const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                                blk_acc[m] = fitq2_fma16_u4(qf0, qf1, qf2, qf3, xi_base[uint64_t(xr) * k_tiles + kt], blk_acc[m]);
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t m = 0u; m < MChunk; ++m) {
                        if (m < c_cnt) {
                            const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                            const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                            acc_f32[m] += fitq2_blk_contrib_f4<CodeId>(blk_acc[m], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
                        }
                    }
                }
            }
        }

        if constexpr (CtaSk > 1u) {
            if (sk_part > 0u) {
                #pragma unroll
                for (uint32_t m = 0u; m < MChunk; ++m) {
                    if (m < c_cnt) hix2_metal::kir_metal_fitq2_splitk_store_tg<CtaSk, WhCount>(tg_red, m, sk_part, whalf, lane, acc_f32[m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sk_part == 0u && tile_valid && col < args.out_stride) {
                #pragma unroll
                for (uint32_t m = 0u; m < MChunk; ++m) {
                    if (m < c_cnt) {
                        const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                        const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<CtaSk, WhCount>(tg_red, m, whalf, lane, acc_f32[m]);
                        fitq2_store_elem(args.out_va, uint64_t(op) * args.out_stride + col, args.out_f32, tot * s_row);
                    }
                }
            }
            if (m_off + MChunk < m_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (tile_valid && col < args.out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < MChunk; ++m) {
                if (m < c_cnt) {
                    const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    fitq2_store_elem(args.out_va, uint64_t(op) * args.out_stride + col, args.out_f32, acc_f32[m] * s_row);
                }
            }
        }

        m_off += MChunk;
    } while (m_off < m_cnt);
}

template <uint32_t CodeId, bool SplitK, uint32_t BM>
static inline void fitq2_gemm_a8_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup int32_t* tg_c,
    threadgroup uint32_t* out_pid_tg,
    threadgroup uint32_t* src_row_tg) {
    constexpr uint32_t BN = (BM == 16u) ? 128u : 64u;
    constexpr uint32_t CTA_THREADS = (BM == 64u) ? 256u : 128u;
    const uint32_t split_k = SplitK ? ((args.split_k > 1u) ? args.split_k : 1u) : 1u;
    const uint32_t z = SplitK ? tg_id.z : 0u;
    if (SplitK && z >= split_k) return;

    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    const uint32_t rt = tg_id.y;
    if (is_moe) {
        const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
        if (tg_id.x >= n_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tg_id.x];
        eid = (args.expert_mod > 0u) ? (uint32_t(ci.eid) % args.expert_mod) : 0u;
        start = uint32_t(ci.start);
        count = uint32_t(ci.count);
        if (count == 0u) return;
        if (count > BM) count = BM;
    } else {
        const uint32_t m0 = tg_id.x * BM;
        if (m0 >= args.pairs) return;
        start = m0;
        const uint32_t rem = args.pairs - m0;
        count = (rem < BM) ? rem : BM;
    }

    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t n_rt_cta = (BM == 16u) ? ((desc->r_total + 127u) >> 7) : ((desc->r_total + 63u) >> 6);
    if (rt >= n_rt_cta) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t kb_begin = SplitK ? ((k_blk * z) / split_k) : 0u;
    const uint32_t kb_end = SplitK ? ((k_blk * (z + 1u)) / split_k) : k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t n_rt_16 = desc->r_total >> 4;

    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint32_t* xi_base = reinterpret_cast<device const uint32_t*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);

    if (tid < BM) {
        if (tid < count) {
            const uint32_t pid = is_moe
                ? reinterpret_cast<device const uint32_t*>(args.sorted_ids_va)[start + tid]
                : (start + tid);
            out_pid_tg[tid] = pid;
            src_row_tg[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
        } else {
            out_pid_tg[tid] = 0u;
            src_row_tg[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint32_t OUT_ELEMS = BM * BN;
    constexpr uint32_t OUT_PER_T = OUT_ELEMS / CTA_THREADS;
    float facc[OUT_PER_T];
    #pragma unroll
    for (uint32_t i = 0u; i < OUT_PER_T; ++i) facc[i] = 0.0f;

    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    const uint32_t r_tile_base = (BM == 16u) ? (rt * 8u) : (rt * 4u);
    const uint32_t n_rt_local = BN >> 4; // 8 for BM=16, 4 for BM=32/64

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;

#if HIX2_METAL_HAS_NAX
        using GemmI8 = hix2_metal::KirMetalNaxGemmI8<int(BM), int(BN), 32, int(CTA_THREADS / 32u), 1>;
        typename GemmI8::op_type op;
        auto cT = op.template get_destination_cooperative_tensor<
            typename GemmI8::tg_tensor_a, typename GemmI8::tg_tensor_b, int32_t>();
        GemmI8::zero_coop_tensor(cT);
#else
        int32_t acc_kb[OUT_PER_T];
        #pragma unroll
        for (uint32_t i = 0u; i < OUT_PER_T; ++i) acc_kb[i] = 0;
#endif

        for (uint32_t kt0 = kt_b; kt0 < kt_e; kt0 += 2u) {
            const uint32_t n_kt_step = ((kt_e - kt0) < 2u) ? (kt_e - kt0) : 2u;
            const uint32_t n_kw_step = n_kt_step * 4u;

            // Stage A[BM, 32] (BM * 8 uint32 words).
            constexpr uint32_t A_WORDS = (BM * 8u) / CTA_THREADS;
            #pragma unroll
            for (uint32_t rep = 0u; rep < A_WORDS; ++rep) {
                const uint32_t idx = tid + rep * CTA_THREADS;
                const uint32_t am = idx >> 3;
                const uint32_t akw = idx & 7u;
                uint32_t av = 0u;
                if (am < count && akw < n_kw_step) {
                    av = xi_base[uint64_t(src_row_tg[am]) * k_words + uint64_t(kt0) * 4u + akw];
                }
                *reinterpret_cast<threadgroup uint32_t*>(tg_a + am * 32u + akw * 4u) = av;
            }

            // Stage B[BN, 32]: decode 2 K-tiles x n_rt_local R-tiles using 16-lane half-warps.
            constexpr uint32_t B_TILES = n_rt_local * 2u;
            constexpr uint32_t HW_PER_CTA = CTA_THREADS / 16u;
            const uint32_t hw = tid >> 4;
            for (uint32_t bt = hw; bt < B_TILES; bt += HW_PER_CTA) {
                const uint32_t rtl = bt >> 1;
                const uint32_t ktl = bt & 1u;
                const uint32_t tile_r = r_tile_base + rtl;
                uint32_t q[4] = {0u, 0u, 0u, 0u};
                if (tile_r < n_rt_16 && ktl < n_kt_step) {
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt0 + ktl, r, half_base, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(
                            qdata_u32, tile_r, n_rt_16, kt0 + ktl, k_cols, r, half_base, plan, q);
                    }
                }
                const uint32_t brow = rtl * 16u + r;
                const uint32_t bcol = ktl * 16u;
                threadgroup uint32_t* bp = reinterpret_cast<threadgroup uint32_t*>(tg_b + brow * 32u + bcol);
                bp[0] = q[0];
                bp[1] = q[1];
                bp[2] = q[2];
                bp[3] = q[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if HIX2_METAL_HAS_NAX
            GemmI8::run_tg(op, tg_a, tg_b, cT);
#else
            #pragma unroll
            for (uint32_t i = 0u; i < OUT_PER_T; ++i) {
                const uint32_t out_idx = tid + i * CTA_THREADS;
                const uint32_t lm = out_idx / BN;
                const uint32_t ln = out_idx % BN;
                int32_t sum = 0;
                threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + lm * 32u);
                threadgroup const uint32_t* b_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b + ln * 32u);
                #pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) {
                    sum = hix2_dot_i8x4_s16(b_w[kk], a_w[kk], sum);
                }
                acc_kb[i] += sum;
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#if HIX2_METAL_HAS_NAX
        GemmI8::store_tg(cT, tg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        (void)tg_c;
#endif
        #pragma unroll
        for (uint32_t i = 0u; i < OUT_PER_T; ++i) {
            const uint32_t out_idx = tid + i * CTA_THREADS;
            const uint32_t lm = out_idx / BN;
            if (lm < count) {
                const uint64_t blk_off = uint64_t(src_row_tg[lm]) * k_blk + kb;
#if HIX2_METAL_HAS_NAX
                const int32_t dot_v = tg_c[out_idx];
#else
                const int32_t dot_v = acc_kb[i];
#endif
                facc[i] += fitq2_blk_contrib<CodeId>(dot_v, unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
            }
        }
#if HIX2_METAL_HAS_NAX
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

    device const float* eff_sc_ptr = reinterpret_cast<device const float*>(desc->eff_scale_va);
    const uint64_t plane_off = SplitK ? (uint64_t(z) * args.pairs * desc->r_total) : 0ull;
    const uint32_t row_stride = SplitK ? desc->r_total : args.out_stride;
    const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
    const uint32_t max_col = SplitK
        ? desc->r_total
        : ((args.out_stride < desc->r_total) ? args.out_stride : desc->r_total);

    #pragma unroll
    for (uint32_t i = 0u; i < OUT_PER_T; ++i) {
        const uint32_t out_idx = tid + i * CTA_THREADS;
        const uint32_t lm = out_idx / BN;
        const uint32_t ln = out_idx % BN;
        const uint32_t col = rt * BN + ln;
        if (lm < count && col < max_col) {
            const float es = (!SplitK) ? eff_sc_ptr[col] : 1.0f;
            const uint32_t op = out_pid_tg[lm];
            fitq2_store_elem(args.out_va, plane_off + uint64_t(op) * row_stride + col, eff_f32, facc[i] * es);
        }
    }
    (void)wave;
}

static inline float fitq2_code_shift_c(uint32_t code);

#if HIX2_METAL_HAS_NAX
// Metal 4 NAX BK=128 fast path for BM=64, BN=128 MoE/dense GEMM (non-SplitK, k_cols % 128 == 0).
// Eliminates tg_c round-trips (direct fT0/fT1 coop tensors), drops barriers 12 -> 2 per kb=128 block,
// and caches per-row xsc/xsum in tg_sc/tg_sm with branchless CAP=16 accumulation (1.96-2.15x on M5U).
template <uint32_t CodeId>
static inline void fitq2_gemm_bm64_bn128_bk128_nax_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup float* tg_sc,
    threadgroup float* tg_sm,
    threadgroup uint32_t* out_pid_tg,
    threadgroup uint32_t* src_row_tg) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t CTA_THREADS = 256u;
    constexpr uint32_t CAP = 32u;

    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    const uint32_t rt = tg_id.y;
    if (is_moe) {
        const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
        if (tg_id.x >= n_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tg_id.x];
        eid = (args.expert_mod > 0u) ? (uint32_t(ci.eid) % args.expert_mod) : 0u;
        start = uint32_t(ci.start);
        count = uint32_t(ci.count);
        if (count == 0u) return;
        if (count > BM) count = BM;
    } else {
        const uint32_t m0 = tg_id.x * BM;
        if (m0 >= args.pairs) return;
        start = m0;
        const uint32_t rem = args.pairs - m0;
        count = (rem < BM) ? rem : BM;
    }

    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    if (rt >= ((desc->r_total + 127u) >> 7)) return;

    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn.kShiftC : fitq2_code_shift_c(code);
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_blk = k_cols >> 7;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t lane = tid & 31u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint32_t* xi_base = reinterpret_cast<device const uint32_t*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);

    if (tid < BM) {
        if (tid < count) {
            const uint32_t pid = is_moe
                ? reinterpret_cast<device const uint32_t*>(args.sorted_ids_va)[start + tid]
                : (start + tid);
            out_pid_tg[tid] = pid;
            src_row_tg[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
        } else {
            out_pid_tg[tid] = 0u;
            src_row_tg[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using GemmI8 = hix2_metal::KirMetalNaxTileSpec<64, 128, 128, 8, int8_t, int8_t, int32_t, false, true, false, 1, 0>;
    typename GemmI8::op_type op;
    auto cT = op.template get_destination_cooperative_tensor<typename GemmI8::tg_tensor_a, typename GemmI8::tg_tensor_b, int32_t>();
    auto fT = op.template get_destination_cooperative_tensor<typename GemmI8::tg_tensor_a, typename GemmI8::tg_tensor_b, float>();
    uint32_t lm_arr[CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        fT[i] = 0.0f;
        lm_arr[i] = uint32_t(cT.get_multidimensional_index(i)[1]);
    }

    const uint32_t hw = tid >> 4;
    const uint32_t r_tile_base = rt * 8u;
    for (uint32_t kb = 0u; kb < k_blk; ++kb) {
        const uint32_t kt0 = kb * 8u;
        if (tid < count) {
            const uint64_t bo = uint64_t(src_row_tg[tid]) * k_blk + kb;
            const float sc = unit * xsc_base[bo];
            tg_sc[tid] = sc;
            tg_sm[tid] = (sh_c * sc) * float(xsum_base[bo]);
        } else if (tid < BM) {
            tg_sc[tid] = 0.0f;
            tg_sm[tid] = 0.0f;
        }
        #pragma unroll
        for (uint32_t rep = 0u; rep < 2u; ++rep) {
            const uint32_t idx = tid + rep * CTA_THREADS;
            const uint32_t am = idx >> 3;
            const uint32_t ak4 = idx & 7u;
            const uint4 av = (am < count)
                ? *reinterpret_cast<device const uint4*>(xi_base + uint64_t(src_row_tg[am]) * k_words + uint64_t(kt0) * 4u + ak4 * 4u)
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(tg_a + am * 128u + ak4 * 16u) = av;
        }
        #pragma unroll
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            const uint32_t ti = hw + bi * 16u;
            const uint32_t rtl = ti >> 3;
            const uint32_t ktl = ti & 7u;
            const uint32_t tile_r = r_tile_base + rtl;
            uint32_t q[4] = {0u, 0u, 0u, 0u};
            if (tile_r < n_rt_16) {
                if constexpr (fitq2_is_v4_template<CodeId>()) {
                    fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt0 + ktl, r, half_base, plan, dyn, q);
                } else {
                    fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt0 + ktl, k_cols, r, half_base, plan, q);
                }
            }
            threadgroup uint32_t* bp = reinterpret_cast<threadgroup uint32_t*>(
                tg_b + (rtl * 16u + r) * 128u + ktl * 16u);
            bp[0] = q[0]; bp[1] = q[1]; bp[2] = q[2]; bp[3] = q[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT);
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            const uint32_t lm = lm_arr[i];
            fT[i] += fma(float(cT[i]), tg_sc[lm], tg_sm[lm]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* eff_sc_ptr = reinterpret_cast<device const float*>(desc->eff_scale_va);
    const uint32_t row_stride = args.out_stride;
    const uint32_t eff_f32 = args.out_f32;
    const uint32_t max_col = (row_stride < desc->r_total) ? row_stride : desc->r_total;

    if (((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u) &&
        desc->rot_out == 128u && (desc->r_total & 127u) == 0u && (row_stride & 3u) == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Reuse tg_a (8 KiB) as tg_unrot (8 * 128 * 4 = 4 KiB).
        threadgroup float* tg_unrot = reinterpret_cast<threadgroup float*>(tg_a);
        const uint32_t wave = tid >> 5;
        device const uint32_t* osig_ptr = (desc->out_signs_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)
            : nullptr;
        const uint32_t ucol = rt * 128u + lane * 4u;
        const bool uvalid = (ucol + 3u < max_col);
        const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
        for (uint32_t m_start = 0u; m_start < count; m_start += 8u) {
            const uint32_t m_hi = ((count - m_start) < 8u) ? (count - m_start) : 8u;
            #pragma unroll
            for (uint16_t i = 0u; i < CAP; ++i) {
                auto coord = fT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(coord[1]);
                const uint32_t ln = uint32_t(coord[0]);
                if (lm >= m_start && lm < m_start + m_hi) {
                    const uint32_t rm = lm - m_start;
                    const uint32_t col = rt * 128u + ln;
                    tg_unrot[rm * 128u + ln] = (col < max_col) ? (fT[i] * eff_sc_ptr[col]) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t rm = wave; rm < m_hi; rm += 8u) {
                threadgroup const float* up = tg_unrot + rm * 128u + lane * 4u;
                float v[4] = {up[0], up[1], up[2], up[3]};
                fitq2_fwht_block_simd_regs(v, lane, 128u);
                if (uvalid) {
                    if (osig_ptr != nullptr) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], usig, ucol + i);
                    }
                    const uint32_t op_id = out_pid_tg[m_start + rm];
                    fitq2_store_vec4(args.out_va, uint64_t(op_id) * row_stride + ucol, eff_f32, v);
                }
            }
            if (m_start + 8u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        auto coord = fT.get_multidimensional_index(i);
        const uint32_t lm = uint32_t(coord[1]);
        const uint32_t ln = uint32_t(coord[0]);
        if (lm < count) {
            const uint32_t op_id = out_pid_tg[lm];
            const uint32_t col = rt * 128u + ln;
            if (col < max_col) {
                fitq2_store_elem(args.out_va, uint64_t(op_id) * row_stride + col, eff_f32, fT[i] * eff_sc_ptr[col]);
            }
        }
    }
}
#endif

template <uint32_t CodeId, bool SplitK>
static inline void fitq2_gemm_bm64_bn128_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b0,
    threadgroup int8_t* tg_b1,
    threadgroup int32_t* tg_c,
    threadgroup uint32_t* out_pid_tg,
    threadgroup uint32_t* src_row_tg) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t CTA_THREADS = 256u;
    const uint32_t split_k = SplitK ? ((args.split_k > 1u) ? args.split_k : 1u) : 1u;
    const uint32_t z = SplitK ? tg_id.z : 0u;
    if (SplitK && z >= split_k) return;

    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    const uint32_t rt = tg_id.y;
    if (is_moe) {
        const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
        if (tg_id.x >= n_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tg_id.x];
        eid = (args.expert_mod > 0u) ? (uint32_t(ci.eid) % args.expert_mod) : 0u;
        start = uint32_t(ci.start);
        count = uint32_t(ci.count);
        if (count == 0u) return;
        if (count > BM) count = BM;
    } else {
        const uint32_t m0 = tg_id.x * BM;
        if (m0 >= args.pairs) return;
        start = m0;
        const uint32_t rem = args.pairs - m0;
        count = (rem < BM) ? rem : BM;
    }

    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    if (rt >= ((desc->r_total + 127u) >> 7)) return;

    const uint32_t lane = tid & 31u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t kb_begin = SplitK ? ((k_blk * z) / split_k) : 0u;
    const uint32_t kb_end = SplitK ? ((k_blk * (z + 1u)) / split_k) : k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const uint32_t n_rt_16 = desc->r_total >> 4;

    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint32_t* xi_base = reinterpret_cast<device const uint32_t*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);

    if (tid < BM) {
        if (tid < count) {
            const uint32_t pid = is_moe
                ? reinterpret_cast<device const uint32_t*>(args.sorted_ids_va)[start + tid]
                : (start + tid);
            out_pid_tg[tid] = pid;
            src_row_tg[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
        } else {
            out_pid_tg[tid] = 0u;
            src_row_tg[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint32_t HALF_ELEMS = 64u * 64u;
    constexpr uint32_t PER_T = HALF_ELEMS / CTA_THREADS; // 16
    float facc0[PER_T];
    float facc1[PER_T];
    #pragma unroll
    for (uint32_t i = 0u; i < PER_T; ++i) {
        facc0[i] = 0.0f;
        facc1[i] = 0.0f;
    }

    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    const uint32_t r_tile_base = rt * 8u;
    const uint32_t hw = tid >> 4;
    const uint32_t rtl = hw >> 1;
    const uint32_t ktl = hw & 1u;

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        const uint32_t kt_b = kb * 8u;
        const uint32_t kt_e = ((kt_b + 8u) < k_tiles) ? (kt_b + 8u) : k_tiles;

#if HIX2_METAL_HAS_NAX
        using GemmI8 = hix2_metal::KirMetalNaxGemmI8<64, 64, 32, 8, 1>;
        typename GemmI8::op_type op;
        auto cT0 = op.template get_destination_cooperative_tensor<
            typename GemmI8::tg_tensor_a, typename GemmI8::tg_tensor_b, int32_t>();
        auto cT1 = op.template get_destination_cooperative_tensor<
            typename GemmI8::tg_tensor_a, typename GemmI8::tg_tensor_b, int32_t>();
        GemmI8::zero_coop_tensor(cT0);
        GemmI8::zero_coop_tensor(cT1);
#else
        int32_t acc_kb0[PER_T];
        int32_t acc_kb1[PER_T];
        #pragma unroll
        for (uint32_t i = 0u; i < PER_T; ++i) {
            acc_kb0[i] = 0;
            acc_kb1[i] = 0;
        }
#endif

        for (uint32_t kt0 = kt_b; kt0 < kt_e; kt0 += 2u) {
            const uint32_t n_kt_step = ((kt_e - kt0) < 2u) ? (kt_e - kt0) : 2u;
            const uint32_t n_kw_step = n_kt_step * 4u;

            #pragma unroll
            for (uint32_t rep = 0u; rep < 2u; ++rep) {
                const uint32_t idx = tid + rep * CTA_THREADS;
                const uint32_t am = idx >> 3;
                const uint32_t akw = idx & 7u;
                uint32_t av = 0u;
                if (am < count && akw < n_kw_step) {
                    av = xi_base[uint64_t(src_row_tg[am]) * k_words + uint64_t(kt0) * 4u + akw];
                }
                *reinterpret_cast<threadgroup uint32_t*>(tg_a + am * 32u + akw * 4u) = av;
            }

            const uint32_t tile_r = r_tile_base + rtl;
            uint32_t q[4] = {0u, 0u, 0u, 0u};
            if (tile_r < n_rt_16 && ktl < n_kt_step) {
                if constexpr (fitq2_is_v4_template<CodeId>()) {
                    fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt0 + ktl, r, half_base, plan, dyn, q);
                } else {
                    fitq2_decode_tile_row<CodeId, false>(
                        qdata_u32, tile_r, n_rt_16, kt0 + ktl, k_cols, r, half_base, plan, q);
                }
            }
            const uint32_t brow = (rtl & 3u) * 16u + r;
            const uint32_t bcol = ktl * 16u;
            threadgroup uint32_t* bp = reinterpret_cast<threadgroup uint32_t*>(
                ((rtl < 4u) ? tg_b0 : tg_b1) + brow * 32u + bcol);
            bp[0] = q[0];
            bp[1] = q[1];
            bp[2] = q[2];
            bp[3] = q[3];
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if HIX2_METAL_HAS_NAX
            GemmI8::run_tg(op, tg_a, tg_b0, cT0);
            GemmI8::run_tg(op, tg_a, tg_b1, cT1);
#else
            #pragma unroll
            for (uint32_t i = 0u; i < PER_T; ++i) {
                const uint32_t out_idx = tid + i * CTA_THREADS;
                const uint32_t lm = out_idx >> 6;
                const uint32_t ln = out_idx & 63u;
                int32_t s0 = 0;
                int32_t s1 = 0;
                threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + lm * 32u);
                threadgroup const uint32_t* b0_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b0 + ln * 32u);
                threadgroup const uint32_t* b1_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b1 + ln * 32u);
                #pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) {
                    const uint32_t av = a_w[kk];
                    s0 = hix2_dot_i8x4_s16(b0_w[kk], av, s0);
                    s1 = hix2_dot_i8x4_s16(b1_w[kk], av, s1);
                }
                acc_kb0[i] += s0;
                acc_kb1[i] += s1;
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#if HIX2_METAL_HAS_NAX
        GemmI8::store_tg(cT0, tg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t i = 0u; i < PER_T; ++i) {
            const uint32_t out_idx = tid + i * CTA_THREADS;
            const uint32_t lm = out_idx >> 6;
            if (lm < count) {
                const uint64_t blk_off = uint64_t(src_row_tg[lm]) * k_blk + kb;
                facc0[i] += fitq2_blk_contrib<CodeId>(tg_c[out_idx], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::store_tg(cT1, tg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t i = 0u; i < PER_T; ++i) {
            const uint32_t out_idx = tid + i * CTA_THREADS;
            const uint32_t lm = out_idx >> 6;
            if (lm < count) {
                const uint64_t blk_off = uint64_t(src_row_tg[lm]) * k_blk + kb;
                facc1[i] += fitq2_blk_contrib<CodeId>(tg_c[out_idx], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        (void)tg_c;
        #pragma unroll
        for (uint32_t i = 0u; i < PER_T; ++i) {
            const uint32_t out_idx = tid + i * CTA_THREADS;
            const uint32_t lm = out_idx >> 6;
            if (lm < count) {
                const uint64_t blk_off = uint64_t(src_row_tg[lm]) * k_blk + kb;
                const float xsc = xsc_base[blk_off];
                const int32_t xsm = xsum_base[blk_off];
                facc0[i] += fitq2_blk_contrib<CodeId>(acc_kb0[i], unit, xsc, xsm, dyn.kShiftC);
                facc1[i] += fitq2_blk_contrib<CodeId>(acc_kb1[i], unit, xsc, xsm, dyn.kShiftC);
            }
        }
#endif
    }

    device const float* eff_sc_ptr = reinterpret_cast<device const float*>(desc->eff_scale_va);
    const uint64_t plane_off = SplitK ? (uint64_t(z) * args.pairs * desc->r_total) : 0ull;
    const uint32_t row_stride = SplitK ? desc->r_total : args.out_stride;
    const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
    const uint32_t max_col = SplitK
        ? desc->r_total
        : ((args.out_stride < desc->r_total) ? args.out_stride : desc->r_total);

    if (!SplitK && ((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u) &&
        desc->rot_out == 128u && (desc->r_total & 127u) == 0u && (args.out_stride & 3u) == 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* tg_unrot = reinterpret_cast<threadgroup float*>(tg_c);
        const uint32_t wave = tid >> 5;
        device const uint32_t* osig_ptr = (desc->out_signs_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)
            : nullptr;
        const uint32_t ucol = rt * 128u + lane * 4u;
        const bool uvalid = (ucol + 3u < max_col);
        const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
        for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
            const uint32_t m_start = half_m * 32u;
            if (m_start >= count) break;
            const uint32_t m_hi = ((count - m_start) < 32u) ? (count - m_start) : 32u;
            #pragma unroll
            for (uint32_t i = 0u; i < PER_T; ++i) {
                const uint32_t out_idx = tid + i * CTA_THREADS;
                const uint32_t lm = out_idx >> 6;
                const uint32_t ln = out_idx & 63u;
                if (lm >= m_start && lm < m_start + m_hi) {
                    const uint32_t rm = lm - m_start;
                    const uint32_t col0 = rt * 128u + ln;
                    const uint32_t col1 = col0 + 64u;
                    tg_unrot[rm * 128u + ln] = (col0 < max_col) ? (facc0[i] * eff_sc_ptr[col0]) : 0.0f;
                    tg_unrot[rm * 128u + ln + 64u] = (col1 < max_col) ? (facc1[i] * eff_sc_ptr[col1]) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t rm = wave; rm < m_hi; rm += 8u) {
                threadgroup const float* up = tg_unrot + rm * 128u + lane * 4u;
                float v[4] = {up[0], up[1], up[2], up[3]};
                fitq2_fwht_block_simd_regs(v, lane, 128u);
                if (uvalid) {
                    if (osig_ptr != nullptr) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], usig, ucol + i);
                    }
                    const uint32_t op = out_pid_tg[m_start + rm];
                    fitq2_store_vec4(args.out_va, uint64_t(op) * row_stride + ucol, eff_f32, v);
                }
            }
            if (half_m == 0u && count > 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < PER_T; ++i) {
        const uint32_t out_idx = tid + i * CTA_THREADS;
        const uint32_t lm = out_idx >> 6;
        const uint32_t ln = out_idx & 63u;
        if (lm < count) {
            const uint32_t op = out_pid_tg[lm];
            const uint32_t col0 = rt * 128u + ln;
            const uint32_t col1 = col0 + 64u;
            if (col0 < max_col) {
                const float es0 = (!SplitK) ? eff_sc_ptr[col0] : 1.0f;
                fitq2_store_elem(args.out_va, plane_off + uint64_t(op) * row_stride + col0, eff_f32, facc0[i] * es0);
            }
            if (col1 < max_col) {
                const float es1 = (!SplitK) ? eff_sc_ptr[col1] : 1.0f;
                fitq2_store_elem(args.out_va, plane_off + uint64_t(op) * row_stride + col1, eff_f32, facc1[i] * es1);
            }
        }
    }
}

static inline float fitq2_code_shift_c(uint32_t code) {
    switch (code) {
        case HIX2_FITQ_CODE_FQ0P5: return -1.5f;
        case HIX2_FITQ_CODE_FQ0P75: return -1.0f;
        case HIX2_FITQ_CODE_FQ1: return -7.5f;
        case HIX2_FITQ_CODE_FQ1P25:
        case HIX2_FITQ_CODE_FQ1P5:
        case HIX2_FITQ_CODE_FQ1P75: return -15.0f;
        case HIX2_FITQ_CODE_FQ2:
        case HIX2_FITQ_CODE_FQ2P5: return -22.5f;
        case HIX2_FITQ_CODE_FQ3: return -19.0f;
        case HIX2_FITQ_CODE_FQ3P5: return -21.0f;
        case HIX2_FITQ_CODE_FQ4:
        case HIX2_FITQ_CODE_FQ4P5: return -28.5f;
        case HIX2_FITQ_CODE_FQ5: return 13.5f;
        case HIX2_FITQ_CODE_FQ5P5: return 30.5f;
        case HIX2_FITQ_CODE_FQ6: return 8.0f;
        default: return 0.0f;
    }
}

// Pass 1: decode packed FITQ 2.0 tiles [r0..r0+ns, K] -> contiguous signed int8_t[ns, K].
// Grid: (ceil(n_kt / 2), ceil(ns / 64), 1), Block: (128, 1, 1) (8 half-warps: 4 rt x 2 kt).
template <uint32_t CodeId>
static inline void fitq2_decode_to_i8_impl(
    constant Hix2V6DecodeToI8Args& args,
    uint3 tg_id,
    uint32_t tid) {
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va);
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;

    const uint32_t hw = tid >> 4;
    const uint32_t rtl = hw >> 1;
    const uint32_t ktl = hw & 1u;
    const uint32_t lane = tid & 31u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;

    const uint32_t row_local = tg_id.y * 64u + rtl * 16u + r;
    const uint32_t kt = tg_id.x * 2u + ktl;
    const uint32_t n_kt = (args.n_kt != 0u) ? args.n_kt : (desc->k_cols >> 4);
    if (row_local >= args.ns || kt >= n_kt) return;

    const uint32_t tile_r = (args.r0 >> 4) + tg_id.y * 4u + rtl;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    if (tile_r >= n_rt_16) return;

    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    uint32_t q[4];
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    if constexpr (fitq2_is_v4_template<CodeId>()) {
        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
    } else {
        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, desc->k_cols, r, half_base, plan, q);
    }

    device uint4* dst = reinterpret_cast<device uint4*>(
        reinterpret_cast<device int8_t*>(args.out_i8_va) + uint64_t(row_local) * desc->k_cols + uint64_t(kt) * 16u);
    dst[0] = uint4(q[0], q[1], q[2], q[3]);
}

#if HIX2_METAL_HAS_NAX
template <uint32_t BM, uint32_t BN, uint32_t SG, typename DevI8, typename AccI32, typename AccF32>
static inline void fitq2_pf_nax_i8_kloop(
    thread DevI8& tA,
    thread DevI8& tB,
    uint32_t m0,
    uint32_t n0,
    uint32_t max_pair,
    uint32_t k_blk,
    float unit,
    float sh_c,
    device const float* __restrict xsc_base,
    device const int32_t* __restrict xsum_base,
    thread AccI32& cT,
    thread AccF32& fT) {
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroups<int(SG)>> op;
    constexpr uint32_t CAP = (BM * BN) / (SG * 32u);
    uint32_t lm_arr[CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        fT[i] = 0.0f;
        const uint32_t gm = m0 + uint32_t(cT.get_multidimensional_index(i)[1]);
        lm_arr[i] = (gm < max_pair) ? gm : max_pair;
    }

    // Fast reg4 path: on apple10 BM=64,BN=128,SG=8 (CAP=32), each thread owns only 4 unique rows
    // ({0..3,8..11}, {4..7,12..15}, {16..19,24..27}, {20..23,28..31}). Hoisting those 4 loads and
    // deferring sh_c*bias + unit to the epilogue cuts xsc/xsum L1 loads 8x (1.012x, maxd=2.1e-7).
    if constexpr (BM == 64u && BN == 128u && SG == 8u && CAP == 32u) {
        const uint32_t r0 = lm_arr[0], r1 = lm_arr[4], r2 = lm_arr[16], r3 = lm_arr[20];
        bool grp4 = true;
        #pragma unroll
        for (uint16_t i = 0u; i < 4u; ++i) {
            grp4 = grp4 && (lm_arr[i] == r0) && (lm_arr[i + 8u] == r0) &&
                (lm_arr[i + 4u] == r1) && (lm_arr[i + 12u] == r1) &&
                (lm_arr[i + 16u] == r2) && (lm_arr[i + 24u] == r2) &&
                (lm_arr[i + 20u] == r3) && (lm_arr[i + 28u] == r3);
        }
        if (grp4) {
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (uint32_t kb = 0u; kb < k_blk; ++kb) {
                auto mA = tA.slice(int32_t(kb * 128u), int32_t(m0));
                auto mB = tB.slice(int32_t(kb * 128u), int32_t(n0));
                op.run(mA, mB, cT);
                const uint64_t o0 = uint64_t(r0) * k_blk + kb;
                const uint64_t o1 = uint64_t(r1) * k_blk + kb;
                const uint64_t o2 = uint64_t(r2) * k_blk + kb;
                const uint64_t o3 = uint64_t(r3) * k_blk + kb;
                const float s0 = xsc_base[o0], s1 = xsc_base[o1], s2 = xsc_base[o2], s3 = xsc_base[o3];
                b0 = fma(s0, float(xsum_base[o0]), b0);
                b1 = fma(s1, float(xsum_base[o1]), b1);
                b2 = fma(s2, float(xsum_base[o2]), b2);
                b3 = fma(s3, float(xsum_base[o3]), b3);
                #pragma unroll
                for (uint16_t i = 0u; i < 4u; ++i) {
                    fT[i] = fma(float(cT[i]), s0, fT[i]);
                    fT[i + 4u] = fma(float(cT[i + 4u]), s1, fT[i + 4u]);
                    fT[i + 8u] = fma(float(cT[i + 8u]), s0, fT[i + 8u]);
                    fT[i + 12u] = fma(float(cT[i + 12u]), s1, fT[i + 12u]);
                    fT[i + 16u] = fma(float(cT[i + 16u]), s2, fT[i + 16u]);
                    fT[i + 20u] = fma(float(cT[i + 20u]), s3, fT[i + 20u]);
                    fT[i + 24u] = fma(float(cT[i + 24u]), s2, fT[i + 24u]);
                    fT[i + 28u] = fma(float(cT[i + 28u]), s3, fT[i + 28u]);
                }
            }
            b0 *= sh_c; b1 *= sh_c; b2 *= sh_c; b3 *= sh_c;
            #pragma unroll
            for (uint16_t i = 0u; i < 4u; ++i) {
                fT[i] = (fT[i] + b0) * unit;
                fT[i + 8u] = (fT[i + 8u] + b0) * unit;
                fT[i + 4u] = (fT[i + 4u] + b1) * unit;
                fT[i + 12u] = (fT[i + 12u] + b1) * unit;
                fT[i + 16u] = (fT[i + 16u] + b2) * unit;
                fT[i + 24u] = (fT[i + 24u] + b2) * unit;
                fT[i + 20u] = (fT[i + 20u] + b3) * unit;
                fT[i + 28u] = (fT[i + 28u] + b3) * unit;
            }
            return;
        }
    }

    // Hoisted branchless scale-accumulate loop (2.72-2.93x faster on M5U: 38.8 -> 116.9 TOPS).
    // Tail rows clamp lm_arr to max_pair to avoid OOB reads; epilogue guards lm < count.
    for (uint32_t kb = 0u; kb < k_blk; ++kb) {
        auto mA = tA.slice(int32_t(kb * 128u), int32_t(m0));
        auto mB = tB.slice(int32_t(kb * 128u), int32_t(n0));
        op.run(mA, mB, cT);
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            const uint64_t blk_off = uint64_t(lm_arr[i]) * k_blk + kb;
            const float sc = unit * xsc_base[blk_off];
            fT[i] += fma(float(cT[i]), sc, (sh_c * sc) * float(xsum_base[blk_off]));
        }
    }
}
#endif

// Pass 2: pure signed int8 x int8 Metal 4 NAX matmul2d over decoded W_i8[R, K] (passed in args.sorted_ids_va).
// Direct cooperative-tensor float accumulation: zero tg_c round-trips and zero barriers in the K-block loop.
// Reuses Hix2FitqGemmA8Args with zero ABI changes.
template <uint32_t BM, uint32_t BN, uint32_t SG, bool SupportUnrot>
static inline void fitq2_pf_nax_i8_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup float* tg_unrot) {
    const uint32_t m0 = tg_id.x * BM;
    const uint32_t n0 = tg_id.y * BN;
    if (m0 >= args.pairs || args.sorted_ids_va == 0ull) return;

    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    if (n0 >= r_total || (k_cols & 127u) != 0u) return;

    const uint32_t count = ((args.pairs - m0) < BM) ? (args.pairs - m0) : BM;
    const uint32_t k_blk = k_cols >> 7;
    const uint32_t code = desc->code;
    const bool is_plain8 = (code == HIX2_FITQ_CODE_V2_PLAIN8);
    const float unit = is_plain8 ? 1.0f : as_type<float>(desc->pad[0]);
    const float sh_c = fitq2_code_shift_c(code);

    device int8_t* x_i8 = reinterpret_cast<device int8_t*>(args.x_i8_va);
    device int8_t* w_i8 = reinterpret_cast<device int8_t*>(args.sorted_ids_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    device const float* eff_sc_ptr = reinterpret_cast<device const float*>(desc->eff_scale_va);
    const uint32_t row_stride = args.out_stride;
    const uint32_t eff_f32 = args.out_f32;
    const uint32_t max_col = (row_stride < r_total) ? row_stride : r_total;
    const bool do_unrot = SupportUnrot && (BN == 128u) &&
        ((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u) &&
        desc->rot_out == 128u && (r_total & 127u) == 0u && (row_stride & 3u) == 0u;

#if HIX2_METAL_HAS_NAX
    using dev_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    dev_i8_t tA(x_i8, metal::dextents<int32_t, 2>(int(k_cols), int(args.pairs)));
    dev_i8_t tB(w_i8, metal::dextents<int32_t, 2>(int(k_cols), int(r_total)));

    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroups<int(SG)>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), int32_t>();
    auto fT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    fitq2_pf_nax_i8_kloop<BM, BN, SG>(tA, tB, m0, n0, args.pairs - 1u, k_blk, unit, sh_c, xsc_base, xsum_base, cT, fT);

    if constexpr (SupportUnrot) {
        if (do_unrot) {
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            device const uint32_t* osig_ptr = (desc->out_signs_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)
                : nullptr;
            const uint32_t ucol = n0 + lane * 4u;
            const bool uvalid = (ucol + 3u < max_col);
            const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
            for (uint32_t m_start = 0u; m_start < count; m_start += 8u) {
                const uint32_t m_hi = ((count - m_start) < 8u) ? (count - m_start) : 8u;
                #pragma unroll
                for (uint16_t i = 0u; i < fT.get_capacity(); ++i) {
                    if (fT.is_valid_element(i)) {
                        auto coord = fT.get_multidimensional_index(i);
                        const uint32_t lm = uint32_t(coord[1]);
                        const uint32_t ln = uint32_t(coord[0]);
                        if (lm >= m_start && lm < m_start + m_hi) {
                            const uint32_t col = n0 + ln;
                            tg_unrot[(lm - m_start) * 128u + ln] = (col < max_col) ? (fT[i] * eff_sc_ptr[col]) : 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t rm = wave; rm < m_hi; rm += SG) {
                    threadgroup const float* up = tg_unrot + rm * 128u + lane * 4u;
                    float v[4] = {up[0], up[1], up[2], up[3]};
                    fitq2_fwht_block_simd_regs(v, lane, 128u);
                    if (uvalid) {
                        if (osig_ptr != nullptr) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], usig, ucol + i);
                        }
                        fitq2_store_vec4(args.out_va, uint64_t(m0 + m_start + rm) * row_stride + ucol, eff_f32, v);
                    }
                }
                if (m_start + 8u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
    } else {
        (void)tid;
        (void)tg_unrot;
    }

    #pragma unroll
    for (uint16_t i = 0u; i < fT.get_capacity(); ++i) {
        if (fT.is_valid_element(i)) {
            auto coord = fT.get_multidimensional_index(i);
            const uint32_t lm = uint32_t(coord[1]);
            const uint32_t col = n0 + uint32_t(coord[0]);
            if (lm < count && col < max_col) {
                fitq2_store_elem(args.out_va, uint64_t(m0 + lm) * row_stride + col, eff_f32, fT[i] * eff_sc_ptr[col]);
            }
        }
    }
#else
    constexpr uint32_t CTA_THREADS = SG * 32u;
    constexpr uint32_t OUT_ELEMS = BM * BN;
    constexpr uint32_t PER_T = OUT_ELEMS / CTA_THREADS;
    float facc[PER_T];
    #pragma unroll
    for (uint32_t i = 0u; i < PER_T; ++i) facc[i] = 0.0f;

    const uint32_t k_words = k_cols >> 2;
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(x_i8);
    device const uint32_t* w_u32 = reinterpret_cast<device const uint32_t*>(w_i8);
    for (uint32_t kb = 0u; kb < k_blk; ++kb) {
        const uint32_t kw0 = kb * 32u;
        #pragma unroll
        for (uint32_t i = 0u; i < PER_T; ++i) {
            const uint32_t out_idx = tid + i * CTA_THREADS;
            const uint32_t lm = out_idx / BN;
            const uint32_t ln = out_idx % BN;
            const uint32_t col = n0 + ln;
            if (lm < count && col < r_total) {
                const uint32_t gm = m0 + lm;
                int32_t sum = 0;
                device const uint32_t* xp = x_u32 + uint64_t(gm) * k_words + kw0;
                device const uint32_t* wp = w_u32 + uint64_t(col) * k_words + kw0;
                for (uint32_t kk = 0u; kk < 32u; ++kk) sum = hix2_dot_i8x4_s16(wp[kk], xp[kk], sum);
                const uint64_t blk_off = uint64_t(gm) * k_blk + kb;
                facc[i] += (float(sum) + sh_c * float(xsum_base[blk_off])) * (unit * xsc_base[blk_off]);
            }
        }
    }

    if constexpr (SupportUnrot) {
        if (do_unrot) {
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            device const uint32_t* osig_ptr = (desc->out_signs_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)
                : nullptr;
            const uint32_t ucol = n0 + lane * 4u;
            const bool uvalid = (ucol + 3u < max_col);
            const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
            for (uint32_t m_start = 0u; m_start < count; m_start += 8u) {
                const uint32_t m_hi = ((count - m_start) < 8u) ? (count - m_start) : 8u;
                #pragma unroll
                for (uint32_t i = 0u; i < PER_T; ++i) {
                    const uint32_t out_idx = tid + i * CTA_THREADS;
                    const uint32_t lm = out_idx / BN;
                    const uint32_t ln = out_idx % BN;
                    if (lm >= m_start && lm < m_start + m_hi) {
                        const uint32_t col = n0 + ln;
                        tg_unrot[(lm - m_start) * 128u + ln] = (col < max_col) ? (facc[i] * eff_sc_ptr[col]) : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t rm = wave; rm < m_hi; rm += SG) {
                    threadgroup const float* up = tg_unrot + rm * 128u + lane * 4u;
                    float v[4] = {up[0], up[1], up[2], up[3]};
                    fitq2_fwht_block_simd_regs(v, lane, 128u);
                    if (uvalid) {
                        if (osig_ptr != nullptr) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], usig, ucol + i);
                        }
                        fitq2_store_vec4(args.out_va, uint64_t(m0 + m_start + rm) * row_stride + ucol, eff_f32, v);
                    }
                }
                if (m_start + 8u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
    } else {
        (void)tg_unrot;
    }

    #pragma unroll
    for (uint32_t i = 0u; i < PER_T; ++i) {
        const uint32_t out_idx = tid + i * CTA_THREADS;
        const uint32_t lm = out_idx / BN;
        const uint32_t col = n0 + (out_idx % BN);
        if (lm < count && col < max_col) {
            fitq2_store_elem(args.out_va, uint64_t(m0 + lm) * row_stride + col, eff_f32, facc[i] * eff_sc_ptr[col]);
        }
    }
#endif
}

// Grid: (ceil(M / 32), ceil(R / 128), 1), Block: (128, 1, 1) — zero TG memory fast path
kernel void hix2_fitq2_pf_nax_i8_bm32_bn128(
    constant Hix2FitqGemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    fitq2_pf_nax_i8_impl<32u, 128u, 4u, false>(args, tg_id, tid, nullptr);
}

// Grid: (ceil(M / 32), ceil(R / 128), 1), Block: (128, 1, 1) — with fused rot_out==128 unrot
kernel void hix2_fitq2_pf_nax_i8_bm32_bn128_unrot(
    constant Hix2FitqGemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_unrot[8u * 128u];
    fitq2_pf_nax_i8_impl<32u, 128u, 4u, true>(args, tg_id, tid, tg_unrot);
}

// Grid: (ceil(M / 64), ceil(R / 128), 1), Block: (256, 1, 1)
kernel void hix2_fitq2_pf_nax_i8_bm64_bn128(
    constant Hix2FitqGemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_unrot[8u * 128u];
    fitq2_pf_nax_i8_impl<64u, 128u, 8u, true>(args, tg_id, tid, tg_unrot);
}

// No-unrot variant: omitting tg_unrot/FWHT eliminates register spilling (187 vs 333 us, 1.78x / 138.6 TOPS on M5U).
kernel void hix2_fitq2_pf_nax_i8_bm64_bn128_nounrot(
    constant Hix2FitqGemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    fitq2_pf_nax_i8_impl<64u, 128u, 8u, false>(args, tg_id, tid, nullptr);
}

// Chunked Pass 2: reuses Hix2Fitq2I8GemmA8Args so matrices larger than scratch_bytes run via n_chunk slices.
template <uint32_t BM, uint32_t BN, uint32_t SG, bool SupportUnrot>
static inline void fitq2_pf_nax_i8_chunk_impl(
    constant Hix2Fitq2I8GemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup float* tg_unrot) {
    const uint32_t m0 = tg_id.x * BM;
    const uint32_t n0 = tg_id.y * BN;
    const uint32_t r_total = args.ns;
    const uint32_t k_cols = args.K;
    if (m0 >= args.M || n0 >= r_total || args.w_i8_va == 0ull || (k_cols & 127u) != 0u) return;

    const uint32_t count = ((args.M - m0) < BM) ? (args.M - m0) : BM;
    const uint32_t k_blk = k_cols >> 7;
    const float unit = args.unit;
    const float sh_c = args.shift_c;
    const uint32_t row_stride = args.out_stride;
    const uint32_t eff_f32 = ((args.flags & HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32) != 0u) ? 1u : 0u;
    const uint32_t max_col = (row_stride < r_total) ? row_stride : r_total;
    const bool do_unrot = SupportUnrot && (BN == 128u) &&
        ((args.flags & HIX2_FITQ2_I8_GEMM_FLAG_UNROT) != 0u) &&
        (r_total & 127u) == 0u && (row_stride & 3u) == 0u;

    device int8_t* x_i8 = reinterpret_cast<device int8_t*>(args.x_i8_va);
    device int8_t* w_i8 = reinterpret_cast<device int8_t*>(args.w_i8_va);
    device const float* __restrict xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* __restrict xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    device const float* __restrict eff_sc_ptr = reinterpret_cast<device const float*>(args.eff_scale_va);

#if HIX2_METAL_HAS_NAX
    using dev_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    dev_i8_t tA(x_i8, metal::dextents<int32_t, 2>(int(k_cols), int(args.M)));
    dev_i8_t tB(w_i8, metal::dextents<int32_t, 2>(int(k_cols), int(r_total)));

    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroups<int(SG)>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), int32_t>();
    auto fT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    constexpr uint32_t CAP = (BM * BN) / (SG * 32u);
    fitq2_pf_nax_i8_kloop<BM, BN, SG>(tA, tB, m0, n0, args.M - 1u, k_blk, unit, sh_c, xsc_base, xsum_base, cT, fT);

    if constexpr (SupportUnrot) {
        if (do_unrot) {
            const uint32_t wave = tid >> 5;
            const uint32_t lane = tid & 31u;
            device const uint32_t* osig_ptr = (args.out_signs_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(args.out_signs_va)
                : nullptr;
            const uint32_t ucol = n0 + lane * 4u;
            const bool uvalid = (ucol + 3u < max_col);
            const uint32_t usig = (uvalid && osig_ptr != nullptr) ? osig_ptr[ucol >> 5] : 0u;
            for (uint32_t m_start = 0u; m_start < count; m_start += 8u) {
                const uint32_t m_hi = ((count - m_start) < 8u) ? (count - m_start) : 8u;
                #pragma unroll
                for (uint16_t i = 0u; i < fT.get_capacity(); ++i) {
                    if (fT.is_valid_element(i)) {
                        auto coord = fT.get_multidimensional_index(i);
                        const uint32_t lm = uint32_t(coord[1]);
                        const uint32_t ln = uint32_t(coord[0]);
                        if (lm >= m_start && lm < m_start + m_hi) {
                            const uint32_t col = n0 + ln;
                            tg_unrot[(lm - m_start) * 128u + ln] = (col < max_col) ? (fT[i] * eff_sc_ptr[col]) : 0.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t rm = wave; rm < m_hi; rm += SG) {
                    threadgroup const float* up = tg_unrot + rm * 128u + lane * 4u;
                    float v[4] = {up[0], up[1], up[2], up[3]};
                    fitq2_fwht_block_simd_regs(v, lane, 128u);
                    if (uvalid) {
                        if (osig_ptr != nullptr) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], usig, ucol + i);
                        }
                        fitq2_store_vec4(args.out_va, uint64_t(m0 + m_start + rm) * row_stride + ucol, eff_f32, v);
                    }
                }
                if (m_start + 8u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
    } else {
        (void)tid;
        (void)tg_unrot;
    }

    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        auto coord = fT.get_multidimensional_index(i);
        const uint32_t lm = uint32_t(coord[1]);
        const uint32_t col = n0 + uint32_t(coord[0]);
        if (lm < count && col < max_col) {
            fitq2_store_elem(args.out_va, uint64_t(m0 + lm) * row_stride + col, eff_f32, fT[i] * eff_sc_ptr[col]);
        }
    }
#else
    (void)tid;
    (void)tg_unrot;
    (void)x_i8; (void)w_i8; (void)xsc_base; (void)xsum_base; (void)eff_sc_ptr;
    (void)count; (void)k_blk; (void)unit; (void)sh_c; (void)row_stride; (void)eff_f32;
    (void)max_col; (void)do_unrot;
#endif
}

kernel void hix2_fitq2_pf_nax_i8_chunk_bm32_bn128(
    constant Hix2Fitq2I8GemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_unrot[8u * 128u];
    fitq2_pf_nax_i8_chunk_impl<32u, 128u, 4u, true>(args, tg_id, tid, tg_unrot);
}

kernel void hix2_fitq2_pf_nax_i8_chunk_bm64_bn128(
    constant Hix2Fitq2I8GemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_unrot[8u * 128u];
    fitq2_pf_nax_i8_chunk_impl<64u, 128u, 8u, true>(args, tg_id, tid, tg_unrot);
}

kernel void hix2_fitq2_pf_nax_i8_chunk_bm64_bn128_nounrot(
    constant Hix2Fitq2I8GemmA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint32_t tid [[thread_index_in_threadgroup]]) {
    fitq2_pf_nax_i8_chunk_impl<64u, 128u, 8u, false>(args, tg_id, tid, nullptr);
}

// High-occupancy M=1 16-row/TG dense GEMV (`t1_sk8`: 128t, `t1_sk16`: 256t).
// Delegated to hix2-kir Metal primitive `kir_metal_fitq2_gemv_a8_t1`.
template <uint32_t CodeId, uint32_t WAVES, bool FusedUnrot128 = false>
static inline void fitq2_gemv_a8_t1_impl(
    constant Hix2FitqGemvA8Args& args,
    uint32_t tile_r,
    uint32_t pid,
    uint32_t tid,
    threadgroup float* tg_red) {
    if (pid >= args.m_tokens) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va);
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    if (tile_r >= n_rt_16) return;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_v4 = reinterpret_cast<device const uint4*>(args.x_i8_va) + uint64_t(pid) * k_tiles;
    device const float* xsc_row = reinterpret_cast<device const float*>(args.x_sc_va) + uint64_t(pid) * k_blk;
    device const int32_t* xsum_row = reinterpret_cast<device const int32_t*>(args.x_sum_va) + uint64_t(pid) * k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    constexpr bool UseS16 = (!Fitq2CodeMeta<CodeId>::needsXor80 && !Fitq2CodeMeta<CodeId>::isPlain8);
    hix2_metal::kir_metal_fitq2_gemv_a8_t1<WAVES, UseS16, FusedUnrot128>(
        args.out_va,
        args.router_ids_va,
        args.out_stride,
        args.out_f32,
        desc->r_total,
        k_cols,
        tile_r,
        pid,
        tid,
        xi_v4,
        xsc_row,
        xsum_row,
        reinterpret_cast<device const float*>(desc->eff_scale_va),
        tg_red,
        [&](uint32_t kt, uint32_t rr, uint32_t hb, thread uint32_t (&q)[4]) {
            if constexpr (fitq2_is_v4_template<CodeId>()) {
                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, rr, hb, plan, dyn, q);
            } else {
                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, rr, hb, plan, q);
            }
        },
        [](thread const uint32_t (&q)[4], thread float4& qf0, thread float4& qf1, thread float4& qf2, thread float4& qf3) {
            fitq2_unpack_q_f4<CodeId>(q, qf0, qf1, qf2, qf3);
        },
        [&](int32_t blk_i, float xsc, int32_t xsum) {
            return fitq2_blk_contrib_i32<CodeId>(blk_i, unit, xsc, xsum, dyn.kShiftC);
        },
        [&](float4 blk_acc, float xsc, int32_t xsum) {
            return fitq2_blk_contrib_f4<CodeId>(blk_acc, unit, xsc, xsum, dyn.kShiftC);
        },
        [&](uint64_t off_u, thread float (&v)[4]) { fitq2_load_vec4(args.out_va, off_u, args.out_f32, v); },
        [&](uint32_t col_u, thread float (&v)[4]) {
            if (desc->out_signs_va != 0ull) {
                const uint32_t sw = reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col_u + i);
            }
        },
        [&](uint64_t off_e, float val) { fitq2_store_elem(args.out_va, off_e, args.out_f32, val); },
        [&](uint64_t off_u, thread const float (&v)[4]) { fitq2_store_vec4(args.out_va, off_u, args.out_f32, v); });
}

#define HIX2_FITQ2_METAL_DEF_CODE(NAME, CODE_ID) \
kernel void hix2_fitq2_##NAME##_decode_to_i8( \
    constant Hix2V6DecodeToI8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_decode_to_i8_impl<CODE_ID>(args, tg_id, tid); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_gemv_a8_impl<CODE_ID, 1u>(args, tg_id.x, tg_id.y, tid, nullptr); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk4( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[3u * 2u * 32u]; \
    fitq2_gemv_a8_impl<CODE_ID, 4u>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_m4( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u, 1u>(args, tg_id.x, tid, nullptr); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_m8( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 8u, 1u>(args, tg_id.x, tid, nullptr); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_m4( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[4u * 3u * 2u * 32u]; \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u, 4u>(args, tg_id.x, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_m8( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[8u * 3u * 2u * 32u]; \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 8u, 4u>(args, tg_id.x, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[7u * 32u]; \
    fitq2_gemv_a8_impl<CODE_ID, 8u, 2u>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_m4( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[4u * 7u * 32u]; \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u, 8u, 2u>(args, tg_id.x, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_m8( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[8u * 7u * 32u]; \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 8u, 8u, 2u>(args, tg_id.x, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_unrot128( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[7u * 32u]; \
    fitq2_gemv_a8_impl<CODE_ID, 8u, 2u, true>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_m4_unrot128( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[4u * 7u * 32u]; \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u, 8u, 2u, true>(args, tg_id.x, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_m8_unrot128( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[8u * 7u * 32u]; \
    fitq2_gemv_a8_multi_dense_impl<CODE_ID, 8u, 8u, 2u, true>(args, tg_id.x, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_t1_sk8( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[3u * 16u]; \
    fitq2_gemv_a8_t1_impl<CODE_ID, 4u, false>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_t1_sk8_unrot128( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[3u * 16u]; \
    fitq2_gemv_a8_t1_impl<CODE_ID, 4u, true>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_t1_sk16( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[7u * 16u]; \
    fitq2_gemv_a8_t1_impl<CODE_ID, 8u, false>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_t1_sk16_unrot128( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[7u * 16u]; \
    fitq2_gemv_a8_t1_impl<CODE_ID, 8u, true>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk16_t2( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[15u * 32u]; \
    fitq2_gemv_a8_impl<CODE_ID, 16u, 2u, false>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk16_t2_unrot128( \
    constant Hix2FitqGemvA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[15u * 32u]; \
    fitq2_gemv_a8_impl<CODE_ID, 16u, 2u, true>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_grouped( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 1u, 8u>(args, tg_id.x, tg_id.y, tid, nullptr); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_grouped( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[8u * 3u * 2u * 32u]; \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 4u, 8u>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_grouped( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[8u * 7u * 32u]; \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 8u, 8u, 2u>(args, tg_id.x, tg_id.y, tid, tg_red); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[32u * 32u]; \
    threadgroup int8_t tg_b[64u * 32u]; \
    threadgroup int32_t tg_c[32u * 64u]; \
    threadgroup uint32_t out_pid_tg[32u]; \
    threadgroup uint32_t src_row_tg[32u]; \
    fitq2_gemm_a8_impl<CODE_ID, false, 32u>(args, tg_id, tid, tg_a, tg_b, tg_c, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_splitk( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[32u * 32u]; \
    threadgroup int8_t tg_b[64u * 32u]; \
    threadgroup int32_t tg_c[32u * 64u]; \
    threadgroup uint32_t out_pid_tg[32u]; \
    threadgroup uint32_t src_row_tg[32u]; \
    fitq2_gemm_a8_impl<CODE_ID, true, 32u>(args, tg_id, tid, tg_a, tg_b, tg_c, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm16( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[16u * 32u]; \
    threadgroup int8_t tg_b[128u * 32u]; \
    threadgroup int32_t tg_c[16u * 128u]; \
    threadgroup uint32_t out_pid_tg[16u]; \
    threadgroup uint32_t src_row_tg[16u]; \
    fitq2_gemm_a8_impl<CODE_ID, false, 16u>(args, tg_id, tid, tg_a, tg_b, tg_c, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm16_splitk( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[16u * 32u]; \
    threadgroup int8_t tg_b[128u * 32u]; \
    threadgroup int32_t tg_c[16u * 128u]; \
    threadgroup uint32_t out_pid_tg[16u]; \
    threadgroup uint32_t src_row_tg[16u]; \
    fitq2_gemm_a8_impl<CODE_ID, true, 16u>(args, tg_id, tid, tg_a, tg_b, tg_c, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[64u * 32u]; \
    threadgroup int8_t tg_b[64u * 32u]; \
    threadgroup int32_t tg_c[64u * 64u]; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    fitq2_gemm_a8_impl<CODE_ID, false, 64u>(args, tg_id, tid, tg_a, tg_b, tg_c, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64_splitk( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[64u * 32u]; \
    threadgroup int8_t tg_b[64u * 32u]; \
    threadgroup int32_t tg_c[64u * 64u]; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    fitq2_gemm_a8_impl<CODE_ID, true, 64u>(args, tg_id, tid, tg_a, tg_b, tg_c, out_pid_tg, src_row_tg); \
}

#define HIX2_FITQ2_METAL_DEF_GROUPED_M4(NAME, CODE_ID) \
kernel void hix2_fitq2_##NAME##_gemv_a8_grouped_m4( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 1u, 4u>(args, tg_id.x, tg_id.y, tid, nullptr, nullptr); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_grouped_m4( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[4u * 3u * 2u * 32u]; \
    threadgroup short4 tg_x[512u]; \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 4u, 4u>(args, tg_id.x, tg_id.y, tid, tg_red, tg_x); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk8_t2_grouped_m4( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[4u * 7u * 32u]; \
    threadgroup short4 tg_x[4u * 512u]; \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 8u, 4u, 2u, 4u>(args, tg_id.x, tg_id.y, tid, tg_red, tg_x); \
}

#if HIX2_METAL_HAS_NAX
#define HIX2_FITQ2_METAL_DEF_BM64_BN128(NAME, CODE_ID) \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { \
        struct { \
            int8_t A[64u * 128u]; \
            int8_t B0[64u * 128u]; \
            int8_t B1[64u * 128u]; \
        } ab; \
        int32_t C[64u * 64u]; \
    } s_mem; \
    threadgroup float tg_sc[64u]; \
    threadgroup float tg_sm[64u]; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    uint32_t eid_chk = 0u; \
    if (args.sorted_ids_va != 0ull) { \
        const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0]; \
        if (tg_id.x >= n_ctas) return; \
        eid_chk = (args.expert_mod > 0u) ? (uint32_t(reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tg_id.x].eid) % args.expert_mod) : 0u; \
    } \
    const uint32_t k_chk = (reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va) + eid_chk)->k_cols; \
    if ((k_chk & 127u) == 0u) { \
        fitq2_gemm_bm64_bn128_bk128_nax_impl<CODE_ID>( \
            args, tg_id, tid, s_mem.ab.A, s_mem.ab.B0, tg_sc, tg_sm, out_pid_tg, src_row_tg); \
    } else { \
        fitq2_gemm_bm64_bn128_impl<CODE_ID, false>( \
            args, tg_id, tid, s_mem.ab.A, s_mem.ab.B0, s_mem.ab.B1, s_mem.C, out_pid_tg, src_row_tg); \
    } \
} \
/* Precondition: k_cols % 128 == 0. Separate entry avoids non-NAX fallback register bloat. */ \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128_bk128( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[64u * 128u]; \
    threadgroup int8_t tg_b[128u * 128u]; \
    threadgroup float tg_sc[64u]; \
    threadgroup float tg_sm[64u]; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    fitq2_gemm_bm64_bn128_bk128_nax_impl<CODE_ID>( \
        args, tg_id, tid, tg_a, tg_b, tg_sc, tg_sm, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128_splitk( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { \
        struct { \
            int8_t A[64u * 32u]; \
            int8_t B0[64u * 32u]; \
            int8_t B1[64u * 32u]; \
        } ab; \
        int32_t C[64u * 64u]; \
    } s_mem; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    fitq2_gemm_bm64_bn128_impl<CODE_ID, true>( \
        args, tg_id, tid, s_mem.ab.A, s_mem.ab.B0, s_mem.ab.B1, s_mem.C, out_pid_tg, src_row_tg); \
}
#else
#define HIX2_FITQ2_METAL_DEF_BM64_BN128(NAME, CODE_ID) \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { \
        struct { \
            int8_t A[64u * 32u]; \
            int8_t B0[64u * 32u]; \
            int8_t B1[64u * 32u]; \
        } ab; \
        int32_t C[64u * 64u]; \
    } s_mem; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    fitq2_gemm_bm64_bn128_impl<CODE_ID, false>( \
        args, tg_id, tid, s_mem.ab.A, s_mem.ab.B0, s_mem.ab.B1, s_mem.C, out_pid_tg, src_row_tg); \
} \
kernel void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128_splitk( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { \
        struct { \
            int8_t A[64u * 32u]; \
            int8_t B0[64u * 32u]; \
            int8_t B1[64u * 32u]; \
        } ab; \
        int32_t C[64u * 64u]; \
    } s_mem; \
    threadgroup uint32_t out_pid_tg[64u]; \
    threadgroup uint32_t src_row_tg[64u]; \
    fitq2_gemm_bm64_bn128_impl<CODE_ID, true>( \
        args, tg_id, tid, s_mem.ab.A, s_mem.ab.B0, s_mem.ab.B1, s_mem.C, out_pid_tg, src_row_tg); \
}
#endif

HIX2_FITQ2_METAL_DEF_CODE(fq0p5, HIX2_FITQ_CODE_FQ0P5)
HIX2_FITQ2_METAL_DEF_CODE(fq0p75, HIX2_FITQ_CODE_FQ0P75)
HIX2_FITQ2_METAL_DEF_CODE(fq1, HIX2_FITQ_CODE_FQ1)
HIX2_FITQ2_METAL_DEF_CODE(fq1p25, HIX2_FITQ_CODE_FQ1P25)
HIX2_FITQ2_METAL_DEF_CODE(fq1p5, HIX2_FITQ_CODE_FQ1P5)
HIX2_FITQ2_METAL_DEF_CODE(fq1p75, HIX2_FITQ_CODE_FQ1P75)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq1p75, HIX2_FITQ_CODE_FQ1P75)
HIX2_FITQ2_METAL_DEF_CODE(fq2, HIX2_FITQ_CODE_FQ2)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq2, HIX2_FITQ_CODE_FQ2)
HIX2_FITQ2_METAL_DEF_CODE(fq2p5, HIX2_FITQ_CODE_FQ2P5)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq2p5, HIX2_FITQ_CODE_FQ2P5)
HIX2_FITQ2_METAL_DEF_CODE(fq3, HIX2_FITQ_CODE_FQ3)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq3, HIX2_FITQ_CODE_FQ3)
HIX2_FITQ2_METAL_DEF_CODE(fq3p5, HIX2_FITQ_CODE_FQ3P5)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq3p5, HIX2_FITQ_CODE_FQ3P5)
HIX2_FITQ2_METAL_DEF_CODE(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_FITQ2_METAL_DEF_CODE(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_METAL_DEF_CODE(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_METAL_DEF_CODE(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_METAL_DEF_CODE(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_METAL_DEF_BM64_BN128(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_METAL_DEF_CODE(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_METAL_DEF_GROUPED_M4(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_METAL_DEF_BM64_BN128(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_METAL_DEF_CODE(v4_lo, kFitq2V4LoId)
HIX2_FITQ2_METAL_DEF_GROUPED_M4(v4_lo, kFitq2V4LoId)
HIX2_FITQ2_METAL_DEF_BM64_BN128(v4_lo, kFitq2V4LoId)
HIX2_FITQ2_METAL_DEF_CODE(v4_hi, kFitq2V4HiId)
HIX2_FITQ2_METAL_DEF_GROUPED_M4(v4_hi, kFitq2V4HiId)
HIX2_FITQ2_METAL_DEF_BM64_BN128(v4_hi, kFitq2V4HiId)

#if HIX2_METAL_HAS_NAX
// Metal 4 NAX BM=8, BN=32, BK=128 split-K GEMV for M=2..8 dense & lm_head (5 KiB TG, 64 threads).
// Eliminates scalar char4->float4 conversions & FMA bottleneck; 1.6-2.6x faster than sk8_t2_m4/m8.
// Args reuse Hix2FitqGemmA8Args: sorted_ids_va = partial_va (0 when sk==1), cta_info_va = ctr_va,
// split_k = sk | (HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT if fusing unrot128).
template <uint32_t CodeId>
static inline void fitq2_gemv_a8_nax8_gsk_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup uint32_t& s_last) {
    const uint32_t m_tokens = (args.pairs < 8u) ? args.pairs : 8u;
    if (m_tokens == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va);
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t sk = args.split_k & ~HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT;
    const bool do_unrot = ((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u);
    if (sk == 0u) return;
    const uint32_t b32 = tg_id.x;
    const uint32_t n0 = b32 * 32u;
    if (n0 >= desc->r_total) return;

    using G = hix2_metal::KirMetalNaxGemmI8<8, 32, 128, 2, 1>;
    typename G::op_type op;
    auto cT = op.template get_destination_cooperative_tensor<typename G::tg_tensor_a, typename G::tg_tensor_b, int32_t>();

    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t n_ch = k_cols >> 7;
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t hw = tid >> 4;
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn.kShiftC : fitq2_code_shift_c(code);
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const int8_t* x8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    device const float* xsc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsm = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    device const float* eff_sc = reinterpret_cast<device const float*>(desc->eff_scale_va);

    constexpr int CAP = (8 * 32) / 64;
    float acc[CAP];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) acc[i] = 0.0f;

    for (uint32_t ch = tg_id.y; ch < n_ch; ch += sk) {
        const uint32_t k0 = ch << 7;
        const uint32_t kt0 = ch << 3;
        const uint32_t lm_a = tid >> 3;
        const uint32_t lc_a = (tid & 7u) << 4;
        const uint4 xv = (lm_a < m_tokens)
            ? *reinterpret_cast<device const uint4*>(x8 + uint64_t(lm_a) * k_cols + k0 + lc_a)
            : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(tg_a + lm_a * 128u + lc_a) = xv;
        for (uint32_t bt = hw; bt < 16u; bt += 4u) {
            const uint32_t rtl = bt >> 3;
            const uint32_t ktl = bt & 7u;
            uint32_t q[4];
            fitq2_decode_tile_row<CodeId, false>(qdata_u32, (n0 >> 4) + rtl, n_rt_16, kt0 + ktl, k_cols, r, half_base, plan, q);
            *reinterpret_cast<threadgroup uint4*>(tg_b + (rtl * 16u + r) * 128u + ktl * 16u) = uint4(q[0], q[1], q[2], q[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        G::zero_coop_tensor(cT);
        G::run_tg(op, tg_a, tg_b, cT);
        #pragma unroll
        for (uint16_t i = 0; i < CAP; ++i) {
            auto coord = cT.get_multidimensional_index(i);
            const uint32_t lm = uint32_t(coord[1]);
            if (lm < m_tokens) {
                const uint64_t bo = uint64_t(lm) * n_ch + ch;
                acc[i] += (float(cT[i]) + sh_c * float(xsm[bo])) * (unit * xsc[bo]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sk == 1u) {
        #pragma unroll
        for (uint16_t i = 0; i < CAP; ++i) {
            auto coord = cT.get_multidimensional_index(i);
            const uint32_t lm = uint32_t(coord[1]);
            const uint32_t ln = uint32_t(coord[0]);
            const uint32_t col = n0 + ln;
            if (lm < m_tokens && col < desc->r_total && col < args.out_stride) {
                fitq2_store_elem(args.out_va, uint64_t(lm) * args.out_stride + col, args.out_f32, acc[i] * eff_sc[col]);
            }
        }
        return;
    }

    device atomic_uint* partial_u = reinterpret_cast<device atomic_uint*>(args.sorted_ids_va);
    device atomic_uint* p_plane = partial_u + uint64_t(tg_id.y) * uint64_t(m_tokens) * uint64_t(desc->r_total);
    #pragma unroll
    for (uint16_t i = 0; i < CAP; ++i) {
        auto coord = cT.get_multidimensional_index(i);
        const uint32_t lm = uint32_t(coord[1]);
        const uint32_t ln = uint32_t(coord[0]);
        const uint32_t col = n0 + ln;
        if (lm < m_tokens && col < desc->r_total) {
            atomic_store_explicit(&p_plane[uint64_t(lm) * desc->r_total + col], as_type<uint32_t>(acc[i]), memory_order_relaxed);
        }
    }

    device atomic_uint* ctr = reinterpret_cast<device atomic_uint*>(args.cta_info_va);
    const uint32_t n_b32 = (desc->r_total + 31u) >> 5;
    const uint32_t b128 = b32 >> 2;
    const uint32_t col_u = b128 * 128u + lane * 4u;
    hix2_metal::kir_metal_fitq2_nax8_gsk_reduce_unrot(
        partial_u, ctr, eff_sc, b32, n0, m_tokens, desc->r_total, sk, tid, s_last, do_unrot,
        [&](uint32_t lm, uint32_t col, float val) {
            if (col < args.out_stride) {
                fitq2_store_elem(args.out_va, uint64_t(lm) * args.out_stride + col, args.out_f32, val);
            }
        },
        [&](uint32_t wlane) {
            const uint32_t sw = (desc->out_signs_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5]
                : 0u;
            hix2_metal::kir_metal_fitq2_atomic_unrot128_multi_wave0_mod<4u>(
                ctr,
                n_b32 + b128,
                m_tokens,
                wlane,
                [&](uint32_t m, thread float (&v)[4]) {
                    fitq2_load_vec4(args.out_va, uint64_t(m) * args.out_stride + col_u, args.out_f32, v);
                },
                [&](thread float (&v)[4]) {
                    if (desc->out_signs_va != 0ull) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
                    }
                },
                [&](uint32_t m, thread const float (&v)[4]) {
                    fitq2_store_vec4(args.out_va, uint64_t(m) * args.out_stride + col_u, args.out_f32, v);
                });
        });
}

// 4-wave decode + double-buffered tg_a/tg_b variant of nax8_gsk (128t, 10 KiB TG).
// Doubles weight-tile decode throughput (2 tiles/half-wave vs 4) and eliminates the 2nd
// threadgroup_barrier per ch; wins 1.05x-1.17x for R<=2048 (out/o, down, gate/up/kv).
template <uint32_t CodeId>
static inline void fitq2_gemv_a8_nax8_gsk_128db_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup int8_t* tg_b,
    threadgroup uint32_t& s_last) {
    const uint32_t m_tokens = (args.pairs < 8u) ? args.pairs : 8u;
    if (m_tokens == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va);
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t sk = args.split_k & ~HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT;
    const bool do_unrot = ((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u);
    if (sk == 0u) return;
    const uint32_t b32 = tg_id.x;
    const uint32_t n0 = b32 * 32u;
    if (n0 >= desc->r_total) return;

    using G = hix2_metal::KirMetalNaxGemmI8<8, 32, 128, 2, 1>;
    typename G::op_type op;
    auto cT = op.template get_destination_cooperative_tensor<typename G::tg_tensor_a, typename G::tg_tensor_b, int32_t>();

    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t n_ch = k_cols >> 7;
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t hw = tid >> 4;
    const float sh_c = Fitq2CodeMeta<CodeId>::kShiftC;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);

    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device int8_t* x8 = reinterpret_cast<device int8_t*>(args.x_i8_va);
    device const float* xsc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsm = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    device const float* eff_sc = reinterpret_cast<device const float*>(desc->eff_scale_va);

    using dev_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    dev_i8_t tA_dev(x8, metal::dextents<int32_t, 2>(int32_t(k_cols), int32_t(m_tokens)));

    constexpr int CAP = (8 * 32) / 64;
    float acc[CAP];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) acc[i] = 0.0f;

    uint32_t buf = 0u;
    for (uint32_t ch = tg_id.y; ch < n_ch; ch += sk) {
        const uint32_t k0 = ch << 7;
        const uint32_t kt0 = ch << 3;
        threadgroup int8_t* tb = tg_b + buf * (32u * 128u);
        for (uint32_t bt = hw; bt < 16u; bt += 8u) {
            const uint32_t rtl = bt >> 3;
            const uint32_t ktl = bt & 7u;
            uint32_t q[4];
            fitq2_decode_tile_row<CodeId, false>(qdata_u32, (n0 >> 4) + rtl, n_rt_16, kt0 + ktl, k_cols, r, half_base, plan, q);
            *reinterpret_cast<threadgroup uint4*>(tb + (rtl * 16u + r) * 128u + ktl * 16u) = uint4(q[0], q[1], q[2], q[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            G::zero_coop_tensor(cT);
            auto mA = tA_dev.slice(int32_t(k0), 0);
            typename G::tg_tensor_b tB(tb, metal::dextents<int32_t, 2>(128, 32));
            op.run(mA, tB, cT);
            #pragma unroll
            for (uint16_t i = 0; i < CAP; ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto coord = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(coord[1]);
                if (lm < m_tokens) {
                    const uint64_t bo = uint64_t(lm) * n_ch + ch;
                    acc[i] += (float(cT[i]) + sh_c * float(xsm[bo])) * (unit * xsc[bo]);
                }
            }
        }
        buf ^= 1u;
    }

    if (sk == 1u) {
        if (tid < 64u) {
            #pragma unroll
            for (uint16_t i = 0; i < CAP; ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto coord = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(coord[1]);
                const uint32_t ln = uint32_t(coord[0]);
                const uint32_t col = n0 + ln;
                if (lm < m_tokens && col < desc->r_total && col < args.out_stride) {
                    fitq2_store_elem(args.out_va, uint64_t(lm) * args.out_stride + col, args.out_f32, acc[i] * eff_sc[col]);
                }
            }
        }
        return;
    }

    device atomic_float* fout = reinterpret_cast<device atomic_float*>(args.sorted_ids_va);
    if (tid < 64u) {
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto coord = cT.get_multidimensional_index(i);
            const uint32_t lm = uint32_t(coord[1]);
            const uint32_t ln = uint32_t(coord[0]);
            const uint32_t col = n0 + ln;
            if (lm < m_tokens && col < desc->r_total) {
                atomic_fetch_add_explicit(&fout[uint64_t(lm) * desc->r_total + col], acc[i], memory_order_relaxed);
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    device atomic_uint* ctr = reinterpret_cast<device atomic_uint*>(args.cta_info_va);
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint32_t old = atomic_fetch_add_explicit(&ctr[b32], 1u, memory_order_relaxed);
        const bool is_last = (old + 1u == sk);
        if (is_last) atomic_store_explicit(&ctr[b32], 0u, memory_order_relaxed);
        s_last = is_last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint32_t idx = tid; idx < m_tokens * 32u; idx += 128u) {
        const uint32_t lm = idx >> 5;
        const uint32_t ln = idx & 31u;
        const uint32_t col = n0 + ln;
        if (col < desc->r_total) {
            const uint64_t off = uint64_t(lm) * desc->r_total + col;
            const float val = atomic_exchange_explicit(&fout[off], 0.0f, memory_order_relaxed);
            if (col < args.out_stride) {
                fitq2_store_elem(args.out_va, uint64_t(lm) * args.out_stride + col, args.out_f32, val * eff_sc[col]);
            }
        }
    }
    if (do_unrot) {
        const uint32_t n_b32 = (desc->r_total + 31u) >> 5;
        const uint32_t b128 = b32 >> 2;
        const uint32_t col_u = b128 * 128u + lane * 4u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const uint32_t sw = (desc->out_signs_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5]
                : 0u;
            hix2_metal::kir_metal_fitq2_atomic_unrot128_multi_wave0_mod<4u>(
                ctr,
                n_b32 + b128,
                m_tokens,
                lane,
                [&](uint32_t m, thread float (&v)[4]) {
                    fitq2_load_vec4(args.out_va, uint64_t(m) * args.out_stride + col_u, args.out_f32, v);
                },
                [&](thread float (&v)[4]) {
                    if (desc->out_signs_va != 0ull) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
                    }
                },
                [&](uint32_t m, thread const float (&v)[4]) {
                    fitq2_store_vec4(args.out_va, uint64_t(m) * args.out_stride + col_u, args.out_f32, v);
                });
        }
    }
}

// 16-row/TG, 1-SG NAX (8x16x128), 64-thread, 4 KiB double-buffered TG variant of nax8_gsk_128db
// for sk > 1 (M=2..8, R<=8192). Doubles TG occupancy on 64-core M5U (1.12-1.23x vs b32_af32),
// accumulates directly into the zeroed atomic_float tail, and flushes on exact 64B-aligned
// boundaries: b32 (2*sk TGs -> 32 half = 64B) for ur=0, or b128 (8*sk TGs -> FP32 FWHT128 directly
// from fout -> 128 half = 256B) for ur=1 (eliminating half tearing and 16-bit FWHT truncation).
template <uint32_t CodeId>
static inline void fitq2_gemv_a8_nax8_gsk_128db_b16_impl(
    constant Hix2FitqGemmA8Args& args,
    uint3 tg_id,
    uint32_t tid,
    threadgroup int8_t* tg_b,
    threadgroup uint32_t& s_last) {
    const uint32_t m_tokens = (args.pairs < 8u) ? args.pairs : 8u;
    if (m_tokens == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va);
    if (!fitq2_matches_code<CodeId>(desc->code)) return;
    const uint32_t sk = args.split_k & ~HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT;
    const bool do_unrot = ((args.split_k & HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT) != 0u);
    if (sk <= 1u) return;
    const uint32_t b16 = tg_id.x;
    const uint32_t n0 = b16 * 16u;
    if (n0 >= desc->r_total) return;

    using op_t = mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            8, 16, 128, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<1>>;
    using dev_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using tg_i8_t = metal::tensor<threadgroup int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    op_t op;
    auto cT = op.template get_destination_cooperative_tensor<dev_i8_t, tg_i8_t, int32_t>();

    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t n_ch = k_cols >> 7;
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t hw = tid >> 4;
    const float sh_c = Fitq2CodeMeta<CodeId>::kShiftC;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);

    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device int8_t* x8 = reinterpret_cast<device int8_t*>(args.x_i8_va);
    device const float* xsc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsm = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    device const float* eff_sc = reinterpret_cast<device const float*>(desc->eff_scale_va);
    dev_i8_t tA_dev(x8, metal::dextents<int32_t, 2>(int32_t(k_cols), int32_t(m_tokens)));

    constexpr int CAP = (8 * 16) / 32;
    float acc[CAP];
    #pragma unroll
    for (int i = 0; i < CAP; ++i) acc[i] = 0.0f;

    uint32_t buf = 0u;
    for (uint32_t ch = tg_id.y; ch < n_ch; ch += sk) {
        const uint32_t k0 = ch << 7;
        const uint32_t kt0 = ch << 3;
        threadgroup int8_t* tb = tg_b + buf * (16u * 128u);
        for (uint32_t bt = hw; bt < 8u; bt += 4u) {
            uint32_t q[4];
            fitq2_decode_tile_row<CodeId, false>(qdata_u32, b16, n_rt_16, kt0 + bt, k_cols, r, half_base, plan, q);
            *reinterpret_cast<threadgroup uint4*>(tb + r * 128u + bt * 16u) = uint4(q[0], q[1], q[2], q[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            #pragma unroll
            for (uint16_t i = 0u; i < CAP; ++i) {
                if (cT.is_valid_element(i)) cT[i] = 0;
            }
            auto mA = tA_dev.slice(int32_t(k0), 0);
            tg_i8_t tB(tb, metal::dextents<int32_t, 2>(128, 16));
            op.run(mA, tB, cT);
            #pragma unroll
            for (uint16_t i = 0u; i < CAP; ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto coord = cT.get_multidimensional_index(i);
                const uint32_t lm = uint32_t(coord[1]);
                if (lm < m_tokens) {
                    const uint64_t bo = uint64_t(lm) * n_ch + ch;
                    acc[i] += (float(cT[i]) + sh_c * float(xsm[bo])) * (unit * xsc[bo]);
                }
            }
        }
        buf ^= 1u;
    }

    device atomic_float* fout = reinterpret_cast<device atomic_float*>(args.sorted_ids_va);
    device atomic_uint* ctr = reinterpret_cast<device atomic_uint*>(args.cta_info_va);
    if (tid < 32u) {
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            if (!cT.is_valid_element(i)) continue;
            auto coord = cT.get_multidimensional_index(i);
            const uint32_t lm = uint32_t(coord[1]);
            const uint32_t ln = uint32_t(coord[0]);
            const uint32_t col = n0 + ln;
            if (lm < m_tokens && col < desc->r_total) {
                atomic_fetch_add_explicit(&fout[uint64_t(lm) * desc->r_total + col], acc[i], memory_order_relaxed);
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint32_t grp = do_unrot ? (b16 >> 3) : (b16 >> 1);
    const uint32_t need = (do_unrot ? 8u : 2u) * sk;
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint32_t old = atomic_fetch_add_explicit(&ctr[grp], 1u, memory_order_relaxed);
        const bool is_last = (old + 1u == need);
        if (is_last) atomic_store_explicit(&ctr[grp], 0u, memory_order_relaxed);
        s_last = is_last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (do_unrot) {
        if (tid < 32u) {
            const uint32_t col_u = grp * 128u + lane * 4u;
            const float4 esc4 = *reinterpret_cast<device const float4*>(eff_sc + col_u);
            const uint32_t sw = (desc->out_signs_va != 0ull)
                ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5]
                : 0u;
            for (uint32_t m = 0u; m < m_tokens; ++m) {
                const uint64_t base = uint64_t(m) * desc->r_total + col_u;
                float v[4];
                v[0] = atomic_exchange_explicit(&fout[base + 0u], 0.0f, memory_order_relaxed) * esc4.x;
                v[1] = atomic_exchange_explicit(&fout[base + 1u], 0.0f, memory_order_relaxed) * esc4.y;
                v[2] = atomic_exchange_explicit(&fout[base + 2u], 0.0f, memory_order_relaxed) * esc4.z;
                v[3] = atomic_exchange_explicit(&fout[base + 3u], 0.0f, memory_order_relaxed) * esc4.w;
                hix2_metal::kir_metal_fwht_block_simd_regs(v, lane, 128u);
                if (desc->out_signs_va != 0ull) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
                }
                fitq2_store_vec4(args.out_va, uint64_t(m) * args.out_stride + col_u, args.out_f32, v);
            }
        }
    } else {
        const uint32_t g0 = grp * 32u;
        for (uint32_t idx = tid; idx < m_tokens * 32u; idx += 64u) {
            const uint32_t lm = idx >> 5;
            const uint32_t ln = idx & 31u;
            const uint32_t col = g0 + ln;
            if (col < desc->r_total) {
                const uint64_t off = uint64_t(lm) * desc->r_total + col;
                const float val = atomic_exchange_explicit(&fout[off], 0.0f, memory_order_relaxed);
                if (col < args.out_stride) {
                    fitq2_store_elem(args.out_va, uint64_t(lm) * args.out_stride + col, args.out_f32, val * eff_sc[col]);
                }
            }
        }
    }
}

#define HIX2_FITQ2_METAL_DEF_NAX8_GSK(NAME, CODE_ID) \
kernel void hix2_fitq2_##NAME##_gemv_a8_nax8_gsk( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_a[8u * 128u]; \
    threadgroup int8_t tg_b[32u * 128u]; \
    threadgroup uint32_t s_last; \
    fitq2_gemv_a8_nax8_gsk_impl<CODE_ID>(args, tg_id, tid, tg_a, tg_b, s_last); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_nax8_gsk_128db( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_b[2u * 32u * 128u]; \
    threadgroup uint32_t s_last; \
    fitq2_gemv_a8_nax8_gsk_128db_impl<CODE_ID>(args, tg_id, tid, tg_b, s_last); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_nax8_gsk_128db_b16( \
    constant Hix2FitqGemmA8Args& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup int8_t tg_b[2u * 16u * 128u]; \
    threadgroup uint32_t s_last; \
    fitq2_gemv_a8_nax8_gsk_128db_b16_impl<CODE_ID>(args, tg_id, tid, tg_b, s_last); \
}

HIX2_FITQ2_METAL_DEF_NAX8_GSK(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_METAL_DEF_NAX8_GSK(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_METAL_DEF_NAX8_GSK(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_METAL_DEF_NAX8_GSK(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_METAL_DEF_NAX8_GSK(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
#endif

// High-occupancy 32-row/TG MoE w2 routed GEMV with fused KIR atomic FWHT-128 unrotation.
// Grid: (r_total / 32, pairs, 1), Threadgroup: (128, 1, 1) -> 4 waves (sk=4) x 2 tiles/TG = 512 TGs (8 TGs/core on M5U).
// Replaces t8_sk2_unrot128 (128 TGs, starved on cold DRAM) and eliminates hix2_fitq2_unrot_out (-40 ops/-40 barriers).
// Measured 1.695x vs t2_sk8+unrot_out on 168 MB cold DRAM (15.94 -> 9.41 us/L, 445.9 GB/s).
struct Hix2FitqGemvA8MoeUnrotArgs {
    Hix2FitqGemvA8Args base;
    uint64_t ctr_va;
    uint64_t pad0;
};

template <uint32_t CodeId>
static inline void fitq2_gemv_a8_cta_sk4_t2_unrot128_impl(
    constant Hix2FitqGemvA8MoeUnrotArgs& full_args,
    uint32_t rt,
    uint32_t pid,
    uint32_t tid,
    threadgroup float* tg_red) {
    constant Hix2FitqGemvA8Args& args = full_args.base;
    if (pid >= args.m_tokens) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const int32_t eid = fitq2_resolve_local_eid(int32_t(raw_eid), args.expert_mod);
        if (eid < 0) return;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    if (rt >= (desc->r_total >> 5)) return;
    if constexpr (CodeId == kFitq2V4LoId) {
        if (code == HIX2_FITQ_CODE_FQ3P5) { fitq2_gemv_a8_cta_sk4_t2_unrot128_impl<HIX2_FITQ_CODE_FQ3P5>(full_args, rt, pid, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ4)   { fitq2_gemv_a8_cta_sk4_t2_unrot128_impl<HIX2_FITQ_CODE_FQ4>(full_args, rt, pid, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ3)   { fitq2_gemv_a8_cta_sk4_t2_unrot128_impl<HIX2_FITQ_CODE_FQ3>(full_args, rt, pid, tid, tg_red); return; }
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_v4 = reinterpret_cast<device const uint4*>(args.x_i8_va) + uint64_t(xrow) * k_tiles;
    device const float* xsc_row = reinterpret_cast<device const float*>(args.x_sc_va) + uint64_t(xrow) * k_blk;
    device const int32_t* xsum_row = reinterpret_cast<device const int32_t*>(args.x_sum_va) + uint64_t(xrow) * k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);

    float acc_f32 = 0.0f;
    for (uint32_t kb = wave; kb < k_blk; kb += 4u) {
        const uint32_t kt_begin = kb * 8u;
        const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
        int32_t blk_i = 0;
        for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
            uint32_t q[4];
            if constexpr (fitq2_is_v4_template<CodeId>()) {
                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
            } else {
                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
            }
            short4 qs0, qs1, qs2, qs3;
            fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
            blk_i += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_v4[kt]);
        }
        acc_f32 += fitq2_blk_contrib_i32<CodeId>(blk_i, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
    }

    if (wave > 0u) hix2_metal::kir_metal_fitq2_splitk_store_tg<4u, 1u>(tg_red, 0u, wave, 0u, lane, acc_f32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave == 0u) {
        const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<4u, 1u>(tg_red, 0u, 0u, lane, acc_f32);
        const float s_row = (col < args.out_stride)
            ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
            : 0.0f;
        if (col < args.out_stride) {
            fitq2_store_elem(args.out_va, uint64_t(pid) * args.out_stride + col, args.out_f32, tot * s_row);
        }
        if (desc->rot_out == 128u) {
            const uint32_t n_b128 = desc->r_total >> 7;
            const uint32_t b128 = rt >> 2;
            const uint32_t col_u = b128 * 128u + lane * 4u;
            const uint64_t off_u = uint64_t(pid) * args.out_stride + col_u;
            hix2_metal::kir_metal_fitq2_atomic_unrot128_wave0(
                reinterpret_cast<device atomic_uint*>(full_args.ctr_va),
                pid * n_b128 + b128,
                lane,
                [&](thread float (&v)[4]) { fitq2_load_vec4(args.out_va, off_u, args.out_f32, v); },
                [&](thread float (&v)[4]) {
                    if (desc->out_signs_va != 0ull) {
                        const uint32_t sw = reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5];
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) v[i] = fitq2_apply_sign_word(v[i], sw, col_u + i);
                    }
                },
                [&](thread const float (&v)[4]) { fitq2_store_vec4(args.out_va, off_u, args.out_f32, v); });
        }
    }
}

kernel void hix2_fitq2_v4_lo_gemv_a8_cta_sk4_t2_unrot128(
    constant Hix2FitqGemvA8MoeUnrotArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_red[3 * 32];
    fitq2_gemv_a8_cta_sk4_t2_unrot128_impl<kFitq2V4LoId>(args, tg_id.x, tg_id.y, tid, tg_red);
}

// Grouped M=2..8 MoE w2 GEMV (64 rows/TG, 256t, CtaSk=4, MChunk=4) with fused atomic FWHT-128 unrotation.
// Both TGs in each 128-row block (rt & ~1, rt | 1) share the same group g_idx, so one self-resetting
// mod-2 atomic counter per (g_idx, b128) unrots all c_cnt outputs in a single fence round.
// Eliminates all 40 w2 hix2_fitq2_unrot_out launches + 40 barriers on M=2..5.
struct Hix2FitqGemvA8GroupedUnrotArgs {
    Hix2FitqGemvA8GroupedArgs base;
    uint64_t ctr_va;
    uint64_t pad0;
};

template <uint32_t CodeId>
static inline void fitq2_gemv_a8_cta_sk4_grouped_m4_unrot128_impl(
    constant Hix2FitqGemvA8GroupedUnrotArgs& full_args,
    uint32_t rt,
    uint32_t g_idx,
    uint32_t tid,
    threadgroup float* tg_red) {
    constant Hix2FitqGemvA8GroupedArgs& args = full_args.base;
    const uint32_t n_uniq = reinterpret_cast<device const uint32_t*>(args.num_uniq_va)[0];
    if (g_idx >= n_uniq) return;

    device const Hix2MoeUniqueGroup* grp = reinterpret_cast<device const Hix2MoeUniqueGroup*>(args.groups_va) + g_idx;
    const uint32_t eid = grp->eid;
    const uint32_t m_cnt_raw = grp->count;
    const uint32_t m_cnt = (m_cnt_raw < 8u) ? m_cnt_raw : 8u;
    if (int32_t(eid) < 0 || m_cnt == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    if (rt >= ((desc->r_total + 63u) >> 6)) return;
    if constexpr (CodeId == kFitq2V4LoId) {
        if (code == HIX2_FITQ_CODE_FQ3P5) { fitq2_gemv_a8_cta_sk4_grouped_m4_unrot128_impl<HIX2_FITQ_CODE_FQ3P5>(full_args, rt, g_idx, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ4)   { fitq2_gemv_a8_cta_sk4_grouped_m4_unrot128_impl<HIX2_FITQ_CODE_FQ4>(full_args, rt, g_idx, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ3)   { fitq2_gemv_a8_cta_sk4_grouped_m4_unrot128_impl<HIX2_FITQ_CODE_FQ3>(full_args, rt, g_idx, tid, tg_red); return; }
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t op_w0 = reinterpret_cast<device const uint32_t*>(grp->out_pid)[0];
    const uint32_t op_w1 = reinterpret_cast<device const uint32_t*>(grp->out_pid)[1];
    const uint32_t xr_w0 = (args.x_is_pid != 0u) ? op_w0 : reinterpret_cast<device const uint32_t*>(grp->xrow)[0];
    const uint32_t xr_w1 = (args.x_is_pid != 0u) ? op_w1 : reinterpret_cast<device const uint32_t*>(grp->xrow)[1];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t whalf = wave & 1u;
    const uint32_t sk_part = wave >> 1;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 4u + whalf * 2u + (lane >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_base = reinterpret_cast<device const uint4*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    const float s_row = (col < args.out_stride)
        ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
        : 0.0f;

    const uint32_t n_b128 = desc->r_total >> 7;
    const uint32_t b128 = rt >> 1;
    const uint32_t col_u = b128 * 128u + lane * 4u;
    const uint32_t sw = (desc->out_signs_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5]
        : 0u;
    device atomic_uint* ctr = reinterpret_cast<device atomic_uint*>(full_args.ctr_va);

    // Singleton fast path (~90% of groups at K=3..4, 256 experts).
    if (m_cnt == 1u) {
        const uint32_t xr0 = xr_w0 & 0xFFu;
        const uint32_t op0 = op_w0 & 0xFFu;
        device const uint4* xi_row = xi_base + uint64_t(xr0) * k_tiles;
        device const float* xsc_row = xsc_base + uint64_t(xr0) * k_blk;
        device const int32_t* xsum_row = xsum_base + uint64_t(xr0) * k_blk;
        float acc0 = 0.0f;
        for (uint32_t kb = sk_part; kb < k_blk; kb += 4u) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            int32_t blk_i0 = 0;
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                if constexpr (fitq2_is_v4_template<CodeId>()) {
                    fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                } else {
                    fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                }
                short4 qs0, qs1, qs2, qs3;
                fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                blk_i0 += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_row[kt]);
            }
            acc0 += fitq2_blk_contrib_i32<CodeId>(blk_i0, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
        }
        if (sk_part > 0u) hix2_metal::kir_metal_fitq2_splitk_store_tg<4u, 2u>(tg_red, 0u, sk_part, whalf, lane, acc0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk_part == 0u && col < args.out_stride) {
            const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<4u, 2u>(tg_red, 0u, whalf, lane, acc0);
            fitq2_store_elem(args.out_va, uint64_t(op0) * args.out_stride + col, args.out_f32, tot * s_row);
        }
        if (desc->rot_out == 128u) {
            // Ensure both whalf=0 (wave 0) and whalf=1 (wave 1) out_va writes are visible before wave 0 signals unrot128.
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (wave == 0u) {
                const uint64_t off_u = uint64_t(op0) * args.out_stride + col_u;
                hix2_metal::kir_metal_fitq2_atomic_unrot128_wave0_mod<2u>(
                    ctr,
                    (g_idx * 2u) * n_b128 + b128,
                    lane,
                    [&](thread float (&v)[4]) { fitq2_load_vec4(args.out_va, off_u, args.out_f32, v); },
                    [&](thread float (&v)[4]) {
                        if (desc->out_signs_va != 0ull) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
                        }
                    },
                    [&](thread const float (&v)[4]) { fitq2_store_vec4(args.out_va, off_u, args.out_f32, v); });
            }
        }
        return;
    }

    uint32_t m_off = 0u;
    do {
        const uint32_t rem = m_cnt - m_off;
        const uint32_t c_cnt = (rem < 4u) ? rem : 4u;
        const uint32_t xr_lo = (m_off == 0u) ? xr_w0 : xr_w1;
        const uint32_t op_lo = (m_off == 0u) ? op_w0 : op_w1;

        float acc_f32[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t kb = sk_part; kb < k_blk; kb += 4u) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            int32_t blk_i[4] = { 0, 0, 0, 0 };
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                if constexpr (fitq2_is_v4_template<CodeId>()) {
                    fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, half_base, plan, dyn, q);
                } else {
                    fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                }
                short4 qs0, qs1, qs2, qs3;
                fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (m < c_cnt) {
                        const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                        blk_i[m] += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_base[uint64_t(xr) * k_tiles + kt]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (m < c_cnt) {
                    const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                    const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                    acc_f32[m] += fitq2_blk_contrib_i32<CodeId>(blk_i[m], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
                }
            }
        }
        if (sk_part > 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (m < c_cnt) hix2_metal::kir_metal_fitq2_splitk_store_tg<4u, 2u>(tg_red, m, sk_part, whalf, lane, acc_f32[m]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk_part == 0u && col < args.out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (m < c_cnt) {
                    const uint32_t op = (op_lo >> (m * 8u)) & 0xFFu;
                    const float tot = hix2_metal::kir_metal_fitq2_splitk_sum_tg<4u, 2u>(tg_red, m, whalf, lane, acc_f32[m]);
                    fitq2_store_elem(args.out_va, uint64_t(op) * args.out_stride + col, args.out_f32, tot * s_row);
                }
            }
        }
        if (desc->rot_out == 128u) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (wave == 0u) {
                // Disjoint self-resetting mod-2 counter per (g_idx, m_chunk) avoids races when m_cnt > 4.
                hix2_metal::kir_metal_fitq2_atomic_unrot128_multi_wave0_mod<2u>(
                    ctr,
                    (g_idx * 2u + (m_off >> 2)) * n_b128 + b128,
                    c_cnt,
                    lane,
                    [&](uint32_t m, thread float (&v)[4]) {
                        const uint32_t op = (op_lo >> (m * 8u)) & 0xFFu;
                        fitq2_load_vec4(args.out_va, uint64_t(op) * args.out_stride + col_u, args.out_f32, v);
                    },
                    [&](thread float (&v)[4]) {
                        if (desc->out_signs_va != 0ull) {
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
                        }
                    },
                    [&](uint32_t m, thread const float (&v)[4]) {
                        const uint32_t op = (op_lo >> (m * 8u)) & 0xFFu;
                        fitq2_store_vec4(args.out_va, uint64_t(op) * args.out_stride + col_u, args.out_f32, v);
                    });
            }
        }
        if (m_off + 4u < m_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
        m_off += 4u;
    } while (m_off < m_cnt);
}

kernel void hix2_fitq2_v4_lo_gemv_a8_cta_sk4_grouped_m4_unrot128(
    constant Hix2FitqGemvA8GroupedUnrotArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_red[4u * 3u * 2u * 32u];
    fitq2_gemv_a8_cta_sk4_grouped_m4_unrot128_impl<kFitq2V4LoId>(args, tg_id.x, tg_id.y, tid, tg_red);
}

// Zero-atomic 128-col/TG grouped MoE w2 GEMV + in-register FWHT128 epilogue (256t = 128 cols x 2 K-halves).
// Owns one complete 128-col output block per TG: eliminates global atomic counter contention,
// mem_device barrier, and DRAM reload. Uses pre-unpacked tg_x on m_cnt == 1 (k_tiles <= 128).
template <uint32_t CodeId>
static inline void fitq2_gemv_a8_noat128_grouped_m4_unrot128_impl(
    constant Hix2FitqGemvA8GroupedUnrotArgs& full_args,
    uint32_t b128,
    uint32_t g_idx,
    uint32_t tid,
    threadgroup float* tg_h,
    threadgroup half4* tg_x) {
    constant Hix2FitqGemvA8GroupedArgs& args = full_args.base;
    const uint32_t n_uniq = reinterpret_cast<device const uint32_t*>(args.num_uniq_va)[0];
    if (g_idx >= n_uniq) return;

    device const Hix2MoeUniqueGroup* grp = reinterpret_cast<device const Hix2MoeUniqueGroup*>(args.groups_va) + g_idx;
    const uint32_t eid = grp->eid;
    const uint32_t m_cnt_raw = grp->count;
    const uint32_t m_cnt = (m_cnt_raw < 8u) ? m_cnt_raw : 8u;
    if (int32_t(eid) < 0 || m_cnt == 0u) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    if (b128 >= (desc->r_total >> 7)) return;
    if constexpr (CodeId == kFitq2V4LoId) {
        if (code == HIX2_FITQ_CODE_FQ3P5) { fitq2_gemv_a8_noat128_grouped_m4_unrot128_impl<HIX2_FITQ_CODE_FQ3P5>(full_args, b128, g_idx, tid, tg_h, tg_x); return; }
        if (code == HIX2_FITQ_CODE_FQ4)   { fitq2_gemv_a8_noat128_grouped_m4_unrot128_impl<HIX2_FITQ_CODE_FQ4>(full_args, b128, g_idx, tid, tg_h, tg_x); return; }
        if (code == HIX2_FITQ_CODE_FQ3)   { fitq2_gemv_a8_noat128_grouped_m4_unrot128_impl<HIX2_FITQ_CODE_FQ3>(full_args, b128, g_idx, tid, tg_h, tg_x); return; }
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t op_w0 = reinterpret_cast<device const uint32_t*>(grp->out_pid)[0];
    const uint32_t op_w1 = reinterpret_cast<device const uint32_t*>(grp->out_pid)[1];
    const uint32_t xr_w0 = (args.x_is_pid != 0u) ? op_w0 : reinterpret_cast<device const uint32_t*>(grp->xrow)[0];
    const uint32_t xr_w1 = (args.x_is_pid != 0u) ? op_w1 : reinterpret_cast<device const uint32_t*>(grp->xrow)[1];

    const uint32_t col_loc = tid & 127u;
    const uint32_t k_half = tid >> 7;
    const uint32_t r = col_loc & 15u;
    const uint32_t tile_r = b128 * 8u + (col_loc >> 4);
    const uint32_t col = tile_r * 16u + r;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_base = reinterpret_cast<device const uint4*>(args.x_i8_va);
    device const float* xsc_base = reinterpret_cast<device const float*>(args.x_sc_va);
    device const int32_t* xsum_base = reinterpret_cast<device const int32_t*>(args.x_sum_va);
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, 0u, dyn)
        : fitq2_make_lane_plan<CodeId>(r, 0u);
    const float s_row = (col < args.out_stride)
        ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
        : 0.0f;
    const uint32_t col_u = b128 * 128u + (tid & 31u) * 4u;
    const uint32_t sw = (desc->out_signs_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(desc->out_signs_va)[col_u >> 5]
        : 0u;
    const bool use_tgx = (k_tiles <= 128u);

    if (m_cnt == 1u) {
        const uint32_t xr0 = xr_w0 & 0xFFu;
        const uint32_t op0 = op_w0 & 0xFFu;
        device const uint4* xi_row = xi_base + uint64_t(xr0) * k_tiles;
        device const float* xsc_row = xsc_base + uint64_t(xr0) * k_blk;
        device const int32_t* xsum_row = xsum_base + uint64_t(xr0) * k_blk;
        if (use_tgx) {
            if (tid < k_tiles) {
                const uint4 xv = xi_row[tid];
                tg_x[tid * 4u + 0u] = half4(as_type<char4>(xv.x));
                tg_x[tid * 4u + 1u] = half4(as_type<char4>(xv.y));
                tg_x[tid * 4u + 2u] = half4(as_type<char4>(xv.z));
                tg_x[tid * 4u + 3u] = half4(as_type<char4>(xv.w));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn.kShiftC : Fitq2CodeMeta<CodeId>::kShiftC;
        float acc0 = 0.0f;
        for (uint32_t kb = k_half; kb < k_blk; kb += 2u) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            if (use_tgx) {
                float bf0 = 0.0f;
                for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, 0u, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, 0u, plan, q);
                    }
                    threadgroup const half4* xp = &tg_x[kt * 4u];
                    const half4 ah = fma(half4(as_type<uchar4>(q[0])), xp[0],
                                     fma(half4(as_type<uchar4>(q[1])), xp[1],
                                     fma(half4(as_type<uchar4>(q[2])), xp[2],
                                         half4(as_type<uchar4>(q[3])) * xp[3])));
                    bf0 += (float(ah.x) + float(ah.y)) + (float(ah.z) + float(ah.w));
                }
                acc0 += (bf0 + sh_c * float(xsum_row[kb])) * (unit * xsc_row[kb]);
            } else {
                int32_t bi0 = 0;
                for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, 0u, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, 0u, plan, q);
                    }
                    short4 qs0, qs1, qs2, qs3;
                    fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                    bi0 += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_row[kt]);
                }
                acc0 += fitq2_blk_contrib_i32<CodeId>(bi0, unit, xsc_row[kb], xsum_row[kb], dyn.kShiftC);
            }
        }
        tg_h[k_half * 128u + col_loc] = acc0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            device const float* es = reinterpret_cast<device const float*>(desc->eff_scale_va) + b128 * 128u + tid * 4u;
            float v[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) v[j] = (tg_h[tid * 4u + j] + tg_h[128u + tid * 4u + j]) * es[j];
            if (desc->rot_out == 128u) fitq2_fwht_block_simd_regs(v, tid, 128u);
            if (desc->out_signs_va != 0ull) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
            }
            fitq2_store_vec4(args.out_va, uint64_t(op0) * args.out_stride + col_u, args.out_f32, v);
        }
        return;
    }

    uint32_t m_off = 0u;
    do {
        const uint32_t rem = m_cnt - m_off;
        const uint32_t c_cnt = (rem < 4u) ? rem : 4u;
        const uint32_t xr_lo = (m_off == 0u) ? xr_w0 : xr_w1;
        const uint32_t op_lo = (m_off == 0u) ? op_w0 : op_w1;
        if (use_tgx) {
            if (tid < k_tiles) {
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (m < c_cnt) {
                        const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                        const uint4 xv = xi_base[uint64_t(xr) * k_tiles + tid];
                        tg_x[m * 512u + tid * 4u + 0u] = half4(as_type<char4>(xv.x));
                        tg_x[m * 512u + tid * 4u + 1u] = half4(as_type<char4>(xv.y));
                        tg_x[m * 512u + tid * 4u + 2u] = half4(as_type<char4>(xv.z));
                        tg_x[m * 512u + tid * 4u + 3u] = half4(as_type<char4>(xv.w));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float sh_c = fitq2_is_v4_template<CodeId>() ? dyn.kShiftC : Fitq2CodeMeta<CodeId>::kShiftC;
        float acc_f32[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t kb = k_half; kb < k_blk; kb += 2u) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            if (use_tgx) {
                float bf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, 0u, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, 0u, plan, q);
                    }
                    const half4 q0 = half4(as_type<uchar4>(q[0])), q1 = half4(as_type<uchar4>(q[1]));
                    const half4 q2 = half4(as_type<uchar4>(q[2])), q3 = half4(as_type<uchar4>(q[3]));
                    #pragma unroll
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        if (m < c_cnt) {
                            threadgroup const half4* xp = &tg_x[m * 512u + kt * 4u];
                            const half4 ah = fma(q0, xp[0], fma(q1, xp[1], fma(q2, xp[2], q3 * xp[3])));
                            bf[m] += (float(ah.x) + float(ah.y)) + (float(ah.z) + float(ah.w));
                        }
                    }
                }
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (m < c_cnt) {
                        const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                        const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                        acc_f32[m] += (bf[m] + sh_c * float(xsum_base[blk_off])) * (unit * xsc_base[blk_off]);
                    }
                }
            } else {
                int32_t blk_i[4] = { 0, 0, 0, 0 };
                for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                    uint32_t q[4];
                    if constexpr (fitq2_is_v4_template<CodeId>()) {
                        fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, r, 0u, plan, dyn, q);
                    } else {
                        fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, 0u, plan, q);
                    }
                    short4 qs0, qs1, qs2, qs3;
                    fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                    #pragma unroll
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        if (m < c_cnt) {
                            const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                            blk_i[m] += fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_base[uint64_t(xr) * k_tiles + kt]);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t m = 0u; m < 4u; ++m) {
                    if (m < c_cnt) {
                        const uint32_t xr = (xr_lo >> (m * 8u)) & 0xFFu;
                        const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                        acc_f32[m] += fitq2_blk_contrib_i32<CodeId>(blk_i[m], unit, xsc_base[blk_off], xsum_base[blk_off], dyn.kShiftC);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < 4u; ++m) {
            if (m < c_cnt && k_half == 1u) tg_h[m * 128u + col_loc] = acc_f32[m];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_half == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (m < c_cnt) tg_h[m * 128u + col_loc] = (acc_f32[m] + tg_h[m * 128u + col_loc]) * s_row;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                if (m < c_cnt) {
                    const uint32_t op = (op_lo >> (m * 8u)) & 0xFFu;
                    float v[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) v[j] = tg_h[m * 128u + tid * 4u + j];
                    if (desc->rot_out == 128u) fitq2_fwht_block_simd_regs(v, tid, 128u);
                    if (desc->out_signs_va != 0ull) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) v[j] = fitq2_apply_sign_word(v[j], sw, col_u + j);
                    }
                    fitq2_store_vec4(args.out_va, uint64_t(op) * args.out_stride + col_u, args.out_f32, v);
                }
            }
        }
        if (m_off + 4u < m_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
        m_off += 4u;
    } while (m_off < m_cnt);
}

kernel void hix2_fitq2_v4_lo_gemv_a8_noat128_grouped_m4_unrot128(
    constant Hix2FitqGemvA8GroupedUnrotArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_h[4u * 128u];
    threadgroup half4 tg_x[4u * 512u];
    fitq2_gemv_a8_noat128_grouped_m4_unrot128_impl<kFitq2V4LoId>(args, tg_id.x, tg_id.y, tid, tg_h, tg_x);
}

// High-occupancy routed MoE w13 M=1 GEMV (16 rows/TG, 256t, SK=16) for v4_lo codecs.
// Reuses `kir_metal_fitq2_gemv_a8_t1<8u, true, false>` with static FQ3P5/FQ4/FQ3 dispatch;
// wins 1.16x-1.22x over cta_sk8_t2 on M5U (1024x2048, pairs=8).
template <uint32_t CodeId>
static inline void fitq2_gemv_a8_t1_sk16_routed_impl(
    constant Hix2FitqGemvA8Args& args,
    uint32_t tile_r,
    uint32_t pid,
    uint32_t tid,
    threadgroup float* tg_red) {
    if (pid >= args.m_tokens) return;
    int32_t eid = int32_t(pid);
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = fitq2_resolve_local_eid(int32_t(raw_eid), args.expert_mod);
        if (eid < 0) return;
    }
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va) + eid;
    const uint32_t code = desc->code;
    if (!fitq2_matches_code<CodeId>(code)) return;
    const uint32_t n_rt_16 = desc->r_total >> 4;
    if (tile_r >= n_rt_16) return;
    if constexpr (CodeId == kFitq2V4LoId) {
        if (code == HIX2_FITQ_CODE_FQ3P5) { fitq2_gemv_a8_t1_sk16_routed_impl<HIX2_FITQ_CODE_FQ3P5>(args, tile_r, pid, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ4)   { fitq2_gemv_a8_t1_sk16_routed_impl<HIX2_FITQ_CODE_FQ4>(args, tile_r, pid, tid, tg_red); return; }
        if (code == HIX2_FITQ_CODE_FQ3)   { fitq2_gemv_a8_t1_sk16_routed_impl<HIX2_FITQ_CODE_FQ3>(args, tile_r, pid, tid, tg_red); return; }
    }
    const Fitq2V4Dyn dyn = fitq2_is_v4_template<CodeId>() ? fitq2_make_v4_dyn<CodeId>(code) : Fitq2V4Dyn{0u, 0.0f};
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    device const uint32_t* qdata_u32 = reinterpret_cast<device const uint32_t*>(desc->qdata_va);
    device const uint4* xi_v4 = reinterpret_cast<device const uint4*>(args.x_i8_va) + uint64_t(xrow) * k_tiles;
    device const float* xsc_row = reinterpret_cast<device const float*>(args.x_sc_va) + uint64_t(xrow) * k_blk;
    device const int32_t* xsum_row = reinterpret_cast<device const int32_t*>(args.x_sum_va) + uint64_t(xrow) * k_blk;
    const float unit = fitq2_desc_unit<CodeId>(desc);
    const Fitq2LanePlan plan = fitq2_is_v4_template<CodeId>()
        ? fitq2_make_lane_plan_v4(r, half_base, dyn)
        : fitq2_make_lane_plan<CodeId>(r, half_base);
    hix2_metal::kir_metal_fitq2_gemv_a8_t1<8u, true, false>(
        args.out_va,
        0ull,
        args.out_stride,
        args.out_f32,
        desc->r_total,
        k_cols,
        tile_r,
        pid,
        tid,
        xi_v4,
        xsc_row,
        xsum_row,
        reinterpret_cast<device const float*>(desc->eff_scale_va),
        tg_red,
        [&](uint32_t kt, uint32_t rr, uint32_t hb, thread uint32_t (&q)[4]) {
            if constexpr (fitq2_is_v4_template<CodeId>()) {
                fitq2_decode_tile_row_v4<CodeId>(qdata_u32, tile_r, n_rt_16, kt, rr, hb, plan, dyn, q);
            } else {
                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, rr, hb, plan, q);
            }
        },
        [](thread const uint32_t (&q)[4], thread float4& qf0, thread float4& qf1, thread float4& qf2, thread float4& qf3) {
            fitq2_unpack_q_f4<CodeId>(q, qf0, qf1, qf2, qf3);
        },
        [&](int32_t blk_i, float xsc, int32_t xsum) {
            return fitq2_blk_contrib_i32<CodeId>(blk_i, unit, xsc, xsum, dyn.kShiftC);
        },
        [&](float4 blk_acc, float xsc, int32_t xsum) {
            return fitq2_blk_contrib_f4<CodeId>(blk_acc, unit, xsc, xsum, dyn.kShiftC);
        },
        [&](uint64_t, thread float (&)[4]) {},
        [&](uint32_t, thread float (&)[4]) {},
        [&](uint64_t off, float v) { fitq2_store_elem(args.out_va, off, args.out_f32, v); },
        [&](uint64_t, thread const float (&)[4]) {});
}

kernel void hix2_fitq2_v4_lo_gemv_a8_t1_sk16_routed(
    constant Hix2FitqGemvA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_red[7u * 16u];
    fitq2_gemv_a8_t1_sk16_routed_impl<kFitq2V4LoId>(args, tg_id.x, tg_id.y, tid, tg_red);
}
