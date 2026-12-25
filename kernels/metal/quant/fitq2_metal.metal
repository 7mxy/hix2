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
//   - All 15 packed codecs (fq0p5..fq6) + v2_plain8 (`gemv_a8`, `gemv_a8_cta_sk4`,
//     `gemv_a8_grouped`, `gemv_a8_cta_sk4_grouped`, `gemm_a8`, `gemm_a8_splitk`,
//     `gemm_a8_bm16`, `gemm_a8_bm16_splitk`, `gemm_a8_bm64`, `gemm_a8_bm64_splitk`).

#include "hix2_metal_common.h"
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

static inline uint32_t fitq2_alignbit(uint32_t hi, uint32_t lo, uint32_t shift) {
    const uint32_t sh = shift & 31u;
    if (sh == 0u) return lo;
    return (hi << (32u - sh)) | (lo >> sh);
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

static inline uint32_t fitq2_pack_i8x4(float v0, float v1, float v2, float v3, float inv) {
    const int q0 = clamp(int(rint(v0 * inv)), -127, 127);
    const int q1 = clamp(int(rint(v1 * inv)), -127, 127);
    const int q2 = clamp(int(rint(v2 * inv)), -127, 127);
    const int q3 = clamp(int(rint(v3 * inv)), -127, 127);
    return (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q3))) << 24);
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

static inline int32_t fitq2_dot16_u4(thread const uint32_t (&q)[4], uint4 xv) {
    int32_t d = hix2_dot_i8x4_s16(q[0], xv.x, 0);
    d = hix2_dot_i8x4_s16(q[1], xv.y, d);
    d = hix2_dot_i8x4_s16(q[2], xv.z, d);
    d = hix2_dot_i8x4_s16(q[3], xv.w, d);
    return d;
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
static inline float fitq2_blk_contrib(int32_t dot_i32, float unit, float x_sc, int32_t x_sum) {
    const float corr = float(dot_i32) + Fitq2CodeMeta<CodeId>::kShiftC * float(x_sum);
    return corr * (unit * x_sc);
}

constant constexpr uint32_t kFitq2CoarseK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant constexpr uint32_t kFitq2CoarseK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

static inline uint32_t fitq2_shfl_wf5(uint32_t wf0, uint32_t wf1, uint32_t half_base, uint32_t idx) {
    const uint16_t src = static_cast<uint16_t>(half_base | (idx & 15u));
    const uint32_t a = simd_shuffle(wf0, src);
    const uint32_t b = simd_shuffle(wf1, src);
    return (idx < 16u) ? a : b;
}

struct Fitq2LanePlan {
    uint8_t prev_lane;
    uint8_t j_idx[3];
    uint8_t lane_idx[3];
    uint8_t p_sel[4];
    uint8_t c_sel[4];
    uint8_t rshift[4];
};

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
        const uint32_t w_min = ((4u * r + 1u) * M::kS - 1u) >> 5;
        const uint32_t j0 = (w_min + M::Wc - 1u) % M::Wc;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t jk = (j0 + k >= M::Wc) ? (j0 + k - M::Wc) : (j0 + k);
            plan.j_idx[k] = static_cast<uint8_t>(jk);
            plan.lane_idx[k] = static_cast<uint8_t>(half_base | (jk & 15u));
        }
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t e = (4u * r + p + 1u) * M::kS;
            const uint32_t w = (e - 1u) >> 5;
            const uint32_t pw = (w + M::Wc - 1u) % M::Wc;
            const uint32_t dp = (pw >= j0) ? (pw - j0) : (pw + M::Wc - j0);
            const uint32_t dc = (w >= j0) ? (w - j0) : (w + M::Wc - j0);
            plan.p_sel[p] = static_cast<uint8_t>(dp);
            plan.c_sel[p] = static_cast<uint8_t>(dc);
            plan.rshift[p] = static_cast<uint8_t>(32u * (w + 1u) - e);
        }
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
    const uint32_t wc0 = (r < M::Wc) ? tile_ptr[r] : 0u;
    uint32_t wc1 = 0u;
    if constexpr (M::Wc > 16u) {
        if (r < (M::Wc - 16u)) wc1 = tile_ptr[16u + r];
    }

    if constexpr (M::V == 16u) {
        const uint32_t pw = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[0]));
        const uint32_t cw = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[1]));
        const uint32_t x = fitq2_alignbit(pw, cw, plan.rshift[0]);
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
            const uint32_t pw = simd_shuffle(wc0, static_cast<ushort>(plan.p_sel[s]));
            const uint32_t cw = simd_shuffle(wc0, static_cast<ushort>(plan.c_sel[s]));
            const uint32_t x = fitq2_alignbit(pw, cw, plan.rshift[s]);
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
        uint32_t wf_r = 0u, wf_a = 0u, wf_b = 0u, wf_c = 0u;
        if constexpr (M::fBits == 1u) {
            const uint32_t wf_self = (r < 8u) ? tile_ptr[M::Wc + r] : 0u;
            wf_a = simd_shuffle(wf_self, static_cast<ushort>(half_base | (r >> 1)));
        } else if constexpr (M::fBits == 2u) {
            wf_r = tile_ptr[M::Wc + r];
        } else if constexpr (M::fBits == 3u) {
            const uint32_t wf0 = tile_ptr[M::Wc + r];
            const uint32_t wf1 = (r < 8u) ? tile_ptr[M::Wc + 16u + r] : 0u;
            const uint32_t g3 = 3u * (r >> 1);
            wf_a = fitq2_shfl_wf5(wf0, wf1, half_base, g3 + 0u);
            wf_b = fitq2_shfl_wf5(wf0, wf1, half_base, g3 + 1u);
            wf_c = fitq2_shfl_wf5(wf0, wf1, half_base, g3 + 2u);
        } else if constexpr (M::fBits == 4u) {
            wf_a = tile_ptr[M::Wc + 2u * r + 0u];
            wf_b = tile_ptr[M::Wc + 2u * r + 1u];
        }

        uint32_t raw_arr[4];
        if constexpr (M::Wc == 16u && M::kS == 8u && M::L == 32u) {
            const uint32_t wc_prev = simd_shuffle(wc0, static_cast<ushort>(plan.prev_lane));
            raw_arr[0] = fitq2_alignbit(wc_prev, wc0, 24u);
            raw_arr[1] = fitq2_alignbit(wc_prev, wc0, 16u);
            raw_arr[2] = fitq2_alignbit(wc_prev, wc0, 8u);
            raw_arr[3] = wc0;
        } else {
            uint32_t w0, w1, w2;
            if constexpr (M::Wc <= 16u) {
                w0 = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[0]));
                w1 = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[1]));
                w2 = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[2]));
            } else {
                const uint32_t a0 = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[0]));
                const uint32_t b0 = simd_shuffle(wc1, static_cast<ushort>(plan.lane_idx[0]));
                w0 = (plan.j_idx[0] < 16u) ? a0 : b0;
                const uint32_t a1 = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[1]));
                const uint32_t b1 = simd_shuffle(wc1, static_cast<ushort>(plan.lane_idx[1]));
                w1 = (plan.j_idx[1] < 16u) ? a1 : b1;
                const uint32_t a2 = simd_shuffle(wc0, static_cast<ushort>(plan.lane_idx[2]));
                const uint32_t b2 = simd_shuffle(wc1, static_cast<ushort>(plan.lane_idx[2]));
                w2 = (plan.j_idx[2] < 16u) ? a2 : b2;
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t ps = plan.p_sel[p];
                const uint8_t cs = plan.c_sel[p];
                const uint32_t pw = (ps == 0u) ? w0 : ((ps == 1u) ? w1 : w2);
                const uint32_t cw = (cs == 0u) ? w0 : ((cs == 1u) ? w1 : w2);
                raw_arr[p] = fitq2_alignbit(pw, cw, plan.rshift[p]);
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
// Shared FWHT + Activation Quantization Helpers
// ---------------------------------------------------------------------------

static inline void fitq2_fwht_bfly_step(thread float (&a)[4], uint32_t lane, ushort mask) {
    const bool hi = (lane & mask) != 0u;
    const float p0 = simd_shuffle_xor(a[0], mask);
    const float p1 = simd_shuffle_xor(a[1], mask);
    const float p2 = simd_shuffle_xor(a[2], mask);
    const float p3 = simd_shuffle_xor(a[3], mask);
    a[0] = hi ? (p0 - a[0]) : (a[0] + p0);
    a[1] = hi ? (p1 - a[1]) : (a[1] + p1);
    a[2] = hi ? (p2 - a[2]) : (a[2] + p2);
    a[3] = hi ? (p3 - a[3]) : (a[3] + p3);
}

static inline void fitq2_fwht_block_simd_regs(thread float (&a)[4], uint32_t lane, uint32_t rot_b) {
    if (rot_b <= 1u) return;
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
    if (rot_b >= 8u) fitq2_fwht_bfly_step(a, lane, ushort(1u));
    if (rot_b >= 16u) fitq2_fwht_bfly_step(a, lane, ushort(2u));
    if (rot_b >= 32u) fitq2_fwht_bfly_step(a, lane, ushort(4u));
    if (rot_b >= 64u) fitq2_fwht_bfly_step(a, lane, ushort(8u));
    if (rot_b >= 128u) fitq2_fwht_bfly_step(a, lane, ushort(16u));
    const float inv_sqrt = rsqrt(float(rot_b));
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] *= inv_sqrt;
}

static inline void fitq2_tg_fwht_chunk(
    threadgroup float* tg_buf, uint32_t chunk_elems, uint32_t rot_in, uint32_t tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t max_rot = (rot_in <= chunk_elems) ? rot_in : chunk_elems;
    const uint32_t half_n = chunk_elems >> 1;
    for (uint32_t step = 1u; step < max_rot; step <<= 1u) {
        const uint32_t low_mask = step - 1u;
        for (uint32_t p = tid; p < half_n; p += 256u) {
            const uint32_t j = p & low_mask;
            const uint32_t i0 = ((p & ~low_mask) << 1) | j;
            const uint32_t i1 = i0 | step;
            const float a = tg_buf[i0];
            const float b = tg_buf[i1];
            tg_buf[i0] = a + b;
            tg_buf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_sqrt = rsqrt(float(max_rot));
    for (uint32_t i = tid; i < chunk_elems; i += 256u) {
        tg_buf[i] *= inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
        const uint32_t q4 = fitq2_pack_i8x4(v[0], v[1], v[2], v[3], inv);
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

kernel void hix2_fitq2_quant_a8_blk128(
    constant Hix2FitqQuantA8Blk128Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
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

    if (rot_in == 1u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (col + 3u < k_cols) {
                const uint2 xv = fitq2_load_h4_bits(xp + col);
                hix2_unpack_h2_word(xv.x, v[0], v[1]);
                hix2_unpack_h2_word(xv.y, v[2], v[3]);
            }
            fitq2_quantize_blk128_simd(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    threadgroup float tg_buf[4096];
    if (rot_in <= 4096u) {
        for (uint32_t c0 = 0u; c0 < k_cols; c0 += 4096u) {
            const uint32_t rem = k_cols - c0;
            const uint32_t chunk = (rem < 4096u) ? rem : 4096u;
            for (uint32_t i = tid; i < chunk; i += 256u) {
                tg_buf[i] = fitq2_load_x_elem(xp, sig, c0 + i, k_cols);
            }
                fitq2_tg_fwht_quant_finish(tg_buf, out_w, out_sc_row, out_sum_row, c0, chunk, rot_in, true, k_cols, tid);
        }
    } else {
        const uint32_t b_sub = rot_in >> 12;
        for (uint32_t r0 = 0u; r0 < k_cols; r0 += rot_in) {
            for (uint32_t b = 0u; b < b_sub; ++b) {
                const uint32_t c0 = r0 + b * 4096u;
                for (uint32_t i = tid; i < 4096u; i += 256u) {
                    const float x0 = fitq2_load_x_elem(xp, sig, r0 + i, k_cols);
                    const float x1 = fitq2_load_x_elem(xp, sig, r0 + 4096u + i, k_cols);
                    const float x2 = (b_sub == 2u) ? 0.0f : fitq2_load_x_elem(xp, sig, r0 + 8192u + i, k_cols);
                    const float x3 = (b_sub == 2u) ? 0.0f : fitq2_load_x_elem(xp, sig, r0 + 12288u + i, k_cols);
                    tg_buf[i] = fitq2_kronecker_combine_elem(b, b_sub, x0, x1, x2, x3);
                }
                fitq2_tg_fwht_quant_finish(tg_buf, out_w, out_sc_row, out_sum_row, c0, 4096u, 4096u, true, k_cols, tid);
            }
        }
    }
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

static inline void fitq2_swiglu_load_unrot128_group(
    device const uint16_t* gp,
    device const uint16_t* up,
    device const uint32_t* w13_osig,
    uint32_t w13_rot_out,
    device const uint32_t* w2_isig,
    uint32_t w2_rot_in,
    uint32_t k_cols,
    uint32_t col_base,
    uint32_t lane,
    thread float (&out4)[4]) {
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
    if (w13_rot_out > 1u) {
        fitq2_fwht_block_simd_regs(g, lane, w13_rot_out);
        fitq2_fwht_block_simd_regs(u, lane, w13_rot_out);
        if (w13_osig != nullptr && col + 3u < k_cols) {
            const uint32_t gs = w13_osig[col >> 5];
            const uint32_t us = w13_osig[(k_cols + col) >> 5];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                g[i] = fitq2_apply_sign_word(g[i], gs, col + i);
                u[i] = fitq2_apply_sign_word(u[i], us, k_cols + col + i);
            }
        }
    }
    const uint32_t isw = (w2_rot_in > 1u && w2_isig != nullptr && col + 3u < k_cols) ? w2_isig[col >> 5] : 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float v = hix2_silu_f32(g[i]) * u[i];
        if (w2_rot_in > 1u && w2_isig != nullptr) v = fitq2_apply_sign_word(v, isw, col + i);
        out4[i] = v;
    }
}

kernel void hix2_fitq2_swiglu_quant_a8_blk128(
    constant Hix2FitqSwigluQuantA8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t p = tg_id.x;
    if (p >= args.n_pairs) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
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

    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(args.gate_up_va) + uint64_t(p) * stride;
    device const uint16_t* up = gp + k_cols;
    device uint32_t* out_w = reinterpret_cast<device uint32_t*>(args.out_i8_va) + (uint64_t(p) * k_cols >> 2);
    device float* out_sc_row = reinterpret_cast<device float*>(args.out_sc_va) + uint64_t(p) * k_blk;
    device int32_t* out_sum_row = reinterpret_cast<device int32_t*>(args.out_sum_va) + uint64_t(p) * k_blk;

    threadgroup float tg_buf[4096];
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
                    fitq2_swiglu_load_unrot128_group(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, c0 + tile * 128u, lane, v);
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
                    fitq2_swiglu_load_unrot128_group(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, r0 + tile * 128u, lane, x0);
                    fitq2_swiglu_load_unrot128_group(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, r0 + 4096u + tile * 128u, lane, x1);
                    if (b_sub != 2u) {
                        fitq2_swiglu_load_unrot128_group(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, r0 + 8192u + tile * 128u, lane, x2);
                        fitq2_swiglu_load_unrot128_group(gp, up, w13_osig, w13_rot_out, w2_isig, w2_rot_in, k_cols, r0 + 12288u + tile * 128u, lane, x3);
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
    device const int32_t* sids = reinterpret_cast<device const int32_t*>(args.sorted_ids_va);
    device const int32_t* eids = reinterpret_cast<device const int32_t*>(args.eids_va);
    device const float* wts = reinterpret_cast<device const float*>(args.weights_va);
    device const Hix2FitqDesc* descs = reinterpret_cast<device const Hix2FitqDesc*>(args.descs_va);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t t_base = uint64_t(tok) * args.top_k;
    for (uint32_t k = 0u; k < args.top_k; ++k) {
        const int32_t pid = sids[t_base + k];
        const int32_t eid_raw = eids[t_base + k];
        if (pid < 0 || eid_raw < 0) continue;
        const float wt = wts[t_base + k];
        const uint32_t eid = (args.expert_mod > 0u) ? (uint32_t(eid_raw) % args.expert_mod) : uint32_t(eid_raw);
        const Hix2FitqDesc desc = descs[eid];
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

// ---------------------------------------------------------------------------
// GEMV / Grouped GEMV / GEMM Templates
// ---------------------------------------------------------------------------

template <uint32_t CodeId, uint32_t CtaSk>
static inline void fitq2_gemv_a8_impl(
    constant Hix2FitqGemvA8Args& args,
    uint32_t rt,
    uint32_t pid,
    uint32_t tid,
    threadgroup float* tg_red) {
    if (pid >= args.m_tokens) return;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }
    if (desc->code != CodeId || rt >= ((desc->r_total + 63u) >> 6)) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t whalf = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 4u + whalf * 2u + (lane >> 4);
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

    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);
    float acc_f32 = 0.0f;

    if (tile_valid) {
        for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            int32_t blk_dot = 0;
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                blk_dot += fitq2_dot16_u4(q, xi_v4[kt]);
            }
            acc_f32 += fitq2_blk_contrib<CodeId>(blk_dot, unit, xsc_row[kb], xsum_row[kb]);
        }
    }

    const float s_row = (tile_valid && col < args.out_stride)
        ? reinterpret_cast<device const float*>(desc->eff_scale_va)[col]
        : 0.0f;

    if constexpr (CtaSk > 1u) {
        if (sk_part > 0u) tg_red[((sk_part - 1u) * 2u + whalf) * 32u + lane] = acc_f32;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            float tot = acc_f32;
            #pragma unroll
            for (uint32_t s = 0u; s < CtaSk - 1u; ++s) tot += tg_red[(s * 2u + whalf) * 32u + lane];
            fitq2_store_elem(args.out_va, uint64_t(pid) * args.out_stride + col, args.out_f32, tot * s_row);
        }
    } else if (tile_valid && col < args.out_stride) {
        fitq2_store_elem(args.out_va, uint64_t(pid) * args.out_stride + col, args.out_f32, acc_f32 * s_row);
    }
}

template <uint32_t CodeId, uint32_t CtaSk>
static inline void fitq2_gemv_a8_grouped_impl(
    constant Hix2FitqGemvA8GroupedArgs& args,
    uint32_t rt,
    uint32_t g_idx,
    uint32_t tid,
    threadgroup float* tg_red) {
    const uint32_t n_uniq = reinterpret_cast<device const uint32_t*>(args.num_uniq_va)[0];
    if (g_idx >= n_uniq) return;

    device const Hix2MoeUniqueGroup* grp = reinterpret_cast<device const Hix2MoeUniqueGroup*>(args.groups_va) + g_idx;
    const uint32_t eid = grp->eid;
    device const Hix2FitqDesc* desc = reinterpret_cast<device const Hix2FitqDesc*>(args.desc_va) + eid;
    if (desc->code != CodeId || rt >= ((desc->r_total + 63u) >> 6)) return;

    const uint32_t m_cnt = grp->count;
    const uint32_t op_lo = reinterpret_cast<device const uint32_t*>(grp->out_pid)[0];
    const uint32_t op_hi = reinterpret_cast<device const uint32_t*>(grp->out_pid)[1];
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo : reinterpret_cast<device const uint32_t*>(grp->xrow)[0];
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi : reinterpret_cast<device const uint32_t*>(grp->xrow)[1];

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t whalf = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t half_base = lane & 16u;
    const uint32_t r = lane & 15u;
    const uint32_t tile_r = rt * 4u + whalf * 2u + (lane >> 4);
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

    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);
    float acc_f32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (tile_valid) {
        for (uint32_t kb = sk_part; kb < k_blk; kb += CtaSk) {
            const uint32_t kt_begin = kb * 8u;
            const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
            int32_t blk_dot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                fitq2_decode_tile_row<CodeId, false>(qdata_u32, tile_r, n_rt_16, kt, k_cols, r, half_base, plan, q);
                #pragma unroll
                for (uint32_t m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                        blk_dot[m] += fitq2_dot16_u4(q, xi_base[uint64_t(xr) * k_tiles + kt]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    const uint64_t blk_off = uint64_t(xr) * k_blk + kb;
                    acc_f32[m] += fitq2_blk_contrib<CodeId>(blk_dot[m], unit, xsc_base[blk_off], xsum_base[blk_off]);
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
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) tg_red[((m * (CtaSk - 1u) + (sk_part - 1u)) * 2u + whalf) * 32u + lane] = acc_f32[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sk_part == 0u && tile_valid && col < args.out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    float tot = acc_f32[m];
                    #pragma unroll
                    for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                        tot += tg_red[((m * (CtaSk - 1u) + s) * 2u + whalf) * 32u + lane];
                    }
                    fitq2_store_elem(args.out_va, uint64_t(op) * args.out_stride + col, args.out_f32, tot * s_row);
                }
            }
        }
    } else if (tile_valid && col < args.out_stride) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                fitq2_store_elem(args.out_va, uint64_t(op) * args.out_stride + col, args.out_f32, acc_f32[m] * s_row);
            }
        }
    }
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
    if (desc->code != CodeId) return;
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

    const Fitq2LanePlan plan = fitq2_make_lane_plan<CodeId>(r, half_base);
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
                    fitq2_decode_tile_row<CodeId, false>(
                        qdata_u32, tile_r, n_rt_16, kt0 + ktl, k_cols, r, half_base, plan, q);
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
                facc[i] += fitq2_blk_contrib<CodeId>(dot_v, unit, xsc_base[blk_off], xsum_base[blk_off]);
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

#define HIX2_FITQ2_METAL_DEF_CODE(NAME, CODE_ID) \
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
kernel void hix2_fitq2_##NAME##_gemv_a8_grouped( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 1u>(args, tg_id.x, tg_id.y, tid, nullptr); \
} \
kernel void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_grouped( \
    constant Hix2FitqGemvA8GroupedArgs& args [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float tg_red[8u * 3u * 2u * 32u]; \
    fitq2_gemv_a8_grouped_impl<CODE_ID, 4u>(args, tg_id.x, tg_id.y, tid, tg_red); \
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

HIX2_FITQ2_METAL_DEF_CODE(fq0p5, HIX2_FITQ_CODE_FQ0P5)
HIX2_FITQ2_METAL_DEF_CODE(fq0p75, HIX2_FITQ_CODE_FQ0P75)
HIX2_FITQ2_METAL_DEF_CODE(fq1, HIX2_FITQ_CODE_FQ1)
HIX2_FITQ2_METAL_DEF_CODE(fq1p25, HIX2_FITQ_CODE_FQ1P25)
HIX2_FITQ2_METAL_DEF_CODE(fq1p5, HIX2_FITQ_CODE_FQ1P5)
HIX2_FITQ2_METAL_DEF_CODE(fq1p75, HIX2_FITQ_CODE_FQ1P75)
HIX2_FITQ2_METAL_DEF_CODE(fq2, HIX2_FITQ_CODE_FQ2)
HIX2_FITQ2_METAL_DEF_CODE(fq2p5, HIX2_FITQ_CODE_FQ2P5)
HIX2_FITQ2_METAL_DEF_CODE(fq3, HIX2_FITQ_CODE_FQ3)
HIX2_FITQ2_METAL_DEF_CODE(fq3p5, HIX2_FITQ_CODE_FQ3P5)
HIX2_FITQ2_METAL_DEF_CODE(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_FITQ2_METAL_DEF_CODE(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_METAL_DEF_CODE(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_METAL_DEF_CODE(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_METAL_DEF_CODE(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_METAL_DEF_CODE(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
