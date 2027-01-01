// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: HI2 v7.0 (hi2v7) Metal 4 NAX & Metal 3.2 Parity Kernels
// Matches kernels/hip/quant/hi2_v7.hip and src/quant/hi2_v7.zig bit-exact:
//   - hix2_v7_decode_to_i8        (cid 40/41/42/43, input_major SoA & AoS)
//   - hix2_v7_gemv_w4nl_perm      (cid 40, MicroExpU4 + OutlierStrip + QadDeltaOverlay)
//   - hix2_v7_gemv_mxfp_e2m1_k2   (cid 41, 2x OCP E2M1 + MicroExpU4 + epilogue)
//   - hix2_v7_gemv_mxfp_e2m1_k3   (cid 42, 2x OCP E2M1 + MicroExpU4 + epilogue)
//   - hix2_v7_gemv_draft_u2       (cid 43, g128 asymmetric scale/zp + epilogue)
//   - hix2_v7_gemm_w4nl_perm      (cid 40, Metal 4 NAX int8 matmul2d(16,32,32) / fallback)
//   - hix2_v7_gemm_mxfp_e2m1_k2   (cid 41, Metal 4 NAX int8 matmul2d(16,32,32) / fallback)
//   - hix2_v7_gemm_mxfp_e2m1_k3   (cid 42, Metal 4 NAX int8 matmul2d(16,32,32) / fallback)
//   - hix2_v7_apply_epilogue      (standalone OutlierStrip + QadDeltaOverlay)

#include "hix2_metal_common.h"
#include "common/hix2_hi2_v7_abi.h"
#include "hix2_metal_epilogue.h"
#include "hix2_metal_fwht.h"
#include "hix2_metal_nax.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_tiles.h"
#include "hix2_metal_u24_k0.h"
#include "hix2_metal_hi2_v6.h"
#include "../qwen4/qwen4_hi2v7_moe_abi_metal.h"

constant uint32_t kHix2V7U24K0[4] = HIX2_U24_K0_INIT;

static_assert(HIX2_HI2V7_W4NL_LUT_W0 == 0x261A1005u, "W4NL LUT W0");
static_assert(HIX2_HI2V7_W4NL_LUT_W1 == 0x72554233u, "W4NL LUT W1");
static_assert(HIX2_HI2V7_W4NL_LUT_W2 == 0xDAE6F0FBu, "W4NL LUT W2");
static_assert(HIX2_HI2V7_W4NL_LUT_W3 == 0x8EABBECDu, "W4NL LUT W3");
static_assert(HIX2_HI2V7_E2M1_LUT_W0 == 0x03020100u, "E2M1 LUT W0");
static_assert(HIX2_HI2V7_E2M1_LUT_W1 == 0x0C080604u, "E2M1 LUT W1");
static_assert(HIX2_HI2V7_E2M1_LUT_W2 == 0xFDFEFF00u, "E2M1 LUT W2");
static_assert(HIX2_HI2V7_E2M1_LUT_W3 == 0xF4F8FAFCu, "E2M1 LUT W3");

#define HIX2_UNPACK16_U8(w0, w1, w2, w3) \
    uint8_t((w0) & 0xFFu), uint8_t(((w0) >> 8) & 0xFFu), uint8_t(((w0) >> 16) & 0xFFu), uint8_t(((w0) >> 24) & 0xFFu), \
    uint8_t((w1) & 0xFFu), uint8_t(((w1) >> 8) & 0xFFu), uint8_t(((w1) >> 16) & 0xFFu), uint8_t(((w1) >> 24) & 0xFFu), \
    uint8_t((w2) & 0xFFu), uint8_t(((w2) >> 8) & 0xFFu), uint8_t(((w2) >> 16) & 0xFFu), uint8_t(((w2) >> 24) & 0xFFu), \
    uint8_t((w3) & 0xFFu), uint8_t(((w3) >> 8) & 0xFFu), uint8_t(((w3) >> 16) & 0xFFu), uint8_t(((w3) >> 24) & 0xFFu)

constant uint8_t kHix2V7E2m1Lut16[16] = {
    HIX2_UNPACK16_U8(HIX2_HI2V7_E2M1_LUT_W0, HIX2_HI2V7_E2M1_LUT_W1, HIX2_HI2V7_E2M1_LUT_W2, HIX2_HI2V7_E2M1_LUT_W3)
};
constant uint8_t kHix2V7W4nlLut16[16] = {
    HIX2_UNPACK16_U8(HIX2_HI2V7_W4NL_LUT_W0, HIX2_HI2V7_W4NL_LUT_W1, HIX2_HI2V7_W4NL_LUT_W2, HIX2_HI2V7_W4NL_LUT_W3)
};
#undef HIX2_UNPACK16_U8

static inline void hix2_v7_decode_w4nl_8(
    uint32_t w,
    bool use_default_lut,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    uint32_t q_e, q_o;
    if (use_default_lut) {
        q_e = hix2_metal_lut_u8x4(kHix2V7W4nlLut16, w & 0x0F0F0F0Fu);
        q_o = hix2_metal_lut_u8x4(kHix2V7W4nlLut16, (w >> 4) & 0x0F0F0F0Fu);
    } else {
        const uint32_t m_e = w & 0x07070707u;
        const uint32_t s_e = ((w >> 1) & 0x04040404u) | 0x03020100u;
        q_e = hix2_metal_v_perm_lut(
            hix2_metal_v_perm_lut(lut3, lut2, m_e),
            hix2_metal_v_perm_lut(lut1, lut0, m_e),
            s_e);
        const uint32_t m_o = (w >> 4) & 0x07070707u;
        const uint32_t s_o = ((w >> 5) & 0x04040404u) | 0x03020100u;
        q_o = hix2_metal_v_perm_lut(
            hix2_metal_v_perm_lut(lut3, lut2, m_o),
            hix2_metal_v_perm_lut(lut1, lut0, m_o),
            s_o);
    }
    // Byte interleave q_e[0,1,2,3] & q_o[0,1,2,3] -> {e0,o0,e1,o1} & {e2,o2,e3,o3}.
    q03 = as_type<uint32_t>(uchar4(
        uint8_t(q_e), uint8_t(q_o), uint8_t(q_e >> 8), uint8_t(q_o >> 8)));
    q47 = as_type<uint32_t>(uchar4(
        uint8_t(q_e >> 16), uint8_t(q_o >> 16), uint8_t(q_e >> 24), uint8_t(q_o >> 24)));
}

static inline uint32_t hix2_v7_decode_mxfp_e2m1_4(uint32_t x24, uint32_t phase) {
    const uint32_t a = mul24(x24 & 0xFFFFFFu, kHix2V7U24K0[phase & 3u]);
    return hix2_metal_lut_u8x4(kHix2V7E2m1Lut16, (a >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t hix2_v7_decode_draft_u2_4(uint32_t w, uint32_t shift_bits) {
    const uint32_t s = w >> shift_bits;
    return (s & 0x03u) |
           ((s & 0x0Cu) << 6) |
           ((s & 0x30u) << 12) |
           ((s & 0xC0u) << 18);
}

template <uint32_t NWORDS, uint32_t KS>
static inline uint32_t hix2_v7_extract_mxfp_window24(uint32_t tile_w, uint32_t t) {
    constexpr uint32_t kBc = 64u * KS;
    const uint32_t end_bit = (t + 1u) * KS;
    uint32_t start_bit = end_bit + (kBc - 24u);
    if (start_bit >= kBc) start_bit -= kBc;
    const uint32_t w0_idx = start_bit >> 5;
    const uint32_t w1_idx = (w0_idx + 1u == NWORDS) ? 0u : (w0_idx + 1u);
    const uint32_t sh = start_bit & 31u;
    const uint32_t hi_w = simd_shuffle(tile_w, static_cast<ushort>(w0_idx));
    const uint32_t lo_w = simd_shuffle(tile_w, static_cast<ushort>(w1_idx));
    return (sh == 0u) ? (hi_w >> 8) : (((hi_w << sh) | (lo_w >> (32u - sh))) >> 8);
}

static inline uint32_t hix2_v7_load_word(
    device const uint32_t* codes,
    bool is_soa,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t word_idx) {
    if (word_idx >= n_words) return 0u;
    const uint64_t off = is_soa
        ? ((uint64_t(kt) * n_words + word_idx) * n_rt + rt)
        : ((uint64_t(kt) * n_rt + rt) * n_words + word_idx);
    return codes[off];
}

static inline void hix2_v7_load_lut_words(
    device const Hix2Hi2V7Desc* desc,
    thread uint32_t& l0,
    thread uint32_t& l1,
    thread uint32_t& l2,
    thread uint32_t& l3) {
    if ((desc->flags & HIX2_HI2V7_FLAG_HAS_W4NL_LUT) != 0u) {
        l0 = desc->w4nl_lut_words[0];
        l1 = desc->w4nl_lut_words[1];
        l2 = desc->w4nl_lut_words[2];
        l3 = desc->w4nl_lut_words[3];
    } else {
        l0 = HIX2_HI2V7_W4NL_LUT_W0;
        l1 = HIX2_HI2V7_W4NL_LUT_W1;
        l2 = HIX2_HI2V7_W4NL_LUT_W2;
        l3 = HIX2_HI2V7_W4NL_LUT_W3;
    }
}

static inline float hix2_v7_micro_exp_pow2_f32(
    device const uint8_t* exp_u4,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t kt) {
    if (blk_k == 0u || exp_u4 == nullptr) return 1.0f;
    const uint32_t shift = (blk_k == 32u) ? 5u : 6u;
    const uint64_t row_bytes = uint64_t(k_cols >> (shift + 1u));
    const uint64_t blk_idx = uint64_t((kt << 4) >> shift);
    const uint8_t byte = exp_u4[uint64_t(r) * row_bytes + (blk_idx >> 1)];
    const uint32_t delta = ((blk_idx & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
    return as_type<float>((127u - delta) << 23);
}

static inline float hix2_v7_load_x_raw_elem(
    uint64_t x_raw_va,
    uint32_t m,
    uint32_t x_raw_stride,
    uint32_t col,
    bool x_raw_f32) {
    const uint64_t off = uint64_t(m) * x_raw_stride + col;
    if (x_raw_f32) {
        return reinterpret_cast<device const float*>(x_raw_va)[off];
    }
    return hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(x_raw_va)[off]);
}

static inline float hix2_v7_outlier_dot_f32(
    device const Hix2Hi2V7Desc* desc,
    uint64_t x_raw_va,
    uint32_t m,
    uint32_t r,
    uint32_t x_raw_stride,
    bool x_raw_f32) {
    const uint32_t k_out = static_cast<uint32_t>(desc->k_out);
    if (k_out == 0u || x_raw_va == 0ull || desc->out_idx_va == 0ull ||
        desc->out_w_va == 0ull || desc->out_scale_va == 0ull) {
        return 0.0f;
    }
    device const uint16_t* out_idx = reinterpret_cast<device const uint16_t*>(desc->out_idx_va);
    device const int8_t* out_w = reinterpret_cast<device const int8_t*>(desc->out_w_va) + uint64_t(r) * k_out;
    device const uint16_t* out_sc = reinterpret_cast<device const uint16_t*>(desc->out_scale_va);
    float acc = 0.0f;
    for (uint32_t j = 0u; j < k_out; ++j) {
        const uint32_t col = static_cast<uint32_t>(out_idx[j]);
        acc += float(out_w[j]) * hix2_v7_load_x_raw_elem(x_raw_va, m, x_raw_stride, col, x_raw_f32);
    }
    return acc * hix2_h_bits2f(out_sc[r]);
}

static inline float hix2_v7_qad_scale_mult(device const Hix2Hi2V7Desc* desc, uint32_t r) {
    if (desc->qad_scale_mult_va == 0ull) return 1.0f;
    return reinterpret_cast<device const float*>(desc->qad_scale_mult_va)[r];
}

static inline void hix2_v7_store_out_elem(
    uint64_t out_va,
    uint64_t idx,
    float val,
    bool out_f32) {
    if (out_f32) {
        reinterpret_cast<device float*>(out_va)[idx] = val;
    } else {
        reinterpret_cast<device uint16_t*>(out_va)[idx] = hix2_f2h_bits(val);
    }
}

static inline uint32_t hix2_v7_decode_p3_f1_d12(uint32_t x_win, uint32_t fw1, uint32_t k) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t vsum = hix2_metal_lut_u8x4(kHix2V6P3Sum128, (a >> 1) & 0x77777777u);
    return ((vsum + fw1 * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
}

static inline void hix2_v7_decode_v6_tri_pair(
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    const uint32_t w_lo = hix2_v7_load_word(codes, is_soa, n_words, kt, rt, n_rt, lane);
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    if (cid == 2u) {
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc10_pair(w_lo, lane, x0, x1);
        q03 = hix2_v6_decode_tri_f0_k(x0, k0);
        q47 = hix2_v6_decode_tri_f0_k(x1, k1);
    } else if (cid == 5u) {
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc7_pair(w_lo, lane, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 14u + (lane >> 2));
        const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
        q03 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 4u);
        q47 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 4u);
    } else if (cid == 6u) {
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc8_pair(w_lo, lane, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 16u + (lane >> 2));
        const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
        q03 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 3u);
        q47 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 3u);
    } else if (cid == 9u) {
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc8_pair(w_lo, lane, x0, x1);
        const uint32_t fw = hix2_v6_shfl_u32(w_lo, 16u + (lane >> 1));
        const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
        const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
        q03 = hix2_v6_decode_cid9_k(x0, f0, k0);
        q47 = hix2_v6_decode_cid9_k(x1, f1, k1);
    } else if (cid == 10u) {
        const uint32_t w_hi = (lane < 2u) ? hix2_v7_load_word(codes, is_soa, 34u, kt, rt, n_rt, 32u + lane) : 0u;
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc9_pair(w_lo, lane, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_w64(w_lo, w_hi, 18u + (lane >> 1));
        const uint32_t f_sh = f_raw >> (h * 4u);
        q03 = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
        q47 = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
    } else {
        q03 = 0u;
        q47 = 0u;
    }
}

static inline void hix2_v7_decode_v6_p3sum_pair(
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    const uint32_t w_lo = hix2_v7_load_word(codes, is_soa, n_words, kt, rt, n_rt, lane);
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    if (cid == 17u) {
        uint32_t x0 = 0u, x1 = 0u, f_raw = 0u;
        if (!is_soa) {
            device const uint32_t* wptr = codes + (uint64_t(kt) * n_rt + rt) * n_words;
            hix2_metal::kir_metal_hi2_extract_l1_ksc9_pair(wptr, lane, x0, x1);
            f_raw = wptr[18u + (lane >> 2)];
        } else {
            hix2_v6_extract_ksc9_pair(w_lo, lane, x0, x1);
            f_raw = hix2_v6_shfl_u32(w_lo, 18u + (lane >> 2));
        }
        const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
        q03 = hix2_v6_decode_p3_f1_k(x0, f_sh & 0x01010101u, k0, 16u);
        q47 = hix2_v6_decode_p3_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 16u);
    } else if (cid == 18u) {
        uint32_t x0 = 0u, x1 = 0u, f_raw = 0u;
        if (!is_soa) {
            device const uint32_t* wptr = codes + (uint64_t(kt) * n_rt + rt) * n_words;
            hix2_metal::kir_metal_hi2_extract_l1_ksc7_pair(wptr, lane, x0, x1);
            f_raw = wptr[14u + (lane >> 1)];
        } else {
            hix2_v6_extract_ksc7_pair(w_lo, lane, x0, x1);
            f_raw = hix2_v6_shfl_u32(w_lo, 14u + (lane >> 1));
        }
        const uint32_t f_sh = f_raw >> (h * 4u);
        q03 = hix2_v6_decode_cid18_k_luts_fw4(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
        q47 = hix2_v6_decode_cid18_k_luts_fw4(x1, f_sh & 0x0C0C0C0Cu, k1, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
    } else if (cid == 38u) {
        int s0 = static_cast<int>((2u * lane + 1u) * 10u) - 24;
        if (s0 < 0) s0 += 640;
        const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
        const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
        const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
        uint32_t x0, x1, f_raw;
        const uint32_t sh0 = 40u - sb0;
        const uint32_t sh1 = sh0 - 10u;
        if (!is_soa) {
            device const uint32_t* wptr = codes + (uint64_t(kt) * n_rt + rt) * n_words;
            hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wptr, wi0, wi1, sh0, sh1, x0, x1);
            f_raw = wptr[20u + (lane >> 2)];
        } else {
            const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
            const uint64_t pair64 = uint64_t(wb) | (uint64_t(wa) << 32);
            x0 = static_cast<uint32_t>(pair64 >> sh0) & 0xFFFFFFu;
            x1 = static_cast<uint32_t>(pair64 >> sh1) & 0xFFFFFFu;
            f_raw = hix2_v6_shfl_u32(w_lo, 20u + (lane >> 2));
        }
        const uint32_t fsb = (lane & 3u) * 2u;
        q03 = hix2_v7_decode_p3_f1_d12(x0, (f_raw >> fsb) & 0x01010101u, k0);
        q47 = hix2_v7_decode_p3_f1_d12(x1, (f_raw >> (fsb + 1u)) & 0x01010101u, k1);
    } else {
        q03 = 0u;
        q47 = 0u;
    }
}

static inline void hix2_v7_load_plain8_pair(
    device const uint32_t* codes,
    bool is_soa,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    const uint32_t i0 = lane << 1;
    q03 = hix2_v7_load_word(codes, is_soa, 64u, kt, rt, n_rt, i0);
    q47 = hix2_v7_load_word(codes, is_soa, 64u, kt, rt, n_rt, i0 + 1u);
}

static inline void hix2_v7_decode_tile_pair_for_lane(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t cid,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    if (cid == HIX2_HI2V7_CID_W4NL_PERM) {
        const bool has_custom_lut = ((desc->flags & HIX2_HI2V7_FLAG_HAS_W4NL_LUT) != 0u);
        uint32_t l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u;
        if (has_custom_lut) hix2_v7_load_lut_words(desc, l0, l1, l2, l3);
        const uint32_t w = hix2_v7_load_word(codes, is_soa, 32u, kt, rt, n_rt, lane);
        hix2_v7_decode_w4nl_8(w, !has_custom_lut, l0, l1, l2, l3, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K2) {
        const uint32_t tw = hix2_v7_load_word(codes, is_soa, 16u, kt, rt, n_rt, lane);
        const uint32_t t0 = lane << 1;
        q03 = hix2_v7_decode_mxfp_e2m1_4(hix2_v7_extract_mxfp_window24<16u, 8u>(tw, t0), t0 & 3u);
        q47 = hix2_v7_decode_mxfp_e2m1_4(hix2_v7_extract_mxfp_window24<16u, 8u>(tw, t0 + 1u), (t0 + 1u) & 3u);
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K3) {
        const uint32_t tw = hix2_v7_load_word(codes, is_soa, 24u, kt, rt, n_rt, lane);
        const uint32_t t0 = lane << 1;
        q03 = hix2_v7_decode_mxfp_e2m1_4(hix2_v7_extract_mxfp_window24<24u, 12u>(tw, t0), t0 & 3u);
        q47 = hix2_v7_decode_mxfp_e2m1_4(hix2_v7_extract_mxfp_window24<24u, 12u>(tw, t0 + 1u), (t0 + 1u) & 3u);
    } else if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        hix2_v7_decode_v6_tri_pair(codes, is_soa, cid, desc->n_words, kt, rt, n_rt, lane, q03, q47);
    } else if (cid == 17u || cid == 18u || cid == 38u) {
        hix2_v7_decode_v6_p3sum_pair(codes, is_soa, cid, desc->n_words, kt, rt, n_rt, lane, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_PLAIN8) {
        hix2_v7_load_plain8_pair(codes, is_soa, kt, rt, n_rt, lane, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_DRAFT_U2) {
        const uint32_t row_in = lane >> 1;
        const uint32_t khalf = lane & 1u;
        const uint32_t tw = hix2_v7_load_word(codes, is_soa, 16u, kt, rt, n_rt, lane);
        const uint32_t w_row = simd_shuffle(tw, static_cast<ushort>(row_in));
        const uint32_t sh = khalf << 4;
        q03 = hix2_v7_decode_draft_u2_4(w_row, sh);
        q47 = hix2_v7_decode_draft_u2_4(w_row, sh + 8u);
    } else {
        q03 = 0u;
        q47 = 0u;
    }
}

// ---------------------------------------------------------------------------
// 1. Tile Decoder (`hix2_v7_decode_to_i8`)
//    Grid: (ns / 16, k_cols / 16, 1), Threadgroup: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_v7_decode_to_i8(
    constant Hix2Hi2V7DecodeI8Args& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint32_t rt_local = tg_id.x;
    const uint32_t kt = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t n_rt_local = args.ns >> 4;
    const uint32_t n_rt_total = desc->r_total >> 4;
    const uint32_t n_kt = desc->k_cols >> 4;
    if (rt_local >= n_rt_local || kt >= n_kt) return;

    const uint32_t rt = (args.r0 >> 4) + rt_local;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device uint32_t* out_u32 = reinterpret_cast<device uint32_t*>(args.out_i8_va);

    uint32_t q03 = 0u, q47 = 0u;
    hix2_v7_decode_tile_pair_for_lane(
        desc, codes, is_soa, kt, rt, n_rt_total, lane, static_cast<uint32_t>(desc->uniform_cid), q03, q47);

    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint64_t dst_off = uint64_t((rt_local << 4) + row_in) * (desc->k_cols >> 2) + (kt << 2) + (khalf << 1);
    out_u32[dst_off + 0u] = q03;
    out_u32[dst_off + 1u] = q47;
}

// ---------------------------------------------------------------------------
// 2. Decode GEMVs (SIMD32 cooperative, zero threadgroup memory)
//    Grid: (r_total / 16, m_tokens, 1), Threadgroup: (32, 1, 1)
// ---------------------------------------------------------------------------
template <uint32_t CID>
static inline void hix2_v7_gemv_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t rt,
    uint32_t m,
    uint32_t lane) {
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m >= args.m_tokens) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);
    const uint32_t blk_k = desc->blk_k;

    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    float acc = 0.0f;

    const uint32_t cid_rt = (CID == 0u) ? static_cast<uint32_t>(desc->uniform_cid) : CID;
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        uint32_t q03 = 0u, q47 = 0u;
        hix2_v7_decode_tile_pair_for_lane(desc, codes, is_soa, kt, rt, n_rt, lane, cid_rt, q03, q47);
        const uint32_t x_col = (kt << 2) + (khalf << 1);
        int32_t dot = hix2_metal::kir_metal_dot_i8x4(q03, x_u32[x_col + 0u], 0);
        dot = hix2_metal::kir_metal_dot_i8x4(q47, x_u32[x_col + 1u], dot);
        acc += float(dot) * hix2_v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
    }

    acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);
    if (khalf == 0u && r < r_total) {
        device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
        device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
        const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
        float val = acc * x_sc[m] * rscale;
        val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
        hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
    }
}

kernel void hix2_v7_gemv_w4nl_perm(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    hix2_v7_gemv_impl<HIX2_HI2V7_CID_W4NL_PERM>(args, tg_id.x, tg_id.y, lane);
}

kernel void hix2_v7_gemv_mxfp_e2m1_k2(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    hix2_v7_gemv_impl<HIX2_HI2V7_CID_MXFP_E2M1_K2>(args, tg_id.x, tg_id.y, lane);
}

kernel void hix2_v7_gemv_mxfp_e2m1_k3(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    hix2_v7_gemv_impl<HIX2_HI2V7_CID_MXFP_E2M1_K3>(args, tg_id.x, tg_id.y, lane);
}

kernel void hix2_v7_gemv_v6_tri(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    hix2_v7_gemv_impl<0u>(args, tg_id.x, tg_id.y, lane);
}

kernel void hix2_v7_gemv_v6_p3sum(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    hix2_v7_gemv_impl<0u>(args, tg_id.x, tg_id.y, lane);
}

// Coalesced AoS plain8 (cid=23, blk_k=0) multi-wave SIMD32 dot product.
// Each SIMD32 wave reads 2 consecutive kt tiles (16 rows x 16 cols each) using
// 16-byte aligned uint4 loads across lanes 0..15 (kt) and 16..31 (kt+1).
static inline void hix2_v7_plain8_aos_wave_acc(
    device const uint32_t* codes,
    device const uint32_t* x_u32,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t wave,
    uint32_t n_waves,
    uint32_t lane,
    thread int32_t& out_acc_i) {
    const uint32_t row_in = lane & 15u;
    const uint32_t k_off = lane >> 4; // 0 or 1
    int32_t acc0 = 0;
    int32_t acc1 = 0;
    const uint32_t n_pairs = n_kt >> 1;
    const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
    const uint32_t pair_step = n_waves;
    const uint32_t pair_step2 = pair_step * 2u;

    uint32_t p = wave;
    // 2x unrolled loop for memory-level parallelism on 64-core M5U.
    for (; p + pair_step < n_pairs; p += pair_step2) {
        const uint32_t kt0 = (p << 1) + k_off;
        const uint32_t kt1 = ((p + pair_step) << 1) + k_off;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt0) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 << 2));
        const uint4 w1 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt1) * kt_stride_words + row_word_off);
        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt1 << 2));
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.x, x0.x, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.y, x0.y, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.z, x0.z, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.w, x0.w, acc0);
        acc1 = hix2_metal::kir_metal_dot_i8x4(w1.x, x1.x, acc1);
        acc1 = hix2_metal::kir_metal_dot_i8x4(w1.y, x1.y, acc1);
        acc1 = hix2_metal::kir_metal_dot_i8x4(w1.z, x1.z, acc1);
        acc1 = hix2_metal::kir_metal_dot_i8x4(w1.w, x1.w, acc1);
    }
    for (; p < n_pairs; p += pair_step) {
        const uint32_t kt0 = (p << 1) + k_off;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt0) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 << 2));
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.x, x0.x, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.y, x0.y, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.z, x0.z, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.w, x0.w, acc0);
    }
    // Tail single kt when n_kt is odd (wave 0 lanes 0..15).
    if ((n_kt & 1u) != 0u && wave == 0u && k_off == 0u) {
        const uint32_t kt_last = n_kt - 1u;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt_last) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt_last << 2));
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.x, x0.x, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.y, x0.y, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.z, x0.z, acc0);
        acc0 = hix2_metal::kir_metal_dot_i8x4(w0.w, x0.w, acc0);
    }
    int32_t sum = acc0 + acc1;
    sum += hix2_metal::kir_metal_shfl_xor_i32<16>(sum);
    out_acc_i = sum;
}

static inline void hix2_v7_plain8_aos_wave_acc_f32(
    device const uint32_t* codes,
    device const uint32_t* x_u32,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t wave,
    uint32_t n_waves,
    uint32_t lane,
    thread float& out_acc_f) {
    const uint32_t row_in = lane & 15u;
    const uint32_t k_off = lane >> 4; // 0 or 1
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const uint32_t n_pairs = n_kt >> 1;
    const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
    const uint32_t pair_step = n_waves;
    const uint32_t pair_step2 = pair_step * 2u;

    uint32_t p = wave;
    // 2x unrolled vectorized float4 FMA loop: 1,175-1,184 GB/s on M5U (1.22-1.27x vs int32 dot_i8x4).
    for (; p + pair_step < n_pairs; p += pair_step2) {
        const uint32_t kt0 = (p << 1) + k_off;
        const uint32_t kt1 = ((p + pair_step) << 1) + k_off;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt0) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 << 2));
        const uint4 w1 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt1) * kt_stride_words + row_word_off);
        const uint4 x1 = *reinterpret_cast<device const uint4*>(x_u32 + (kt1 << 2));
        acc0 = fma(float4(as_type<char4>(w0.x)), float4(as_type<char4>(x0.x)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.y)), float4(as_type<char4>(x0.y)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.z)), float4(as_type<char4>(x0.z)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.w)), float4(as_type<char4>(x0.w)), acc0);
        acc1 = fma(float4(as_type<char4>(w1.x)), float4(as_type<char4>(x1.x)), acc1);
        acc1 = fma(float4(as_type<char4>(w1.y)), float4(as_type<char4>(x1.y)), acc1);
        acc1 = fma(float4(as_type<char4>(w1.z)), float4(as_type<char4>(x1.z)), acc1);
        acc1 = fma(float4(as_type<char4>(w1.w)), float4(as_type<char4>(x1.w)), acc1);
    }
    for (; p < n_pairs; p += pair_step) {
        const uint32_t kt0 = (p << 1) + k_off;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt0) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt0 << 2));
        acc0 = fma(float4(as_type<char4>(w0.x)), float4(as_type<char4>(x0.x)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.y)), float4(as_type<char4>(x0.y)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.z)), float4(as_type<char4>(x0.z)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.w)), float4(as_type<char4>(x0.w)), acc0);
    }
    // Tail single kt when n_kt is odd (wave 0 lanes 0..15).
    if ((n_kt & 1u) != 0u && wave == 0u && k_off == 0u) {
        const uint32_t kt_last = n_kt - 1u;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt_last) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<device const uint4*>(x_u32 + (kt_last << 2));
        acc0 = fma(float4(as_type<char4>(w0.x)), float4(as_type<char4>(x0.x)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.y)), float4(as_type<char4>(x0.y)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.z)), float4(as_type<char4>(x0.z)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.w)), float4(as_type<char4>(x0.w)), acc0);
    }
    const float4 v = acc0 + acc1;
    float sum = (v.x + v.y) + (v.z + v.w);
    sum += hix2_metal::kir_metal_shfl_xor_f32<16>(sum);
    out_acc_f = sum;
}

static inline void hix2_v7_plain8_aos_wave_acc_f32_tg(
    device const uint32_t* codes,
    threadgroup const uint32_t* x_u32,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t wave,
    uint32_t n_waves,
    uint32_t lane,
    thread float& out_acc_f) {
    const uint32_t row_in = lane & 15u;
    const uint32_t k_off = lane >> 4;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const uint32_t n_pairs = n_kt >> 1;
    const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
    const uint32_t pair_step = n_waves;
    const uint32_t pair_step2 = pair_step * 2u;

    uint32_t p = wave;
    for (; p + pair_step < n_pairs; p += pair_step2) {
        const uint32_t kt0 = (p << 1) + k_off;
        const uint32_t kt1 = ((p + pair_step) << 1) + k_off;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt0) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<threadgroup const uint4*>(x_u32 + (kt0 << 2));
        const uint4 w1 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt1) * kt_stride_words + row_word_off);
        const uint4 x1 = *reinterpret_cast<threadgroup const uint4*>(x_u32 + (kt1 << 2));
        acc0 = fma(float4(as_type<char4>(w0.x)), float4(as_type<char4>(x0.x)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.y)), float4(as_type<char4>(x0.y)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.z)), float4(as_type<char4>(x0.z)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.w)), float4(as_type<char4>(x0.w)), acc0);
        acc1 = fma(float4(as_type<char4>(w1.x)), float4(as_type<char4>(x1.x)), acc1);
        acc1 = fma(float4(as_type<char4>(w1.y)), float4(as_type<char4>(x1.y)), acc1);
        acc1 = fma(float4(as_type<char4>(w1.z)), float4(as_type<char4>(x1.z)), acc1);
        acc1 = fma(float4(as_type<char4>(w1.w)), float4(as_type<char4>(x1.w)), acc1);
    }
    for (; p < n_pairs; p += pair_step) {
        const uint32_t kt0 = (p << 1) + k_off;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt0) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<threadgroup const uint4*>(x_u32 + (kt0 << 2));
        acc0 = fma(float4(as_type<char4>(w0.x)), float4(as_type<char4>(x0.x)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.y)), float4(as_type<char4>(x0.y)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.z)), float4(as_type<char4>(x0.z)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.w)), float4(as_type<char4>(x0.w)), acc0);
    }
    if ((n_kt & 1u) != 0u && wave == 0u && k_off == 0u) {
        const uint32_t kt_last = n_kt - 1u;
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt_last) * kt_stride_words + row_word_off);
        const uint4 x0 = *reinterpret_cast<threadgroup const uint4*>(x_u32 + (kt_last << 2));
        acc0 = fma(float4(as_type<char4>(w0.x)), float4(as_type<char4>(x0.x)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.y)), float4(as_type<char4>(x0.y)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.z)), float4(as_type<char4>(x0.z)), acc0);
        acc0 = fma(float4(as_type<char4>(w0.w)), float4(as_type<char4>(x0.w)), acc0);
    }
    const float4 v = acc0 + acc1;
    float sum = (v.x + v.y) + (v.z + v.w);
    sum += hix2_metal::kir_metal_shfl_xor_f32<16>(sum);
    out_acc_f = sum;
}

// Fused shared-expert SwiGLU + inv_col_scale + pw_sign + FWHT-128 + int8 quant + plain8 float4 FMA GEMV.
// Reuses Hix2Hi2V7MatmulArgs with zero new ABI: x_i8_va = nullable inv_col_scale_va, _pad0 = col_off.
// Preconditions: AoS plain8, blk_k == 0, k_out == 0, rot_in == 128, 128 <= k_cols <= 1024, (k_cols & 127) == 0.
// Grid: (r_total / 16, m_tokens, 1), Threadgroup: (128, 1, 1) (4 waves).
kernel void hix2_v7_gemv_plain8_swiglu_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t rt = tg_id.x;
    const uint32_t m = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    if (rt >= n_rt || m >= args.m_tokens || k_cols < 128u || k_cols > 1024u || (k_cols & 127u) != 0u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_grp = k_cols >> 7; // 1..8
    const uint32_t gu_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : (2u * k_cols);
    device const uint16_t* gu_row = reinterpret_cast<device const uint16_t*>(args.x_raw_va) + uint64_t(m) * gu_stride;
    device const uint16_t* ics = reinterpret_cast<device const uint16_t*>(args.x_i8_va);
    const uint32_t col_off = args._pad0;
    const uint32_t seed = desc->col_seed;
    const float fwht128_norm = 1.0f / sqrt(128.0f);

    threadgroup float s_red[4];
    threadgroup float s_acc_f[4][16];
    threadgroup uint32_t s_xi8[256]; // up to 1024 int8s = 1 KiB

    float4 rv_cache[2];
    float local_am = 0.0f;
    uint32_t gi = 0u;
    for (uint32_t g = wave; g < n_grp; g += 4u) {
        const uint32_t col0 = g * 128u + lane * 4u;
        const uint2 g_pk = *reinterpret_cast<device const uint2*>(gu_row + col0);
        const uint2 u_pk = *reinterpret_cast<device const uint2*>(gu_row + k_cols + col0);
        float g0, g1, g2, g3, u0, u1, u2, u3;
        hix2_unpack_h2_word(g_pk.x, g0, g1);
        hix2_unpack_h2_word(g_pk.y, g2, g3);
        hix2_unpack_h2_word(u_pk.x, u0, u1);
        hix2_unpack_h2_word(u_pk.y, u2, u3);
        float f0 = hix2_silu_f32(g0) * u0;
        float f1 = hix2_silu_f32(g1) * u1;
        float f2 = hix2_silu_f32(g2) * u2;
        float f3 = hix2_silu_f32(g3) * u3;
        if (ics != nullptr) {
            const uint2 ic_pk = *reinterpret_cast<device const uint2*>(ics + col0);
            float i0, i1, i2, i3;
            hix2_unpack_h2_word(ic_pk.x, i0, i1);
            hix2_unpack_h2_word(ic_pk.y, i2, i3);
            f0 *= i0; f1 *= i1; f2 *= i2; f3 *= i3;
        }
        const uint32_t cbase = col_off + col0;
        f0 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 0u, seed);
        f1 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 1u, seed);
        f2 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 2u, seed);
        f3 *= hix2_metal::kir_metal_pw_sign_f32(cbase + 3u, seed);
        hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
        const float4 rv = float4(f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm);
        rv_cache[gi++] = rv;
        local_am = fmax(local_am, fmax(fmax(fabs(rv.x), fabs(rv.y)), fmax(fabs(rv.z), fabs(rv.w))));
    }

    const float tok_am = hix2_metal::kir_metal_block_max_f32<128>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    const float x_sc_local = tok_am * (1.0f / 127.0f);

    gi = 0u;
    for (uint32_t g = wave; g < n_grp; g += 4u) {
        const uint32_t col0 = g * 128u + lane * 4u;
        const float4 rv = rv_cache[gi++];
        s_xi8[col0 >> 2] = hix2_metal::kir_metal_pack_i8x4(rv.x, rv.y, rv.z, rv.w, inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    const uint32_t n_kt = k_cols >> 4;
    float sum_f = 0.0f;
    hix2_v7_plain8_aos_wave_acc_f32_tg(codes, s_xi8, rt, n_rt, n_kt, wave, 4u, lane, sum_f);
    if (lane < 16u) s_acc_f[wave][lane] = sum_f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || lane >= 16u) return;

    const uint32_t r = (rt << 4) + lane;
    if (r < r_total) {
        const float tot = (s_acc_f[0][lane] + s_acc_f[1][lane]) + (s_acc_f[2][lane] + s_acc_f[3][lane]);
        const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
        const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
        device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
        const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
        hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, tot * x_sc_local * rscale, out_f32);
    }
}

// Multi-M plain8 float4 FMA GEMV for Metal (M = 2..8): reads each uint4 weight word ONCE across all M tokens.
// Uses scalar float acc[M] (4x lower VGPR pressure than float4 acc[M]) + 8/16 waves (256/512t) -> 3.4x-9.9x faster than nax_32x64 on M=4/6.
// Exact int32 cross-wave reduction (per-wave FP32 partial <= 2^24 when (k_cols >> 1) <= n_waves * 1024).
// Grid: (r_total / 16, 1, 1), Threadgroup: (n_waves * 32, 1, 1) (n_waves in {8, 16}).
template <uint32_t M_CAP, bool USE_EXACT_M>
static inline void hix2_v7_gemv_plain8_m_f32_body(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t rt,
    uint32_t tid,
    uint32_t n_waves,
    threadgroup int32_t* s_acc) {
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t m_tokens = USE_EXACT_M ? M_CAP : args.m_tokens;
    const uint32_t n_rt = r_total >> 4;
    if (rt >= n_rt || args.m_tokens == 0u || args.m_tokens > M_CAP) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in = lane & 15u;
    const uint32_t k_off = lane >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t x_stride_u32 = ((args.x_stride != 0u) ? args.x_stride : k_cols) >> 2;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* x_base = reinterpret_cast<device const uint32_t*>(args.x_i8_va);
    const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;

    float acc[M_CAP];
    #pragma unroll
    for (uint32_t m = 0u; m < M_CAP; ++m) acc[m] = 0.0f;

    for (uint32_t kt = (wave << 1) + k_off; kt < n_kt; kt += (n_waves << 1)) {
        const uint4 w0 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt) * kt_stride_words + row_word_off);
        const float4 wf0 = float4(as_type<char4>(w0.x));
        const float4 wf1 = float4(as_type<char4>(w0.y));
        const float4 wf2 = float4(as_type<char4>(w0.z));
        const float4 wf3 = float4(as_type<char4>(w0.w));
        const uint32_t x_off = kt << 2;
        #pragma unroll
        for (uint32_t m = 0u; m < M_CAP; ++m) {
            if (USE_EXACT_M || m < m_tokens) {
                const uint4 x0 = *reinterpret_cast<device const uint4*>(x_base + uint64_t(m) * x_stride_u32 + x_off);
                acc[m] += dot(wf0, float4(as_type<char4>(x0.x)))
                        + dot(wf1, float4(as_type<char4>(x0.y)))
                        + dot(wf2, float4(as_type<char4>(x0.z)))
                        + dot(wf3, float4(as_type<char4>(x0.w)));
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < M_CAP; ++m) {
        if (USE_EXACT_M || m < m_tokens) {
            float s = acc[m] + hix2_metal::kir_metal_shfl_xor_f32<16>(acc[m]);
            if (lane < 16u) s_acc[(wave * M_CAP + m) * 16u + lane] = int32_t(s);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || lane >= 16u) return;

    const uint32_t r = (rt << 4) + lane;
    if (r >= r_total) return;

    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);

    #pragma unroll
    for (uint32_t m = 0u; m < M_CAP; ++m) {
        if (USE_EXACT_M || m < m_tokens) {
            int32_t tot_i = 0;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                tot_i += s_acc[(w * M_CAP + m) * 16u + lane];
            }
            float val = float(tot_i) * (x_sc[m] * rscale);
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
        }
    }
}

template <uint32_t M_CAP>
static inline void hix2_v7_gemv_plain8_m_f32_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t rt,
    uint32_t tid,
    uint32_t n_waves,
    threadgroup int32_t* s_acc) {
    if (args.m_tokens == M_CAP) {
        hix2_v7_gemv_plain8_m_f32_body<M_CAP, true>(args, rt, tid, n_waves, s_acc);
    } else {
        hix2_v7_gemv_plain8_m_f32_body<M_CAP, false>(args, rt, tid, n_waves, s_acc);
    }
}

kernel void hix2_v7_gemv_plain8_m4_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[16 * 4 * 16]; // 4 KiB
    hix2_v7_gemv_plain8_m_f32_impl<4u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8_m5_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[16 * 5 * 16]; // 5 KiB
    hix2_v7_gemv_plain8_m_f32_impl<5u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8_m6_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[16 * 6 * 16]; // 6 KiB
    hix2_v7_gemv_plain8_m_f32_impl<6u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8_m8_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[16 * 8 * 16]; // 8 KiB
    hix2_v7_gemv_plain8_m_f32_impl<8u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

// 2-rt-tile (32 rows/TG) hoisted-weight plain8 float4 FMA GEMV for Metal (M = 2..8):
// Hoists weight char4->float4 outside the M loop AND shares x char4->float4 across 2 output rows
// -> 3.0x fewer ALU conversions on M=6, up to 3.15x faster than r1 on qkv/gdn_z/o_prj!
// Exact int32 cross-wave reduction (per-wave FP32 partial <= 2^24 when k_cols <= n_waves * 2048).
// Grid: (r_total / 32, 1, 1), Threadgroup: (n_waves * 32, 1, 1) (n_waves <= 8).
template <uint32_t M_CAP, bool USE_EXACT_M>
static inline void hix2_v7_gemv_plain8_m_r2_f32_body(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t rt_pair,
    uint32_t tid,
    uint32_t n_waves,
    threadgroup int32_t* s_acc) {
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t m_tokens = USE_EXACT_M ? M_CAP : args.m_tokens;
    const uint32_t rt0 = rt_pair << 1;
    const uint32_t n_rt = r_total >> 4;
    if (rt0 + 1u >= n_rt || args.m_tokens == 0u || args.m_tokens > M_CAP) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row_in = lane & 15u;
    const uint32_t k_off = lane >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t x_stride_u32 = ((args.x_stride != 0u) ? args.x_stride : k_cols) >> 2;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* x_base = reinterpret_cast<device const uint32_t*>(args.x_i8_va);
    const uint64_t row_word_off = uint64_t(rt0) * 64u + uint64_t(row_in) * 4u;
    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;

    float a0[M_CAP];
    float a1[M_CAP];
    #pragma unroll
    for (uint32_t m = 0u; m < M_CAP; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }

    for (uint32_t kt = (wave << 1) + k_off; kt < n_kt; kt += (n_waves << 1)) {
        const uint64_t kb = uint64_t(kt) * kt_stride_words + row_word_off;
        const uint4 wa = *reinterpret_cast<device const uint4*>(codes + kb);
        const uint4 wb = *reinterpret_cast<device const uint4*>(codes + kb + 64u);
        const float4 fa0 = float4(as_type<char4>(wa.x));
        const float4 fa1 = float4(as_type<char4>(wa.y));
        const float4 fa2 = float4(as_type<char4>(wa.z));
        const float4 fa3 = float4(as_type<char4>(wa.w));
        const float4 fb0 = float4(as_type<char4>(wb.x));
        const float4 fb1 = float4(as_type<char4>(wb.y));
        const float4 fb2 = float4(as_type<char4>(wb.z));
        const float4 fb3 = float4(as_type<char4>(wb.w));
        const uint32_t x_off = kt << 2;
        #pragma unroll
        for (uint32_t m = 0u; m < M_CAP; ++m) {
            if (USE_EXACT_M || m < m_tokens) {
                const uint4 x0 = *reinterpret_cast<device const uint4*>(x_base + uint64_t(m) * x_stride_u32 + x_off);
                const float4 fx0 = float4(as_type<char4>(x0.x));
                const float4 fx1 = float4(as_type<char4>(x0.y));
                const float4 fx2 = float4(as_type<char4>(x0.z));
                const float4 fx3 = float4(as_type<char4>(x0.w));
                a0[m] += dot(fa0, fx0) + dot(fa1, fx1) + dot(fa2, fx2) + dot(fa3, fx3);
                a1[m] += dot(fb0, fx0) + dot(fb1, fx1) + dot(fb2, fx2) + dot(fb3, fx3);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < M_CAP; ++m) {
        if (USE_EXACT_M || m < m_tokens) {
            const float s0 = a0[m] + hix2_metal::kir_metal_shfl_xor_f32<16>(a0[m]);
            const float s1 = a1[m] + hix2_metal::kir_metal_shfl_xor_f32<16>(a1[m]);
            if (lane < 16u) {
                s_acc[(wave * M_CAP + m) * 32u + lane] = int32_t(s0);
                s_acc[(wave * M_CAP + m) * 32u + 16u + lane] = int32_t(s1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u) return;

    const uint32_t r = (rt0 << 4) + lane;
    if (r >= r_total) return;

    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);

    #pragma unroll
    for (uint32_t m = 0u; m < M_CAP; ++m) {
        if (USE_EXACT_M || m < m_tokens) {
            int32_t tot_i = 0;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                tot_i += s_acc[(w * M_CAP + m) * 32u + lane];
            }
            float val = float(tot_i) * (x_sc[m] * rscale);
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
        }
    }
}

template <uint32_t M_CAP>
static inline void hix2_v7_gemv_plain8_m_r2_f32_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t rt_pair,
    uint32_t tid,
    uint32_t n_waves,
    threadgroup int32_t* s_acc) {
    if (args.m_tokens == M_CAP) {
        hix2_v7_gemv_plain8_m_r2_f32_body<M_CAP, true>(args, rt_pair, tid, n_waves, s_acc);
    } else {
        hix2_v7_gemv_plain8_m_r2_f32_body<M_CAP, false>(args, rt_pair, tid, n_waves, s_acc);
    }
}

kernel void hix2_v7_gemv_plain8_m4_r2_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[8 * 4 * 32]; // 4 KiB
    hix2_v7_gemv_plain8_m_r2_f32_impl<4u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8_m5_r2_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[8 * 5 * 32]; // 5 KiB
    hix2_v7_gemv_plain8_m_r2_f32_impl<5u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8_m6_r2_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[8 * 6 * 32]; // 6 KiB
    hix2_v7_gemv_plain8_m_r2_f32_impl<6u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8_m8_r2_f32(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    threadgroup int32_t s_acc[8 * 8 * 32]; // 8 KiB
    hix2_v7_gemv_plain8_m_r2_f32_impl<8u>(args, tg_id.x, tid, tg_size.x >> 5, s_acc);
}

kernel void hix2_v7_gemv_plain8(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint32_t rt = tg_id.x;
    const uint32_t m = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    if (rt >= n_rt || m >= args.m_tokens) return;

    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const uint32_t n_waves = tg_size.x >> 5;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);
    const bool fast_aos = (!is_soa) && (desc->blk_k == 0u) && (n_waves <= 8u) &&
        ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(x_u32) & 15ull) == 0ull);

    if (fast_aos) {
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t n_kt = k_cols >> 4;
        // Exact FP32 range check: per-wave partial <= 2^24 when n_kt <= 64 * n_waves (worst-case ±127);
        // reduce across waves in exact int32 so full-dot totals > 2^24 never lose low bits.
        const bool use_f32 = (n_waves >= 2u) && ((k_cols >> 1) <= n_waves * 512u);
        threadgroup int32_t s_acc[8][16];
        int32_t sum_i = 0;
        if (use_f32) {
            float sum_f_w = 0.0f;
            hix2_v7_plain8_aos_wave_acc_f32(codes, x_u32, rt, n_rt, n_kt, wave, n_waves, lane, sum_f_w);
            sum_i = int32_t(sum_f_w);
        } else {
            hix2_v7_plain8_aos_wave_acc(codes, x_u32, rt, n_rt, n_kt, wave, n_waves, lane, sum_i);
        }
        if (n_waves > 1u) {
            if (lane < 16u) s_acc[wave][lane] = sum_i;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wave != 0u || lane >= 16u) return;
            int32_t tot = 0;
            for (uint32_t w = 0u; w < n_waves; ++w) tot += s_acc[w][lane];
            sum_i = tot;
        } else if (lane >= 16u) {
            return;
        }
        const float sum_f = float(sum_i);

        const uint32_t r = (rt << 4) + lane;
        if (r < r_total) {
            const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
            const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
            const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
            const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
            device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
            device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
            const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
            float val = sum_f * x_sc[m] * rscale;
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
        }
        return;
    }

    if (tid < 32u) {
        hix2_v7_gemv_impl<HIX2_HI2V7_CID_PLAIN8>(args, rt, m, tid);
    }
}

kernel void hix2_v7_gemv_draft_u2(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint32_t rt = tg_id.x;
    const uint32_t m = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_grp = k_cols >> 7;
    if (rt >= n_rt || m >= args.m_tokens || desc->blk_k != 0u) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);
    device const uint16_t* draft_sc = reinterpret_cast<device const uint16_t*>(desc->draft_scale_va);
    device const uint16_t* draft_zp = reinterpret_cast<device const uint16_t*>(desc->draft_zp_va);

    const uint32_t row_in = lane & 15u;
    const uint32_t kh = lane >> 4;
    const uint32_t r = (rt << 4) + row_in;
    float acc_f32 = 0.0f;

    for (uint32_t g = 0u; g < n_grp; ++g) {
        int32_t dot_qx = 0;
        int32_t sum_x = 0;
        const uint32_t kt_base = g << 3;
        for (uint32_t p = 0u; p < 8u; p += 2u) {
            const uint32_t kt_a = kt_base + p;
            const uint32_t w_a = hix2_v7_load_word(codes, is_soa, 16u, kt_a, rt, n_rt, lane);
            const uint32_t w_b = hix2_v7_load_word(codes, is_soa, 16u, kt_a + 1u, rt, n_rt, lane);
            const uint32_t w_a_row = simd_shuffle(w_a, static_cast<ushort>(row_in));
            const uint32_t w_b_row = simd_shuffle(w_b, static_cast<ushort>(row_in));
            const uint32_t w_row = (kh == 0u) ? w_a_row : w_b_row;
            const uint32_t x_col = (kt_a + kh) << 2;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t qv = hix2_v7_decode_draft_u2_4(w_row, q << 3);
                const uint32_t xv = x_u32[x_col + q];
                dot_qx = hix2_metal::kir_metal_dot_i8x4(qv, xv, dot_qx);
                sum_x = hix2_metal::kir_metal_dot_i8x4(0x01010101u, xv, sum_x);
            }
        }
        dot_qx += hix2_metal::kir_metal_shfl_xor_i32<16>(dot_qx);
        sum_x += hix2_metal::kir_metal_shfl_xor_i32<16>(sum_x);
        if (kh == 0u && r < r_total) {
            const float sc_f = hix2_h_bits2f(draft_sc[uint64_t(r) * n_grp + g]);
            const float zp_f = hix2_h_bits2f(draft_zp[uint64_t(r) * n_grp + g]);
            acc_f32 += zp_f * float(sum_x) + sc_f * float(dot_qx);
        }
    }

    if (kh == 0u && r < r_total) {
        device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
        float val = acc_f32 * x_sc[m] * hix2_v7_qad_scale_mult(desc, r);
        val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
        hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
    }
}

// ---------------------------------------------------------------------------
// 3. Tiled Prefill GEMMs (Metal 4 NAX int8 matmul2d(16,32,32) + Metal 3.2 fallback)
//    Grid: (ceil(r_total / 32), ceil(m_tokens / 16), 1), Threadgroup: (128, 1, 1)
// ---------------------------------------------------------------------------
template <uint32_t CID>
static inline void hix2_v7_gemm_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t tg_n,
    uint32_t tg_m,
    uint32_t tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup int32_t* tg_c) {
    constexpr uint32_t kBM = 16u;
    constexpr uint32_t kBN = 32u;
    constexpr uint32_t kBK = 32u;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t m0 = tg_m * kBM;
    const uint32_t r0 = tg_n * kBN;
    if (m0 >= args.m_tokens || r0 >= r_total) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t blk_k = desc->blk_k;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    float acc_tile[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) acc_tile[i] = 0.0f;

    const uint32_t n_chunks = k_cols / kBK;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t k0 = ch * kBK;
        const uint32_t kt0 = ch * 2u;

        // Stage A[16, 32] (512 bytes = 128 u32 words -> 1 u32/thread).
        const uint32_t a_row = tid >> 3;
        const uint32_t a_col4 = tid & 7u;
        const uint32_t gm = m0 + a_row;
        uint32_t av = 0u;
        if (gm < args.m_tokens) {
            av = *reinterpret_cast<device const uint32_t*>(x_i8 + uint64_t(gm) * x_stride + k0 + (a_col4 << 2));
        }
        *reinterpret_cast<threadgroup uint32_t*>(tg_a + a_row * kBK + (a_col4 << 2)) = av;

        // Stage B[32, 32] decoded weights (4 waves handle 2 rt x 2 kt 16x16 tiles).
        const uint32_t rt_local = wave >> 1;
        const uint32_t kt_local = wave & 1u;
        const uint32_t rt = (r0 >> 4) + rt_local;
        const uint32_t kt = kt0 + kt_local;
        uint32_t q03 = 0u, q47 = 0u;
        const uint32_t cid_rt = (CID == 0u) ? static_cast<uint32_t>(desc->uniform_cid) : CID;
        if (rt < n_rt) {
            hix2_v7_decode_tile_pair_for_lane(desc, codes, is_soa, kt, rt, n_rt, lane, cid_rt, q03, q47);
        }
        const uint32_t b_row = (rt_local << 4) + (lane >> 1);
        const uint32_t b_col = (kt_local << 4) + ((lane & 1u) << 3);
        *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * kBK + b_col + 0u) = q03;
        *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * kBK + b_col + 4u) = q47;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#if HIX2_METAL_HAS_NAX
        using GemmI8 = hix2_metal::KirMetalNaxGemmI8<16, 32, 32, 4, 1>;
        GemmI8::op_type op;
        auto cT = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        GemmI8::zero_coop_tensor(cT);
        GemmI8::run_tg(op, tg_a, tg_b, cT);
        GemmI8::store_tg(cT, tg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        // Metal 3.2 SIMD32 fallback: 128 threads x 4 outputs = 512 int32 accumulators.
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t out_idx = tid + i * 128u;
            const uint32_t lm = out_idx >> 5;
            const uint32_t ln = out_idx & 31u;
            int32_t sum = 0;
            threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + lm * kBK);
            threadgroup const uint32_t* b_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b + ln * kBK);
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                sum = hix2_metal::kir_metal_dot_i8x4(b_w[kk], a_w[kk], sum);
            }
            tg_c[out_idx] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t out_idx = tid + i * 128u;
            const uint32_t ln = out_idx & 31u;
            const uint32_t gr = r0 + ln;
            const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, kt0) : 1.0f;
            acc_tile[i] += float(tg_c[out_idx]) * p2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t out_idx = tid + i * 128u;
        const uint32_t lm = out_idx >> 5;
        const uint32_t ln = out_idx & 31u;
        const uint32_t gm = m0 + lm;
        const uint32_t gr = r0 + ln;
        if (gm < args.m_tokens && gr < r_total) {
            const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
            float val = acc_tile[i] * x_sc[gm] * rscale;
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, gm, gr, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(gm) * out_stride + gr, val, out_f32);
        }
    }
}

kernel void hix2_v7_gemm_w4nl_perm(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<HIX2_HI2V7_CID_W4NL_PERM>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
}

kernel void hix2_v7_gemm_mxfp_e2m1_k2(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<HIX2_HI2V7_CID_MXFP_E2M1_K2>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
}

kernel void hix2_v7_gemm_mxfp_e2m1_k3(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<HIX2_HI2V7_CID_MXFP_E2M1_K3>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
}

kernel void hix2_v7_gemm_v6_tri(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<0u>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
}

kernel void hix2_v7_gemm_v6_p3sum(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<0u>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
}

kernel void hix2_v7_gemm_plain8(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<HIX2_HI2V7_CID_PLAIN8>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
}

#if HIX2_METAL_HAS_NAX
template <uint32_t BM, uint32_t BN, uint32_t BK, int ExecSg>
static inline void hix2_v7_gemm_plain8_nax_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint32_t tg_n,
    uint32_t tg_m,
    uint32_t tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup int32_t* tg_c) {
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t m0 = tg_m * BM;
    const uint32_t r0 = tg_n * BN;
    if (m0 >= args.m_tokens || r0 >= r_total) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    constexpr uint32_t n_threads = uint32_t(ExecSg) * 32u;

    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);

    using GemmI8 = hix2_metal::KirMetalNaxGemmI8<int(BM), int(BN), int(BK), ExecSg, 1>;
    typename GemmI8::op_type op;
    auto cT = op.template get_destination_cooperative_tensor<
        typename GemmI8::tg_tensor_a,
        typename GemmI8::tg_tensor_b,
        int32_t>();
    GemmI8::zero_coop_tensor(cT);

    constexpr uint32_t a_u4_per_row = BK / 16u;
    constexpr uint32_t a_total_u4 = BM * a_u4_per_row;
    constexpr uint32_t b_tiles_n = BN / 16u;
    constexpr uint32_t b_tiles_k = BK / 16u;
    constexpr uint32_t b_total_u4 = b_tiles_n * b_tiles_k * 16u; // 16 rows/tile, 1 uint4/row
    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
    const uint32_t n_chunks = k_cols / BK;

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t k0 = ch * BK;
        const uint32_t kt0 = ch * b_tiles_k;

        // Cooperative 16-byte coalesced load of A[BM, BK].
        for (uint32_t i = tid; i < a_total_u4; i += n_threads) {
            const uint32_t ar = i / a_u4_per_row;
            const uint32_t ac = (i - ar * a_u4_per_row) * 16u;
            const uint32_t gm = m0 + ar;
            uint4 v = uint4(0u);
            if (gm < args.m_tokens) {
                v = *reinterpret_cast<device const uint4*>(x_i8 + uint64_t(gm) * x_stride + k0 + ac);
            }
            *reinterpret_cast<threadgroup uint4*>(tg_a + ar * BK + ac) = v;
        }

        // Cooperative 16-byte coalesced load of AoS plain8 B[BN, BK].
        for (uint32_t i = tid; i < b_total_u4; i += n_threads) {
            const uint32_t tile_idx = i >> 4;
            const uint32_t row_in = i & 15u;
            const uint32_t kt_local = tile_idx % b_tiles_k;
            const uint32_t rt_local = tile_idx / b_tiles_k;
            const uint32_t rt = (r0 >> 4) + rt_local;
            uint4 v = uint4(0u);
            if (rt < n_rt) {
                v = *reinterpret_cast<device const uint4*>(
                    codes + uint64_t(kt0 + kt_local) * kt_stride_words + uint64_t(rt) * 64u + uint64_t(row_in) * 4u);
            }
            const uint32_t br = (rt_local << 4) + row_in;
            const uint32_t bc = kt_local << 4;
            *reinterpret_cast<threadgroup uint4*>(tg_b + br * BK + bc) = v;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Single store_tg AFTER the entire K-loop (zero per-chunk epilogue round-trip!).
    GemmI8::store_tg(cT, tg_c);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    constexpr uint32_t total_out = BM * BN;
    for (uint32_t idx = tid; idx < total_out; idx += n_threads) {
        const uint32_t lm = idx / BN;
        const uint32_t ln = idx - lm * BN;
        const uint32_t gm = m0 + lm;
        const uint32_t gr = r0 + ln;
        if (gm < args.m_tokens && gr < r_total) {
            const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
            float val = float(tg_c[idx]) * x_sc[gm] * rscale;
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, gm, gr, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(gm) * out_stride + gr, val, out_f32);
        }
    }
}
#endif

// Grid: (ceil(r_total/64), ceil(m_tokens/32), 1), Threadgroup: (128, 1, 1)
kernel void hix2_v7_gemm_plain8_nax_32x64(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
#if HIX2_METAL_HAS_NAX
    // Union A+B (12 KiB at BK=128) with C (8 KiB): smaller than BK=64 (14 KiB) and half the barriers (1.26x on gdn_qkv, bit-exact).
    threadgroup union {
        struct {
            int8_t A[32 * 128];
            int8_t B[64 * 128];
        } ab;
        int32_t C[32 * 64];
    } s_mem;
    const uint32_t k_cols = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va)->k_cols;
    if ((k_cols & 127u) == 0u) {
        hix2_v7_gemm_plain8_nax_impl<32, 64, 128, 4>(args, tg_id.x, tg_id.y, tid, s_mem.ab.A, s_mem.ab.B, s_mem.C);
    } else {
        hix2_v7_gemm_plain8_nax_impl<32, 64, 64, 4>(args, tg_id.x, tg_id.y, tid, s_mem.ab.A, s_mem.ab.B, s_mem.C);
    }
#else
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<HIX2_HI2V7_CID_PLAIN8>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
#endif
}

// Grid: (ceil(r_total/64), ceil(m_tokens/64), 1), Threadgroup: (128, 1, 1)
// Uses direct device tensor tA + 8 KiB tg_b ONLY at BK=128 (4 TGs/core, 132-145 TOPS on M5U).
// Do NOT declare fallback threadgroup arrays in this kernel: Metal allocates all TG memory
// unconditionally even after an early return, which previously blew TG from 8 KiB -> 24 KiB (75 TOPS).
// Callers must guard (k_cols & 127) == 0 && (x_stride & 15) == 0 (else dispatch 32x64).
kernel void hix2_v7_gemm_plain8_nax_64x64(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
#if HIX2_METAL_HAS_NAX
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    if ((k_cols & 127u) != 0u || (x_stride & 15u) != 0u) return;

    const uint32_t n_rt = r_total >> 4;
    const uint32_t m0 = tg_id.y * 64u;
    const uint32_t r0 = tg_id.x * 64u;
    if (m0 >= args.m_tokens || r0 >= r_total) return;

    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const bool has_qad = (desc->qad_scale_mult_va != 0ull);
    const bool has_out = (desc->k_out != 0u && desc->out_idx_va != 0ull && desc->out_w_va != 0ull && desc->out_scale_va != 0ull && args.x_raw_va != 0ull);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device int8_t* x_i8 = reinterpret_cast<device int8_t*>(args.x_i8_va);

    threadgroup int8_t tg_b[64 * 128]; // 8 KiB ONLY (4 TGs/core!)
    using dev_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using tg_i8_t = metal::tensor<threadgroup int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    dev_i8_t tA(x_i8, metal::dextents<int32_t, 2>(int(k_cols), int(args.m_tokens)), metal::array<int32_t, 2>{1, int(x_stride)});
    tg_i8_t tB(tg_b, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>{1, 128});
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), tg_i8_t, int32_t>();
    constexpr uint32_t CAP = (64u * 64u) / 128u;
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) cT[i] = 0;

    const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
    const uint32_t n_chunks = k_cols >> 7;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t kt0 = ch << 3;
        for (uint32_t i = tid; i < 512u; i += 128u) {
            const uint32_t tile_idx = i >> 4;
            const uint32_t row_in = i & 15u;
            const uint32_t kt_l = tile_idx & 7u;
            const uint32_t rt_l = tile_idx >> 3;
            const uint32_t rt = (r0 >> 4) + rt_l;
            uint4 v = uint4(0u);
            if (rt < n_rt) {
                v = *reinterpret_cast<device const uint4*>(
                    codes + uint64_t(kt0 + kt_l) * kt_stride_words + uint64_t(rt) * 64u + uint64_t(row_in) * 4u);
            }
            *reinterpret_cast<threadgroup uint4*>(tg_b + ((rt_l << 4) + row_in) * 128u + (kt_l << 4)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(int32_t(ch << 7), int32_t(m0));
        op.run(mA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device half* out_h = reinterpret_cast<device half*>(args.out_va);
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        auto coord = cT.get_multidimensional_index(i);
        const uint32_t gm = m0 + uint32_t(coord[1]);
        const uint32_t gr = r0 + uint32_t(coord[0]);
        if (gm < args.m_tokens && gr < r_total) {
            float rscale = (row_sc != nullptr) ? row_sc[gr] : 1.0f;
            if (has_qad) rscale *= hix2_v7_qad_scale_mult(desc, gr);
            float val = float(cT[i]) * x_sc[gm] * rscale;
            if (has_out) val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, gm, gr, x_raw_stride, x_raw_f32);
            if (!out_f32) {
                out_h[uint64_t(gm) * out_stride + gr] = half(val);
            } else {
                reinterpret_cast<device float*>(args.out_va)[uint64_t(gm) * out_stride + gr] = val;
            }
        }
    }
#else
    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    hix2_v7_gemm_impl<HIX2_HI2V7_CID_PLAIN8>(args, tg_id.x, tg_id.y, tid, tg_a, tg_b, tg_c);
#endif
}

// ---------------------------------------------------------------------------
// 4. Standalone Fused OutlierStrip + QadDeltaOverlay Epilogue
//    Grid: (ceil(r_total / 32), m_tokens, 1), Threadgroup: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_v7_apply_epilogue(
    constant Hix2Hi2V7EpilogueArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint32_t r = tg_id.x * 32u + lane;
    const uint32_t m = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    if (r >= r_total || m >= args.m_tokens) return;

    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : desc->k_cols;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint64_t out_idx = uint64_t(m) * out_stride + r;

    float val = out_f32
        ? reinterpret_cast<device const float*>(args.inout_va)[out_idx]
        : hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(args.inout_va)[out_idx]);
    val *= hix2_v7_qad_scale_mult(desc, r);
    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
    hix2_v7_store_out_elem(args.inout_va, out_idx, val, out_f32);
}

// ---------------------------------------------------------------------------
// 5. Batched/Grouped Qwen4 HI2 v7 MoE Kernels (routed through hix2-kir Metal)
//    - hix2_qwen4_hi2v7_moe_fwht_i8            (w13 plain / w2 fused SwiGLU)
//    - hix2_qwen4_hi2v7_moe_gemv_pair          (w13 or rot_out==1 GEMV across pairs)
//    - hix2_qwen4_hi2v7_moe_gemv_pair_unrot128 (w2 GEMV + fused FWHT-128 unrot)
// ---------------------------------------------------------------------------
#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

static inline float hix2_v7_load_moe_act_elem(
    thread const hix2_metal::KirMetalGl<uint16_t, 1, 1, -1, -1, false>& x_gl,
    uint32_t row,
    uint32_t col,
    uint32_t k_cols,
    uint32_t swiglu_mode,
    device const uint16_t* ics) {
    float v = 0.0f;
    if (swiglu_mode == 0u) {
        v = hix2_h_bits2f(*x_gl.at(0u, 0u, row, col));
    } else {
        const float g = hix2_h_bits2f(*x_gl.at(0u, 0u, row, col));
        const float u = hix2_h_bits2f(*x_gl.at(0u, 0u, row, k_cols + col));
        // Round SwiGLU output via KIR KirMetalSiluExact to f16 to match `q4_silu` bit-exact.
        const hix2_metal::KirMetalSiluExact silu_epi{};
        v = hix2_round_f16_f(silu_epi.apply(g, int(row), int(col)) * u);
    }
    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
    return v;
}

#define HIX2_V7_HROW(T, bias, off) \
    half(int32_t(T[off + 0]) - (bias)), half(int32_t(T[off + 1]) - (bias)), \
    half(int32_t(T[off + 2]) - (bias)), half(int32_t(T[off + 3]) - (bias)), \
    half(int32_t(T[off + 4]) - (bias)), half(int32_t(T[off + 5]) - (bias)), \
    half(int32_t(T[off + 6]) - (bias)), half(int32_t(T[off + 7]) - (bias)), \
    0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h
#define HIX2_V7_HBLK(T, bias) \
    HIX2_V7_HROW(T, bias,  0), HIX2_V7_HROW(T, bias, 16), \
    HIX2_V7_HROW(T, bias, 32), HIX2_V7_HROW(T, bias, 48), \
    HIX2_V7_HROW(T, bias, 64), HIX2_V7_HROW(T, bias, 80), \
    HIX2_V7_HROW(T, bias, 96), HIX2_V7_HROW(T, bias, 112)

// Pre-biased FP16 LUTs (512 B for CID=17/38, 256 B for CID=18) -> float4 FMA on Apple M5/Metal.
// Integers in [-127, 127] are exact in IEEE-754 half; per-wave sums stay << 2^24 when sk >= 2.
constant half kHix2V7C17H256[256] = {
    HIX2_V7_HBLK(kHix2V6P3Sum128, 144),
    HIX2_V7_HBLK(kHix2V6P3Sum128, 112),
};
constant half kHix2V7C38H256[256] = {
    HIX2_V7_HBLK(kHix2V6P3Sum128, 140),
    HIX2_V7_HBLK(kHix2V6P3Sum128, 116),
};
constant half kHix2V7C18H128[128] = {
    HIX2_V7_HBLK(kHix2V6Cid18Sum128, 128),
};
#undef HIX2_V7_HBLK
#undef HIX2_V7_HROW

static inline void hix2_v7_init_f32_lut(
    uint32_t cid_rt,
    uint32_t tid,
    uint32_t tg_size_x,
    threadgroup half* tg_lut) {
    if (cid_rt == 17u) {
        for (uint32_t i = tid; i < 256u; i += tg_size_x) tg_lut[i] = kHix2V7C17H256[i];
    } else if (cid_rt == 38u) {
        for (uint32_t i = tid; i < 256u; i += tg_size_x) tg_lut[i] = kHix2V7C38H256[i];
    } else if (cid_rt == 18u) {
        for (uint32_t i = tid; i < 128u; i += tg_size_x) tg_lut[i] = kHix2V7C18H128[i];
    }
}

static inline float4 hix2_v7_fma_f32_lut256(
    threadgroup const half* tg_lut,
    uint32_t j0,
    uint32_t j1,
    uint2 xv,
    float4 acc) {
    const half4 h0 = half4(
        tg_lut[j0 & 0xFFu], tg_lut[(j0 >> 8) & 0xFFu],
        tg_lut[(j0 >> 16) & 0xFFu], tg_lut[(j0 >> 24) & 0xFFu]);
    const half4 h1 = half4(
        tg_lut[j1 & 0xFFu], tg_lut[(j1 >> 8) & 0xFFu],
        tg_lut[(j1 >> 16) & 0xFFu], tg_lut[(j1 >> 24) & 0xFFu]);
    acc = fma(float4(h0), float4(as_type<char4>(xv.x)), acc);
    acc = fma(float4(h1), float4(as_type<char4>(xv.y)), acc);
    return acc;
}

static inline float4 hix2_v7_fma_f32_c18(
    threadgroup const half* tg_lut,
    uint32_t i0,
    uint32_t i1,
    uint32_t f0,
    uint32_t f1,
    uint2 xv,
    float4 acc) {
    const half4 h0 = half4(
        tg_lut[(i0 >> 0) & 0x77u], tg_lut[(i0 >> 8) & 0x77u],
        tg_lut[(i0 >> 16) & 0x77u], tg_lut[(i0 >> 24) & 0x77u]);
    const half4 h1 = half4(
        tg_lut[(i1 >> 0) & 0x77u], tg_lut[(i1 >> 8) & 0x77u],
        tg_lut[(i1 >> 16) & 0x77u], tg_lut[(i1 >> 24) & 0x77u]);
    const float4 fv0 = float4(
        float((f0 >> 0) & 0xCu), float((f0 >> 8) & 0xCu),
        float((f0 >> 16) & 0xCu), float((f0 >> 24) & 0xCu));
    const float4 fv1 = float4(
        float((f1 >> 0) & 0xCu), float((f1 >> 8) & 0xCu),
        float((f1 >> 16) & 0xCu), float((f1 >> 24) & 0xCu));
    acc = fma(fma(fv0, float4(5.0f), float4(h0)), float4(as_type<char4>(xv.x)), acc);
    acc = fma(fma(fv1, float4(5.0f), float4(h1)), float4(as_type<char4>(xv.y)), acc);
    return acc;
}

// Specialized zero-branch AoS inner dot loop for Qwen4 HI2v7 CIDs {9, 10, 17, 18, 38}:
// - Hoists all loop-invariant bit-extraction indices, shuffle lanes, and k-constants
// - Eliminates per-kt 64-bit mul + bounds branch via strided pointer increment
// - Uses FP32 fma() + per-TG f32 LUT (CID=17/38: 1 KiB, CID=18: 512 B) / direct dot(float4) (CID=9/10: 0 B)
// - Uses coalesced uint2 activation loads + 4x software-pipelined weight prefetch
template <uint32_t CID, bool X_IS_TG = false>
static inline float hix2_v7_gemv_dot_aos_fast_impl(
    device const uint32_t* codes,
    device const uint32_t* x_dev,
    threadgroup const uint32_t* x_tg,
    threadgroup const half* tg_lut,
    bool use_f32,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t khalf,
    uint32_t lane,
    uint32_t kt_start,
    uint32_t kt_step) {
    constexpr uint32_t NW =
        (CID == 2u) ? 20u :
        (CID == 5u) ? 22u :
        (CID == 6u) ? 24u :
        (CID == 9u) ? 32u :
        (CID == 10u) ? 34u :
        (CID == 17u) ? 26u :
        (CID == 18u) ? 30u : 28u; // CID == 38u
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];

    // Loop-invariant extraction schedules per CID (direct L1 broadcast reads + u64 shifts).
    const uint32_t r8 = lane >> 1;
    const uint32_t prev8 = (r8 == 0u) ? 15u : (r8 - 1u);
    const uint32_t f_src_t6 = 16u + (lane >> 2);
    const uint32_t f_sh_t6 = (lane & 3u) * 2u;
    const uint32_t f_src_t9 = 16u + (lane >> 1);
    const uint32_t f_src_10 = 18u + (lane >> 1);
    const uint32_t f_src_17 = 18u + (lane >> 2);
    const uint32_t f_src_18 = 14u + (lane >> 1);
    const uint32_t f_src_38 = 20u + (lane >> 2);

    // ksc9 (CID=10/17)
    int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
    if (s9 < 0) s9 += 576;
    const uint32_t wi0_9 = static_cast<uint32_t>(s9 >> 5);
    const uint32_t sb0_9 = static_cast<uint32_t>(s9 & 31);
    const uint32_t wi1_9 = (wi0_9 + 1u < 18u) ? (wi0_9 + 1u) : 0u;
    const uint32_t sh1_9 = 31u - sb0_9;
    const uint32_t sh0_9_64 = 40u - sb0_9;

    // ksc10 (CID=38)
    int s10 = static_cast<int>(2u * lane + 1u) * 10 - 24;
    if (s10 < 0) s10 += 640;
    const uint32_t wi0_10 = static_cast<uint32_t>(s10 >> 5);
    const uint32_t sb0_10 = static_cast<uint32_t>(s10 & 31);
    const uint32_t wi1_10 = (wi0_10 + 1u < 20u) ? (wi0_10 + 1u) : 0u;
    const uint32_t sh0_10 = 40u - sb0_10;
    const uint32_t sh1_10 = sh0_10 - 10u;

    auto decode_w = [&](device const uint32_t* wptr, thread uint32_t& q03, thread uint32_t& q47) {
        if (CID == 2u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wptr, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
            q03 = hix2_v6_decode_tri_f0_k(x0, k0);
            q47 = hix2_v6_decode_tri_f0_k(x1, k1);
        } else if (CID == 5u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc7_pair(wptr, lane, x0, x1);
            const uint32_t f_sh = wptr[14u + (lane >> 2)] >> f_sh_t6;
            q03 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 4u);
            q47 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 4u);
        } else if (CID == 6u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wptr, r8, prev8, h, x0, x1);
            const uint32_t f_sh = wptr[f_src_t6] >> f_sh_t6;
            q03 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 3u);
            q47 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 3u);
        } else if (CID == 9u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wptr, r8, prev8, h, x0, x1);
            const uint32_t fw = wptr[f_src_t9];
            const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
            const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
            q03 = hix2_v6_decode_cid9_k(x0, f0, k0);
            q47 = hix2_v6_decode_cid9_k(x1, f1, k1);
        } else if (CID == 10u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0_9, wi1_9, sh0_9_64, sh1_9, 0xFFFFFFu, x0, x1);
            const uint32_t f_sh = wptr[f_src_10] >> (h * 4u);
            q03 = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
            q47 = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
        } else if (CID == 17u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0_9, wi1_9, sh0_9_64, sh1_9, 0xFFFFFFu, x0, x1);
            const uint32_t f_sh = wptr[f_src_17] >> f_sh_t6;
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            const uint32_t vs0 = hix2_metal_lut_u8x4(kHix2V6P3Sum128, (a0 >> 1) & 0x77777777u);
            const uint32_t vs1 = hix2_metal_lut_u8x4(kHix2V6P3Sum128, (a1 >> 1) & 0x77777777u);
            q03 = ((vs0 + (f_sh & 0x01010101u) * 32u) - 0x10101010u) ^ 0x80808080u;
            q47 = ((vs1 + ((f_sh >> 1) & 0x01010101u) * 32u) - 0x10101010u) ^ 0x80808080u;
        } else if (CID == 18u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc7_pair(wptr, lane, x0, x1);
            const uint32_t f_sh = wptr[f_src_18] >> (h * 4u);
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            const uint32_t vs0 = hix2_metal_lut_u8x4(kHix2V6Cid18Sum128, (a0 >> 1) & 0x77777777u);
            const uint32_t vs1 = hix2_metal_lut_u8x4(kHix2V6Cid18Sum128, (a1 >> 1) & 0x77777777u);
            const uint32_t fw0 = (f_sh << 2) & 0x0C0C0C0Cu;
            const uint32_t fw1 = f_sh & 0x0C0C0C0Cu;
            q03 = (((fw0 << 2) + fw0) + vs0) ^ 0x80808080u;
            q47 = (((fw1 << 2) + fw1) + vs1) ^ 0x80808080u;
        } else {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wptr, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
            const uint32_t f_raw = wptr[f_src_38];
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            const uint32_t vs0 = hix2_metal_lut_u8x4(kHix2V6P3Sum128, (a0 >> 1) & 0x77777777u);
            const uint32_t vs1 = hix2_metal_lut_u8x4(kHix2V6P3Sum128, (a1 >> 1) & 0x77777777u);
            q03 = ((vs0 + ((f_raw >> f_sh_t6) & 0x01010101u) * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
            q47 = ((vs1 + ((f_raw >> (f_sh_t6 + 1u)) & 0x01010101u) * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
        }
    };

    auto dec_dot_f32 = [&](device const uint32_t* wptr, uint2 xv, float4 acc) -> float4 {
        if (CID == 2u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wptr, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
            const uint32_t q0 = hix2_v6_decode_tri_f0_k(x0, k0);
            const uint32_t q1 = hix2_v6_decode_tri_f0_k(x1, k1);
            acc = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), acc);
            return fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), acc);
        } else if (CID == 5u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc7_pair(wptr, lane, x0, x1);
            const uint32_t f_sh = wptr[14u + (lane >> 2)] >> f_sh_t6;
            const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 4u);
            const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 4u);
            acc = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), acc);
            return fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), acc);
        } else if (CID == 6u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wptr, r8, prev8, h, x0, x1);
            const uint32_t f_sh = wptr[f_src_t6] >> f_sh_t6;
            const uint32_t q0 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 3u);
            const uint32_t q1 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 3u);
            acc = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), acc);
            return fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), acc);
        } else if (CID == 9u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wptr, r8, prev8, h, x0, x1);
            const uint32_t fw = wptr[f_src_t9];
            const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
            const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
            const uint32_t q0 = hix2_v6_decode_cid9_k(x0, f0, k0);
            const uint32_t q1 = hix2_v6_decode_cid9_k(x1, f1, k1);
            acc = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), acc);
            return fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), acc);
        } else if (CID == 10u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0_9, wi1_9, sh0_9_64, sh1_9, 0xFFFFFFu, x0, x1);
            const uint32_t f_sh = wptr[f_src_10] >> (h * 4u);
            const uint32_t q0 = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
            const uint32_t q1 = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
            acc = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), acc);
            return fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), acc);
        } else if (CID == 17u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0_9, wi1_9, sh0_9_64, sh1_9, 0xFFFFFFu, x0, x1);
            const uint32_t f_sh = wptr[f_src_17] >> f_sh_t6;
            const uint32_t f0 = f_sh & 0x01010101u;
            const uint32_t f1 = (f_sh >> 1) & 0x01010101u;
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            const uint32_t j0 = ((a0 >> 1) & 0x77777777u) | (f0 << 7);
            const uint32_t j1 = ((a1 >> 1) & 0x77777777u) | (f1 << 7);
            return hix2_v7_fma_f32_lut256(tg_lut, j0, j1, xv, acc);
        } else if (CID == 18u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc7_pair(wptr, lane, x0, x1);
            const uint32_t f_sh = wptr[f_src_18] >> (h * 4u);
            const uint32_t f0 = (f_sh << 2) & 0x0C0C0C0Cu;
            const uint32_t f1 = f_sh & 0x0C0C0C0Cu;
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            const uint32_t i0 = (a0 >> 1) & 0x77777777u;
            const uint32_t i1 = (a1 >> 1) & 0x77777777u;
            return hix2_v7_fma_f32_c18(tg_lut, i0, i1, f0, f1, xv, acc);
        } else {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wptr, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
            const uint32_t f_raw = wptr[f_src_38];
            const uint32_t f0 = (f_raw >> f_sh_t6) & 0x01010101u;
            const uint32_t f1 = (f_raw >> (f_sh_t6 + 1u)) & 0x01010101u;
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            const uint32_t j0 = ((a0 >> 1) & 0x77777777u) | (f0 << 7);
            const uint32_t j1 = ((a1 >> 1) & 0x77777777u) | (f1 << 7);
            return hix2_v7_fma_f32_lut256(tg_lut, j0, j1, xv, acc);
        }
    };

    auto load_x2 = [&](uint32_t x_off) -> uint2 {
        if (X_IS_TG) {
            return uint2(x_tg[x_off], x_tg[x_off + 1u]);
        }
        return *reinterpret_cast<device const uint2*>(x_dev + x_off);
    };
    const uint64_t stride_kt = uint64_t(n_rt) * NW * kt_step;
    device const uint32_t* w_ptr = codes + (uint64_t(kt_start) * n_rt + rt) * NW;
    const uint32_t kt_step2 = kt_step * 2u;
    const uint32_t kt_step4 = kt_step * 4u;
    uint32_t kt = kt_start;

    if (use_f32) {
        float4 acc_f0 = float4(0.0f);
        float4 acc_f1 = float4(0.0f);
        for (; kt + kt_step * 3u < n_kt; kt += kt_step4) {
            const uint2 xa = load_x2((kt << 2) + (khalf << 1));
            const uint2 xb = load_x2(((kt + kt_step) << 2) + (khalf << 1));
            const uint2 xc = load_x2(((kt + kt_step2) << 2) + (khalf << 1));
            const uint2 xd = load_x2(((kt + kt_step * 3u) << 2) + (khalf << 1));
            acc_f0 = dec_dot_f32(w_ptr, xa, acc_f0);
            acc_f1 = dec_dot_f32(w_ptr + stride_kt, xb, acc_f1);
            acc_f0 = dec_dot_f32(w_ptr + stride_kt * 2u, xc, acc_f0);
            acc_f1 = dec_dot_f32(w_ptr + stride_kt * 3u, xd, acc_f1);
            w_ptr += stride_kt * 4u;
        }
        for (; kt + kt_step < n_kt; kt += kt_step2) {
            const uint2 xa = load_x2((kt << 2) + (khalf << 1));
            const uint2 xb = load_x2(((kt + kt_step) << 2) + (khalf << 1));
            acc_f0 = dec_dot_f32(w_ptr, xa, acc_f0);
            acc_f1 = dec_dot_f32(w_ptr + stride_kt, xb, acc_f1);
            w_ptr += stride_kt * 2u;
        }
        for (; kt < n_kt; kt += kt_step) {
            const uint2 xa = load_x2((kt << 2) + (khalf << 1));
            acc_f0 = dec_dot_f32(w_ptr, xa, acc_f0);
            w_ptr += stride_kt;
        }
        const float4 fv = acc_f0 + acc_f1;
        return (fv.x + fv.y) + (fv.z + fv.w);
    }

    int32_t acc_i0 = 0;
    int32_t acc_i1 = 0;
    int32_t acc_i2 = 0;
    int32_t acc_i3 = 0;
    if (CID == 10u) {
        for (; kt + kt_step * 3u < n_kt; kt += kt_step4) {
            const uint2 xa = load_x2((kt << 2) + (khalf << 1));
            const uint2 xb = load_x2(((kt + kt_step) << 2) + (khalf << 1));
            const uint2 xc = load_x2(((kt + kt_step2) << 2) + (khalf << 1));
            const uint2 xd = load_x2(((kt + kt_step * 3u) << 2) + (khalf << 1));
            uint32_t q03, q47;
            decode_w(w_ptr, q03, q47);
            acc_i0 = hix2_metal::kir_metal_dot_i8x4(q03, xa.x, acc_i0);
            acc_i0 = hix2_metal::kir_metal_dot_i8x4(q47, xa.y, acc_i0);
            decode_w(w_ptr + stride_kt, q03, q47);
            acc_i1 = hix2_metal::kir_metal_dot_i8x4(q03, xb.x, acc_i1);
            acc_i1 = hix2_metal::kir_metal_dot_i8x4(q47, xb.y, acc_i1);
            decode_w(w_ptr + stride_kt * 2u, q03, q47);
            acc_i2 = hix2_metal::kir_metal_dot_i8x4(q03, xc.x, acc_i2);
            acc_i2 = hix2_metal::kir_metal_dot_i8x4(q47, xc.y, acc_i2);
            decode_w(w_ptr + stride_kt * 3u, q03, q47);
            acc_i3 = hix2_metal::kir_metal_dot_i8x4(q03, xd.x, acc_i3);
            acc_i3 = hix2_metal::kir_metal_dot_i8x4(q47, xd.y, acc_i3);
            w_ptr += stride_kt * 4u;
        }
    }
    for (; kt + kt_step < n_kt; kt += kt_step2) {
        const uint2 xa = load_x2((kt << 2) + (khalf << 1));
        const uint2 xb = load_x2(((kt + kt_step) << 2) + (khalf << 1));
        uint32_t q03_a, q47_a, q03_b, q47_b;
        decode_w(w_ptr, q03_a, q47_a);
        decode_w(w_ptr + stride_kt, q03_b, q47_b);
        acc_i0 = hix2_metal::kir_metal_dot_i8x4(q03_a, xa.x, acc_i0);
        acc_i0 = hix2_metal::kir_metal_dot_i8x4(q47_a, xa.y, acc_i0);
        acc_i1 = hix2_metal::kir_metal_dot_i8x4(q03_b, xb.x, acc_i1);
        acc_i1 = hix2_metal::kir_metal_dot_i8x4(q47_b, xb.y, acc_i1);
        w_ptr += stride_kt * 2u;
    }
    for (; kt < n_kt; kt += kt_step) {
        const uint2 xa = load_x2((kt << 2) + (khalf << 1));
        uint32_t q03, q47;
        decode_w(w_ptr, q03, q47);
        acc_i0 = hix2_metal::kir_metal_dot_i8x4(q03, xa.x, acc_i0);
        acc_i0 = hix2_metal::kir_metal_dot_i8x4(q47, xa.y, acc_i0);
        w_ptr += stride_kt;
    }
    return float(acc_i0 + acc_i1 + acc_i2 + acc_i3);
}

template <uint32_t CID>
static inline float hix2_v7_gemv_dot_aos_fast(
    device const uint32_t* codes,
    device const uint32_t* x_u32,
    threadgroup const half* tg_lut,
    bool use_f32,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t khalf,
    uint32_t lane,
    uint32_t kt_start,
    uint32_t kt_step) {
    return hix2_v7_gemv_dot_aos_fast_impl<CID, false>(codes, x_u32, nullptr, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step);
}

template <uint32_t CID, bool IS_SOA, bool HAS_EXP>
static inline float hix2_v7_gemv_dot_loop(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    device const uint8_t* exp_u4,
    device const uint32_t* x_u32,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t khalf,
    uint32_t lane,
    uint32_t kt_start,
    uint32_t kt_step) {
    const uint32_t cid_rt = (CID == 0u) ? static_cast<uint32_t>(desc->uniform_cid) : CID;
    if (!HAS_EXP) {
        int32_t acc_i0 = 0;
        int32_t acc_i1 = 0;
        const uint32_t kt_step2 = kt_step * 2u;
        uint32_t kt = kt_start;
        for (; kt + kt_step < n_kt; kt += kt_step2) {
            uint32_t q03_a = 0u, q47_a = 0u;
            uint32_t q03_b = 0u, q47_b = 0u;
            hix2_v7_decode_tile_pair_for_lane(desc, codes, IS_SOA, kt, rt, n_rt, lane, cid_rt, q03_a, q47_a);
            hix2_v7_decode_tile_pair_for_lane(desc, codes, IS_SOA, kt + kt_step, rt, n_rt, lane, cid_rt, q03_b, q47_b);
            const uint32_t x_col_a = (kt << 2) + (khalf << 1);
            const uint32_t x_col_b = ((kt + kt_step) << 2) + (khalf << 1);
            acc_i0 = hix2_metal::kir_metal_dot_i8x4(q03_a, x_u32[x_col_a + 0u], acc_i0);
            acc_i0 = hix2_metal::kir_metal_dot_i8x4(q47_a, x_u32[x_col_a + 1u], acc_i0);
            acc_i1 = hix2_metal::kir_metal_dot_i8x4(q03_b, x_u32[x_col_b + 0u], acc_i1);
            acc_i1 = hix2_metal::kir_metal_dot_i8x4(q47_b, x_u32[x_col_b + 1u], acc_i1);
        }
        for (; kt < n_kt; kt += kt_step) {
            uint32_t q03 = 0u, q47 = 0u;
            hix2_v7_decode_tile_pair_for_lane(desc, codes, IS_SOA, kt, rt, n_rt, lane, cid_rt, q03, q47);
            const uint32_t x_col = (kt << 2) + (khalf << 1);
            acc_i0 = hix2_metal::kir_metal_dot_i8x4(q03, x_u32[x_col + 0u], acc_i0);
            acc_i0 = hix2_metal::kir_metal_dot_i8x4(q47, x_u32[x_col + 1u], acc_i0);
        }
        return float(acc_i0 + acc_i1);
    }
    float acc = 0.0f;
    for (uint32_t kt = kt_start; kt < n_kt; kt += kt_step) {
        uint32_t q03 = 0u, q47 = 0u;
        hix2_v7_decode_tile_pair_for_lane(desc, codes, IS_SOA, kt, rt, n_rt, lane, cid_rt, q03, q47);
        const uint32_t x_col = (kt << 2) + (khalf << 1);
        int32_t dot = hix2_metal::kir_metal_dot_i8x4(q03, x_u32[x_col + 0u], 0);
        dot = hix2_metal::kir_metal_dot_i8x4(q47, x_u32[x_col + 1u], dot);
        acc += float(dot) * hix2_v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
    }
    return acc;
}

template <bool IS_SOA, bool HAS_EXP>
static inline float hix2_v7_gemv_dot_dispatch_cid(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    device const uint8_t* exp_u4,
    device const uint32_t* x_u32,
    uint32_t cid_rt,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t khalf,
    uint32_t lane,
    uint32_t kt_start,
    uint32_t kt_step) {
    switch (cid_rt) {
        case 6u:  return hix2_v7_gemv_dot_loop<6u,  IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 10u: return hix2_v7_gemv_dot_loop<10u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 18u: return hix2_v7_gemv_dot_loop<18u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 38u: return hix2_v7_gemv_dot_loop<38u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 23u: return hix2_v7_gemv_dot_loop<23u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 40u: return hix2_v7_gemv_dot_loop<40u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 41u: return hix2_v7_gemv_dot_loop<41u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        case 42u: return hix2_v7_gemv_dot_loop<42u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        default:  return hix2_v7_gemv_dot_loop<0u,  IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
    }
}

static inline void hix2_v7_gemv_dot_for_desc_sk_lut(
    device const Hix2Hi2V7Desc* desc,
    uint32_t rt,
    device const uint32_t* x_u32,
    threadgroup const half* tg_lut,
    bool use_f32,
    uint32_t lane,
    uint32_t kt_start,
    uint32_t kt_step,
    thread uint32_t& out_r,
    thread float& out_acc,
    thread bool& out_valid,
    thread bool& apply_row_scale) {
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);

    // Fast specialized AoS path with hoisted schedules, FP32-FMA + TG LUT, and coalesced uint2 x loads.
    // Note: CID=6 stays on hix2_v7_gemv_dot_loop<6u> for !use_f32 (M5U microbench showed 0.62x/0.60x regression on int32 aos_fast).
    if (!is_soa && desc->blk_k == 0u && rt < n_rt &&
        (cid_rt == 9u || cid_rt == 10u || cid_rt == 17u || cid_rt == 18u || cid_rt == 38u ||
         (use_f32 && (cid_rt == 2u || cid_rt == 5u || cid_rt == 6u))) &&
        ((reinterpret_cast<uint64_t>(x_u32) & 7ull) == 0ull)) {
        const uint32_t n_kt = k_cols >> 4;
        const uint32_t row_in = lane >> 1;
        const uint32_t khalf = lane & 1u;
        const uint32_t r = (rt << 4) + row_in;
        float acc = 0.0f;
        switch (cid_rt) {
            case 2u:  acc = hix2_v7_gemv_dot_aos_fast<2u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            case 5u:  acc = hix2_v7_gemv_dot_aos_fast<5u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            case 6u:  acc = hix2_v7_gemv_dot_aos_fast<6u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            case 9u:  acc = hix2_v7_gemv_dot_aos_fast<9u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            case 10u: acc = hix2_v7_gemv_dot_aos_fast<10u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            case 17u: acc = hix2_v7_gemv_dot_aos_fast<17u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            case 18u: acc = hix2_v7_gemv_dot_aos_fast<18u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
            default:  acc = hix2_v7_gemv_dot_aos_fast<38u>(codes, x_u32, tg_lut, use_f32, n_kt, rt, n_rt, khalf, lane, kt_start, kt_step); break;
        }
        acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);
        out_r = r;
        out_acc = acc;
        out_valid = (khalf == 0u && r < r_total);
        apply_row_scale = true;
        return;
    }

    // Coalesced uint4 fast path for AoS plain8 without micro-exponents.
    if (cid_rt == HIX2_HI2V7_CID_PLAIN8 && !is_soa && desc->blk_k == 0u &&
        ((reinterpret_cast<uint64_t>(codes) & 15ull) == 0ull) &&
        ((reinterpret_cast<uint64_t>(x_u32) & 15ull) == 0ull)) {
        const uint32_t n_kt = k_cols >> 4;
        const uint32_t row_in = lane & 15u;
        const uint32_t k_off = lane >> 4;
        const uint32_t r = (rt << 4) + row_in;
        int32_t acc_i = 0;
        if (rt < n_rt) {
            const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
            const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
            for (uint32_t kt = kt_start * 2u + k_off; kt < n_kt; kt += kt_step * 2u) {
                const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt) * kt_stride_words + row_word_off);
                const uint4 x4 = *reinterpret_cast<device const uint4*>(x_u32 + (kt << 2));
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.x, x4.x, acc_i);
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.y, x4.y, acc_i);
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.z, x4.z, acc_i);
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.w, x4.w, acc_i);
            }
        }
        acc_i += hix2_metal::kir_metal_shfl_xor_i32<16>(acc_i);
        out_r = r;
        out_acc = float(acc_i);
        out_valid = (k_off == 0u && r < r_total);
        apply_row_scale = true;
        return;
    }

    if (cid_rt == HIX2_HI2V7_CID_DRAFT_U2) {
        const uint32_t n_grp = k_cols >> 7;
        device const uint16_t* draft_sc = reinterpret_cast<device const uint16_t*>(desc->draft_scale_va);
        device const uint16_t* draft_zp = reinterpret_cast<device const uint16_t*>(desc->draft_zp_va);
        const uint32_t row_in = lane & 15u;
        const uint32_t kh = lane >> 4;
        const uint32_t r = (rt << 4) + row_in;
        float acc_f32 = 0.0f;
        if (rt < n_rt && desc->blk_k == 0u) {
            for (uint32_t g = kt_start; g < n_grp; g += kt_step) {
                int32_t dot_qx = 0;
                int32_t sum_x = 0;
                const uint32_t kt_base = g << 3;
                for (uint32_t p = 0u; p < 8u; p += 2u) {
                    const uint32_t kt_a = kt_base + p;
                    const uint32_t w_a = hix2_v7_load_word(codes, is_soa, 16u, kt_a, rt, n_rt, lane);
                    const uint32_t w_b = hix2_v7_load_word(codes, is_soa, 16u, kt_a + 1u, rt, n_rt, lane);
                    const uint32_t w_a_row = simd_shuffle(w_a, static_cast<ushort>(row_in));
                    const uint32_t w_b_row = simd_shuffle(w_b, static_cast<ushort>(row_in));
                    const uint32_t w_row = (kh == 0u) ? w_a_row : w_b_row;
                    const uint32_t x_col = (kt_a + kh) << 2;
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t qv = hix2_v7_decode_draft_u2_4(w_row, q << 3);
                        const uint32_t xv = x_u32[x_col + q];
                        dot_qx = hix2_metal::kir_metal_dot_i8x4(qv, xv, dot_qx);
                        sum_x = hix2_metal::kir_metal_dot_i8x4(0x01010101u, xv, sum_x);
                    }
                }
                dot_qx += hix2_metal::kir_metal_shfl_xor_i32<16>(dot_qx);
                sum_x += hix2_metal::kir_metal_shfl_xor_i32<16>(sum_x);
                if (kh == 0u && r < r_total) {
                    const float sc_f = hix2_h_bits2f(draft_sc[uint64_t(r) * n_grp + g]);
                    const float zp_f = hix2_h_bits2f(draft_zp[uint64_t(r) * n_grp + g]);
                    acc_f32 += zp_f * float(sum_x) + sc_f * float(dot_qx);
                }
            }
        }
        out_r = r;
        out_acc = acc_f32;
        out_valid = (kh == 0u && r < r_total);
        apply_row_scale = false;
        return;
    }

    const uint32_t n_kt = k_cols >> 4;
    const uint32_t blk_k = desc->blk_k;
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    float acc = 0.0f;
    if (rt < n_rt) {
        if (is_soa) {
            acc = has_exp
                ? hix2_v7_gemv_dot_dispatch_cid<true, true>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step)
                : hix2_v7_gemv_dot_dispatch_cid<true, false>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        } else {
            acc = has_exp
                ? hix2_v7_gemv_dot_dispatch_cid<false, true>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step)
                : hix2_v7_gemv_dot_dispatch_cid<false, false>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane, kt_start, kt_step);
        }
    }
    acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);
    out_r = r;
    out_acc = acc;
    out_valid = (khalf == 0u && r < r_total);
    apply_row_scale = true;
}

static inline bool hix2_v7_col_in_outliers(
    uint32_t col,
    uint32_t k_out,
    threadgroup const uint16_t* s_out_idx,
    device const uint16_t* g_out_idx) {
    if (k_out <= 16u) {
        for (uint32_t j = 0u; j < k_out; ++j) {
            if (static_cast<uint32_t>(s_out_idx[j]) == col) return true;
        }
        return false;
    }
    for (uint32_t j = 0u; j < k_out; ++j) {
        if (static_cast<uint32_t>(g_out_idx[j]) == col) return true;
    }
    return false;
}

// Grid: (pairs, 1, 1), Threadgroup: (256, 1, 1)
kernel void hix2_qwen4_hi2v7_moe_fwht_i8(
    constant Hix2Qwen4Hi2V7MoeFwhtArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint32_t pid = tg_id.x;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    // swiglu_mode == 2: deduplicated plain w13 activation (1 row per unique token, shared col_seed).
    const bool shared_plain = (args.swiglu_mode == 2u);
    const uint32_t swiglu_eff = shared_plain ? 0u : args.swiglu_mode;
    uint32_t eid = 0u;
    if (!shared_plain) {
        const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        eid = raw_eid % args.expert_mod;
    }
    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    device const uint16_t* ics = reinterpret_cast<device const uint16_t*>(entry->inv_col_scale_va);

    const uint32_t k_cols = args.k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t rot_in = static_cast<uint32_t>(desc->rot_in);
    const uint32_t seed = desc->col_seed;

    const hix2_metal::KirMetalGl<uint16_t, 1, 1, -1, -1, false> x_gl(
        reinterpret_cast<device const uint16_t*>(args.x_va), 1u, 1u, args.pairs, x_stride, x_stride);
    const hix2_metal::KirMetalGl<int8_t, 1, 1, -1, -1, true> out_gl(
        reinterpret_cast<device int8_t*>(args.out_i8_va), 1u, 1u, args.pairs, k_cols, k_cols);
    device int8_t* out_i8 = out_gl.at(0u, 0u, pid, 0u);
    device float* out_sc = reinterpret_cast<device float*>(args.out_sc_va);

    threadgroup float s_red[8];
    threadgroup float s_rot512[512];
    threadgroup uint16_t s_out_idx[16];
    const uint32_t k_out = (!shared_plain && swiglu_eff == 0u) ? static_cast<uint32_t>(desc->k_out) : 0u;
    device const uint16_t* g_out_idx = reinterpret_cast<device const uint16_t*>(desc->out_idx_va);
    const bool has_strip = (k_out > 0u && g_out_idx != nullptr);
    if (has_strip && k_out <= 16u) {
        if (tid < k_out) s_out_idx[tid] = g_out_idx[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const hix2_metal::KirMetalStView<float, 1, 512> rot_tile(s_rot512);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = k_cols >> 7;
    const float fwht128_norm = 1.0f / sqrt(128.0f);

    // Compact 4-wave fast path for K=512 (zero idle waves vs block=256).
    if (tg_size.x == 128u && rot_in <= 128u && tiles == 4u) {
        const uint32_t col0 = wave * 128u + lane * 4u;
        float f0, f1, f2, f3;
        if (swiglu_eff == 0u && ics == nullptr) {
            const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, col0));
            hix2_unpack_h2_word(x_pk.x, f0, f1);
            hix2_unpack_h2_word(x_pk.y, f2, f3);
        } else if (swiglu_eff != 0u && ics == nullptr) {
            const uint2 g_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, col0));
            const uint2 u_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, k_cols + col0));
            float g0, g1, g2, g3, u0, u1, u2, u3;
            hix2_unpack_h2_word(g_pk.x, g0, g1);
            hix2_unpack_h2_word(g_pk.y, g2, g3);
            hix2_unpack_h2_word(u_pk.x, u0, u1);
            hix2_unpack_h2_word(u_pk.y, u2, u3);
            const hix2_metal::KirMetalSiluExact silu_epi{};
            f0 = hix2_round_f16_f(silu_epi.apply(g0, int(xrow), int(col0 + 0u)) * u0);
            f1 = hix2_round_f16_f(silu_epi.apply(g1, int(xrow), int(col0 + 1u)) * u1);
            f2 = hix2_round_f16_f(silu_epi.apply(g2, int(xrow), int(col0 + 2u)) * u2);
            f3 = hix2_round_f16_f(silu_epi.apply(g3, int(xrow), int(col0 + 3u)) * u3);
        } else {
            f0 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 0u, k_cols, swiglu_eff, ics);
            f1 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 1u, k_cols, swiglu_eff, ics);
            f2 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 2u, k_cols, swiglu_eff, ics);
            f3 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 3u, k_cols, swiglu_eff, ics);
        }
        if (has_strip) {
            if (hix2_v7_col_in_outliers(col0 + 0u, k_out, s_out_idx, g_out_idx)) f0 = 0.0f;
            if (hix2_v7_col_in_outliers(col0 + 1u, k_out, s_out_idx, g_out_idx)) f1 = 0.0f;
            if (hix2_v7_col_in_outliers(col0 + 2u, k_out, s_out_idx, g_out_idx)) f2 = 0.0f;
            if (hix2_v7_col_in_outliers(col0 + 3u, k_out, s_out_idx, g_out_idx)) f3 = 0.0f;
        }
        f0 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 0u, seed);
        f1 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 1u, seed);
        f2 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 2u, seed);
        f3 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 3u, seed);
        hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
        f0 *= fwht128_norm; f1 *= fwht128_norm; f2 *= fwht128_norm; f3 *= fwht128_norm;
        const float local_am = fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3)));
        const float tok_am = hix2_metal::kir_metal_block_max_f32<128>(local_am, tid, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[pid] = tok_am * (1.0f / 127.0f);
        *reinterpret_cast<device uint32_t*>(out_i8 + col0) = hix2_metal::kir_metal_pack_i8x4(f0, f1, f2, f3, inv);
        return;
    }

    // Fast path: single-pass in-register FWHT-128 for rot_in <= 128 && k_cols <= 6144.
    if (rot_in <= 128u && tiles <= 48u) {
        float4 rot_cache[6];
        float local_am = 0.0f;
        uint32_t ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f0, f1, f2, f3;
            if (swiglu_eff == 0u && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, col0));
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
            } else if (swiglu_eff != 0u && ics == nullptr) {
                const uint2 g_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, col0));
                const uint2 u_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, k_cols + col0));
                float g0, g1, g2, g3, u0, u1, u2, u3;
                hix2_unpack_h2_word(g_pk.x, g0, g1);
                hix2_unpack_h2_word(g_pk.y, g2, g3);
                hix2_unpack_h2_word(u_pk.x, u0, u1);
                hix2_unpack_h2_word(u_pk.y, u2, u3);
                const hix2_metal::KirMetalSiluExact silu_epi{};
                f0 = hix2_round_f16_f(silu_epi.apply(g0, int(xrow), int(col0 + 0u)) * u0);
                f1 = hix2_round_f16_f(silu_epi.apply(g1, int(xrow), int(col0 + 1u)) * u1);
                f2 = hix2_round_f16_f(silu_epi.apply(g2, int(xrow), int(col0 + 2u)) * u2);
                f3 = hix2_round_f16_f(silu_epi.apply(g3, int(xrow), int(col0 + 3u)) * u3);
            } else {
                f0 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 0u, k_cols, swiglu_eff, ics);
                f1 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 1u, k_cols, swiglu_eff, ics);
                f2 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 2u, k_cols, swiglu_eff, ics);
                f3 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 3u, k_cols, swiglu_eff, ics);
            }
            if (has_strip) {
                if (hix2_v7_col_in_outliers(col0 + 0u, k_out, s_out_idx, g_out_idx)) f0 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 1u, k_out, s_out_idx, g_out_idx)) f1 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 2u, k_out, s_out_idx, g_out_idx)) f2 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 3u, k_out, s_out_idx, g_out_idx)) f3 = 0.0f;
            }
            f0 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 0u, seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 1u, seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 2u, seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 3u, seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            const float4 rv = float4(f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm);
            rot_cache[ti++] = rv;
            local_am = fmax(local_am, fmax(fmax(fabs(rv.x), fabs(rv.y)), fmax(fabs(rv.z), fabs(rv.w))));
        }

        const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[pid] = tok_am * (1.0f / 127.0f);

        ti = 0u;
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            const float4 rv = rot_cache[ti++];
            *reinterpret_cast<device uint32_t*>(out_i8 + col0) = hix2_metal::kir_metal_pack_i8x4(
                rv.x, rv.y, rv.z, rv.w, inv);
        }
        return;
    }

    float local_am = 0.0f;
    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f0, f1, f2, f3;
            if (args.swiglu_mode == 0u && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, col0));
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
            } else {
                f0 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 0u, k_cols, args.swiglu_mode, ics);
                f1 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 1u, k_cols, args.swiglu_mode, ics);
                f2 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 2u, k_cols, args.swiglu_mode, ics);
                f3 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 3u, k_cols, args.swiglu_mode, ics);
            }
            if (has_strip) {
                if (hix2_v7_col_in_outliers(col0 + 0u, k_out, s_out_idx, g_out_idx)) f0 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 1u, k_out, s_out_idx, g_out_idx)) f1 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 2u, k_out, s_out_idx, g_out_idx)) f2 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 3u, k_out, s_out_idx, g_out_idx)) f3 = 0.0f;
            }
            f0 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 0u, seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 1u, seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 2u, seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 3u, seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            local_am = fmax(local_am, fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))) * fwht128_norm);
        }
    } else {
        const float fwht_r_norm = rsqrt(float(rot_in));
        for (uint32_t blk = 0u; blk < k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                const float v = (has_strip && hix2_v7_col_in_outliers(col, k_out, s_out_idx, g_out_idx))
                    ? 0.0f
                    : hix2_v7_load_moe_act_elem(x_gl, xrow, col, k_cols, args.swiglu_mode, ics);
                rot_tile.store_elem(0, int(i), v * hix2_metal::kir_metal_pw_sign_f32(col, seed));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hix2_metal::kir_metal_fwht_tg_inplace<256, 512>(rot_tile, rot_in, tid);
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                local_am = fmax(local_am, fabs(rot_tile.load_elem(0, int(i)) * fwht_r_norm));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float tok_am = hix2_metal::kir_metal_block_max_f32<256>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[pid] = tok_am * (1.0f / 127.0f);

    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f0, f1, f2, f3;
            if (args.swiglu_mode == 0u && ics == nullptr) {
                const uint2 x_pk = *reinterpret_cast<device const uint2*>(x_gl.at(0u, 0u, xrow, col0));
                hix2_unpack_h2_word(x_pk.x, f0, f1);
                hix2_unpack_h2_word(x_pk.y, f2, f3);
            } else {
                f0 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 0u, k_cols, args.swiglu_mode, ics);
                f1 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 1u, k_cols, args.swiglu_mode, ics);
                f2 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 2u, k_cols, args.swiglu_mode, ics);
                f3 = hix2_v7_load_moe_act_elem(x_gl, xrow, col0 + 3u, k_cols, args.swiglu_mode, ics);
            }
            if (has_strip) {
                if (hix2_v7_col_in_outliers(col0 + 0u, k_out, s_out_idx, g_out_idx)) f0 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 1u, k_out, s_out_idx, g_out_idx)) f1 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 2u, k_out, s_out_idx, g_out_idx)) f2 = 0.0f;
                if (hix2_v7_col_in_outliers(col0 + 3u, k_out, s_out_idx, g_out_idx)) f3 = 0.0f;
            }
            f0 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 0u, seed);
            f1 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 1u, seed);
            f2 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 2u, seed);
            f3 *= hix2_metal::kir_metal_pw_sign_f32(col0 + 3u, seed);
            hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
            *reinterpret_cast<device uint32_t*>(out_i8 + col0) = hix2_metal::kir_metal_pack_i8x4(
                f0 * fwht128_norm,
                f1 * fwht128_norm,
                f2 * fwht128_norm,
                f3 * fwht128_norm,
                inv);
        }
    } else {
        const float fwht_r_norm = rsqrt(float(rot_in));
        for (uint32_t blk = 0u; blk < k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                const float v = (has_strip && hix2_v7_col_in_outliers(col, k_out, s_out_idx, g_out_idx))
                    ? 0.0f
                    : hix2_v7_load_moe_act_elem(x_gl, xrow, col, k_cols, args.swiglu_mode, ics);
                rot_tile.store_elem(0, int(i), v * hix2_metal::kir_metal_pw_sign_f32(col, seed));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            hix2_metal::kir_metal_fwht_tg_inplace<256, 512>(rot_tile, rot_in, tid);
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const float r = rot_tile.load_elem(0, int(i)) * fwht_r_norm;
                out_i8[blk + i] = int8_t(clamp(int(rint(r * inv)), -127, 127));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Grid: (r_total / (16 * rts_per_tg), pairs, 1), Threadgroup: (rts_per_tg * sk * 32, 1, 1)
// Supports both legacy (grid.x = r_total/64, block=128 -> sk=1) and split-K
// (e.g. grid.x = r_total/16, block=64/128/256 -> sk=2/4/8) with zero ABI changes.
kernel void hix2_qwen4_hi2v7_moe_gemv_pair(
    constant Hix2Qwen4Hi2V7MoeGemvArgs& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = tg_size.x >> 5;
    const uint32_t pid = tg_id.y;
    if (pid >= args.pairs || args.expert_mod == 0u || grid_dim.x == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        const uint32_t n_rt_skip = args.out_stride >> 4;
        const uint32_t rts_per_tg = (n_rt_skip != 0u && grid_dim.x <= n_rt_skip) ? (n_rt_skip / grid_dim.x) : 4u;
        const uint32_t sk = (rts_per_tg > 0u && n_waves >= rts_per_tg) ? (n_waves / rts_per_tg) : 1u;
        const uint32_t rt_local = wave / sk;
        const uint32_t k_sub = wave - rt_local * sk;
        if (k_sub == 0u && rt_local < rts_per_tg && (lane & 1u) == 0u) {
            const uint32_t rt = tg_id.x * rts_per_tg + rt_local;
            const uint32_t r = (rt << 4) + (lane >> 1);
            if (r < args.out_stride) {
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * args.out_stride + r, 0.0f, out_f32);
            }
        }
        return;
    }

    const uint32_t eid = raw_eid % args.expert_mod;
    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t n_rt = desc->r_total >> 4;
    const uint32_t rts_per_tg = (n_rt > 0u && (n_rt % grid_dim.x) == 0u && (n_waves % (n_rt / grid_dim.x)) == 0u)
        ? (n_rt / grid_dim.x)
        : n_waves;
    const uint32_t sk = (rts_per_tg > 0u) ? (n_waves / rts_per_tg) : 1u;
    const uint32_t rt_local = wave / sk;
    const uint32_t k_sub = wave - rt_local * sk;
    const uint32_t rt = tg_id.x * rts_per_tg + rt_local;

    const uint32_t k_cols = desc->k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const bool x_dedup = ((args.flags & HIX2_HI2V7_X_DEDUP_BIT) != 0u);
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
    const hix2_metal::KirMetalGl<uint32_t, 1, 1, -1, -1, false> x_gl(
        reinterpret_cast<device const uint32_t*>(args.x_i8_va), 1u, 1u, args.pairs, x_stride >> 2, x_stride >> 2);

    threadgroup half s_f32_lut[256];
    const uint32_t cid_w13 = static_cast<uint32_t>(desc->uniform_cid);
    const bool use_f32_w13 = (sk > 1u) && ((desc->flags & HIX2_HI2V7_FLAG_SOA) == 0u) && (desc->blk_k == 0u);
    if (use_f32_w13 && (cid_w13 == 17u || cid_w13 == 18u || cid_w13 == 38u)) {
        hix2_v7_init_f32_lut(cid_w13, tid, tg_size.x, s_f32_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    hix2_v7_gemv_dot_for_desc_sk_lut(desc, rt, x_gl.at(0u, 0u, x_i8_row, 0u), s_f32_lut, use_f32_w13, lane, k_sub, sk, r, acc, valid, apply_row_scale);

    if (sk > 1u) {
        threadgroup float s_sk[8][16]; // max 8 waves/TG
        if (valid) s_sk[wave][r & 15u] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_sub != 0u) return;
        if (valid) {
            float tot = 0.0f;
            const uint32_t w_base = rt_local * sk;
            for (uint32_t s = 0u; s < sk; ++s) tot += s_sk[w_base + s][r & 15u];
            acc = tot;
        }
    }

    if (valid) {
        device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
        float rscale = hix2_v7_qad_scale_mult(desc, r);
        if (apply_row_scale) {
            device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
            rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
        }
        const hix2_metal::KirMetalScale scale_epi{ x_sc[x_i8_row] * rscale };
        float val = scale_epi.apply(acc, int(pid), int(r));
        val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + r, val, out_f32);
    }
}

// Clean self-contained u=2 FP32-FMA per-CID helpers for Apple M5/Metal (zero cross-branch hoisted regs,
// zero dead int32/SoA/exp/Draft bloat -> 1.64x faster than monolithic aos_fast, 0 bit diffs for sk >= 2).
template <bool X_IS_TG>
static inline uint2 hix2_v7_load_x2_any(device const uint32_t* x_dev, threadgroup const uint32_t* x_tg, uint32_t x_off) {
    if (X_IS_TG) return uint2(x_tg[x_off], x_tg[x_off + 1u]);
    return *reinterpret_cast<device const uint2*>(x_dev + x_off);
}

template <bool X_IS_TG>
static inline float hix2_v7_run_cid9_f32_u2(
    device const uint32_t* codes, device const uint32_t* x_dev, threadgroup const uint32_t* x_tg,
    uint32_t n_kt, uint32_t rt, uint32_t n_rt, uint32_t k_sub, uint32_t sk, uint32_t lane) {
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    const uint32_t r8 = lane >> 1;
    const uint32_t prev8 = (r8 == 0u) ? 15u : (r8 - 1u);
    const uint32_t fsrc = 16u + (lane >> 1);
    const uint64_t skt = uint64_t(n_rt) * 32u * sk;
    // Direct L1 broadcast reads + 64-bit shift replace simd_shuffle (1.39x on M5U, bit-exact).
    device const uint32_t* wp = codes + (uint64_t(k_sub) * n_rt + rt) * 32u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    auto one = [&](device const uint32_t* wptr, uint2 xv, thread float4& ac) {
        uint32_t x0, x1;
        hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wptr, r8, prev8, h, x0, x1);
        const uint32_t fw = wptr[fsrc];
        const uint32_t q0 = hix2_v6_decode_cid9_k(x0, (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu, k0);
        const uint32_t q1 = hix2_v6_decode_cid9_k(x1, (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu, k1);
        ac = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), ac);
        ac = fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), ac);
    };
    uint32_t kt = k_sub;
    for (; kt + sk < n_kt; kt += sk * 2u) {
        const uint2 x0 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1));
        const uint2 x1 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, ((kt + sk) << 2) + (h << 1));
        one(wp, x0, a0); one(wp + skt, x1, a1);
        wp += skt * 2u;
    }
    for (; kt < n_kt; kt += sk) {
        one(wp, hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1)), a0);
        wp += skt;
    }
    const float4 v = a0 + a1;
    return (v.x + v.y) + (v.z + v.w);
}

template <bool X_IS_TG>
static inline float hix2_v7_run_cid10_f32_u2(
    device const uint32_t* codes, device const uint32_t* x_dev, threadgroup const uint32_t* x_tg,
    uint32_t n_kt, uint32_t rt, uint32_t n_rt, uint32_t k_sub, uint32_t sk, uint32_t lane) {
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
    if (s9 < 0) s9 += 576;
    const uint32_t wi0 = static_cast<uint32_t>(s9 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s9 & 31);
    const uint32_t wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
    const uint32_t sh1 = 31u - sb0;
    const uint32_t sh0_64 = 40u - sb0;
    const uint32_t fsrc = 18u + (lane >> 1);
    const uint64_t skt = uint64_t(n_rt) * 34u * sk;
    device const uint32_t* wp = codes + (uint64_t(k_sub) * n_rt + rt) * 34u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    auto one = [&](device const uint32_t* wptr, uint2 xv, thread float4& ac) {
        uint32_t x0, x1;
        hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0, wi1, sh0_64, sh1, 0xFFFFFFu, x0, x1);
        const uint32_t fr = wptr[fsrc] >> (h * 4u);
        const uint32_t q0 = hix2_v6_decode_cid9_k(x0, (fr << 2) & 0x0C0C0C0Cu, k0);
        const uint32_t q1 = hix2_v6_decode_cid9_k(x1, fr & 0x0C0C0C0Cu, k1);
        ac = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), ac);
        ac = fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), ac);
    };
    uint32_t kt = k_sub;
    for (; kt + sk < n_kt; kt += sk * 2u) {
        const uint2 x0 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1));
        const uint2 x1 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, ((kt + sk) << 2) + (h << 1));
        one(wp, x0, a0); one(wp + skt, x1, a1);
        wp += skt * 2u;
    }
    for (; kt < n_kt; kt += sk) {
        one(wp, hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1)), a0);
        wp += skt;
    }
    const float4 v = a0 + a1;
    return (v.x + v.y) + (v.z + v.w);
}

template <bool X_IS_TG>
static inline float hix2_v7_run_cid17_f32_u2(
    device const uint32_t* codes, device const uint32_t* x_dev, threadgroup const uint32_t* x_tg,
    threadgroup const half* lut, uint32_t n_kt, uint32_t rt, uint32_t n_rt, uint32_t k_sub, uint32_t sk, uint32_t lane) {
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
    if (s9 < 0) s9 += 576;
    const uint32_t wi0 = static_cast<uint32_t>(s9 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s9 & 31);
    const uint32_t wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
    const uint32_t sh1 = 31u - sb0;
    const uint32_t sh0_64 = 40u - sb0;
    const uint32_t fsrc = 18u + (lane >> 2);
    const uint32_t fsh = (lane & 3u) * 2u;
    const uint64_t skt = uint64_t(n_rt) * 26u * sk;
    device const uint32_t* wp = codes + (uint64_t(k_sub) * n_rt + rt) * 26u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    auto one = [&](device const uint32_t* wptr, uint2 xv, thread float4& ac) {
        uint32_t x0, x1;
        hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0, wi1, sh0_64, sh1, 0xFFFFFFu, x0, x1);
        const uint32_t fs = wptr[fsrc] >> fsh;
        const uint32_t j0 = ((hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u) | ((fs & 0x01010101u) << 7);
        const uint32_t j1 = ((hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u) | (((fs >> 1) & 0x01010101u) << 7);
        ac = hix2_v7_fma_f32_lut256(lut, j0, j1, xv, ac);
    };
    uint32_t kt = k_sub;
    for (; kt + sk < n_kt; kt += sk * 2u) {
        const uint2 x0 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1));
        const uint2 x1 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, ((kt + sk) << 2) + (h << 1));
        one(wp, x0, a0); one(wp + skt, x1, a1);
        wp += skt * 2u;
    }
    for (; kt < n_kt; kt += sk) {
        one(wp, hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1)), a0);
        wp += skt;
    }
    const float4 v = a0 + a1;
    return (v.x + v.y) + (v.z + v.w);
}

template <bool X_IS_TG>
static inline float hix2_v7_run_cid18_f32_u2(
    device const uint32_t* codes, device const uint32_t* x_dev, threadgroup const uint32_t* x_tg,
    threadgroup const half* lut, uint32_t n_kt, uint32_t rt, uint32_t n_rt, uint32_t k_sub, uint32_t sk, uint32_t lane) {
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    int s7 = static_cast<int>(2u * lane + 1u) * 7 - 24;
    if (s7 < 0) s7 += 448;
    const uint32_t wi0 = static_cast<uint32_t>(s7 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s7 & 31);
    const uint32_t wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
    const uint32_t sh31 = 33u - sb0;
    const uint32_t fsrc = 14u + (lane >> 1);
    const uint64_t skt = uint64_t(n_rt) * 30u * sk;
    device const uint32_t* wp = codes + (uint64_t(k_sub) * n_rt + rt) * 30u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    auto one = [&](device const uint32_t* wptr, uint2 xv, thread float4& ac) {
        uint32_t x0, x1;
        hix2_metal::kir_metal_hi2_extract_l1_dual(wptr, wi0, wi1, sh31 + 7u, sh31, 0xFFFFFFu, x0, x1);
        const uint32_t fs = wptr[fsrc] >> (h * 4u);
        const uint32_t f0 = (fs << 2) & 0x0C0C0C0Cu;
        const uint32_t f1 = fs & 0x0C0C0C0Cu;
        const uint32_t i0 = (hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u;
        const uint32_t i1 = (hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u;
        ac = hix2_v7_fma_f32_c18(lut, i0, i1, f0, f1, xv, ac);
    };
    uint32_t kt = k_sub;
    for (; kt + sk < n_kt; kt += sk * 2u) {
        const uint2 x0 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1));
        const uint2 x1 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, ((kt + sk) << 2) + (h << 1));
        one(wp, x0, a0); one(wp + skt, x1, a1);
        wp += skt * 2u;
    }
    for (; kt < n_kt; kt += sk) {
        one(wp, hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1)), a0);
        wp += skt;
    }
    const float4 v = a0 + a1;
    return (v.x + v.y) + (v.z + v.w);
}

template <bool X_IS_TG>
static inline float hix2_v7_run_cid38_f32_u2(
    device const uint32_t* codes, device const uint32_t* x_dev, threadgroup const uint32_t* x_tg,
    threadgroup const half* lut, uint32_t n_kt, uint32_t rt, uint32_t n_rt, uint32_t k_sub, uint32_t sk, uint32_t lane) {
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    int s10 = static_cast<int>(2u * lane + 1u) * 10 - 24;
    if (s10 < 0) s10 += 640;
    const uint32_t wi0 = static_cast<uint32_t>(s10 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s10 & 31);
    const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - 10u;
    const uint32_t fsrc = 20u + (lane >> 2);
    const uint32_t fsh = (lane & 3u) * 2u;
    const uint64_t skt = uint64_t(n_rt) * 28u * sk;
    device const uint32_t* wp = codes + (uint64_t(k_sub) * n_rt + rt) * 28u;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    auto one = [&](device const uint32_t* wptr, uint2 xv, thread float4& ac) {
        uint32_t x0, x1;
        hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wptr, wi0, wi1, sh0, sh1, x0, x1);
        const uint32_t fr = wptr[fsrc];
        const uint32_t j0 = ((hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u) | (((fr >> fsh) & 0x01010101u) << 7);
        const uint32_t j1 = ((hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u) | (((fr >> (fsh + 1u)) & 0x01010101u) << 7);
        ac = hix2_v7_fma_f32_lut256(lut, j0, j1, xv, ac);
    };
    uint32_t kt = k_sub;
    for (; kt + sk < n_kt; kt += sk * 2u) {
        const uint2 x0 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1));
        const uint2 x1 = hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, ((kt + sk) << 2) + (h << 1));
        one(wp, x0, a0); one(wp + skt, x1, a1);
        wp += skt * 2u;
    }
    for (; kt < n_kt; kt += sk) {
        one(wp, hix2_v7_load_x2_any<X_IS_TG>(x_dev, x_tg, (kt << 2) + (h << 1)), a0);
        wp += skt;
    }
    const float4 v = a0 + a1;
    return (v.x + v.y) + (v.z + v.w);
}

// Dedicated low-register w13 fast path for AoS blk_k==0 CIDs {9, 10, 17, 18, 38, plain8} with sk=8 (block=256).
// Preconditions: (flags & HIX2_HI2V7_FLAG_SOA) == 0, blk_k == 0, (x_stride & 7) == 0, grid.x == r_total / 16.
kernel void hix2_qwen4_hi2v7_moe_gemv_pair_f32(
    constant Hix2Qwen4Hi2V7MoeGemvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pid = tg_id.y;
    const uint32_t rt = tg_id.x;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if (wave == 0u && (lane & 1u) == 0u) {
            const uint32_t r = (rt << 4) + (lane >> 1);
            if (r < args.out_stride) {
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * args.out_stride + r, 0.0f, out_f32);
            }
        }
        return;
    }

    const uint32_t eid = raw_eid % args.expert_mod;
    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    if (rt >= n_rt) return;

    const uint32_t n_kt = k_cols >> 4;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool x_dedup = ((args.flags & HIX2_HI2V7_X_DEDUP_BIT) != 0u);
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(x_i8_row) * (x_stride >> 2);
    const uint32_t cid = static_cast<uint32_t>(desc->uniform_cid);

    threadgroup half lut[256];
    if (cid == 17u) { lut[tid] = kHix2V7C17H256[tid]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    else if (cid == 38u) { lut[tid] = kHix2V7C38H256[tid]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    else if (cid == 18u) { if (tid < 128u) lut[tid] = kHix2V7C18H128[tid]; threadgroup_barrier(mem_flags::mem_threadgroup); }

    uint32_t r = 0u;
    int32_t acc_i = 0;
    bool valid = false;
    threadgroup int32_t s_sk_i[8][16];
    if (cid == HIX2_HI2V7_CID_PLAIN8) {
        const uint32_t row_in = lane & 15u;
        const uint32_t k_off = lane >> 4;
        r = (rt << 4) + row_in;
        const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
        const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
        if (n_kt <= 512u) {
            // Each wave sums <= 64 kt * 16 products <= 2^24 (exact in FP32); reduce across waves in int32.
            float4 acc_f = float4(0.0f);
            for (uint32_t kt = wave * 2u + k_off; kt < n_kt; kt += 16u) {
                const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt) * kt_stride_words + row_word_off);
                const uint4 x4 = *reinterpret_cast<device const uint4*>(x_u32 + (kt << 2));
                acc_f = fma(float4(as_type<char4>(w4.x)), float4(as_type<char4>(x4.x)), acc_f);
                acc_f = fma(float4(as_type<char4>(w4.y)), float4(as_type<char4>(x4.y)), acc_f);
                acc_f = fma(float4(as_type<char4>(w4.z)), float4(as_type<char4>(x4.z)), acc_f);
                acc_f = fma(float4(as_type<char4>(w4.w)), float4(as_type<char4>(x4.w)), acc_f);
            }
            float wf = (acc_f.x + acc_f.y) + (acc_f.z + acc_f.w);
            wf += hix2_metal::kir_metal_shfl_xor_f32<16>(wf);
            acc_i = int32_t(wf);
        } else {
            for (uint32_t kt = wave * 2u + k_off; kt < n_kt; kt += 16u) {
                const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt) * kt_stride_words + row_word_off);
                const uint4 x4 = *reinterpret_cast<device const uint4*>(x_u32 + (kt << 2));
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.x, x4.x, acc_i);
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.y, x4.y, acc_i);
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.z, x4.z, acc_i);
                acc_i = hix2_metal::kir_metal_dot_i8x4(w4.w, x4.w, acc_i);
            }
            acc_i += hix2_metal::kir_metal_shfl_xor_i32<16>(acc_i);
        }
        valid = (k_off == 0u && r < r_total);
    } else {
        r = (rt << 4) + (lane >> 1);
        float acc = 0.0f;
        if (cid == 17u)      acc = hix2_v7_run_cid17_f32_u2<false>(codes, x_u32, nullptr, lut, n_kt, rt, n_rt, wave, 8u, lane);
        else if (cid == 10u) acc = hix2_v7_run_cid10_f32_u2<false>(codes, x_u32, nullptr, n_kt, rt, n_rt, wave, 8u, lane);
        else if (cid == 9u)  acc = hix2_v7_run_cid9_f32_u2<false>(codes, x_u32, nullptr, n_kt, rt, n_rt, wave, 8u, lane);
        else if (cid == 18u) acc = hix2_v7_run_cid18_f32_u2<false>(codes, x_u32, nullptr, lut, n_kt, rt, n_rt, wave, 8u, lane);
        else if (cid == 38u) acc = hix2_v7_run_cid38_f32_u2<false>(codes, x_u32, nullptr, lut, n_kt, rt, n_rt, wave, 8u, lane);
        acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);
        // Quantized integer LUT weights: per-wave partial <= 2^24 for n_kt <= 512; reduce across waves in exact int32.
        acc_i = int32_t(acc);
        valid = ((lane & 1u) == 0u && r < r_total);
    }
    if (valid) s_sk_i[wave][r & 15u] = acc_i;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || !valid) return;
    int32_t tot_i = 0;
    for (uint32_t s = 0u; s < 8u; ++s) tot_i += s_sk_i[s][r & 15u];
    const float tot = float(tot_i);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
    float val = tot * (x_sc[x_i8_row] * rscale);
    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + r, val, out_f32);
}

// Grid: (r_total / 128, pairs, 1), Threadgroup: (8 * sk * 32, 1, 1) (sk in {1,2,4})
// Computes 128 contiguous output rows in FP32 and fuses FWHT-128 unrotation +
// OUTER_SVH post_unrot_scale directly into threadgroup memory (zero f32 global round-trip).
kernel void hix2_qwen4_hi2v7_moe_gemv_pair_unrot128(
    constant Hix2Qwen4Hi2V7MoeGemvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint32_t blk_r = tg_id.x;
    const uint32_t pid = tg_id.y;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if (tid < 128u) {
            const uint32_t c = (blk_r << 7) + tid;
            if (c < args.out_stride) {
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * args.out_stride + c, 0.0f, out_f32);
            }
        }
        return;
    }

    const uint32_t eid = raw_eid % args.expert_mod;
    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t col0 = blk_r << 7;
    if (col0 >= r_total) return;

    const uint32_t k_cols = desc->k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = tg_size.x >> 5;
    const uint32_t sk = (n_waves >= 8u && (n_waves & 7u) == 0u) ? (n_waves >> 3) : 1u;
    const uint32_t rt_local = wave / sk;
    const uint32_t k_sub = wave - rt_local * sk;
    const uint32_t rt = (blk_r << 3) + rt_local;
    const hix2_metal::KirMetalGl<uint32_t, 1, 1, -1, -1, false> x_gl(
        reinterpret_cast<device const uint32_t*>(args.x_i8_va), 1u, 1u, args.pairs, x_stride >> 2, x_stride >> 2);

    threadgroup half s_f32_lut[256];
    const uint32_t cid_ur = static_cast<uint32_t>(desc->uniform_cid);
    const bool use_f32_ur = (sk > 1u) && ((desc->flags & HIX2_HI2V7_FLAG_SOA) == 0u) && (desc->blk_k == 0u);
    if (use_f32_ur && (cid_ur == 17u || cid_ur == 18u || cid_ur == 38u)) {
        hix2_v7_init_f32_lut(cid_ur, tid, tg_size.x, s_f32_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    hix2_v7_gemv_dot_for_desc_sk_lut(desc, rt, x_gl.at(0u, 0u, pid, 0u), s_f32_lut, use_f32_ur, lane, k_sub, sk, r, acc, valid, apply_row_scale);

    threadgroup float s_buf[128];
    if (sk > 1u) {
        threadgroup float s_sk[32][16]; // max 32 waves (1024 threads)
        if (valid) s_sk[wave][r & 15u] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_sub == 0u && valid) {
            float tot = 0.0f;
            const uint32_t w_base = rt_local * sk;
            for (uint32_t s = 0u; s < sk; ++s) tot += s_sk[w_base + s][r & 15u];
            acc = tot;
        }
    }

    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);

    // Uniform across entire threadgroup (single expert descriptor per `pid`).
    if (desc->rot_out != 128u) {
        if (k_sub == 0u && valid) {
            float rscale = hix2_v7_qad_scale_mult(desc, r);
            if (apply_row_scale) {
                rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
            }
            const hix2_metal::KirMetalScale scale_epi{ x_sc[pid] * rscale };
            float val = scale_epi.apply(acc, int(pid), int(r));
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + r, val, out_f32);
        }
        return;
    }

    const hix2_metal::KirMetalStView<float, 1, 128> out_tile(s_buf);
    if (k_sub == 0u && valid) {
        float val = acc * x_sc[pid];
        if (!outer_svh) {
            float rscale = hix2_v7_qad_scale_mult(desc, r);
            if (apply_row_scale) {
                rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
            }
            val *= rscale;
        }
        out_tile.store_elem(0, int((rt_local << 4) + (r & 15u)), val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wave == 0u) {
        const uint32_t i0 = lane * 4u;
        float f0 = out_tile.load_elem(0, int(i0 + 0u));
        float f1 = out_tile.load_elem(0, int(i0 + 1u));
        float f2 = out_tile.load_elem(0, int(i0 + 2u));
        float f3 = out_tile.load_elem(0, int(i0 + 3u));
        hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
        device const float* post_sc = reinterpret_cast<device const float*>(entry->post_unrot_scale_va);
        const float fv[4] = { f0, f1, f2, f3 };
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t c = col0 + i0 + q;
            float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
            if (outer_svh) {
                if (post_sc != nullptr) {
                    mult *= post_sc[c];
                } else if (apply_row_scale) {
                    mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                }
            }
            const hix2_metal::KirMetalScale post_epi{ mult };
            const float v = post_epi.apply(fv[q], int(pid), int(c));
            hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, v, out_f32);
        }
    }
}

// Fused w2 SwiGLU + FWHT-128 + int8 quant (in threadgroup SRAM) + GEMV + FWHT-128 unrotation.
// Eliminates separate hix2_qwen4_hi2v7_moe_fwht_i8 launch + q_pipe barrier + x_i8/x_sc DRAM round-trip.
// Preconditions: k_cols == 512, rot_in <= 128, rot_out == 128, inv_col_scale_va == 0,
//   !is_soa, blk_k == 0, k_out == 0, cid in {9, 10, 17, 18, 38, plain8}, tg_size.x == 512 (sk=2).
// Reuses Hix2Qwen4Hi2V7MoeGemvArgs with x_raw_va = gu ([pairs, 2*512] fp16), x_raw_stride = 2*512.
kernel void hix2_qwen4_hi2v7_moe_gemv_pair_fwht_unrot128(
    constant Hix2Qwen4Hi2V7MoeGemvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint32_t blk_r = tg_id.x;
    const uint32_t pid = tg_id.y;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if (tid < 128u) {
            const uint32_t c = (blk_r << 7) + tid;
            if (c < args.out_stride) {
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * args.out_stride + c, 0.0f, out_f32);
            }
        }
        return;
    }

    const uint32_t eid = raw_eid % args.expert_mod;
    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t col0_out = blk_r << 7;
    if (col0_out >= r_total) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_waves = tg_size.x >> 5; // 16 for block=512 (sk=2)
    const uint32_t sk = (n_waves >= 8u && (n_waves & 7u) == 0u) ? (n_waves >> 3) : 1u;
    const uint32_t rt_local = wave / sk;
    const uint32_t k_sub = wave - rt_local * sk;
    const uint32_t rt = (blk_r << 3) + rt_local;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t gu_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : 1024u;

    // 1. Inline SwiGLU + FWHT-128 + int8 quant directly from gu[pid] (2 KiB, SLC-hot) into s_xi8[128].
    threadgroup float s_red[16];
    threadgroup uint32_t s_xi8[128];
    const float fwht128_norm = 1.0f / sqrt(128.0f);
    float4 rv = float4(0.0f);
    float local_am = 0.0f;
    if (wave < 4u) {
        const uint32_t c0 = wave * 128u + lane * 4u;
        device const uint16_t* gu_row = reinterpret_cast<device const uint16_t*>(args.x_raw_va) + uint64_t(pid) * gu_stride;
        const uint2 g_pk = *reinterpret_cast<device const uint2*>(gu_row + c0);
        const uint2 u_pk = *reinterpret_cast<device const uint2*>(gu_row + 512u + c0);
        float g0, g1, g2, g3, u0, u1, u2, u3;
        hix2_unpack_h2_word(g_pk.x, g0, g1);
        hix2_unpack_h2_word(g_pk.y, g2, g3);
        hix2_unpack_h2_word(u_pk.x, u0, u1);
        hix2_unpack_h2_word(u_pk.y, u2, u3);
        const hix2_metal::KirMetalSiluExact silu_epi{};
        const uint32_t seed = desc->col_seed;
        float f0 = hix2_round_f16_f(silu_epi.apply(g0, int(pid), int(c0 + 0u)) * u0) * hix2_metal::kir_metal_pw_sign_f32(c0 + 0u, seed);
        float f1 = hix2_round_f16_f(silu_epi.apply(g1, int(pid), int(c0 + 1u)) * u1) * hix2_metal::kir_metal_pw_sign_f32(c0 + 1u, seed);
        float f2 = hix2_round_f16_f(silu_epi.apply(g2, int(pid), int(c0 + 2u)) * u2) * hix2_metal::kir_metal_pw_sign_f32(c0 + 2u, seed);
        float f3 = hix2_round_f16_f(silu_epi.apply(g3, int(pid), int(c0 + 3u)) * u3) * hix2_metal::kir_metal_pw_sign_f32(c0 + 3u, seed);
        hix2_metal::kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
        rv = float4(f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm);
        local_am = fmax(fmax(fabs(rv.x), fabs(rv.y)), fmax(fabs(rv.z), fabs(rv.w)));
    }
    const float tok_am = (n_waves == 16u)
        ? hix2_metal::kir_metal_block_max_f32<512>(local_am, tid, s_red)
        : hix2_metal::kir_metal_block_max_f32<1024>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    const float x_sc_local = tok_am * (1.0f / 127.0f);
    threadgroup half s_f32_lut[256];
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const bool use_f32_w2 = (sk > 1u);
    if (use_f32_w2 && (cid_rt == 17u || cid_rt == 18u || cid_rt == 38u)) {
        hix2_v7_init_f32_lut(cid_rt, tid, tg_size.x, s_f32_lut);
    }
    if (wave < 4u) {
        const uint32_t c0 = wave * 128u + lane * 4u;
        s_xi8[c0 >> 2] = hix2_metal::kir_metal_pack_i8x4(rv.x, rv.y, rv.z, rv.w, inv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. w2 GEMV reading s_xi8 from threadgroup SRAM (zero x_i8/x_sc global traffic).
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = 32u; // 512 >> 4
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    if (cid_rt == HIX2_HI2V7_CID_PLAIN8) {
        const uint32_t row_in = lane & 15u;
        const uint32_t k_off = lane >> 4;
        r = (rt << 4) + row_in;
        float acc_f = 0.0f;
        if (rt < n_rt) {
            const uint64_t row_word_off = uint64_t(rt) * 64u + uint64_t(row_in) * 4u;
            const uint64_t kt_stride_words = uint64_t(n_rt) * 64u;
            for (uint32_t kt = k_sub * 2u + k_off; kt < n_kt; kt += sk * 2u) {
                const uint4 w4 = *reinterpret_cast<device const uint4*>(codes + uint64_t(kt) * kt_stride_words + row_word_off);
                const uint32_t xo = kt << 2;
                acc_f += dot(float4(as_type<char4>(w4.x)), float4(as_type<char4>(s_xi8[xo + 0u])));
                acc_f += dot(float4(as_type<char4>(w4.y)), float4(as_type<char4>(s_xi8[xo + 1u])));
                acc_f += dot(float4(as_type<char4>(w4.z)), float4(as_type<char4>(s_xi8[xo + 2u])));
                acc_f += dot(float4(as_type<char4>(w4.w)), float4(as_type<char4>(s_xi8[xo + 3u])));
            }
        }
        acc_f += hix2_metal::kir_metal_shfl_xor_f32<16>(acc_f);
        acc = acc_f;
        valid = (k_off == 0u && r < r_total);
    } else {
        const uint32_t row_in = lane >> 1;
        const uint32_t khalf = lane & 1u;
        r = (rt << 4) + row_in;
        if (rt < n_rt) {
            if (cid_rt == 17u)      acc = hix2_v7_run_cid17_f32_u2<true>(codes, nullptr, s_xi8, s_f32_lut, n_kt, rt, n_rt, k_sub, sk, lane);
            else if (cid_rt == 10u) acc = hix2_v7_run_cid10_f32_u2<true>(codes, nullptr, s_xi8, n_kt, rt, n_rt, k_sub, sk, lane);
            else if (cid_rt == 9u)  acc = hix2_v7_run_cid9_f32_u2<true>(codes, nullptr, s_xi8, n_kt, rt, n_rt, k_sub, sk, lane);
            else if (cid_rt == 18u) acc = hix2_v7_run_cid18_f32_u2<true>(codes, nullptr, s_xi8, s_f32_lut, n_kt, rt, n_rt, k_sub, sk, lane);
            else if (cid_rt == 38u) acc = hix2_v7_run_cid38_f32_u2<true>(codes, nullptr, s_xi8, s_f32_lut, n_kt, rt, n_rt, k_sub, sk, lane);
        }
        acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);
        valid = (khalf == 0u && r < r_total);
    }

    threadgroup float s_buf[128];
    if (sk > 1u) {
        threadgroup float s_sk[32][16];
        if (valid) s_sk[wave][r & 15u] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_sub == 0u && valid) {
            float tot = 0.0f;
            const uint32_t w_base = rt_local * sk;
            for (uint32_t s = 0u; s < sk; ++s) tot += s_sk[w_base + s][r & 15u];
            acc = tot;
        }
    }

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    const hix2_metal::KirMetalStView<float, 1, 128> out_tile(s_buf);
    if (k_sub == 0u && valid) {
        float val = acc * x_sc_local;
        if (!outer_svh) {
            val *= hix2_v7_qad_scale_mult(desc, r) * ((row_sc != nullptr) ? row_sc[r] : 1.0f);
        }
        out_tile.store_elem(0, int((rt_local << 4) + (r & 15u)), val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wave == 0u) {
        const uint32_t i0 = lane * 4u;
        float f0 = out_tile.load_elem(0, int(i0 + 0u));
        float f1 = out_tile.load_elem(0, int(i0 + 1u));
        float f2 = out_tile.load_elem(0, int(i0 + 2u));
        float f3 = out_tile.load_elem(0, int(i0 + 3u));
        hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
        device const float* post_sc = reinterpret_cast<device const float*>(entry->post_unrot_scale_va);
        const float fv[4] = { f0, f1, f2, f3 };
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t c = col0_out + i0 + q;
            float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
            if (outer_svh) {
                if (post_sc != nullptr) {
                    mult *= post_sc[c];
                } else {
                    mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                }
            }
            const hix2_metal::KirMetalScale post_epi{ mult };
            hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, post_epi.apply(fv[q], int(pid), int(c)), out_f32);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Sorted NAX MoE Prefill GEMMs (`matmul2d(16, 32, 32)` over expert tiles)
//    Pairs with `hix2_qwen4_moe_sort_tiles_1cta` (tile_bm = 16).
//    Reads & decodes each hit expert weight ONCE per tile instead of once per pair!
// ---------------------------------------------------------------------------
struct Hix2Qwen4Hi2V7MoeSortedArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_raw_va;
    uint64_t expert_tbl_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t out_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t x_stride;
    uint32_t x_raw_stride;
    uint32_t expert_mod;
    uint32_t flags;
    uint32_t pad0;
};

static_assert(sizeof(Hix2Qwen4Hi2V7MoeSortedArgs) == 96, "Hix2Qwen4Hi2V7MoeSortedArgs size");

static inline void hix2_v7_moe_stage_a_16x32(
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t k0,
    uint32_t tid,
    uint32_t x_i8_div = 1u) {
    const uint32_t a_row = tid >> 3;
    const uint32_t a_col4 = tid & 7u;
    uint32_t av = 0u;
    if (a_row < count) {
        const int32_t p = s_pid[a_row];
        if (p >= 0) {
            const uint32_t x_row = (x_i8_div > 1u) ? (uint32_t(p) / x_i8_div) : uint32_t(p);
            av = *reinterpret_cast<device const uint32_t*>(x_i8 + uint64_t(x_row) * x_stride + k0 + (a_col4 << 2));
        }
    }
    *reinterpret_cast<threadgroup uint32_t*>(tg_a + a_row * 32u + (a_col4 << 2)) = av;
}

static inline void hix2_v7_moe_stage_b_32x32(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid_rt,
    uint32_t r0,
    uint32_t n_rt,
    uint32_t kt0,
    uint32_t wave,
    uint32_t lane,
    threadgroup int8_t* tg_b) {
    const uint32_t rt_local = wave >> 1;
    const uint32_t kt_local = wave & 1u;
    const uint32_t rt = (r0 >> 4) + rt_local;
    const uint32_t kt = kt0 + kt_local;
    uint32_t q03 = 0u, q47 = 0u;
    if (rt < n_rt) {
        hix2_v7_decode_tile_pair_for_lane(desc, codes, is_soa, kt, rt, n_rt, lane, cid_rt, q03, q47);
    }
    const uint32_t b_row = (rt_local << 4) + (lane >> 1);
    const uint32_t b_col = (kt_local << 4) + ((lane & 1u) << 3);
    *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * 32u + b_col + 0u) = q03;
    *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * 32u + b_col + 4u) = q47;
}

// Grid: (r_total / 32, max_tiles, 1), Threadgroup: (128, 1, 1)
// Supports all GPU-direct HI2v7 codecs with blk_k == 0, rot_out == 1, plus OutlierStrip.
kernel void hix2_qwen4_hi2v7_moe_gemm_nax_w13(
    constant Hix2Qwen4Hi2V7MoeSortedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t tile_idx = tg_id.y;
    const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
    if (tile_idx >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo info = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tile_idx];
    const uint32_t eid = uint32_t(info.eid);
    const uint32_t start = uint32_t(info.start);
    const uint32_t count = min(uint32_t(info.count), 16u);
    if (eid >= args.expert_mod || count == 0u) return;

    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t r0 = tg_id.x * 32u;
    if (r0 >= r_total) return;

    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    threadgroup int32_t s_pid[16];

    if (tid < 16u) {
        s_pid[tid] = (tid < count)
            ? reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[start + tid]
            : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_rt = r_total >> 4;
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const bool x_dedup = ((args.flags & HIX2_HI2V7_X_DEDUP_BIT) != 0u);
    const uint32_t x_i8_div = (x_dedup && args.x_src_div > 1u) ? args.x_src_div : 1u;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const uint32_t blk_k = desc->blk_k;
    const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = k_cols >> 5;

    float acc_e[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#if HIX2_METAL_HAS_NAX
    using GemmI8 = hix2_metal::KirMetalNaxGemmI8<16, 32, 32, 4, 1>;
    GemmI8::op_type op;
    auto cT = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    if (has_exp) {
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            hix2_v7_moe_stage_a_16x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid, x_i8_div);
            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0, n_rt, ch << 1, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GemmI8::zero_coop_tensor(cT);
            GemmI8::run_tg(op, tg_a, tg_b, cT);
            GemmI8::store_tg(cT, tg_c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t gr = r0 + (out_idx & 31u);
                const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                acc_e[i] += float(tg_c[out_idx]) * p2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        GemmI8::zero_coop_tensor(cT);
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            hix2_v7_moe_stage_a_16x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid, x_i8_div);
            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0, n_rt, ch << 1, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GemmI8::run_tg(op, tg_a, tg_b, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        GemmI8::store_tg(cT, tg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    int32_t acc_fb[4] = { 0, 0, 0, 0 };
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        hix2_v7_moe_stage_a_16x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid, x_i8_div);
        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0, n_rt, ch << 1, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t out_idx = tid + i * 128u;
            const uint32_t lm = out_idx >> 5;
            const uint32_t ln = out_idx & 31u;
            threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + lm * 32u);
            threadgroup const uint32_t* b_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b + ln * 32u);
            int32_t s = has_exp ? 0 : acc_fb[i];
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) s = hix2_metal::kir_metal_dot_i8x4(b_w[kk], a_w[kk], s);
            if (has_exp) {
                const uint32_t gr = r0 + ln;
                const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                acc_e[i] += float(s) * p2;
            } else {
                acc_fb[i] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!has_exp) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) tg_c[tid + i * 128u] = acc_fb[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t out_idx = tid + i * 128u;
        const uint32_t lm = out_idx >> 5;
        const uint32_t ln = out_idx & 31u;
        if (lm < count) {
            const int32_t p = s_pid[lm];
            const uint32_t gr = r0 + ln;
            if (p >= 0 && gr < r_total) {
                const uint32_t pid = uint32_t(p);
                const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
                const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
                const float raw_dot = has_exp ? acc_e[i] : float(tg_c[out_idx]);
                float val = raw_dot * x_sc[x_i8_row] * rscale;
                val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, gr, x_raw_stride, x_raw_f32);
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + gr, val, out_f32);
            }
        }
    }
}

// Grid: (r_total / 128, max_tiles, 1), Threadgroup: (128, 1, 1)
// Computes 16x128 tile as 4 x (16x32) NAX sub-tiles sharing tg_a[16,32], then fuses
// in-register FWHT-128 unrotation + OUTER_SVH post_unrot_scale (zero global f32 round-trip).
kernel void hix2_qwen4_hi2v7_moe_gemm_nax_w2_unrot128(
    constant Hix2Qwen4Hi2V7MoeSortedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t tile_idx = tg_id.y;
    const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
    if (tile_idx >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo info = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tile_idx];
    const uint32_t eid = uint32_t(info.eid);
    const uint32_t start = uint32_t(info.start);
    const uint32_t count = min(uint32_t(info.count), 16u);
    if (eid >= args.expert_mod || count == 0u) return;

    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t col0 = tg_id.x * 128u;
    if (col0 >= r_total) return;

    threadgroup int8_t tg_a[16 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[16 * 32];
    threadgroup float tg_u[16 * 128]; // 8 KiB, total ~11.6 KiB
    threadgroup int32_t s_pid[16];

    if (tid < 16u) {
        s_pid[tid] = (tid < count)
            ? reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[start + tid]
            : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_rt = r_total >> 4;
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const uint32_t blk_k = desc->blk_k;
    const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = k_cols >> 5;

#if HIX2_METAL_HAS_NAX
    using GemmI8 = hix2_metal::KirMetalNaxGemmI8<16, 32, 32, 4, 1>;
    GemmI8::op_type op;
    if (has_exp) {
        auto cT = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        float acc_e[4][4];
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) acc_e[sub][i] = 0.0f;
        }
        // Single pass over K: stage tg_a[16,32] ONCE and reuse across all 4 x (16x32) sub-tiles
        // (eliminates 4x redundant DRAM activation staging vs sub-outer loop).
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            hix2_v7_moe_stage_a_16x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid);
            const uint32_t kt0 = ch << 1;
            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + sub * 32u, n_rt, kt0, wave, lane, tg_b);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                GemmI8::zero_coop_tensor(cT);
                GemmI8::run_tg(op, tg_a, tg_b, cT);
                GemmI8::store_tg(cT, tg_c);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t out_idx = tid + i * 128u;
                    const uint32_t gr = col0 + sub * 32u + (out_idx & 31u);
                    const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, kt0) : 1.0f;
                    acc_e[sub][i] += float(tg_c[out_idx]) * p2;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                float val = 0.0f;
                if (lm < count && s_pid[lm] >= 0) {
                    const uint32_t pid = uint32_t(s_pid[lm]);
                    const uint32_t c = col0 + sub * 32u + ln;
                    val = acc_e[sub][i] * x_sc[pid];
                    if (!outer_svh || desc->rot_out != 128u) {
                        val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                    }
                }
                tg_u[lm * 128u + sub * 32u + ln] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        auto cT0 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        auto cT1 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        auto cT2 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        auto cT3 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        GemmI8::zero_coop_tensor(cT0);
        GemmI8::zero_coop_tensor(cT1);
        GemmI8::zero_coop_tensor(cT2);
        GemmI8::zero_coop_tensor(cT3);

        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            hix2_v7_moe_stage_a_16x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid);
            const uint32_t kt0 = ch << 1;

            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 0u, n_rt, kt0, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GemmI8::run_tg(op, tg_a, tg_b, cT0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 32u, n_rt, kt0, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GemmI8::run_tg(op, tg_a, tg_b, cT1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 64u, n_rt, kt0, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GemmI8::run_tg(op, tg_a, tg_b, cT2);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 96u, n_rt, kt0, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            GemmI8::run_tg(op, tg_a, tg_b, cT3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            if (sub == 0u) GemmI8::store_tg(cT0, tg_c);
            else if (sub == 1u) GemmI8::store_tg(cT1, tg_c);
            else if (sub == 2u) GemmI8::store_tg(cT2, tg_c);
            else GemmI8::store_tg(cT3, tg_c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                float val = 0.0f;
                if (lm < count && s_pid[lm] >= 0) {
                    const uint32_t pid = uint32_t(s_pid[lm]);
                    const uint32_t c = col0 + sub * 32u + ln;
                    val = float(tg_c[out_idx]) * x_sc[pid];
                    if (!outer_svh || desc->rot_out != 128u) {
                        val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                    }
                }
                tg_u[lm * 128u + sub * 32u + ln] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    for (uint32_t sub = 0u; sub < 4u; ++sub) {
        int32_t acc_fb[4] = { 0, 0, 0, 0 };
        float acc_e[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            hix2_v7_moe_stage_a_16x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid);
            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + sub * 32u, n_rt, ch << 1, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + lm * 32u);
                threadgroup const uint32_t* b_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b + ln * 32u);
                int32_t s = has_exp ? 0 : acc_fb[i];
                #pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) s = hix2_metal::kir_metal_dot_i8x4(b_w[kk], a_w[kk], s);
                if (has_exp) {
                    const uint32_t gr = col0 + sub * 32u + ln;
                    const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                    acc_e[i] += float(s) * p2;
                } else {
                    acc_fb[i] = s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t out_idx = tid + i * 128u;
            const uint32_t lm = out_idx >> 5;
            const uint32_t ln = out_idx & 31u;
            float val = 0.0f;
            if (lm < count && s_pid[lm] >= 0) {
                const uint32_t pid = uint32_t(s_pid[lm]);
                const uint32_t c = col0 + sub * 32u + ln;
                val = (has_exp ? acc_e[i] : float(acc_fb[i])) * x_sc[pid];
                if (!outer_svh || desc->rot_out != 128u) {
                    val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                }
            }
            tg_u[lm * 128u + sub * 32u + ln] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    if (desc->rot_out != 128u) {
        for (uint32_t lm = wave; lm < count; lm += 4u) {
            const int32_t p = s_pid[lm];
            if (p < 0) continue;
            const uint32_t pid = uint32_t(p);
            const uint32_t i0 = lane * 4u;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t c = col0 + i0 + q;
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, tg_u[lm * 128u + i0 + q], out_f32);
            }
        }
        return;
    }

    device const float* post_sc = reinterpret_cast<device const float*>(entry->post_unrot_scale_va);
    for (uint32_t lm = wave; lm < count; lm += 4u) {
        const int32_t p = s_pid[lm];
        if (p < 0) continue;
        const uint32_t pid = uint32_t(p);
        const uint32_t i0 = lane * 4u;
        float f0 = tg_u[lm * 128u + i0 + 0u];
        float f1 = tg_u[lm * 128u + i0 + 1u];
        float f2 = tg_u[lm * 128u + i0 + 2u];
        float f3 = tg_u[lm * 128u + i0 + 3u];
        hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
        const float fv[4] = { f0, f1, f2, f3 };
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t c = col0 + i0 + q;
            float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
            if (outer_svh) {
                if (post_sc != nullptr) {
                    mult *= post_sc[c];
                } else {
                    mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                }
            }
            const hix2_metal::KirMetalScale post_epi{ mult };
            hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, post_epi.apply(fv[q], int(pid), int(c)), out_f32);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. BM=64 Sorted NAX MoE Prefill GEMMs (Wave 3 — M5U)
//    Reduces expert-weight reads & HI2v7 decodes by ~3.1x at M=1536 (n_exp=256)
//    by pairing with `hix2_qwen4_moe_sort_tiles_1cta` (tile_bm = 64).
// ---------------------------------------------------------------------------
static inline void hix2_v7_moe_stage_a_64x32(
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t k0,
    uint32_t tid,
    uint32_t x_i8_div = 1u) {
    #pragma unroll
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t idx = tid + step * 128u;
        const uint32_t a_row = idx >> 3;
        const uint32_t a_col4 = idx & 7u;
        uint32_t av = 0u;
        if (a_row < count) {
            const int32_t p = s_pid[a_row];
            if (p >= 0) {
                const uint32_t x_row = (x_i8_div > 1u) ? (uint32_t(p) / x_i8_div) : uint32_t(p);
                av = *reinterpret_cast<device const uint32_t*>(x_i8 + uint64_t(x_row) * x_stride + k0 + (a_col4 << 2));
            }
        }
        *reinterpret_cast<threadgroup uint32_t*>(tg_a + a_row * 32u + (a_col4 << 2)) = av;
    }
}

// Generalized BK-tiled stage helpers for Metal 4 NAX MoE BM=64 fast paths (BK in {64, 128}).
template <uint32_t BK, uint32_t CTA_THREADS = 128u>
static inline void hix2_v7_moe_stage_a_64xBK(
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t k0,
    uint32_t tid,
    uint32_t x_i8_div = 1u) {
    hix2_metal::kir_metal_moe_stage_a_u4<64u, BK, CTA_THREADS>(
        x_i8, tg_a, s_pid, count, x_stride, k0, tid, x_i8_div);
}

template <uint32_t CID>
static inline void hix2_v7_decode_p3sum_pair_tg(
    device const uint32_t* codes,
    bool is_soa,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    threadgroup const uint8_t* tg_lut,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    device const uint32_t* wptr = !is_soa ? (codes + (uint64_t(kt) * n_rt + rt) * n_words) : nullptr;
    hix2_metal::kir_metal_hi2_decode_p3sum_pair_tg<CID>(
        lane, k0, k1, tg_lut,
        [&]() { return hix2_v7_load_word(codes, is_soa, n_words, kt, rt, n_rt, lane); },
        [](uint32_t v, uint32_t s) { return hix2_v6_shfl_u32(v, s); },
        [](uint32_t a, uint32_t b) { return hix2_v6_umul24(a, b); },
        [](uint32_t a, uint32_t b, uint32_t s) { return hix2_metal_alignbit(a, b, s); },
        [](uint32_t w, uint32_t ln, thread uint32_t& x0, thread uint32_t& x1) { hix2_v6_extract_ksc9_pair(w, ln, x0, x1); },
        [](uint32_t w, uint32_t ln, thread uint32_t& x0, thread uint32_t& x1) { hix2_v6_extract_ksc7_pair(w, ln, x0, x1); },
        q03, q47, wptr);
}

template <uint32_t BN, uint32_t BK, uint32_t NUM_WAVES = 4u, uint32_t CID = 0xFFu>
static inline void hix2_v7_moe_stage_b_BNxBK(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid_rt,
    uint32_t r0,
    uint32_t n_rt,
    uint32_t kt0,
    uint32_t wave,
    uint32_t lane,
    threadgroup int8_t* tg_b,
    threadgroup const uint8_t* tg_lut = nullptr) {
    constexpr uint32_t RT_N = BN / 16u;
    constexpr uint32_t KT_N = BK / 16u;
    constexpr uint32_t TOT_TILES = RT_N * KT_N;
    const uint32_t cid_eff = (CID == 0xFFu) ? cid_rt : CID;
    if constexpr (CID == 2u || CID == 5u || CID == 6u) {
        if (!is_soa) {
            constexpr uint32_t NW = (CID == 2u) ? 20u : (CID == 5u) ? 22u : 24u;
            const uint32_t h = lane & 1u;
            const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
            const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
            const uint32_t fsh = (lane & 3u) * 2u;
            const uint32_t r8 = lane >> 1;
            const uint32_t prev8 = (r8 == 0u) ? 15u : (r8 - 1u);
            int s10 = static_cast<int>(2u * lane + 1u) * 10 - 24;
            if (s10 < 0) s10 += 640;
            const uint32_t wi0_10 = static_cast<uint32_t>(s10 >> 5);
            const uint32_t sb0_10 = static_cast<uint32_t>(s10 & 31);
            const uint32_t wi1_10 = (wi0_10 + 1u < 20u) ? (wi0_10 + 1u) : 0u;
            const uint32_t sh0_10 = 40u - sb0_10;
            const uint32_t sh1_10 = sh0_10 - 10u;
            int s7 = static_cast<int>(2u * lane + 1u) * 7 - 24;
            if (s7 < 0) s7 += 448;
            const uint32_t wi0_7 = static_cast<uint32_t>(s7 >> 5);
            const uint32_t sb0_7 = static_cast<uint32_t>(s7 & 31);
            const uint32_t wi1_7 = (wi0_7 + 1u < 14u) ? (wi0_7 + 1u) : 0u;
            const uint32_t sh7 = 33u - sb0_7;
            for (uint32_t ti = wave; ti < TOT_TILES; ti += NUM_WAVES) {
                const uint32_t rtl = ti / KT_N;
                const uint32_t ktl = ti % KT_N;
                const uint32_t rt = (r0 >> 4) + rtl;
                const uint32_t kt = kt0 + ktl;
                uint32_t q03 = 0u, q47 = 0u;
                if (rt < n_rt) {
                    device const uint32_t* wp = codes + (uint64_t(kt) * n_rt + rt) * NW;
                    if constexpr (CID == 2u) {
                        uint32_t x0 = 0u, x1 = 0u;
                        hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wp, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
                        q03 = hix2_v6_decode_tri_f0_k(x0, k0);
                        q47 = hix2_v6_decode_tri_f0_k(x1, k1);
                    } else if constexpr (CID == 5u) {
                        const uint64_t p = uint64_t(wp[wi1_7]) | (uint64_t(wp[wi0_7]) << 32);
                        const uint32_t w31 = static_cast<uint32_t>(p >> sh7);
                        const uint32_t fs = wp[14u + (lane >> 2)] >> fsh;
                        q03 = hix2_v6_decode_tri_f1_k((w31 >> 7) & 0xFFFFFFu, fs & 0x01010101u, k0, 4u);
                        q47 = hix2_v6_decode_tri_f1_k(w31 & 0xFFFFFFu, (fs >> 1) & 0x01010101u, k1, 4u);
                    } else {
                        uint32_t x0 = 0u, x1 = 0u;
                        hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wp, r8, prev8, h, x0, x1);
                        const uint32_t fs = wp[16u + (lane >> 2)] >> fsh;
                        q03 = hix2_v6_decode_tri_f1_k(x0, fs & 0x01010101u, k0, 3u);
                        q47 = hix2_v6_decode_tri_f1_k(x1, (fs >> 1) & 0x01010101u, k1, 3u);
                    }
                }
                const uint32_t b_row = (rtl << 4) + (lane >> 1);
                const uint32_t b_col = (ktl << 4) + (h << 3);
                *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * BK + b_col + 0u) = q03;
                *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * BK + b_col + 4u) = q47;
            }
            return;
        }
    }
    for (uint32_t ti = wave; ti < TOT_TILES; ti += NUM_WAVES) {
        const uint32_t rtl = ti / KT_N;
        const uint32_t ktl = ti % KT_N;
        const uint32_t rt = (r0 >> 4) + rtl;
        const uint32_t kt = kt0 + ktl;
        uint32_t q03 = 0u, q47 = 0u;
        if (rt < n_rt) {
            if constexpr (CID == 17u || CID == 18u || CID == 38u) {
                if (tg_lut != nullptr) {
                    hix2_v7_decode_p3sum_pair_tg<CID>(codes, is_soa, desc->n_words, kt, rt, n_rt, lane, tg_lut, q03, q47);
                } else {
                    hix2_v7_decode_tile_pair_for_lane(desc, codes, is_soa, kt, rt, n_rt, lane, cid_eff, q03, q47);
                }
            } else {
                hix2_v7_decode_tile_pair_for_lane(desc, codes, is_soa, kt, rt, n_rt, lane, cid_eff, q03, q47);
            }
        }
        const uint32_t b_row = (rtl << 4) + (lane >> 1);
        const uint32_t b_col = (ktl << 4) + ((lane & 1u) << 3);
        *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * BK + b_col + 0u) = q03;
        *reinterpret_cast<threadgroup uint32_t*>(tg_b + b_row * BK + b_col + 4u) = q47;
    }
}

#if HIX2_METAL_HAS_NAX
template <uint32_t CID>
static inline void hix2_v7_moe_w13_bk128_loop(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid_rt,
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t x_i8_div,
    uint32_t r0,
    uint32_t n_rt,
    uint32_t k_cols,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    thread hix2_metal::KirMetalNaxGemmI8<64, 64, 128, 4, 1>::op_type& op128,
    thread decltype(op128.template get_destination_cooperative_tensor<
        hix2_metal::KirMetalNaxGemmI8<64, 64, 128, 4, 1>::tg_tensor_a,
        hix2_metal::KirMetalNaxGemmI8<64, 64, 128, 4, 1>::tg_tensor_b,
        int32_t>())& cT) {
    using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, 64, 128, 4, 1>;
    const uint32_t n_ch128 = k_cols >> 7;
    for (uint32_t ch = 0u; ch < n_ch128; ++ch) {
        hix2_v7_moe_stage_a_64xBK<128u, 128u>(x_i8, tg_a, s_pid, count, x_stride, ch << 7, tid, x_i8_div);
        hix2_v7_moe_stage_b_BNxBK<64u, 128u, 4u, CID>(desc, codes, is_soa, cid_rt, r0, n_rt, ch << 3, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Gemm128::run_tg(op128, tg_a, tg_b, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint32_t CID>
static inline void hix2_v7_moe_w2_bk128_loop(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid_rt,
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t col0,
    uint32_t n_rt,
    uint32_t k_cols,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    thread hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>::op_type& op128,
    thread decltype(op128.template get_destination_cooperative_tensor<
        hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>::tg_tensor_a,
        hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>::tg_tensor_b,
        int32_t>())& cT,
    threadgroup const uint8_t* tg_lut = nullptr) {
    using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>;
    const uint32_t n_ch128 = k_cols >> 7;
    for (uint32_t ch = 0u; ch < n_ch128; ++ch) {
        hix2_v7_moe_stage_a_64xBK<128u, 256u>(x_i8, tg_a, s_pid, count, x_stride, ch << 7, tid);
        hix2_v7_moe_stage_b_BNxBK<128u, 128u, 8u, CID>(desc, codes, is_soa, cid_rt, col0, n_rt, ch << 3, wave, lane, tg_b, tg_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Gemm128::run_tg(op128, tg_a, tg_b, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

#if HIX2_METAL_HAS_NAX
template <uint32_t CID>
static inline void hix2_v7_moe_w13_bn128_bk128_loop(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid_rt,
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    threadgroup int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t x_i8_div,
    uint32_t r0,
    uint32_t n_rt,
    uint32_t k_cols,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    thread hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>::op_type& op128,
    thread decltype(op128.template get_destination_cooperative_tensor<
        hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>::tg_tensor_a,
        hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>::tg_tensor_b,
        int32_t>())& cT,
    threadgroup const uint8_t* tg_lut = nullptr) {
    using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>;
    const uint32_t n_ch128 = k_cols >> 7;
    for (uint32_t ch = 0u; ch < n_ch128; ++ch) {
        hix2_v7_moe_stage_a_64xBK<128u, 256u>(x_i8, tg_a, s_pid, count, x_stride, ch << 7, tid, x_i8_div);
        hix2_v7_moe_stage_b_BNxBK<128u, 128u, 8u, CID>(desc, codes, is_soa, cid_rt, r0, n_rt, ch << 3, wave, lane, tg_b, tg_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Gemm128::run_tg(op128, tg_a, tg_b, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid: (r_total / 128, max_tiles, 1), Threadgroup: (256, 1, 1)
// Metal 4 NAX 64x128x128 w13 MoE prefill kernel: halves A-tile gathers vs 64x64x128 (+2.5%..+4.8%, bit_diffs=0 on M5U).
kernel void hix2_qwen4_hi2v7_moe_gemm_nax_w13_bm64_bn128(
    constant Hix2Qwen4Hi2V7MoeSortedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t tile_idx = tg_id.y;
    const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
    if (tile_idx >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo info = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tile_idx];
    const uint32_t eid = uint32_t(info.eid);
    const uint32_t start = uint32_t(info.start);
    const uint32_t count = min(uint32_t(info.count), 64u);
    if (eid >= args.expert_mod || count == 0u) return;

    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t r0 = tg_id.x * 128u;
    if (r0 >= r_total || (k_cols & 127u) != 0u) return;

    threadgroup int8_t tg_a[64 * 128];
    threadgroup int8_t tg_b[128 * 128];
    threadgroup uint8_t tg_lut[128];
    threadgroup int32_t s_pid[64];
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    if (tid < 64u) {
        s_pid[tid] = (tid < count)
            ? reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[start + tid]
            : -1;
    }
    if (tid < 128u && (cid_rt == 17u || cid_rt == 18u || cid_rt == 38u)) {
        tg_lut[tid] = (cid_rt == 18u) ? kHix2V6Cid18Sum128[tid] : kHix2V6P3Sum128[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_rt = r_total >> 4;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const bool x_dedup = ((args.flags & HIX2_HI2V7_X_DEDUP_BIT) != 0u);
    const uint32_t x_i8_div = (x_dedup && args.x_src_div > 1u) ? args.x_src_div : 1u;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>;
    Gemm128::op_type op128;
    auto cT = op128.get_destination_cooperative_tensor<Gemm128::tg_tensor_a, Gemm128::tg_tensor_b, int32_t>();
    Gemm128::zero_coop_tensor(cT);
    switch (cid_rt) {
        case 9u:  hix2_v7_moe_w13_bn128_bk128_loop<9u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 10u: hix2_v7_moe_w13_bn128_bk128_loop<10u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 17u: hix2_v7_moe_w13_bn128_bk128_loop<17u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT, tg_lut); break;
        case 18u: hix2_v7_moe_w13_bn128_bk128_loop<18u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT, tg_lut); break;
        case 38u: hix2_v7_moe_w13_bn128_bk128_loop<38u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT, tg_lut); break;
        default:  hix2_v7_moe_w13_bn128_bk128_loop<0xFFu>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
    }
    constexpr uint32_t CAP = (64u * 128u) / 256u;
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        auto coord = cT.get_multidimensional_index(i);
        const uint32_t lm = uint32_t(coord[1]);
        const uint32_t ln = uint32_t(coord[0]);
        if (lm < count) {
            const int32_t p = s_pid[lm];
            const uint32_t gr = r0 + ln;
            if (p >= 0 && gr < r_total) {
                const uint32_t pid = uint32_t(p);
                const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
                const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
                float val = float(cT[i]) * x_sc[x_i8_row] * rscale;
                val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, gr, x_raw_stride, x_raw_f32);
                hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + gr, val, out_f32);
            }
        }
    }
}
#endif

// Grid: (r_total / 64, max_tiles, 1), Threadgroup: (128, 1, 1)
// Metal 4 NAX: uses 64x64x128 direct coop-tensor epilogue when !has_exp && k_cols % 128 == 0
// (256 -> 32 barriers/tile, 1.40x faster on M5U, bit-exact); falls back to 64x32x32 otherwise.
kernel void hix2_qwen4_hi2v7_moe_gemm_nax_w13_bm64(
    constant Hix2Qwen4Hi2V7MoeSortedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t tile_idx = tg_id.y;
    const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
    if (tile_idx >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo info = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tile_idx];
    const uint32_t eid = uint32_t(info.eid);
    const uint32_t start = uint32_t(info.start);
    const uint32_t count = min(uint32_t(info.count), 64u);
    if (eid >= args.expert_mod || count == 0u) return;

    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t r0 = tg_id.x * 64u;
    if (r0 >= r_total) return;

#if HIX2_METAL_HAS_NAX
    threadgroup union {
        struct {
            int8_t A[64 * 128];
            int8_t B[64 * 128];
        } bk128;
        struct {
            int8_t A[64 * 32];
            int8_t B[32 * 32];
            int32_t C[64 * 32];
        } bk32;
    } s_mem;
    threadgroup int8_t* tg_a = s_mem.bk32.A;
    threadgroup int8_t* tg_b = s_mem.bk32.B;
    threadgroup int32_t* tg_c = s_mem.bk32.C;
#else
    threadgroup int8_t tg_a[64 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[64 * 32];
#endif
    threadgroup uint8_t tg_lut[128];
    threadgroup int32_t s_pid[64];
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);

    if (tid < 64u) {
        s_pid[tid] = (tid < count)
            ? reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[start + tid]
            : -1;
    }
    if (tid < 128u && (cid_rt == 17u || cid_rt == 18u || cid_rt == 38u)) {
        tg_lut[tid] = (cid_rt == 18u) ? kHix2V6Cid18Sum128[tid] : kHix2V6P3Sum128[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_rt = r_total >> 4;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const bool x_dedup = ((args.flags & HIX2_HI2V7_X_DEDUP_BIT) != 0u);
    const uint32_t x_i8_div = (x_dedup && args.x_src_div > 1u) ? args.x_src_div : 1u;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const uint32_t blk_k = desc->blk_k;
    const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = k_cols >> 5;

#if HIX2_METAL_HAS_NAX
    if (!has_exp && ((k_cols & 127u) == 0u)) {
        using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, 64, 128, 4, 1>;
        Gemm128::op_type op128;
        auto cT = op128.get_destination_cooperative_tensor<Gemm128::tg_tensor_a, Gemm128::tg_tensor_b, int32_t>();
        Gemm128::zero_coop_tensor(cT);
        switch (cid_rt) {
            case 9u:  hix2_v7_moe_w13_bk128_loop<9u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            case 10u: hix2_v7_moe_w13_bk128_loop<10u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            case 17u: hix2_v7_moe_w13_bk128_loop<17u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            case 18u: hix2_v7_moe_w13_bk128_loop<18u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            case 38u: hix2_v7_moe_w13_bk128_loop<38u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            default:  hix2_v7_moe_w13_bk128_loop<0xFFu>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, x_i8_div, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        }
        constexpr uint32_t CAP = (64u * 64u) / 128u;
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            auto coord = cT.get_multidimensional_index(i);
            const uint32_t lm = uint32_t(coord[1]);
            const uint32_t ln = uint32_t(coord[0]);
            if (lm < count) {
                const int32_t p = s_pid[lm];
                const uint32_t gr = r0 + ln;
                if (p >= 0 && gr < r_total) {
                    const uint32_t pid = uint32_t(p);
                    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                    const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
                    const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
                    float val = float(cT[i]) * x_sc[x_i8_row] * rscale;
                    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, gr, x_raw_stride, x_raw_f32);
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + gr, val, out_f32);
                }
            }
        }
        return;
    }
    using GemmI8 = hix2_metal::KirMetalNaxGemmI8<64, 32, 32, 4, 1>;
    GemmI8::op_type op;
    if (has_exp) {
        auto cT = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            float acc_e[16];
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) acc_e[i] = 0.0f;
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                hix2_v7_moe_stage_a_64x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid, x_i8_div);
                hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0 + sub * 32u, n_rt, ch << 1, wave, lane, tg_b);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                GemmI8::zero_coop_tensor(cT);
                GemmI8::run_tg(op, tg_a, tg_b, cT);
                GemmI8::store_tg(cT, tg_c);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t out_idx = tid + i * 128u;
                    const uint32_t gr = r0 + sub * 32u + (out_idx & 31u);
                    const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                    acc_e[i] += float(tg_c[out_idx]) * p2;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                if (lm < count) {
                    const int32_t p = s_pid[lm];
                    const uint32_t gr = r0 + sub * 32u + ln;
                    if (p >= 0 && gr < r_total) {
                        const uint32_t pid = uint32_t(p);
                        const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                        const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
                        const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
                        float val = acc_e[i] * x_sc[x_i8_row] * rscale;
                        val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, gr, x_raw_stride, x_raw_f32);
                        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + gr, val, out_f32);
                    }
                }
            }
        }
        return;
    }

    auto cT0 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    auto cT1 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    GemmI8::zero_coop_tensor(cT0);
    GemmI8::zero_coop_tensor(cT1);
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        hix2_v7_moe_stage_a_64x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid, x_i8_div);
        const uint32_t kt0 = ch << 1;
        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0, n_rt, kt0, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0 + 32u, n_rt, kt0, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        if (sub == 0u) GemmI8::store_tg(cT0, tg_c);
        else GemmI8::store_tg(cT1, tg_c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t out_idx = tid; out_idx < 64u * 32u; out_idx += 128u) {
            const uint32_t lm = out_idx >> 5;
            const uint32_t ln = out_idx & 31u;
            if (lm < count) {
                const int32_t p = s_pid[lm];
                const uint32_t gr = r0 + sub * 32u + ln;
                if (p >= 0 && gr < r_total) {
                    const uint32_t pid = uint32_t(p);
                    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                    const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
                    const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
                    float val = float(tg_c[out_idx]) * x_sc[x_i8_row] * rscale;
                    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, gr, x_raw_stride, x_raw_f32);
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + gr, val, out_f32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        int32_t acc_fb[16];
        float acc_e[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) { acc_fb[i] = 0; acc_e[i] = 0.0f; }
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            hix2_v7_moe_stage_a_64x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid, x_i8_div);
            hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, r0 + sub * 32u, n_rt, ch << 1, wave, lane, tg_b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + lm * 32u);
                threadgroup const uint32_t* b_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b + ln * 32u);
                int32_t s = has_exp ? 0 : acc_fb[i];
                #pragma unroll
                for (uint32_t kk = 0u; kk < 8u; ++kk) s = hix2_metal::kir_metal_dot_i8x4(b_w[kk], a_w[kk], s);
                if (has_exp) {
                    const uint32_t gr = r0 + sub * 32u + ln;
                    const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                    acc_e[i] += float(s) * p2;
                } else {
                    acc_fb[i] = s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t out_idx = tid + i * 128u;
            const uint32_t lm = out_idx >> 5;
            const uint32_t ln = out_idx & 31u;
            if (lm < count) {
                const int32_t p = s_pid[lm];
                const uint32_t gr = r0 + sub * 32u + ln;
                if (p >= 0 && gr < r_total) {
                    const uint32_t pid = uint32_t(p);
                    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                    const uint32_t x_i8_row = x_dedup ? x_raw_row : pid;
                    const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
                    float val = (has_exp ? acc_e[i] : float(acc_fb[i])) * x_sc[x_i8_row] * rscale;
                    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, gr, x_raw_stride, x_raw_f32);
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + gr, val, out_f32);
                }
            }
        }
    }
#endif
}

// Grid: (r_total / 128, max_tiles, 1), Threadgroup: (128, 1, 1)
// Computes 64x128 tile as 4 x (64x32) NAX sub-tiles sharing tg_a[64,32], then runs
// fused in-register FWHT-128 unrotation in 4 x 16-row slices sharing tg_u[16,128] (19.25 KiB TG mem).
kernel void hix2_qwen4_hi2v7_moe_gemm_nax_w2_unrot128_bm64(
    constant Hix2Qwen4Hi2V7MoeSortedArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t tile_idx = tg_id.y;
    const uint32_t n_ctas = reinterpret_cast<device const uint32_t*>(args.num_ctas_va)[0];
    if (tile_idx >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo info = reinterpret_cast<device const Hix2MoeCtaInfo*>(args.cta_info_va)[tile_idx];
    const uint32_t eid = uint32_t(info.eid);
    const uint32_t start = uint32_t(info.start);
    const uint32_t count = min(uint32_t(info.count), 64u);
    if (eid >= args.expert_mod || count == 0u) return;

    device const Hix2Hi2V7MoeExpertEntry* entry =
        &reinterpret_cast<device const Hix2Hi2V7MoeExpertEntry*>(args.expert_tbl_va)[eid];
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(entry->desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t col0 = tg_id.x * 128u;
    if (col0 >= r_total) return;

#if HIX2_METAL_HAS_NAX
    threadgroup union {
        struct {
            int8_t A[64 * 128];
            int8_t B[128 * 128];
        } bk128;
        float u[16 * 128];
        struct {
            int8_t A[64 * 32];
            int8_t B[32 * 32];
            int32_t C[64 * 32];
        } bk32;
    } s_mem;
    threadgroup int8_t* tg_a = s_mem.bk32.A;
    threadgroup int8_t* tg_b = s_mem.bk32.B;
    threadgroup int32_t* tg_c = s_mem.bk32.C;
    threadgroup float* tg_u = s_mem.u;
#else
    threadgroup int8_t tg_a[64 * 32];
    threadgroup int8_t tg_b[32 * 32];
    threadgroup int32_t tg_c[64 * 32];
    threadgroup float tg_u[16 * 128];
#endif
    threadgroup uint8_t tg_lut[128];
    threadgroup int32_t s_pid[64];
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);

    if (tid < 64u) {
        s_pid[tid] = (tid < count)
            ? reinterpret_cast<device const int32_t*>(args.sorted_ids_va)[start + tid]
            : -1;
    }
    if (tid < 128u && (cid_rt == 17u || cid_rt == 18u || cid_rt == 38u)) {
        tg_lut[tid] = (cid_rt == 18u) ? kHix2V6Cid18Sum128[tid] : kHix2V6P3Sum128[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t n_rt = r_total >> 4;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const uint32_t blk_k = desc->blk_k;
    const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* post_sc = reinterpret_cast<device const float*>(entry->post_unrot_scale_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_chunks = k_cols >> 5;

#if HIX2_METAL_HAS_NAX
    if (!has_exp && ((k_cols & 127u) == 0u)) {
        // 64x128x128 (8 waves, 24 KiB TG reusing s_mem for tg_u) + hoisted CID switch (1.30x faster on M5U).
        using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, 128, 128, 8, 1>;
        Gemm128::op_type op128;
        auto cT = op128.get_destination_cooperative_tensor<Gemm128::tg_tensor_a, Gemm128::tg_tensor_b, int32_t>();
        Gemm128::zero_coop_tensor(cT);
        switch (cid_rt) {
            case 9u:  hix2_v7_moe_w2_bk128_loop<9u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, col0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            case 10u: hix2_v7_moe_w2_bk128_loop<10u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, col0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
            case 17u: hix2_v7_moe_w2_bk128_loop<17u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, col0, n_rt, k_cols, tid, wave, lane, op128, cT, tg_lut); break;
            case 18u: hix2_v7_moe_w2_bk128_loop<18u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, col0, n_rt, k_cols, tid, wave, lane, op128, cT, tg_lut); break;
            case 38u: hix2_v7_moe_w2_bk128_loop<38u>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, col0, n_rt, k_cols, tid, wave, lane, op128, cT, tg_lut); break;
            default:  hix2_v7_moe_w2_bk128_loop<0xFFu>(desc, codes, is_soa, cid_rt, x_i8, s_mem.bk128.A, s_mem.bk128.B, s_pid, count, x_stride, col0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        }
        constexpr uint32_t CAP = (64u * 128u) / 256u;
        for (uint32_t mb = 0u; mb < 64u; mb += 16u) {
            if (mb >= count) break;
            const uint32_t m_cnt = min(16u, count - mb);
            #pragma unroll
            for (uint16_t i = 0u; i < CAP; ++i) {
                auto coord = cT.get_multidimensional_index(i);
                const uint32_t lm_full = uint32_t(coord[1]);
                if (lm_full >= mb && lm_full < mb + 16u) {
                    const uint32_t lm = lm_full - mb;
                    const uint32_t ln = uint32_t(coord[0]);
                    float val = 0.0f;
                    if (lm < m_cnt && s_pid[lm_full] >= 0) {
                        const uint32_t pid = uint32_t(s_pid[lm_full]);
                        const uint32_t c = col0 + ln;
                        val = float(cT[i]) * x_sc[pid];
                        if (!outer_svh || desc->rot_out != 128u) {
                            val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                        }
                    }
                    tg_u[lm * 128u + ln] = val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t lm = wave; lm < m_cnt; lm += 8u) {
                const int32_t p = s_pid[mb + lm];
                if (p < 0) continue;
                const uint32_t pid = uint32_t(p);
                const uint32_t i0 = lane * 4u;
                if (desc->rot_out != 128u) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, tg_u[lm * 128u + i0 + q], out_f32);
                    }
                } else {
                    float f0 = tg_u[lm * 128u + i0 + 0u];
                    float f1 = tg_u[lm * 128u + i0 + 1u];
                    float f2 = tg_u[lm * 128u + i0 + 2u];
                    float f3 = tg_u[lm * 128u + i0 + 3u];
                    hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
                    const float fv[4] = { f0, f1, f2, f3 };
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
                        if (outer_svh) {
                            if (post_sc != nullptr) mult *= post_sc[c];
                            else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                        }
                        const hix2_metal::KirMetalScale post_epi{ mult };
                        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, post_epi.apply(fv[q], int(pid), int(c)), out_f32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    using GemmI8 = hix2_metal::KirMetalNaxGemmI8<64, 32, 32, 4, 1>;
    GemmI8::op_type op;
    if (has_exp) {
        auto cT = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
        for (uint32_t mb = 0u; mb < 64u; mb += 16u) {
            if (mb >= count) break;
            const uint32_t m_cnt = min(16u, count - mb);
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                float acc_e[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    hix2_v7_moe_stage_a_64x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid);
                    hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + sub * 32u, n_rt, ch << 1, wave, lane, tg_b);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    GemmI8::zero_coop_tensor(cT);
                    GemmI8::run_tg(op, tg_a, tg_b, cT);
                    GemmI8::store_tg(cT, tg_c);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t out_idx = tid + i * 128u;
                        const uint32_t gr = col0 + sub * 32u + (out_idx & 31u);
                        const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                        acc_e[i] += float(tg_c[mb * 32u + out_idx]) * p2;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t out_idx = tid + i * 128u;
                    const uint32_t lm = out_idx >> 5;
                    const uint32_t ln = out_idx & 31u;
                    float val = 0.0f;
                    if (lm < m_cnt && s_pid[mb + lm] >= 0) {
                        const uint32_t pid = uint32_t(s_pid[mb + lm]);
                        const uint32_t c = col0 + sub * 32u + ln;
                        val = acc_e[i] * x_sc[pid];
                        if (!outer_svh || desc->rot_out != 128u) {
                            val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                        }
                    }
                    tg_u[lm * 128u + sub * 32u + ln] = val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint32_t lm = wave; lm < m_cnt; lm += 4u) {
                const int32_t p = s_pid[mb + lm];
                if (p < 0) continue;
                const uint32_t pid = uint32_t(p);
                const uint32_t i0 = lane * 4u;
                if (desc->rot_out != 128u) {
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, tg_u[lm * 128u + i0 + q], out_f32);
                    }
                } else {
                    float f0 = tg_u[lm * 128u + i0 + 0u];
                    float f1 = tg_u[lm * 128u + i0 + 1u];
                    float f2 = tg_u[lm * 128u + i0 + 2u];
                    float f3 = tg_u[lm * 128u + i0 + 3u];
                    hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
                    const float fv[4] = { f0, f1, f2, f3 };
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
                        if (outer_svh) {
                            if (post_sc != nullptr) mult *= post_sc[c];
                            else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                        }
                        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, fv[q] * mult, out_f32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    auto cT0 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    auto cT1 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    auto cT2 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    auto cT3 = op.get_destination_cooperative_tensor<GemmI8::tg_tensor_a, GemmI8::tg_tensor_b, int32_t>();
    GemmI8::zero_coop_tensor(cT0);
    GemmI8::zero_coop_tensor(cT1);
    GemmI8::zero_coop_tensor(cT2);
    GemmI8::zero_coop_tensor(cT3);

    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        hix2_v7_moe_stage_a_64x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid);
        const uint32_t kt0 = ch << 1;

        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 0u, n_rt, kt0, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 32u, n_rt, kt0, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 64u, n_rt, kt0, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + 96u, n_rt, kt0, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GemmI8::run_tg(op, tg_a, tg_b, cT3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t mb = 0u; mb < 64u; mb += 16u) {
        if (mb >= count) break;
        const uint32_t m_cnt = min(16u, count - mb);
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            if (sub == 0u) GemmI8::store_tg(cT0, tg_c);
            else if (sub == 1u) GemmI8::store_tg(cT1, tg_c);
            else if (sub == 2u) GemmI8::store_tg(cT2, tg_c);
            else GemmI8::store_tg(cT3, tg_c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                float val = 0.0f;
                if (lm < m_cnt && s_pid[mb + lm] >= 0) {
                    const uint32_t pid = uint32_t(s_pid[mb + lm]);
                    const uint32_t c = col0 + sub * 32u + ln;
                    val = float(tg_c[(mb + lm) * 32u + ln]) * x_sc[pid];
                    if (!outer_svh || desc->rot_out != 128u) {
                        val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                    }
                }
                tg_u[lm * 128u + sub * 32u + ln] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint32_t lm = wave; lm < m_cnt; lm += 4u) {
            const int32_t p = s_pid[mb + lm];
            if (p < 0) continue;
            const uint32_t pid = uint32_t(p);
            const uint32_t i0 = lane * 4u;
            if (desc->rot_out != 128u) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t c = col0 + i0 + q;
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, tg_u[lm * 128u + i0 + q], out_f32);
                }
            } else {
                float f0 = tg_u[lm * 128u + i0 + 0u];
                float f1 = tg_u[lm * 128u + i0 + 1u];
                float f2 = tg_u[lm * 128u + i0 + 2u];
                float f3 = tg_u[lm * 128u + i0 + 3u];
                hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
                const float fv[4] = { f0, f1, f2, f3 };
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t c = col0 + i0 + q;
                    float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
                    if (outer_svh) {
                        if (post_sc != nullptr) mult *= post_sc[c];
                        else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                    }
                    const hix2_metal::KirMetalScale post_epi{ mult };
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, post_epi.apply(fv[q], int(pid), int(c)), out_f32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    for (uint32_t mb = 0u; mb < 64u; mb += 16u) {
        if (mb >= count) break;
        const uint32_t m_cnt = min(16u, count - mb);
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            int32_t acc_fb[4] = { 0, 0, 0, 0 };
            float acc_e[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                hix2_v7_moe_stage_a_64x32(x_i8, tg_a, s_pid, count, x_stride, ch << 5, tid);
                hix2_v7_moe_stage_b_32x32(desc, codes, is_soa, cid_rt, col0 + sub * 32u, n_rt, ch << 1, wave, lane, tg_b);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t out_idx = tid + i * 128u;
                    const uint32_t lm = out_idx >> 5;
                    const uint32_t ln = out_idx & 31u;
                    threadgroup const uint32_t* a_w = reinterpret_cast<threadgroup const uint32_t*>(tg_a + (mb + lm) * 32u);
                    threadgroup const uint32_t* b_w = reinterpret_cast<threadgroup const uint32_t*>(tg_b + ln * 32u);
                    int32_t s = has_exp ? 0 : acc_fb[i];
                    #pragma unroll
                    for (uint32_t kk = 0u; kk < 8u; ++kk) s = hix2_metal::kir_metal_dot_i8x4(b_w[kk], a_w[kk], s);
                    if (has_exp) {
                        const uint32_t gr = col0 + sub * 32u + ln;
                        const float p2 = (gr < r_total) ? hix2_v7_micro_exp_pow2_f32(exp_u4, gr, k_cols, blk_k, ch << 1) : 1.0f;
                        acc_e[i] += float(s) * p2;
                    } else {
                        acc_fb[i] = s;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t out_idx = tid + i * 128u;
                const uint32_t lm = out_idx >> 5;
                const uint32_t ln = out_idx & 31u;
                float val = 0.0f;
                if (lm < m_cnt && s_pid[mb + lm] >= 0) {
                    const uint32_t pid = uint32_t(s_pid[mb + lm]);
                    const uint32_t c = col0 + sub * 32u + ln;
                    val = (has_exp ? acc_e[i] : float(acc_fb[i])) * x_sc[pid];
                    if (!outer_svh || desc->rot_out != 128u) {
                        val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                    }
                }
                tg_u[lm * 128u + sub * 32u + ln] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint32_t lm = wave; lm < m_cnt; lm += 4u) {
            const int32_t p = s_pid[mb + lm];
            if (p < 0) continue;
            const uint32_t pid = uint32_t(p);
            const uint32_t i0 = lane * 4u;
            if (desc->rot_out != 128u) {
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t c = col0 + i0 + q;
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, tg_u[lm * 128u + i0 + q], out_f32);
                }
            } else {
                float f0 = tg_u[lm * 128u + i0 + 0u];
                float f1 = tg_u[lm * 128u + i0 + 1u];
                float f2 = tg_u[lm * 128u + i0 + 2u];
                float f3 = tg_u[lm * 128u + i0 + 3u];
                hix2_metal::kir_metal_fwht128_norm_reg(lane, f0, f1, f2, f3);
                const float fv[4] = { f0, f1, f2, f3 };
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t c = col0 + i0 + q;
                    float mult = hix2_metal::kir_metal_pw_sign_f32(c, desc->row_seed);
                    if (outer_svh) {
                        if (post_sc != nullptr) mult *= post_sc[c];
                        else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * hix2_v7_qad_scale_mult(desc, c);
                    }
                    const hix2_metal::KirMetalScale post_epi{ mult };
                    hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + c, post_epi.apply(fv[q], int(pid), int(c)), out_f32);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// ===========================================================================
// Dense HI2-v7 Metal 4 Fast Paths (Muse-Glimmer-1.5 / Inkling-2 / Qwen4 edges)
// Reuses existing tile decoders, TG LUT FMA GEMV, and KirMetalNaxGemmI8.
// ===========================================================================

// Multi-wave Split-K=8 dense GEMV for all non-plain8 HI2-v7 CIDs (AoS blk_k=0 and SoA blk_k=32/64).
// Grid: (n_rt, m_tokens, 1), Block: (256, 1, 1) (8 Wave32s cooperatively reduce k_cols for 16 rows).
kernel void hix2_v7_gemv_dense_sk8(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size [[threads_per_threadgroup]]) {
    const uint32_t rt = tg_id.x;
    const uint32_t m = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t n_rt = desc->r_total >> 4;
    if (rt >= n_rt || m >= args.m_tokens) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);

    threadgroup half s_f32_lut[256];
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool use_f32 = !is_soa && (desc->blk_k == 0u);
    if (use_f32 && (cid_rt == 17u || cid_rt == 18u || cid_rt == 38u)) {
        hix2_v7_init_f32_lut(cid_rt, tid, tg_size.x, s_f32_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    hix2_v7_gemv_dot_for_desc_sk_lut(desc, rt, x_u32, s_f32_lut, use_f32, lane, wave, 8u, r, acc, valid, apply_row_scale);

    threadgroup float s_sk[8][16];
    if (valid) s_sk[wave][r & 15u] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || !valid) return;

    float tot = 0.0f;
    const uint32_t row_in = r & 15u;
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) tot += s_sk[s][row_in];

    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    float rscale = hix2_v7_qad_scale_mult(desc, r);
    if (apply_row_scale) {
        device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
        rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
    }
    float val = tot * x_sc[m] * rscale;
    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
    hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
}

// Multi-wave Split-K=16 dense SoA GEMV with specialized CID=5/6/17 decoders, float4 FMA,
// and hoisted micro-exponent row pointer (Glimmer down_proj: 1.59x vs SK8 i8-dot, 120 dB exact).
// Grid: (n_rt, m_tokens, 1), Block: (512, 1, 1)
kernel void hix2_v7_gemv_dense_sk16_soa_fma(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t rt = tg_id.x;
    const uint32_t m = tg_id.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t n_rt = desc->r_total >> 4;
    if (rt >= n_rt || m >= args.m_tokens) return;
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const uint32_t blk_k = desc->blk_k;
    const uint32_t shift = (blk_k == 32u) ? 5u : 6u;
    const uint64_t exp_rb = uint64_t(k_cols >> (shift + 1u));
    device const uint8_t* exp_row = (blk_k != 0u && exp_u4 != nullptr && r < desc->r_total)
        ? (exp_u4 + uint64_t(r) * exp_rb)
        : nullptr;
    const uint32_t n_words = desc->n_words;
    const uint32_t k0 = khalf ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = khalf ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    const uint32_t f_src_t6 = 14u + (lane >> 2);
    const uint32_t f_src_t8 = 16u + (lane >> 2);
    const uint32_t f_src_t9 = 18u + (lane >> 2);
    const uint32_t f_sh_t6 = (lane & 3u) * 2u;

    float4 acc_f = float4(0.0f);
    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint32_t w_lo = hix2_v7_load_word(codes, true, n_words, kt, rt, n_rt, lane);
        uint32_t q03 = 0u, q47 = 0u;
        if (cid_rt == 5u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_v6_extract_ksc7_pair(w_lo, lane, x0, x1);
            const uint32_t f_sh = hix2_v6_shfl_u32(w_lo, f_src_t6) >> f_sh_t6;
            q03 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 4u);
            q47 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 4u);
        } else if (cid_rt == 6u) {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_v6_extract_ksc8_pair(w_lo, lane, x0, x1);
            const uint32_t f_sh = hix2_v6_shfl_u32(w_lo, f_src_t8) >> f_sh_t6;
            q03 = hix2_v6_decode_tri_f1_k(x0, f_sh & 0x01010101u, k0, 3u);
            q47 = hix2_v6_decode_tri_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 3u);
        } else {
            uint32_t x0 = 0u, x1 = 0u;
            hix2_v6_extract_ksc9_pair(w_lo, lane, x0, x1);
            const uint32_t f_sh = hix2_v6_shfl_u32(w_lo, f_src_t9) >> f_sh_t6;
            q03 = hix2_v6_decode_p3_f1_k(x0, f_sh & 0x01010101u, k0, 16u);
            q47 = hix2_v6_decode_p3_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 16u);
        }
        float p2 = 1.0f;
        if (exp_row != nullptr) {
            const uint32_t bi = (kt << 4) >> shift;
            const uint8_t eb = exp_row[bi >> 1];
            const uint32_t delta = ((bi & 1u) == 0u) ? (eb & 0x0Fu) : (eb >> 4);
            p2 = as_type<float>((127u - delta) << 23);
        }
        const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + (kt << 2) + (khalf << 1));
        acc_f = fma(float4(as_type<char4>(q03)) * p2, float4(as_type<char4>(xv.x)), acc_f);
        acc_f = fma(float4(as_type<char4>(q47)) * p2, float4(as_type<char4>(xv.y)), acc_f);
    }
    float acc = (acc_f.x + acc_f.y) + (acc_f.z + acc_f.w);
    acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);

    threadgroup float s_sk[16][16];
    if (khalf == 0u && r < desc->r_total) s_sk[wave][row_in] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || khalf != 0u || r >= desc->r_total) return;

    float tot = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < 16u; ++s) tot += s_sk[s][row_in];

    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    float val = tot * x_sc[m] * ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
    hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
}

#if HIX2_METAL_HAS_NAX
template <uint32_t BK, uint32_t NTHREADS = 256u>
static inline void hix2_v7_dense_stage_a_64xBK(
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    uint32_t m0,
    uint32_t m_tokens,
    uint32_t x_stride,
    uint32_t k0,
    uint32_t tid) {
    constexpr uint32_t VEC_PER_ROW = BK >> 4;
    constexpr uint32_t TOT_VEC = 64u * VEC_PER_ROW;
    for (uint32_t idx = tid; idx < TOT_VEC; idx += NTHREADS) {
        const uint32_t row = idx / VEC_PER_ROW;
        const uint32_t col4 = idx % VEC_PER_ROW;
        const uint32_t gm = m0 + row;
        uint4 v = uint4(0u);
        if (gm < m_tokens) {
            v = *reinterpret_cast<device const uint4*>(x_i8 + uint64_t(gm) * x_stride + k0 + (col4 << 4));
        }
        *reinterpret_cast<threadgroup uint4*>(tg_a + row * BK + (col4 << 4)) = v;
    }
}

template <uint32_t BN, uint32_t CID>
static inline void hix2_v7_dense_nax_bk128_loop(
    device const Hix2Hi2V7Desc* desc,
    device const uint32_t* codes,
    bool is_soa,
    uint32_t cid_rt,
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b,
    uint32_t m0,
    uint32_t m_tokens,
    uint32_t x_stride,
    uint32_t r0,
    uint32_t n_rt,
    uint32_t k_cols,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    thread typename hix2_metal::KirMetalNaxGemmI8<64, BN, 128, 8, 1>::op_type& op128,
    thread decltype(op128.template get_destination_cooperative_tensor<
        typename hix2_metal::KirMetalNaxGemmI8<64, BN, 128, 8, 1>::tg_tensor_a,
        typename hix2_metal::KirMetalNaxGemmI8<64, BN, 128, 8, 1>::tg_tensor_b,
        int32_t>())& cT) {
    using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, BN, 128, 8, 1>;
    const uint32_t n_ch128 = k_cols >> 7;
    for (uint32_t ch = 0u; ch < n_ch128; ++ch) {
        hix2_v7_dense_stage_a_64xBK<128u, 256u>(x_i8, tg_a, m0, m_tokens, x_stride, ch << 7, tid);
        hix2_v7_moe_stage_b_BNxBK<BN, 128u, 8u, CID>(desc, codes, is_soa, cid_rt, r0, n_rt, ch << 3, wave, lane, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Gemm128::run_tg(op128, tg_a, tg_b, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint32_t BN>
static inline void hix2_v7_gemm_dense_nax_BN_bk128_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint3 tg_id,
    uint tid,
    threadgroup int8_t* tg_a,
    threadgroup int8_t* tg_b) {
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t r0 = tg_id.x * BN;
    const uint32_t m0 = tg_id.y * 64u;
    if (r0 >= r_total || m0 >= args.m_tokens) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    using Gemm128 = hix2_metal::KirMetalNaxGemmI8<64, BN, 128, 8, 1>;
    typename Gemm128::op_type op128;
    auto cT = op128.template get_destination_cooperative_tensor<
        typename Gemm128::tg_tensor_a,
        typename Gemm128::tg_tensor_b,
        int32_t>();
    Gemm128::zero_coop_tensor(cT);
    switch (cid_rt) {
        case 2u:  hix2_v7_dense_nax_bk128_loop<BN, 2u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 5u:  hix2_v7_dense_nax_bk128_loop<BN, 5u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 6u:  hix2_v7_dense_nax_bk128_loop<BN, 6u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 9u:  hix2_v7_dense_nax_bk128_loop<BN, 9u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 10u: hix2_v7_dense_nax_bk128_loop<BN, 10u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 17u: hix2_v7_dense_nax_bk128_loop<BN, 17u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 18u: hix2_v7_dense_nax_bk128_loop<BN, 18u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        case 38u: hix2_v7_dense_nax_bk128_loop<BN, 38u>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
        default:  hix2_v7_dense_nax_bk128_loop<BN, 0xFFu>(desc, codes, is_soa, cid_rt, x_i8, tg_a, tg_b, m0, args.m_tokens, x_stride, r0, n_rt, k_cols, tid, wave, lane, op128, cT); break;
    }

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    constexpr uint32_t CAP = (64u * BN) / 256u;
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto coord = cT.get_multidimensional_index(i);
        const uint32_t gm = m0 + uint32_t(coord[1]);
        const uint32_t gr = r0 + uint32_t(coord[0]);
        if (gm < args.m_tokens && gr < r_total) {
            const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
            float val = float(cT[i]) * x_sc[gm] * rscale;
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, gm, gr, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(gm) * out_stride + gr, val, out_f32);
        }
    }
}

kernel void hix2_v7_gemm_dense_nax_64x64_bk128(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int8_t tg_a[64 * 128];
    threadgroup int8_t tg_b[64 * 128];
    hix2_v7_gemm_dense_nax_BN_bk128_impl<64u>(args, tg_id, tid, tg_a, tg_b);
}

// Metal 4 NAX 64x64x64 (2x batched BK=64 per outer barrier with hoisted tg_p2)
// for dense HI2-v7 with blk_k == 64 micro-exponents (Glimmer down_proj: 1.53x-1.63x, 120 dB exact).
// Grid: (ceil(r_total/64), ceil(m_tokens/64), 1), Block: (256, 1, 1).
kernel void hix2_v7_gemm_dense_nax_64x64_bk64_exp(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t r0 = tg_id.x * 64u;
    const uint32_t m0 = tg_id.y * 64u;
    if (r0 >= r_total || m0 >= args.m_tokens) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const uint32_t exp_rb = k_cols >> 7;
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    device const int8_t* x_i8 = reinterpret_cast<device const int8_t*>(args.x_i8_va);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    threadgroup int8_t tg_a[64 * 128];
    threadgroup int8_t tg_b[64 * 128];
    threadgroup float tg_p2[128];

    using Gemm64 = hix2_metal::KirMetalNaxGemmI8<64, 64, 64, 8, 1>;
    typename Gemm64::op_type op64;
    auto cT = op64.template get_destination_cooperative_tensor<
        typename Gemm64::tg_tensor_a,
        typename Gemm64::tg_tensor_b,
        int32_t>();

    constexpr uint32_t CAP = (64u * 64u) / 256u;
    float acc_e[CAP];
    uint32_t gr_in[CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        acc_e[i] = 0.0f;
        gr_in[i] = cT.is_valid_element(i) ? uint32_t(cT.get_multidimensional_index(i)[0]) : 64u;
    }

    auto stage_b_64 = [&](uint32_t kt0, threadgroup int8_t* dst) {
        switch (cid_rt) {
            case 5u:  hix2_v7_moe_stage_b_BNxBK<64u, 64u, 8u, 5u>(desc, codes, is_soa, cid_rt, r0, n_rt, kt0, wave, lane, dst); break;
            case 6u:  hix2_v7_moe_stage_b_BNxBK<64u, 64u, 8u, 6u>(desc, codes, is_soa, cid_rt, r0, n_rt, kt0, wave, lane, dst); break;
            case 17u: hix2_v7_moe_stage_b_BNxBK<64u, 64u, 8u, 17u>(desc, codes, is_soa, cid_rt, r0, n_rt, kt0, wave, lane, dst); break;
            default:  hix2_v7_moe_stage_b_BNxBK<64u, 64u, 8u, 0xFFu>(desc, codes, is_soa, cid_rt, r0, n_rt, kt0, wave, lane, dst); break;
        }
    };

    const uint32_t n_ch128 = k_cols >> 7;
    for (uint32_t ch = 0u; ch < n_ch128; ++ch) {
        if (tid < 64u) {
            const uint32_t gr = r0 + tid;
            const uint8_t eb = (gr < r_total) ? exp_u4[uint64_t(gr) * exp_rb + ch] : 0u;
            tg_p2[tid] = as_type<float>((127u - (eb & 0x0Fu)) << 23);
            tg_p2[64u + tid] = as_type<float>((127u - (eb >> 4)) << 23);
        }
        hix2_v7_dense_stage_a_64xBK<64u, 256u>(x_i8, tg_a, m0, args.m_tokens, x_stride, (ch << 7), tid);
        hix2_v7_dense_stage_a_64xBK<64u, 256u>(x_i8, tg_a + 4096u, m0, args.m_tokens, x_stride, (ch << 7) + 64u, tid);
        stage_b_64(ch << 3, tg_b);
        stage_b_64((ch << 3) + 4u, tg_b + 4096u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Gemm64::zero_coop_tensor(cT);
        Gemm64::run_tg(op64, tg_a, tg_b, cT);
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            const uint32_t rr = gr_in[i];
            if (rr < 64u) acc_e[i] = fma(float(cT[i]), tg_p2[rr], acc_e[i]);
        }
        Gemm64::zero_coop_tensor(cT);
        Gemm64::run_tg(op64, tg_a + 4096u, tg_b + 4096u, cT);
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            const uint32_t rr = gr_in[i];
            if (rr < 64u) acc_e[i] = fma(float(cT[i]), tg_p2[64u + rr], acc_e[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if ((k_cols & 64u) != 0u) {
        if (tid < 64u) {
            const uint32_t gr = r0 + tid;
            const uint8_t eb = (gr < r_total && exp_rb > n_ch128) ? exp_u4[uint64_t(gr) * exp_rb + n_ch128] : 0u;
            tg_p2[tid] = as_type<float>((127u - (eb & 0x0Fu)) << 23);
        }
        hix2_v7_dense_stage_a_64xBK<64u, 256u>(x_i8, tg_a, m0, args.m_tokens, x_stride, (n_ch128 << 7), tid);
        stage_b_64(n_ch128 << 3, tg_b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Gemm64::zero_coop_tensor(cT);
        Gemm64::run_tg(op64, tg_a, tg_b, cT);
        #pragma unroll
        for (uint16_t i = 0u; i < CAP; ++i) {
            const uint32_t rr = gr_in[i];
            if (rr < 64u) acc_e[i] = fma(float(cT[i]), tg_p2[rr], acc_e[i]);
        }
    }

    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    #pragma unroll
    for (uint16_t i = 0u; i < CAP; ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto coord = cT.get_multidimensional_index(i);
        const uint32_t gm = m0 + uint32_t(coord[1]);
        const uint32_t gr = r0 + uint32_t(coord[0]);
        if (gm < args.m_tokens && gr < r_total) {
            const float rscale = ((row_sc != nullptr) ? row_sc[gr] : 1.0f) * hix2_v7_qad_scale_mult(desc, gr);
            float val = acc_e[i] * x_sc[gm] * rscale;
            val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, gm, gr, x_raw_stride, x_raw_f32);
            hix2_v7_store_out_elem(args.out_va, uint64_t(gm) * out_stride + gr, val, out_f32);
        }
    }
}
#endif

// ===========================================================================
// Shared IEEE-754 magic bias float4 helpers for tri_f0/tri_f1 (CID=2/5/6).
// Bit-exact (120.0 dB vs char4 cast) on Apple Silicon without i8->f32 sign-ext.
// ===========================================================================
static inline float4 hix2_v7_magic_sub_f4(uint32_t qm, float bias, float4 xf, float4 acc) {
    const uint4 qu = uint4(qm & 0xFFu, (qm >> 8) & 0xFFu, (qm >> 16) & 0xFFu, qm >> 24);
    return fma(as_type<float4>(qu | 0x4B000000u) - float4(bias), xf, acc);
}

static inline float4 hix2_v7_dec_c2_magic(uint32_t xw, uint32_t k, float4 xf, float4 acc) {
    const uint32_t a = hix2_v6_umul24(xw, k);
    return hix2_v7_magic_sub_f4(((a >> 4) & 0x0F0F0F0Fu) + 0x10101010u - (a & 0x0F0F0F0Fu), 8388624.0f, xf, acc);
}

static inline float4 hix2_v7_dec_c5_magic(uint32_t xw, uint32_t fw1, uint32_t k, float4 xf, float4 acc) {
    const uint32_t a = hix2_v6_umul24(xw, k);
    return hix2_v7_magic_sub_f4(((a >> 4) & 0x0F0F0F0Fu) + fw1 * 8u + 0x10101010u - (a & 0x0F0F0F0Fu), 8388628.0f, xf, acc);
}

static inline float4 hix2_v7_dec_c6_magic(uint32_t xw, uint32_t fw1, uint32_t k, float4 xf, float4 acc) {
    const uint32_t a = hix2_v6_umul24(xw, k);
    return hix2_v7_magic_sub_f4(((a >> 4) & 0x0F0F0F0Fu) + fw1 * 6u + 0x10101010u - (a & 0x0F0F0F0Fu), 8388627.0f, xf, acc);
}

// ===========================================================================
// Dense AoS + micro-exponent (blk_k=64) Split-K=16 4-tile-per-block FMA GEMV
// Processes 4 contiguous tiles per blk_k=64 block (1 exp_u4 read + 1 pow2 shift
// per 4 tiles) with magic float4 decode (CID=5/6) or TG LUT (CID=17).
// M5U microbench (R=6656, K=19968): CID=5 1.50x (489 GB/s), CID=6 1.07x (432 GB/s),
// CID=17 501 GB/s vs cur_sk16 (all 120.0 dB exact).
// Grid: (n_rt, m_tokens, 1), Block: (512, 1, 1)
// ===========================================================================
template <uint32_t CID>
static inline void hix2_v7_gemv_dense_sk16_aos_exp_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint3 tg,
    uint tid,
    threadgroup float (*s_sk)[16],
    threadgroup half* s_lut) {
    const uint32_t rt = tg.x;
    const uint32_t m = tg.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t n_rt = desc->r_total >> 4;
    if (rt >= n_rt || m >= args.m_tokens) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_blk = k_cols >> 6;
    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    device const uint8_t* exp_u4 = reinterpret_cast<device const uint8_t*>(desc->exp_u4_va);
    const uint64_t exp_rb = uint64_t(k_cols >> 7);
    device const uint8_t* exp_row = (desc->blk_k == 64u && exp_u4 != nullptr && r < desc->r_total)
        ? (exp_u4 + uint64_t(r) * exp_rb)
        : nullptr;
    if constexpr (CID == 17u || CID == 38u) {
        hix2_v7_init_f32_lut(CID, tid, 512u, s_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint32_t k0 = khalf ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = khalf ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    constexpr uint32_t NW = (CID == 5u) ? 22u : (CID == 6u) ? 24u : (CID == 17u) ? 26u : (CID == 38u) ? 28u : 32u;
    const uint64_t stride_kt = uint64_t(n_rt) * NW;
    const uint32_t f_sh_t6 = (lane & 3u) * 2u;
    const uint32_t r8 = lane >> 1;
    const uint32_t prev8 = (r8 == 0u) ? 15u : (r8 - 1u);
    const uint32_t f_src_t6 = 16u + (lane >> 2);
    const uint32_t f_src_9 = 16u + r8;
    const uint32_t f_src_17 = 18u + (lane >> 2);
    const uint32_t f_src_38 = 20u + (lane >> 2);
    int s10 = static_cast<int>(2u * lane + 1u) * 10 - 24;
    if (s10 < 0) s10 += 640;
    const uint32_t wi0_10 = static_cast<uint32_t>(s10 >> 5);
    const uint32_t sb0_10 = static_cast<uint32_t>(s10 & 31);
    const uint32_t wi1_10 = (wi0_10 + 1u < 20u) ? (wi0_10 + 1u) : 0u;
    const uint32_t sh0_10 = 40u - sb0_10;
    const uint32_t sh1_10 = sh0_10 - 10u;
    int s7 = static_cast<int>(2u * lane + 1u) * 7 - 24;
    if (s7 < 0) s7 += 448;
    const uint32_t wi0_7 = static_cast<uint32_t>(s7 >> 5);
    const uint32_t sb0_7 = static_cast<uint32_t>(s7 & 31);
    const uint32_t wi1_7 = (wi0_7 + 1u < 14u) ? (wi0_7 + 1u) : 0u;
    const uint32_t sh7 = 33u - sb0_7;
    int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
    if (s9 < 0) s9 += 576;
    const uint32_t wi0_9 = static_cast<uint32_t>(s9 >> 5);
    const uint32_t sb0_9 = static_cast<uint32_t>(s9 & 31);
    const uint32_t wi1_9 = (wi0_9 + 1u < 18u) ? (wi0_9 + 1u) : 0u;
    const uint32_t sh9_0 = 40u - sb0_9;
    const uint32_t sh9_1 = 31u - sb0_9;

    float tot_acc = 0.0f;
    for (uint32_t b = wave; b < n_blk; b += 16u) {
        float4 ba = float4(0.0f);
        device const uint32_t* wp = codes + (uint64_t(b << 2) * n_rt + rt) * NW;
        #pragma unroll
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + (((b << 2) + t) << 2) + (khalf << 1));
            if constexpr (CID == 5u) {
                const uint64_t p = uint64_t(wp[wi1_7]) | (uint64_t(wp[wi0_7]) << 32);
                const uint32_t w31 = static_cast<uint32_t>(p >> sh7);
                const uint32_t fs = wp[14u + (lane >> 2)] >> f_sh_t6;
                const float4 xf0 = float4(as_type<char4>(xv.x));
                const float4 xf1 = float4(as_type<char4>(xv.y));
                ba = hix2_v7_dec_c5_magic((w31 >> 7) & 0xFFFFFFu, fs & 0x01010101u, k0, xf0, ba);
                ba = hix2_v7_dec_c5_magic(w31 & 0xFFFFFFu, (fs >> 1) & 0x01010101u, k1, xf1, ba);
            } else if constexpr (CID == 6u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wp, r8, prev8, khalf, x0, x1);
                const uint32_t fs = wp[f_src_t6] >> f_sh_t6;
                const float4 xf0 = float4(as_type<char4>(xv.x));
                const float4 xf1 = float4(as_type<char4>(xv.y));
                ba = hix2_v7_dec_c6_magic(x0, fs & 0x01010101u, k0, xf0, ba);
                ba = hix2_v7_dec_c6_magic(x1, (fs >> 1) & 0x01010101u, k1, xf1, ba);
            } else if constexpr (CID == 9u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wp, r8, prev8, khalf, x0, x1);
                const uint32_t fw = wp[f_src_9];
                const uint32_t f0 = (khalf ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
                const uint32_t f1 = (khalf ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
                const uint32_t q0 = hix2_v6_decode_cid9_k(x0, f0, k0);
                const uint32_t q1 = hix2_v6_decode_cid9_k(x1, f1, k1);
                ba = fma(float4(as_type<char4>(q0)), float4(as_type<char4>(xv.x)), ba);
                ba = fma(float4(as_type<char4>(q1)), float4(as_type<char4>(xv.y)), ba);
            } else if constexpr (CID == 38u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wp, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
                const uint32_t fs = wp[f_src_38] >> f_sh_t6;
                const uint32_t j0 = ((hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u) | ((fs & 0x01010101u) << 7);
                const uint32_t j1 = ((hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u) | (((fs >> 1) & 0x01010101u) << 7);
                ba = hix2_v7_fma_f32_lut256(s_lut, j0, j1, xv, ba);
            } else {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_dual(wp, wi0_9, wi1_9, sh9_0, sh9_1, 0xFFFFFFu, x0, x1);
                const uint32_t fs = wp[f_src_17] >> f_sh_t6;
                const uint32_t j0 = ((hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u) | ((fs & 0x01010101u) << 7);
                const uint32_t j1 = ((hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u) | (((fs >> 1) & 0x01010101u) << 7);
                ba = hix2_v7_fma_f32_lut256(s_lut, j0, j1, xv, ba);
            }
            wp += stride_kt;
        }
        float p2 = 1.0f;
        if (exp_row != nullptr) {
            const uint8_t eb = exp_row[b >> 1];
            const uint32_t delta = ((b & 1u) == 0u) ? (eb & 0x0Fu) : (eb >> 4);
            p2 = as_type<float>((127u - delta) << 23);
        }
        tot_acc = fma((ba.x + ba.y) + (ba.z + ba.w), p2, tot_acc);
    }
    tot_acc += hix2_metal::kir_metal_shfl_xor_f32<1>(tot_acc);
    if (khalf == 0u && r < desc->r_total) s_sk[wave][row_in] = tot_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || khalf != 0u || r >= desc->r_total) return;
    float tot = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < 16u; ++s) tot += s_sk[s][row_in];
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    float val = tot * x_sc[m] * ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
    val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
    hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
}

#define HIX2_V7_DEF_AOS_EXP_CID(name, CID)                                                       \
kernel void name(                                                                                \
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],                                            \
    uint3 tg [[threadgroup_position_in_grid]],                                                   \
    uint tid [[thread_index_in_threadgroup]]) {                                                  \
    threadgroup float s_sk[16][16];                                                              \
    threadgroup half s_lut[(CID == 17u || CID == 38u) ? 256u : 1u];                              \
    hix2_v7_gemv_dense_sk16_aos_exp_impl<CID>(args, tg, tid, s_sk, s_lut);                       \
}

HIX2_V7_DEF_AOS_EXP_CID(hix2_v7_gemv_dense_sk16_aos_exp_c5, 5u)
HIX2_V7_DEF_AOS_EXP_CID(hix2_v7_gemv_dense_sk16_aos_exp_c6, 6u)
HIX2_V7_DEF_AOS_EXP_CID(hix2_v7_gemv_dense_sk16_aos_exp_c9, 9u)
HIX2_V7_DEF_AOS_EXP_CID(hix2_v7_gemv_dense_sk16_aos_exp_c17, 17u)
HIX2_V7_DEF_AOS_EXP_CID(hix2_v7_gemv_dense_sk16_aos_exp_c38, 38u)
#undef HIX2_V7_DEF_AOS_EXP_CID

// ===========================================================================
// Dense AoS blk_k=0 Split-K=16 per-CID multi-row-tile GEMV (zero tg_x,
// minimal TG, branchless unrolled RPT loop for full MLP; requires rows%64==0).
// 360 MiB cold-DRAM ABBA vs #832 uber-kernel (all diffs=0):
//   CID=2  RPT=4: 83.1 -> 57.4 us (723.2 GB/s, 1.45x)
//   CID=5  RPT=2: 98.0 -> 77.3 us (591.2 GB/s, 1.27x)
//   CID=6  RPT=2: 29.6 -> 20.4 us (501.2 GB/s, 1.45x)
//   CID=17 RPT=4: 29.8 -> 24.9 us (445.1 GB/s, 1.20x)
//   CID=18 RPT=2: 32.2 -> 27.9 us (457.6 GB/s, 1.15x)
// Grid: (n_rt/RPT, m_tokens, 1), Block: (512, 1, 1)
// ===========================================================================
template <uint32_t CID, uint32_t RPT>
static inline void hix2_v7_gemv_dense_sk16_aos_magic_impl(
    constant Hix2Hi2V7MatmulArgs& args,
    uint3 tg,
    uint tid,
    threadgroup float (*s_sk)[RPT][16],
    threadgroup half* s_lut) {
    const uint32_t rt0 = tg.x * RPT;
    const uint32_t m = tg.y;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t n_rt = desc->r_total >> 4;
    if (rt0 + RPT > n_rt || m >= args.m_tokens) return;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const uint32_t* x_u32 = reinterpret_cast<device const uint32_t*>(args.x_i8_va) + uint64_t(m) * (x_stride >> 2);
    device const uint32_t* codes = reinterpret_cast<device const uint32_t*>(desc->codes_va);
    if constexpr (CID == 17u || CID == 18u || CID == 38u) {
        hix2_v7_init_f32_lut(CID, tid, 512u, s_lut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint32_t k0 = khalf ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = khalf ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    constexpr uint32_t NW = (CID == 2u) ? 20u : (CID == 5u) ? 22u : (CID == 6u) ? 24u : (CID == 17u) ? 26u : (CID == 38u) ? 28u : (CID == 18u) ? 30u : 32u;
    const uint64_t stride_kt = uint64_t(n_rt) * NW;
    const uint32_t f_sh_t6 = (lane & 3u) * 2u;
    const uint32_t r8 = lane >> 1;
    const uint32_t prev8 = (r8 == 0u) ? 15u : (r8 - 1u);
    const uint32_t f_src_t6 = 16u + (lane >> 2);
    const uint32_t f_src_9 = 16u + r8;
    const uint32_t f_src_17 = 18u + (lane >> 2);
    const uint32_t f_src_38 = 20u + (lane >> 2);
    const uint32_t f_src_18 = 14u + (lane >> 1);
    int s10 = static_cast<int>(2u * lane + 1u) * 10 - 24;
    if (s10 < 0) s10 += 640;
    const uint32_t wi0_10 = static_cast<uint32_t>(s10 >> 5);
    const uint32_t sb0_10 = static_cast<uint32_t>(s10 & 31);
    const uint32_t wi1_10 = (wi0_10 + 1u < 20u) ? (wi0_10 + 1u) : 0u;
    const uint32_t sh0_10 = 40u - sb0_10;
    const uint32_t sh1_10 = sh0_10 - 10u;
    int s7 = static_cast<int>(2u * lane + 1u) * 7 - 24;
    if (s7 < 0) s7 += 448;
    const uint32_t wi0_7 = static_cast<uint32_t>(s7 >> 5);
    const uint32_t sb0_7 = static_cast<uint32_t>(s7 & 31);
    const uint32_t wi1_7 = (wi0_7 + 1u < 14u) ? (wi0_7 + 1u) : 0u;
    const uint32_t sh7 = 33u - sb0_7;
    int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
    if (s9 < 0) s9 += 576;
    const uint32_t wi0_9 = static_cast<uint32_t>(s9 >> 5);
    const uint32_t sb0_9 = static_cast<uint32_t>(s9 & 31);
    const uint32_t wi1_9 = (wi0_9 + 1u < 18u) ? (wi0_9 + 1u) : 0u;
    const uint32_t sh9_0 = 40u - sb0_9;
    const uint32_t sh9_1 = 31u - sb0_9;

    float4 acc[RPT];
    #pragma unroll
    for (uint32_t rr = 0u; rr < RPT; ++rr) acc[rr] = float4(0.0f);
    device const uint32_t* wbase = codes + (uint64_t(wave) * n_rt + rt0) * NW;
    for (uint32_t kt = wave; kt < n_kt; kt += 16u) {
        const uint2 xv = *reinterpret_cast<device const uint2*>(x_u32 + (kt << 2) + (khalf << 1));
        const float4 xf0 = float4(as_type<char4>(xv.x));
        const float4 xf1 = float4(as_type<char4>(xv.y));
        #pragma unroll
        for (uint32_t rr = 0u; rr < RPT; ++rr) {
            device const uint32_t* wp = wbase + rr * NW;
            if constexpr (CID == 2u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wp, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
                acc[rr] = hix2_v7_dec_c2_magic(x0, k0, xf0, acc[rr]);
                acc[rr] = hix2_v7_dec_c2_magic(x1, k1, xf1, acc[rr]);
            } else if constexpr (CID == 5u) {
                const uint64_t p = uint64_t(wp[wi1_7]) | (uint64_t(wp[wi0_7]) << 32);
                const uint32_t w31 = static_cast<uint32_t>(p >> sh7);
                const uint32_t fs = wp[14u + (lane >> 2)] >> f_sh_t6;
                acc[rr] = hix2_v7_dec_c5_magic((w31 >> 7) & 0xFFFFFFu, fs & 0x01010101u, k0, xf0, acc[rr]);
                acc[rr] = hix2_v7_dec_c5_magic(w31 & 0xFFFFFFu, (fs >> 1) & 0x01010101u, k1, xf1, acc[rr]);
            } else if constexpr (CID == 6u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wp, r8, prev8, khalf, x0, x1);
                const uint32_t fs = wp[f_src_t6] >> f_sh_t6;
                acc[rr] = hix2_v7_dec_c6_magic(x0, fs & 0x01010101u, k0, xf0, acc[rr]);
                acc[rr] = hix2_v7_dec_c6_magic(x1, (fs >> 1) & 0x01010101u, k1, xf1, acc[rr]);
            } else if constexpr (CID == 9u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_cid9_pair(wp, r8, prev8, khalf, x0, x1);
                const uint32_t fw = wp[f_src_9];
                const uint32_t f0 = (khalf ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
                const uint32_t f1 = (khalf ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
                const uint32_t q0 = hix2_v6_decode_cid9_k(x0, f0, k0);
                const uint32_t q1 = hix2_v6_decode_cid9_k(x1, f1, k1);
                acc[rr] = fma(float4(as_type<char4>(q0)), xf0, acc[rr]);
                acc[rr] = fma(float4(as_type<char4>(q1)), xf1, acc[rr]);
            } else if constexpr (CID == 38u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_ksc10_pair(wp, wi0_10, wi1_10, sh0_10, sh1_10, x0, x1);
                const uint32_t fs = wp[f_src_38] >> f_sh_t6;
                const uint32_t j0 = ((hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u) | ((fs & 0x01010101u) << 7);
                const uint32_t j1 = ((hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u) | (((fs >> 1) & 0x01010101u) << 7);
                acc[rr] = hix2_v7_fma_f32_lut256(s_lut, j0, j1, xv, acc[rr]);
            } else if constexpr (CID == 17u) {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_dual(wp, wi0_9, wi1_9, sh9_0, sh9_1, 0xFFFFFFu, x0, x1);
                const uint32_t fs = wp[f_src_17] >> f_sh_t6;
                const uint32_t j0 = ((hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u) | ((fs & 0x01010101u) << 7);
                const uint32_t j1 = ((hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u) | (((fs >> 1) & 0x01010101u) << 7);
                acc[rr] = hix2_v7_fma_f32_lut256(s_lut, j0, j1, xv, acc[rr]);
            } else {
                uint32_t x0 = 0u, x1 = 0u;
                hix2_metal::kir_metal_hi2_extract_l1_ksc7_pair(wp, lane, x0, x1);
                const uint32_t fs = wp[f_src_18] >> (khalf * 4u);
                const uint32_t f0 = (fs << 2) & 0x0C0C0C0Cu;
                const uint32_t f1 = fs & 0x0C0C0C0Cu;
                const uint32_t i0 = (hix2_v6_umul24(x0, k0) >> 1) & 0x77777777u;
                const uint32_t i1 = (hix2_v6_umul24(x1, k1) >> 1) & 0x77777777u;
                acc[rr] = hix2_v7_fma_f32_c18(s_lut, i0, i1, f0, f1, xv, acc[rr]);
            }
        }
        wbase += stride_kt * 16u;
    }

    #pragma unroll
    for (uint32_t rr = 0u; rr < RPT; ++rr) {
        float a = (acc[rr].x + acc[rr].y) + (acc[rr].z + acc[rr].w);
        a += hix2_metal::kir_metal_shfl_xor_f32<1>(a);
        if (khalf == 0u) s_sk[wave][rr][row_in] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0u || khalf != 0u) return;
    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    #pragma unroll
    for (uint32_t rr = 0u; rr < RPT; ++rr) {
        const uint32_t r = ((rt0 + rr) << 4) + row_in;
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < 16u; ++s) tot += s_sk[s][rr][row_in];
        float val = tot * x_sc[m] * ((row_sc != nullptr) ? row_sc[r] : 1.0f) * hix2_v7_qad_scale_mult(desc, r);
        val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
        hix2_v7_store_out_elem(args.out_va, uint64_t(m) * out_stride + r, val, out_f32);
    }
}

#define HIX2_V7_DEF_AOS_MAGIC_CID(name, CID, RPT)                                                \
kernel void name(                                                                                \
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],                                            \
    uint3 tg [[threadgroup_position_in_grid]],                                                   \
    uint tid [[thread_index_in_threadgroup]]) {                                                  \
    threadgroup float s_sk[16][RPT][16];                                                         \
    threadgroup half s_lut[(CID == 17u || CID == 18u || CID == 38u) ? 256u : 1u];                \
    hix2_v7_gemv_dense_sk16_aos_magic_impl<CID, RPT>(args, tg, tid, s_sk, s_lut);                \
}

HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c2, 2u, 4u)
HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c5, 5u, 2u)
HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c6, 6u, 2u)
HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c9, 9u, 2u)
HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c17, 17u, 4u)
HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c18, 18u, 2u)
HIX2_V7_DEF_AOS_MAGIC_CID(hix2_v7_gemv_dense_sk16_aos_c38, 38u, 2u)
#undef HIX2_V7_DEF_AOS_MAGIC_CID

// ---------------------------------------------------------------------------
// OutlierStrip Activation Column Stripper (`hix2_v7_strip_outliers`)
// Mirrors kernels/hip/quant/hi2_v7.hip line-for-line: zeroes `out_idx[0..k_out)`
// before FWHT + INT8 quant without mutating `x_raw_va` when out-of-place.
// ---------------------------------------------------------------------------
kernel void hix2_v7_strip_outliers(
    constant Hix2Hi2V7StripOutliersArgs& args [[buffer(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgd3 [[threads_per_threadgroup]]) {
    const uint32_t m = tg.y;
    if (m >= args.m_tokens || args.x_raw_va == 0ull || args.x_clean_va == 0ull) return;
    device const Hix2Hi2V7Desc* desc = reinterpret_cast<device const Hix2Hi2V7Desc*>(args.desc_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_out = static_cast<uint32_t>(desc->k_out);
    const uint32_t stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const bool x_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    device const uint16_t* out_idx = reinterpret_cast<device const uint16_t*>(desc->out_idx_va);

    const bool has_strip = (k_out > 0u && desc->out_idx_va != 0ull);
    const uint64_t row_off = uint64_t(m) * stride;

    if (tg.x == 0u && has_strip && args.out_vals_va != 0ull) {
        for (uint32_t j = tid3.x; j < k_out; j += tgd3.x) {
            const uint32_t col = static_cast<uint32_t>(out_idx[j]);
            if (col < k_cols) {
                const uint64_t s_idx = row_off + col;
                const uint64_t d_idx = uint64_t(m) * k_out + j;
                if (x_f32) {
                    reinterpret_cast<device uint32_t*>(args.out_vals_va)[d_idx] =
                        reinterpret_cast<device const uint32_t*>(args.x_raw_va)[s_idx];
                } else {
                    reinterpret_cast<device uint16_t*>(args.out_vals_va)[d_idx] =
                        reinterpret_cast<device const uint16_t*>(args.x_raw_va)[s_idx];
                }
            }
        }
    }

    if (args.x_clean_va == args.x_raw_va) {
        if (tg.x == 0u && has_strip) {
            for (uint32_t j = tid3.x; j < k_out; j += tgd3.x) {
                const uint32_t col = static_cast<uint32_t>(out_idx[j]);
                if (col < k_cols) {
                    const uint64_t d_idx = row_off + col;
                    if (x_f32) {
                        reinterpret_cast<device uint32_t*>(args.x_clean_va)[d_idx] = 0u;
                    } else {
                        reinterpret_cast<device uint16_t*>(args.x_clean_va)[d_idx] = 0u;
                    }
                }
            }
        }
        return;
    }

    const uint32_t col = tg.x * tgd3.x + tid3.x;
    if (col >= k_cols) return;
    bool is_outlier = false;
    if (has_strip) {
        for (uint32_t j = 0u; j < k_out; ++j) {
            if (col == static_cast<uint32_t>(out_idx[j])) is_outlier = true;
        }
    }
    const uint64_t idx = row_off + col;
    if (x_f32) {
        reinterpret_cast<device uint32_t*>(args.x_clean_va)[idx] =
            is_outlier ? 0u : reinterpret_cast<device const uint32_t*>(args.x_raw_va)[idx];
    } else {
        reinterpret_cast<device uint16_t*>(args.x_clean_va)[idx] =
            is_outlier ? 0u : reinterpret_cast<device const uint16_t*>(args.x_raw_va)[idx];
    }
}
