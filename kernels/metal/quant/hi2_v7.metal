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
    if (cid == 5u) {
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
    } else {
        const uint32_t w_hi = (lane < 2u) ? hix2_v7_load_word(codes, is_soa, 34u, kt, rt, n_rt, 32u + lane) : 0u;
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc9_pair(w_lo, lane, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_w64(w_lo, w_hi, 18u + (lane >> 1));
        const uint32_t f_sh = f_raw >> (h * 4u);
        q03 = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
        q47 = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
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
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc9_pair(w_lo, lane, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 18u + (lane >> 2));
        const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
        q03 = hix2_v6_decode_p3_f1_k(x0, f_sh & 0x01010101u, k0, 16u);
        q47 = hix2_v6_decode_p3_f1_k(x1, (f_sh >> 1) & 0x01010101u, k1, 16u);
    } else if (cid == 18u) {
        uint32_t x0 = 0u, x1 = 0u;
        hix2_v6_extract_ksc7_pair(w_lo, lane, x0, x1);
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 14u + (lane >> 1));
        const uint32_t f_sh = f_raw >> (h * 4u);
        q03 = hix2_v6_decode_cid18_k_luts_fw4(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
        q47 = hix2_v6_decode_cid18_k_luts_fw4(x1, f_sh & 0x0C0C0C0Cu, k1, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
    } else {
        int s0 = static_cast<int>((2u * lane + 1u) * 10u) - 24;
        if (s0 < 0) s0 += 640;
        const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
        const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
        const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
        const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
        const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
        const uint32_t sh0 = 40u - sb0;
        const uint32_t sh1 = sh0 - 10u;
        const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_metal_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
        const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_metal_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 20u + (lane >> 2));
        const uint32_t fsb = (lane & 3u) * 2u;
        q03 = hix2_v7_decode_p3_f1_d12(x0, (f_raw >> fsb) & 0x01010101u, k0);
        q47 = hix2_v7_decode_p3_f1_d12(x1, (f_raw >> (fsb + 1u)) & 0x01010101u, k1);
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
    } else if (cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        hix2_v7_decode_v6_tri_pair(codes, is_soa, cid, desc->n_words, kt, rt, n_rt, lane, q03, q47);
    } else if (cid == 17u || cid == 18u || cid == 38u) {
        hix2_v7_decode_v6_p3sum_pair(codes, is_soa, cid, desc->n_words, kt, rt, n_rt, lane, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_PLAIN8) {
        hix2_v7_load_plain8_pair(codes, is_soa, kt, rt, n_rt, lane, q03, q47);
    } else {
        const uint32_t row_in = lane >> 1;
        const uint32_t khalf = lane & 1u;
        const uint32_t tw = hix2_v7_load_word(codes, is_soa, 16u, kt, rt, n_rt, lane);
        const uint32_t w_row = simd_shuffle(tw, static_cast<ushort>(row_in));
        const uint32_t sh = khalf << 4;
        q03 = hix2_v7_decode_draft_u2_4(w_row, sh);
        q47 = hix2_v7_decode_draft_u2_4(w_row, sh + 8u);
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

kernel void hix2_v7_gemv_plain8(
    constant Hix2Hi2V7MatmulArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    hix2_v7_gemv_impl<HIX2_HI2V7_CID_PLAIN8>(args, tg_id.x, tg_id.y, lane);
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
    uint32_t lane) {
    const uint32_t cid_rt = (CID == 0u) ? static_cast<uint32_t>(desc->uniform_cid) : CID;
    if (!HAS_EXP) {
        int32_t acc_i = 0;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint32_t q03 = 0u, q47 = 0u;
            hix2_v7_decode_tile_pair_for_lane(desc, codes, IS_SOA, kt, rt, n_rt, lane, cid_rt, q03, q47);
            const uint32_t x_col = (kt << 2) + (khalf << 1);
            acc_i = hix2_metal::kir_metal_dot_i8x4(q03, x_u32[x_col + 0u], acc_i);
            acc_i = hix2_metal::kir_metal_dot_i8x4(q47, x_u32[x_col + 1u], acc_i);
        }
        return float(acc_i);
    }
    float acc = 0.0f;
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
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
    uint32_t lane) {
    switch (cid_rt) {
        case 6u:  return hix2_v7_gemv_dot_loop<6u,  IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 10u: return hix2_v7_gemv_dot_loop<10u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 18u: return hix2_v7_gemv_dot_loop<18u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 38u: return hix2_v7_gemv_dot_loop<38u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 23u: return hix2_v7_gemv_dot_loop<23u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 40u: return hix2_v7_gemv_dot_loop<40u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 41u: return hix2_v7_gemv_dot_loop<41u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        case 42u: return hix2_v7_gemv_dot_loop<42u, IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        default:  return hix2_v7_gemv_dot_loop<0u,  IS_SOA, HAS_EXP>(desc, codes, exp_u4, x_u32, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
}

static inline void hix2_v7_gemv_dot_for_desc(
    device const Hix2Hi2V7Desc* desc,
    uint32_t rt,
    device const uint32_t* x_u32,
    uint32_t lane,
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

    if (cid_rt == HIX2_HI2V7_CID_DRAFT_U2) {
        const uint32_t n_grp = k_cols >> 7;
        device const uint16_t* draft_sc = reinterpret_cast<device const uint16_t*>(desc->draft_scale_va);
        device const uint16_t* draft_zp = reinterpret_cast<device const uint16_t*>(desc->draft_zp_va);
        const uint32_t row_in = lane & 15u;
        const uint32_t kh = lane >> 4;
        const uint32_t r = (rt << 4) + row_in;
        float acc_f32 = 0.0f;
        if (rt < n_rt && desc->blk_k == 0u) {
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
                ? hix2_v7_gemv_dot_dispatch_cid<true, true>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane)
                : hix2_v7_gemv_dot_dispatch_cid<true, false>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        } else {
            acc = has_exp
                ? hix2_v7_gemv_dot_dispatch_cid<false, true>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane)
                : hix2_v7_gemv_dot_dispatch_cid<false, false>(desc, codes, exp_u4, x_u32, cid_rt, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
        }
    }
    acc += hix2_metal::kir_metal_shfl_xor_f32<1>(acc);
    out_r = r;
    out_acc = acc;
    out_valid = (khalf == 0u && r < r_total);
    apply_row_scale = true;
}

// Grid: (pairs, 1, 1), Threadgroup: (256, 1, 1)
kernel void hix2_qwen4_hi2v7_moe_fwht_i8(
    constant Hix2Qwen4Hi2V7MoeFwhtArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t pid = tg_id.x;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) return;
    const uint32_t eid = raw_eid % args.expert_mod;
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
    const hix2_metal::KirMetalStView<float, 1, 512> rot_tile(s_rot512);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = k_cols >> 7;
    const float fwht128_norm = 1.0f / sqrt(128.0f);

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
                const float v = hix2_v7_load_moe_act_elem(x_gl, xrow, col, k_cols, args.swiglu_mode, ics);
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
                const float v = hix2_v7_load_moe_act_elem(x_gl, xrow, col, k_cols, args.swiglu_mode, ics);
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

// Grid: (r_total / 64, pairs, 1), Threadgroup: (128, 1, 1) (4 SIMD32 waves)
kernel void hix2_qwen4_hi2v7_moe_gemv_pair(
    constant Hix2Qwen4Hi2V7MoeGemvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = (tg_id.x << 2) + wave;
    const uint32_t pid = tg_id.y;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t raw_eid = reinterpret_cast<device const uint32_t*>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if ((lane & 1u) == 0u) {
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
    const uint32_t k_cols = desc->k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const hix2_metal::KirMetalGl<uint32_t, 1, 1, -1, -1, false> x_gl(
        reinterpret_cast<device const uint32_t*>(args.x_i8_va), 1u, 1u, args.pairs, x_stride >> 2, x_stride >> 2);

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    hix2_v7_gemv_dot_for_desc(desc, rt, x_gl.at(0u, 0u, pid, 0u), lane, r, acc, valid, apply_row_scale);

    if (valid) {
        device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
        float rscale = hix2_v7_qad_scale_mult(desc, r);
        if (apply_row_scale) {
            device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
            rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
        }
        const hix2_metal::KirMetalScale scale_epi{ x_sc[pid] * rscale };
        float val = scale_epi.apply(acc, int(pid), int(r));
        val += hix2_v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
        hix2_v7_store_out_elem(args.out_va, uint64_t(pid) * out_stride + r, val, out_f32);
    }
}

// Grid: (r_total / 128, pairs, 1), Threadgroup: (256, 1, 1) (8 SIMD32 waves)
// Computes 128 contiguous output rows in FP32 and fuses FWHT-128 unrotation +
// OUTER_SVH post_unrot_scale directly into threadgroup memory (zero f32 global round-trip).
kernel void hix2_qwen4_hi2v7_moe_gemv_pair_unrot128(
    constant Hix2Qwen4Hi2V7MoeGemvArgs& args [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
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
    const uint32_t rt = (blk_r << 3) + wave;
    const hix2_metal::KirMetalGl<uint32_t, 1, 1, -1, -1, false> x_gl(
        reinterpret_cast<device const uint32_t*>(args.x_i8_va), 1u, 1u, args.pairs, x_stride >> 2, x_stride >> 2);

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    hix2_v7_gemv_dot_for_desc(desc, rt, x_gl.at(0u, 0u, pid, 0u), lane, r, acc, valid, apply_row_scale);

    device const float* x_sc = reinterpret_cast<device const float*>(args.x_sc_va);
    device const float* row_sc = reinterpret_cast<device const float*>(desc->row_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);

    // Uniform across entire threadgroup (single expert descriptor per `pid`).
    if (desc->rot_out != 128u) {
        if (valid) {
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

    threadgroup float s_buf[128];
    const hix2_metal::KirMetalStView<float, 1, 128> out_tile(s_buf);
    if (valid) {
        float val = acc * x_sc[pid];
        if (!outer_svh) {
            float rscale = hix2_v7_qad_scale_mult(desc, r);
            if (apply_row_scale) {
                rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
            }
            val *= rscale;
        }
        out_tile.store_elem(0, int((wave << 4) + (r & 15u)), val);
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
