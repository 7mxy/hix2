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
#include "hix2_metal_nax.h"
#include "hix2_metal_u24_k0.h"
#include "hix2_metal_hi2_v6.h"

constant uint32_t kHix2V7U24K0[4] = HIX2_U24_K0_INIT;

static_assert(HIX2_HI2V7_W4NL_LUT_W0 == 0x261A1005u, "W4NL LUT W0");
static_assert(HIX2_HI2V7_W4NL_LUT_W1 == 0x72554233u, "W4NL LUT W1");
static_assert(HIX2_HI2V7_W4NL_LUT_W2 == 0xDAE6F0FBu, "W4NL LUT W2");
static_assert(HIX2_HI2V7_W4NL_LUT_W3 == 0x8EABBECDu, "W4NL LUT W3");
static_assert(HIX2_HI2V7_E2M1_LUT_W0 == 0x03020100u, "E2M1 LUT W0");
static_assert(HIX2_HI2V7_E2M1_LUT_W1 == 0x0C080604u, "E2M1 LUT W1");
static_assert(HIX2_HI2V7_E2M1_LUT_W2 == 0xFDFEFF00u, "E2M1 LUT W2");
static_assert(HIX2_HI2V7_E2M1_LUT_W3 == 0xF4F8FAFCu, "E2M1 LUT W3");

static inline uint32_t hix2_v7_perm_lut8(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t r = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t s = (sel >> (b * 8)) & 7u;
        const uint32_t src = (s < 4u) ? lo : hi;
        const uint32_t sh = (s & 3u) * 8u;
        r |= ((src >> sh) & 0xFFu) << (b * 8);
    }
    return r;
}

static inline void hix2_v7_decode_w4nl_8(
    uint32_t w,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    thread uint32_t& q03,
    thread uint32_t& q47) {
    const uint32_t m_e = w & 0x07070707u;
    const uint32_t s_e = ((w >> 1) & 0x04040404u) | 0x03020100u;
    const uint32_t q_e = hix2_v7_perm_lut8(
        hix2_v7_perm_lut8(lut3, lut2, m_e),
        hix2_v7_perm_lut8(lut1, lut0, m_e),
        s_e);

    const uint32_t m_o = (w >> 4) & 0x07070707u;
    const uint32_t s_o = ((w >> 5) & 0x04040404u) | 0x03020100u;
    const uint32_t q_o = hix2_v7_perm_lut8(
        hix2_v7_perm_lut8(lut3, lut2, m_o),
        hix2_v7_perm_lut8(lut1, lut0, m_o),
        s_o);

    q03 = hix2_v7_perm_lut8(q_o, q_e, 0x05010400u);
    q47 = hix2_v7_perm_lut8(q_o, q_e, 0x07030602u);
}

static inline uint32_t hix2_v7_decode_mxfp_e2m1_4(uint32_t x24, uint32_t phase) {
    const uint32_t a = mul24(x24 & 0xFFFFFFu, kHix2V7U24K0[phase & 3u]);
    const uint32_t m_sel = (a >> 4) & 0x07070707u;
    const uint32_t lo = hix2_v7_perm_lut8(HIX2_HI2V7_E2M1_LUT_W1, HIX2_HI2V7_E2M1_LUT_W0, m_sel);
    const uint32_t hi = hix2_v7_perm_lut8(HIX2_HI2V7_E2M1_LUT_W3, HIX2_HI2V7_E2M1_LUT_W2, m_sel);
    const uint32_t s_sel = ((a >> 5) & 0x04040404u) | 0x03020100u;
    return hix2_v7_perm_lut8(hi, lo, s_sel);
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
    const uint32_t ia = (a >> 5) & 0x07070707u;
    const uint32_t ib = (a >> 1) & 0x07070707u;
    const uint32_t va = hix2_metal_v_perm_lut(kHix2V6P3Lut[1], kHix2V6P3Lut[0], ia);
    const uint32_t vb = hix2_metal_v_perm_lut(kHix2V6P3Lut[3], kHix2V6P3Lut[2], ib);
    return ((va + vb + fw1 * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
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
        uint32_t l0, l1, l2, l3;
        hix2_v7_load_lut_words(desc, l0, l1, l2, l3);
        const uint32_t w = hix2_v7_load_word(codes, is_soa, 32u, kt, rt, n_rt, lane);
        hix2_v7_decode_w4nl_8(w, l0, l1, l2, l3, q03, q47);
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
        int32_t dot = hix2_dot_i8x4_s16(q03, x_u32[x_col + 0u], 0);
        dot = hix2_dot_i8x4_s16(q47, x_u32[x_col + 1u], dot);
        acc += float(dot) * hix2_v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
    }

    acc += simd_shuffle_xor(acc, ushort(1u));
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
                dot_qx = hix2_dot_i8x4_s16(qv, xv, dot_qx);
                sum_x = hix2_dot_i8x4_s16(0x01010101u, xv, sum_x);
            }
        }
        dot_qx += simd_shuffle_xor(dot_qx, ushort(16u));
        sum_x += simd_shuffle_xor(sum_x, ushort(16u));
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
                sum = hix2_dot_i8x4_s16(b_w[kk], a_w[kk], sum);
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
