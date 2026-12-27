// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HI2 v7.0 (hi2v7) Wave32 HIP Kernels (gfx1011 / gfx1030 / gfx1100):
//   - Normative spec: docs/specs/hi2-v7.md ("HI2BLOB7", input_major tile order)
//   - Strict <= 12 VALU/4w decode ceiling across all v7 codecs:
//       40: v7_w4nl_perm    (4.00 bpw, hardware-exact 6-VALU/4w v_perm_b32 LUT16)
//       41: v7_mxfp_e2m1_k2 (2.00 bpw, circular L=24 umul24 + 2x OCP E2M1 LUT16)
//       42: v7_mxfp_e2m1_k3 (3.00 bpw, circular L=24 umul24 + 2x OCP E2M1 LUT16)
//       43: v7_draft_u2     (2.00 bpw + g128 asymmetric scale/zp)
//   - Uses hix2_kir::kir_load_u4_nt_view / kir_load_u32_nt_view for NON_TEMPORAL
//     MALL protection (no direct __builtin_nontemporal_load on gfx1030).
//   - Zero LDS, zero flat_load_/flat_store_, zero relocations, 0v/0s spill.
//   - Fused MicroExpU4 + QadDeltaOverlay (qad_scale_mult) + OutlierStrip epilogue.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_hi2_v6.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"

namespace {

static_assert(HIX2_HI2V7_W4NL_LUT_W0 == 0x261A1005u, "W4NL LUT W0");
static_assert(HIX2_HI2V7_W4NL_LUT_W1 == 0x72554233u, "W4NL LUT W1");
static_assert(HIX2_HI2V7_W4NL_LUT_W2 == 0xDAE6F0FBu, "W4NL LUT W2");
static_assert(HIX2_HI2V7_W4NL_LUT_W3 == 0x8EABBECDu, "W4NL LUT W3");
static_assert(HIX2_HI2V7_E2M1_LUT_W0 == 0x03020100u, "E2M1 LUT W0");
static_assert(HIX2_HI2V7_E2M1_LUT_W1 == 0x0C080604u, "E2M1 LUT W1");
static_assert(HIX2_HI2V7_E2M1_LUT_W2 == 0xFDFEFF00u, "E2M1 LUT W2");
static_assert(HIX2_HI2V7_E2M1_LUT_W3 == 0xF4F8FAFCu, "E2M1 LUT W3");

// Relocation-free canonical HI2 v6/v7 U24 MCG multipliers (matches src/loader/hi2_v6.zig).
__device__ __forceinline__ uint32_t v7_u24_k0(uint32_t phase) {
    switch (phase & 3u) {
        case 0u: return 0x9C08B7u;
        case 1u: return 0x21C301u;
        case 2u: return 0xBE79B1u;
        default: return 0x93FDEDu;
    }
}

__device__ __forceinline__ uint32_t v7_bpermute_u32(uint32_t val, uint32_t src_lane) {
    return hix2_kir::kir_bpermute_lane(src_lane, val);
}

__device__ __forceinline__ uint32_t v7_umul24(uint32_t x, uint32_t k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_umul24)
    return __builtin_amdgcn_umul24(x, k);
#else
    return (x & 0xFFFFFFu) * (k & 0xFFFFFFu);
#endif
#else
    return (x & 0xFFFFFFu) * (k & 0xFFFFFFu);
#endif
}

// Hardware-exact RDNA1/2/3 16-entry signed int8 LUT decode (6 VALU/4w).
// All v_perm_b32 selectors stay strictly in 0..7 to avoid the AMD sel>=13 -> 0xFF trap.
__device__ __forceinline__ uint32_t v7_lut16_decode4(
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    uint32_t idx4) {
    const uint32_t m_sel = idx4 & 0x07070707u;
    const uint32_t lo = hix2_v_perm_u32(lut1, lut0, m_sel);
    const uint32_t hi = hix2_v_perm_u32(lut3, lut2, m_sel);
    const uint32_t s_sel = ((idx4 >> 1) & 0x04040404u) | 0x03020100u;
    return hix2_v_perm_u32(hi, lo, s_sel);
}

// Decodes 8 LE 4-bit nibbles from one v7_w4nl_perm word into contiguous [q0..q3], [q4..q7]
// (7.5 VALU/4w including interleave; strictly <= 12 VALU/4w).
__device__ __forceinline__ void v7_decode_w4nl_8(
    uint32_t w,
    uint32_t lut0,
    uint32_t lut1,
    uint32_t lut2,
    uint32_t lut3,
    uint32_t& q03,
    uint32_t& q47) {
    const uint32_t m_e = w & 0x07070707u;
    const uint32_t s_e = ((w >> 1) & 0x04040404u) | 0x03020100u;
    const uint32_t lo_e = hix2_v_perm_u32(lut1, lut0, m_e);
    const uint32_t hi_e = hix2_v_perm_u32(lut3, lut2, m_e);
    const uint32_t q_e = hix2_v_perm_u32(hi_e, lo_e, s_e);

    const uint32_t m_o = (w >> 4) & 0x07070707u;
    const uint32_t s_o = ((w >> 5) & 0x04040404u) | 0x03020100u;
    const uint32_t lo_o = hix2_v_perm_u32(lut1, lut0, m_o);
    const uint32_t hi_o = hix2_v_perm_u32(lut3, lut2, m_o);
    const uint32_t q_o = hix2_v_perm_u32(hi_o, lo_o, s_o);

    q03 = hix2_v_perm_u32(q_o, q_e, 0x05010400u);
    q47 = hix2_v_perm_u32(q_o, q_e, 0x07030602u);
}

// Decodes 4 values of 2x OCP E2M1 from 24-bit trellis state window (8 VALU/4w, strictly <= 12).
__device__ __forceinline__ uint32_t v7_decode_mxfp_e2m1_4(uint32_t x24, uint32_t phase) {
    const uint32_t a = v7_umul24(x24, v7_u24_k0(phase));
    const uint32_t m_sel = (a >> 4) & 0x07070707u;
    const uint32_t lo = hix2_v_perm_u32(HIX2_HI2V7_E2M1_LUT_W1, HIX2_HI2V7_E2M1_LUT_W0, m_sel);
    const uint32_t hi = hix2_v_perm_u32(HIX2_HI2V7_E2M1_LUT_W3, HIX2_HI2V7_E2M1_LUT_W2, m_sel);
    const uint32_t s_sel = ((a >> 5) & 0x04040404u) | 0x03020100u;
    return hix2_v_perm_u32(hi, lo, s_sel);
}

// Unpacks 4 consecutive 2-bit unsigned codes {0,1,2,3} from byte-aligned shift_bits in {0,8,16,24}.
__device__ __forceinline__ uint32_t v7_decode_draft_u2_4(uint32_t w, uint32_t shift_bits) {
    const uint32_t s = w >> shift_bits;
    return (s & 0x03u) |
           ((s & 0x0Cu) << 6) |
           ((s & 0x30u) << 12) |
           ((s & 0xC0u) << 18);
}

template <uint32_t NWORDS, uint32_t KS>
__device__ __forceinline__ uint32_t v7_extract_mxfp_window24(uint32_t tile_w, uint32_t t) {
    constexpr uint32_t kBc = 64u * KS;
    const uint32_t end_bit = (t + 1u) * KS;
    uint32_t start_bit = end_bit + (kBc - 24u);
    if (start_bit >= kBc) start_bit -= kBc;
    const uint32_t w0_idx = start_bit >> 5;
    const uint32_t w1_idx = (w0_idx + 1u == NWORDS) ? 0u : (w0_idx + 1u);
    const uint32_t sh = start_bit & 31u;
    const uint32_t hi_w = v7_bpermute_u32(tile_w, w0_idx);
    const uint32_t lo_w = v7_bpermute_u32(tile_w, w1_idx);
    return (sh == 0u) ? (hi_w >> 8) : (((hi_w << sh) | (lo_w >> (32u - sh))) >> 8);
}

// Loads one 16x16 input_major tile word for the calling lane using NON_TEMPORAL raw buffer views.
// AoS aligned paths emit coalesced b128 kir_load_u4_nt_view + ds_bpermute (zero LDS).
// SoA / unaligned paths emit kir_load_u32_nt_view (zero direct __builtin_nontemporal_load on gfx1030).
template <uint32_t NWORDS>
__device__ __forceinline__ uint32_t v7_load_tile_word(
    G_CPTR(uint32_t) codes_base,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane) {
    static_assert((NWORDS & 3u) == 0u && NWORDS <= 32u, "v7 NWORDS must be multiple of 4 <= 32");
    if (is_soa) {
        if (lane >= NWORDS) return 0u;
        const size_t off = (static_cast<size_t>(kt) * NWORDS + lane) * n_rt + rt;
        return hix2_kir::kir_load_u32_nt_view(codes_base + off, view, use_slc);
    }
    const size_t tile_off = (static_cast<size_t>(kt) * n_rt + rt) * NWORDS;
    if (aligned_aos) {
        constexpr uint32_t kQuads = NWORDS >> 2;
        hix2_kir::kir_u32x4 v = {0u, 0u, 0u, 0u};
        if (lane < kQuads) {
            G_CPTR(hix2_kir::kir_u32x4) p4 =
                reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(codes_base + tile_off) + lane;
            v = hix2_kir::kir_load_u4_nt_view(p4, view, use_slc);
        }
        const uint32_t src_q = (lane < NWORDS) ? (lane >> 2) : 0u;
        const uint32_t comp = lane & 3u;
        const uint32_t c0 = v7_bpermute_u32(v[0], src_q);
        const uint32_t c1 = v7_bpermute_u32(v[1], src_q);
        const uint32_t c2 = v7_bpermute_u32(v[2], src_q);
        const uint32_t c3 = v7_bpermute_u32(v[3], src_q);
        uint32_t out = (comp == 0u) ? c0 : c1;
        out = (comp == 2u) ? c2 : out;
        out = (comp == 3u) ? c3 : out;
        return (lane < NWORDS) ? out : 0u;
    }
    if (lane >= NWORDS) return 0u;
    return hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + lane, view, use_slc);
}

__device__ __forceinline__ float v7_micro_exp_pow2_f32(
    G_CPTR(uint8_t) exp_u4,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t kt) {
    if (blk_k == 0u || exp_u4 == nullptr) return 1.0f;
    const uint32_t shift = (blk_k == 32u) ? 5u : 6u;
    const size_t row_bytes = static_cast<size_t>(k_cols >> (shift + 1u));
    const size_t blk_idx = static_cast<size_t>((kt << 4) >> shift);
    const uint8_t byte = exp_u4[static_cast<size_t>(r) * row_bytes + (blk_idx >> 1)];
    const uint32_t delta = ((blk_idx & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4);
    return __builtin_bit_cast(float, (127u - delta) << 23);
}

__device__ __forceinline__ float v7_load_x_raw_elem(
    uint64_t x_raw_va,
    uint32_t m,
    uint32_t x_raw_stride,
    uint32_t col,
    bool x_raw_f32) {
    const size_t off = static_cast<size_t>(m) * x_raw_stride + col;
    if (x_raw_f32) {
        return reinterpret_cast<G_CPTR(float)>(x_raw_va)[off];
    }
    return hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(x_raw_va)[off]);
}

__device__ __forceinline__ float v7_outlier_dot_f32(
    G_CPTR(Hix2Hi2V7Desc) desc,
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
    G_CPTR(uint16_t) out_idx = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
    G_CPTR(int8_t) out_w = reinterpret_cast<G_CPTR(int8_t)>(desc->out_w_va) + static_cast<size_t>(r) * k_out;
    G_CPTR(uint16_t) out_sc = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
    float acc = 0.0f;
    for (uint32_t j = 0u; j < k_out; ++j) {
        const uint32_t col = static_cast<uint32_t>(out_idx[j]);
        acc += static_cast<float>(out_w[j]) * v7_load_x_raw_elem(x_raw_va, m, x_raw_stride, col, x_raw_f32);
    }
    return acc * hix2_h_bits2f(out_sc[r]);
}

__device__ __forceinline__ float v7_qad_scale_mult(G_CPTR(Hix2Hi2V7Desc) desc, uint32_t r) {
    if (desc->qad_scale_mult_va == 0ull) return 1.0f;
    return reinterpret_cast<G_CPTR(float)>(desc->qad_scale_mult_va)[r];
}

__device__ __forceinline__ void v7_store_out_elem(
    uint64_t out_va,
    size_t idx,
    float val,
    bool out_f32) {
    if (out_f32) {
        reinterpret_cast<G_PTR(float)>(out_va)[idx] = val;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[idx] = hix2_f2h_bits(val);
    }
}

__device__ __forceinline__ void v7_load_lut_words(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint32_t& l0,
    uint32_t& l1,
    uint32_t& l2,
    uint32_t& l3) {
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

template <int CID, int BM>
__device__ __forceinline__ void v7_gemm_m_tile_w4nl_impl(Hix2Hi2V7MatmulArgs args) {
    static_assert(CID == HIX2_HI2V7_CID_W4NL_PERM, "expected v7_w4nl_perm");
    const uint32_t lane = threadIdx.x;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * 32ull * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    const uint32_t blk_k = desc->blk_k;

    uint32_t l0, l1, l2, l3;
    v7_load_lut_words(desc, l0, l1, l2, l3);

    const uint32_t row_in = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t x_row_u32 = x_stride >> 2;

    float acc[BM];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0.0f;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t w = v7_load_tile_word<32u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
        uint32_t q03, q47;
        v7_decode_w4nl_8(w, l0, l1, l2, l3, q03, q47);
        const float p2 = v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
        const uint32_t x_col_u32 = (kt << 2) + (half << 1);
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const uint32_t m = m0 + static_cast<uint32_t>(mi);
            if (m < args.m_tokens) {
                const uint32_t xv0 = x_u32[static_cast<size_t>(m) * x_row_u32 + x_col_u32 + 0u];
                const uint32_t xv1 = x_u32[static_cast<size_t>(m) * x_row_u32 + x_col_u32 + 1u];
                int32_t dot = hix2_kir::kir_dot4_i8(q03, xv0, 0);
                dot = hix2_kir::kir_dot4_i8(q47, xv1, dot);
                acc[mi] += static_cast<float>(dot) * p2;
            }
        }
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);

    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        const float s = hix2_dpp_add_step<1>(acc[mi]);
        const uint32_t m = m0 + static_cast<uint32_t>(mi);
        if (half == 0u && m < args.m_tokens && r < r_total) {
            float val = s * x_sc[m] * rscale;
            val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
            v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
        }
    }
}

template <uint32_t NWORDS, uint32_t KS, int BM>
__device__ __forceinline__ void v7_gemm_m_tile_mxfp_impl(Hix2Hi2V7MatmulArgs args) {
    const uint32_t lane = threadIdx.x;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * NWORDS * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    const uint32_t blk_k = desc->blk_k;

    const uint32_t row_in = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t t0 = lane << 1;
    const uint32_t t1 = t0 + 1u;
    const uint32_t x_row_u32 = x_stride >> 2;

    float acc[BM];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0.0f;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t tw = v7_load_tile_word<NWORDS>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
        const uint32_t xw0 = v7_extract_mxfp_window24<NWORDS, KS>(tw, t0);
        const uint32_t xw1 = v7_extract_mxfp_window24<NWORDS, KS>(tw, t1);
        const uint32_t q03 = v7_decode_mxfp_e2m1_4(xw0, t0 & 3u);
        const uint32_t q47 = v7_decode_mxfp_e2m1_4(xw1, t1 & 3u);
        const float p2 = v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
        const uint32_t x_col_u32 = (kt << 2) + (half << 1);
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const uint32_t m = m0 + static_cast<uint32_t>(mi);
            if (m < args.m_tokens) {
                const uint32_t xv0 = x_u32[static_cast<size_t>(m) * x_row_u32 + x_col_u32 + 0u];
                const uint32_t xv1 = x_u32[static_cast<size_t>(m) * x_row_u32 + x_col_u32 + 1u];
                int32_t dot = hix2_kir::kir_dot4_i8(q03, xv0, 0);
                dot = hix2_kir::kir_dot4_i8(q47, xv1, dot);
                acc[mi] += static_cast<float>(dot) * p2;
            }
        }
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);

    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        const float s = hix2_dpp_add_step<1>(acc[mi]);
        const uint32_t m = m0 + static_cast<uint32_t>(mi);
        if (half == 0u && m < args.m_tokens && r < r_total) {
            float val = s * x_sc[m] * rscale;
            val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
            v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
        }
    }
}

// Variable-width input_major loader for v6.2 lattice codecs (n_words in {22,24,26,28,30,32,34}).
__device__ __forceinline__ void v7_load_tile_words_var(
    G_CPTR(uint32_t) codes_base,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    uint32_t use_slc,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t& w_lo,
    uint32_t& w_hi) {
    if (is_soa) {
        const size_t base = static_cast<size_t>(kt) * n_words;
        w_lo = (lane < n_words)
            ? hix2_kir::kir_load_u32_nt_view(codes_base + (base + lane) * n_rt + rt, view, use_slc)
            : 0u;
        w_hi = (32u + lane < n_words)
            ? hix2_kir::kir_load_u32_nt_view(codes_base + (base + 32u + lane) * n_rt + rt, view, use_slc)
            : 0u;
    } else {
        const size_t tile_off = (static_cast<size_t>(kt) * n_rt + rt) * n_words;
        w_lo = (lane < n_words)
            ? hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + lane, view, use_slc)
            : 0u;
        w_hi = (32u + lane < n_words)
            ? hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + 32u + lane, view, use_slc)
            : 0u;
    }
}

__device__ __forceinline__ void v7_load_plain8_pair(
    G_CPTR(uint32_t) codes_base,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    uint32_t use_slc,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t& q03,
    uint32_t& q47) {
    const uint32_t i0 = lane << 1;
    if (is_soa) {
        const size_t base = static_cast<size_t>(kt) * 64u;
        q03 = hix2_kir::kir_load_u32_nt_view(codes_base + (base + i0) * n_rt + rt, view, use_slc);
        q47 = hix2_kir::kir_load_u32_nt_view(codes_base + (base + i0 + 1u) * n_rt + rt, view, use_slc);
    } else {
        const size_t tile_off = (static_cast<size_t>(kt) * n_rt + rt) * 64u;
        q03 = hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + i0, view, use_slc);
        q47 = hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + i0 + 1u, view, use_slc);
    }
}

// Reuses kHix2V6P3Lut[0..3] / kHix2V6U24K0 for u24_p3sum_k3p5 (cid=38, n_words=28, ks=10, f=1, d=12).
__device__ __forceinline__ uint32_t v7_decode_p3_f1_d12(
    uint32_t x_win,
    uint32_t fw1,
    uint32_t k) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t ia = (a >> 5) & 0x07070707u;
    const uint32_t ib = (a >> 1) & 0x07070707u;
    const uint32_t va = hix2_v_perm_u32(kHix2V6P3Lut[1], kHix2V6P3Lut[0], ia);
    const uint32_t vb = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], ib);
    // va+vb in [69..187], fw1*24 in {0,24} => (va+vb+fw1*24 - 12) in [57..199], exact [-71..+71]+128.
    return ((va + vb + fw1 * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
}

__device__ __forceinline__ void v7_decode_cid38_pre(
    uint32_t ln,
    uint32_t w_lo,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    int s0 = static_cast<int>((2u * ln + 1u) * 10u) - 24;
    if (s0 < 0) s0 += 640;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - 10u;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : __builtin_amdgcn_alignbit(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : __builtin_amdgcn_alignbit(wa, wb, sh1)) & 0xFFFFFFu;
    const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, 20u + (ln >> 2));
    const uint32_t fsb = (ln & 3u) * 2u;
    const uint32_t fw0 = (f_raw >> fsb) & 0x01010101u;
    const uint32_t fw1 = (f_raw >> (fsb + 1u)) & 0x01010101u;
    const uint32_t h = ln & 1u;
    q0_out = v7_decode_p3_f1_d12(x0, fw0, h ? kHix2V6U24K0[2] : kHix2V6U24K0[0]);
    q1_out = v7_decode_p3_f1_d12(x1, fw1, h ? kHix2V6U24K0[3] : kHix2V6U24K0[1]);
}

__device__ __forceinline__ void v7_decode_v6_tri_pair(
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    uint32_t use_slc,
    uint32_t cid,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t& q03,
    uint32_t& q47) {
    uint32_t w_lo = 0u, w_hi = 0u;
    v7_load_tile_words_var(codes, view, is_soa, use_slc, n_words, kt, rt, n_rt, lane, w_lo, w_hi);
    if (cid == 5u) {
        hix2_v6_decode_cid5_pre(lane, w_lo, q03, q47);
    } else if (cid == 6u) {
        hix2_v6_decode_cid6_pre(lane, w_lo, q03, q47);
    } else if (cid == 9u) {
        hix2_v6_decode_cid9_pre(lane, w_lo, q03, q47);
    } else {
        hix2_v6_decode_cid10_pre_w(lane, w_lo, w_hi, q03, q47);
    }
}

__device__ __forceinline__ void v7_decode_v6_p3sum_pair(
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    uint32_t use_slc,
    uint32_t cid,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t& q03,
    uint32_t& q47) {
    uint32_t w_lo = 0u, w_hi = 0u;
    v7_load_tile_words_var(codes, view, is_soa, use_slc, n_words, kt, rt, n_rt, lane, w_lo, w_hi);
    if (cid == 17u) {
        hix2_v6_decode_cid17_pre(lane, w_lo, q03, q47);
    } else if (cid == 18u) {
        hix2_v6_decode_cid18_pre(lane, w_lo, q03, q47);
    } else {
        v7_decode_cid38_pre(lane, w_lo, q03, q47);
    }
}

// MODE: 0 = v6_tri {5,6,9,10}, 1 = v6_p3sum {17,18,38}, 2 = plain8 {23}
template <int MODE, int BM>
__device__ __forceinline__ void v7_gemm_m_tile_v6_impl(Hix2Hi2V7MatmulArgs args) {
    const uint32_t lane = threadIdx.x;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens) return;

    const uint32_t cid = static_cast<uint32_t>(desc->uniform_cid);
    const uint32_t n_words = (MODE == 2) ? 64u : desc->n_words;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    const uint32_t blk_k = desc->blk_k;

    const uint32_t row_in = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t x_row_u32 = x_stride >> 2;

    float acc[BM];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0.0f;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        uint32_t q03 = 0u, q47 = 0u;
        if constexpr (MODE == 0) {
            v7_decode_v6_tri_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        } else if constexpr (MODE == 1) {
            v7_decode_v6_p3sum_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        } else {
            v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, rt, n_rt, lane, q03, q47);
        }
        const float p2 = v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
        const uint32_t x_col_u32 = (kt << 2) + (half << 1);
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const uint32_t m = m0 + static_cast<uint32_t>(mi);
            if (m < args.m_tokens) {
                const uint32_t xv0 = x_u32[static_cast<size_t>(m) * x_row_u32 + x_col_u32 + 0u];
                const uint32_t xv1 = x_u32[static_cast<size_t>(m) * x_row_u32 + x_col_u32 + 1u];
                int32_t dot = hix2_kir::kir_dot4_i8(q03, xv0, 0);
                dot = hix2_kir::kir_dot4_i8(q47, xv1, dot);
                acc[mi] += static_cast<float>(dot) * p2;
            }
        }
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);

    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        const float s = hix2_dpp_add_step<1>(acc[mi]);
        const uint32_t m = m0 + static_cast<uint32_t>(mi);
        if (half == 0u && m < args.m_tokens && r < r_total) {
            float val = s * x_sc[m] * rscale;
            val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
            v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
        }
    }
}

__device__ __forceinline__ bool v7_decode_tile_pair(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    uint32_t cid,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt_total,
    uint32_t row_in,
    uint32_t half,
    uint32_t lane,
    uint32_t& q03,
    uint32_t& q47) {
    if (cid == HIX2_HI2V7_CID_W4NL_PERM) {
        uint32_t l0, l1, l2, l3;
        v7_load_lut_words(desc, l0, l1, l2, l3);
        const uint32_t w = v7_load_tile_word<32u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt_total, lane);
        v7_decode_w4nl_8(w, l0, l1, l2, l3, q03, q47);
        return true;
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K2) {
        const uint32_t tw = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt_total, lane);
        const uint32_t t0 = lane << 1;
        q03 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<16u, 8u>(tw, t0), t0 & 3u);
        q47 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<16u, 8u>(tw, t0 + 1u), (t0 + 1u) & 3u);
        return true;
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K3) {
        const uint32_t tw = v7_load_tile_word<24u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt_total, lane);
        const uint32_t t0 = lane << 1;
        q03 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<24u, 12u>(tw, t0), t0 & 3u);
        q47 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<24u, 12u>(tw, t0 + 1u), (t0 + 1u) & 3u);
        return true;
    } else if (cid == HIX2_HI2V7_CID_DRAFT_U2) {
        const uint32_t tw = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt_total, lane);
        const uint32_t w_row = v7_bpermute_u32(tw, row_in);
        const uint32_t sh = half << 4;
        q03 = v7_decode_draft_u2_4(w_row, sh);
        q47 = v7_decode_draft_u2_4(w_row, sh + 8u);
        return true;
    } else if (cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        v7_decode_v6_tri_pair(codes, view, is_soa, use_slc, cid, desc->n_words, kt, rt, n_rt_total, lane, q03, q47);
        return true;
    } else if (cid == 17u || cid == 18u || cid == 38u) {
        v7_decode_v6_p3sum_pair(codes, view, is_soa, use_slc, cid, desc->n_words, kt, rt, n_rt_total, lane, q03, q47);
        return true;
    } else if (cid == HIX2_HI2V7_CID_PLAIN8) {
        v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, rt, n_rt_total, lane, q03, q47);
        return true;
    }
    return false;
}

__device__ __forceinline__ int v7_clamp_i4(int q) {
    return (q < -8) ? -8 : ((q > 7) ? 7 : q);
}

__device__ __forceinline__ int32_t v7_unpack_i8_byte(uint32_t w, uint32_t idx) {
    return static_cast<int32_t>(static_cast<int8_t>((w >> (idx << 3)) & 0xFFu));
}

__device__ __forceinline__ uint32_t v7_i8x4_amax(uint32_t w) {
    uint32_t m = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const int32_t v = v7_unpack_i8_byte(w, i);
        const uint32_t av = static_cast<uint32_t>(v < 0 ? -v : v);
        m = (av > m) ? av : m;
    }
    return m;
}

__device__ __forceinline__ uint32_t v7_pack_i8x8_to_i4(
    uint32_t q03,
    uint32_t q47,
    float inv,
    int32_t& sq_acc) {
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const int q = v7_clamp_i4(static_cast<int>(rintf(static_cast<float>(v7_unpack_i8_byte(q03, i)) * inv)));
        sq_acc += q;
        out |= (static_cast<uint32_t>(q) & 0xFu) << (i << 2);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const int q = v7_clamp_i4(static_cast<int>(rintf(static_cast<float>(v7_unpack_i8_byte(q47, i)) * inv)));
        sq_acc += q;
        out |= (static_cast<uint32_t>(q) & 0xFu) << ((i + 4u) << 2);
    }
    return out;
}

__device__ __forceinline__ uint32_t v7_pack_affine8_to_i4(
    uint32_t q03,
    uint32_t q47,
    float sc_f,
    float zp_f,
    float inv,
    int32_t& sq_acc) {
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float val = fmaf(sc_f, static_cast<float>(v7_unpack_i8_byte(q03, i)), zp_f);
        const int q = v7_clamp_i4(static_cast<int>(rintf(val * inv)));
        sq_acc += q;
        out |= (static_cast<uint32_t>(q) & 0xFu) << (i << 2);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float val = fmaf(sc_f, static_cast<float>(v7_unpack_i8_byte(q47, i)), zp_f);
        const int q = v7_clamp_i4(static_cast<int>(rintf(val * inv)));
        sq_acc += q;
        out |= (static_cast<uint32_t>(q) & 0xFu) << ((i + 4u) << 2);
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Tile Decoder (`hix2_v7_decode_to_i8`)
//    Grid: (ns / 16, k_cols / 16, 1), Block: (32, 1, 1), zero LDS
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void hix2_v7_decode_to_i8(Hix2Hi2V7DecodeI8Args args) {
    const uint32_t lane = threadIdx.x;
    const uint32_t rt_local = blockIdx.x;
    const uint32_t kt = blockIdx.y;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t n_rt_local = args.ns >> 4;
    const uint32_t n_rt_total = desc->r_total >> 4;
    const uint32_t n_kt = desc->k_cols >> 4;
    if (rt_local >= n_rt_local || kt >= n_kt) return;

    const uint32_t rt = (args.r0 >> 4) + rt_local;
    const uint32_t k_cols = desc->k_cols;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt_total * desc->n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_PTR(uint32_t) out_u32 = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va);
    const uint32_t out_row_u32 = k_cols >> 2;
    const uint32_t row_in = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t dst_row = (rt_local << 4) + row_in;
    const size_t dst_off = static_cast<size_t>(dst_row) * out_row_u32 + (kt << 2) + (half << 1);

    const uint32_t cid = static_cast<uint32_t>(desc->uniform_cid);
    uint32_t q03 = 0u, q47 = 0u;
    if (v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt, rt, n_rt_total, row_in, half, lane, q03, q47)) {
        out_u32[dst_off + 0u] = q03;
        out_u32[dst_off + 1u] = q47;
    }
}

// ---------------------------------------------------------------------------
// 1b. Two-Pass W4A4 Weight Decoder (`hix2_hi2_v7_decode_to_i4_g32`)
//     Decodes two adjacent 16x16 input_major tiles (one g32 group per row)
//     directly into `w4a4_prefill.hip` wire layout:
//       wq[ns, K/8] uint32 (8 LE signed int4 codes per word, [-8, 7])
//       ws[ns, K/32] f16   (per-row, g32 weight scale)
//       sumq[ns, K/32] i16 (sum of 32 signed int4 codes in [-256, 224])
//     Grid: (ns / 16, k_cols / 32, 1), Block: (32, 1, 1), zero LDS
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void hix2_hi2_v7_decode_to_i4_g32(Hix2Hi2V7DecodeI4Args args) {
    const uint32_t lane = threadIdx.x;
    const uint32_t rt_local = blockIdx.x;
    const uint32_t g = blockIdx.y;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt_local = args.ns >> 4;
    const uint32_t n_rt_total = desc->r_total >> 4;
    const uint32_t n_grp = k_cols >> 5;
    if (rt_local >= n_rt_local || g >= n_grp || (k_cols & 31u) != 0u) return;

    const uint32_t n_kt = k_cols >> 4;
    const uint32_t rt = (args.r0 >> 4) + rt_local;
    const uint32_t kt0 = g << 1;
    const uint32_t kt1 = kt0 + 1u;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt_total * desc->n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);

    const uint32_t row_in = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t dst_row = (rt_local << 4) + row_in;
    const uint32_t r_global = (rt << 4) + row_in;
    const uint32_t cid = static_cast<uint32_t>(desc->uniform_cid);

    uint32_t a03 = 0u, a47 = 0u, b03 = 0u, b47 = 0u;
    const bool ok0 = v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt0, rt, n_rt_total, row_in, half, lane, a03, a47);
    const bool ok1 = v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt1, rt, n_rt_total, row_in, half, lane, b03, b47);
    if (!ok0 || !ok1) return;

    uint16_t ws_h = 0u;
    uint32_t u_a = 0u, u_b = 0u;
    int32_t sq = 0;

    if (cid == HIX2_HI2V7_CID_DRAFT_U2) {
        if (desc->blk_k != 0u || desc->draft_scale_va == 0ull || desc->draft_zp_va == 0ull) return;
        const uint32_t n_grp128 = k_cols >> 7;
        const size_t ds_idx = static_cast<size_t>(r_global) * n_grp128 + (g >> 2);
        const float sc_f = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_scale_va)[ds_idx]);
        const float zp_f = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_zp_va)[ds_idx]);
        float amax_f = 0.0f;
        const uint32_t words[4] = { a03, a47, b03, b47 };
        #pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
            #pragma unroll
            for (uint32_t bi = 0u; bi < 4u; ++bi) {
                const float v = fabsf(fmaf(sc_f, static_cast<float>(v7_unpack_i8_byte(words[wi], bi)), zp_f));
                amax_f = fmaxf(amax_f, v);
            }
        }
        amax_f = fmaxf(amax_f, hix2_kir::shfl_xor_f32<1>(amax_f));
        float inv = 0.0f;
        if (amax_f > 0.0f && isfinite(amax_f)) {
            float ws_f = amax_f * (1.0f / 7.0f);
            if (ws_f > 65504.0f) ws_f = 65504.0f;
            ws_h = hix2_f2h_bits(ws_f);
            const float s_q = hix2_h_bits2f(ws_h);
            if (s_q > 0.0f && isfinite(s_q)) inv = 1.0f / s_q;
            else ws_h = 0u;
        }
        if (inv > 0.0f) {
            u_a = v7_pack_affine8_to_i4(a03, a47, sc_f, zp_f, inv, sq);
            u_b = v7_pack_affine8_to_i4(b03, b47, sc_f, zp_f, inv, sq);
        }
    } else {
        G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
        const float p2 = v7_micro_exp_pow2_f32(exp_u4, r_global, k_cols, desc->blk_k, kt0);
        uint32_t amax_i = v7_i8x4_amax(a03);
        const uint32_t m1 = v7_i8x4_amax(a47);
        const uint32_t m2 = v7_i8x4_amax(b03);
        const uint32_t m3 = v7_i8x4_amax(b47);
        amax_i = (m1 > amax_i) ? m1 : amax_i;
        amax_i = (m2 > amax_i) ? m2 : amax_i;
        amax_i = (m3 > amax_i) ? m3 : amax_i;
        const uint32_t peer_max = hix2_kir::shfl_xor_u32<1>(amax_i);
        amax_i = (peer_max > amax_i) ? peer_max : amax_i;

        float inv = 0.0f;
        const float amax_f = static_cast<float>(amax_i) * p2;
        if (amax_f > 0.0f && isfinite(amax_f)) {
            float ws_f = amax_f * (1.0f / 7.0f);
            if (ws_f > 65504.0f) ws_f = 65504.0f;
            ws_h = hix2_f2h_bits(ws_f);
            const float s_q = hix2_h_bits2f(ws_h);
            if (s_q > 0.0f && isfinite(s_q)) inv = p2 / s_q;
            else ws_h = 0u;
        }
        if (inv > 0.0f) {
            u_a = v7_pack_i8x8_to_i4(a03, a47, inv, sq);
            u_b = v7_pack_i8x8_to_i4(b03, b47, inv, sq);
        }
    }

    const uint32_t u1 = hix2_kir::shfl_xor_u32<1>(u_a);
    const uint32_t u3 = hix2_kir::shfl_xor_u32<1>(u_b);
    sq += hix2_kir::shfl_xor_i32<1>(sq);

    if (half == 0u) {
        const size_t gi = static_cast<size_t>(dst_row) * n_grp + g;
        G_PTR(uint32_t) wq = reinterpret_cast<G_PTR(uint32_t)>(args.wq_va) + gi * 4u;
        *reinterpret_cast<G_PTR(uint4)>(wq) = make_uint4(u_a, u1, u_b, u3);
        reinterpret_cast<G_PTR(uint16_t)>(args.ws_va)[gi] = ws_h;
        reinterpret_cast<G_PTR(int16_t)>(args.sumq_va)[gi] = static_cast<int16_t>(sq);
    }
}

// ---------------------------------------------------------------------------
// 2. Decode GEMVs (zero LDS, 1 Wave32 per [rt, m])
//    Grid: (r_total / 16, m_tokens, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_w4nl_perm(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_w4nl_impl<HIX2_HI2V7_CID_W4NL_PERM, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_mxfp_e2m1_k2(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_mxfp_impl<16u, 8u, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_mxfp_e2m1_k3(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_mxfp_impl<24u, 12u, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_draft_u2(Hix2Hi2V7MatmulArgs args) {
    const uint32_t lane = threadIdx.x;
    const uint32_t rt = blockIdx.x;
    const uint32_t m = blockIdx.y;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_grp = k_cols >> 7;
    if (rt >= n_rt || m >= args.m_tokens || desc->blk_k != 0u) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    const uint32_t n_kt = k_cols >> 4;
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * 16ull * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(m) * (x_stride >> 2);
    G_CPTR(uint16_t) draft_sc = reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_scale_va);
    G_CPTR(uint16_t) draft_zp = reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_zp_va);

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
            const uint32_t w_a = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt_a, rt, n_rt, lane);
            const uint32_t w_b = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt_a + 1u, rt, n_rt, lane);
            const uint32_t w_a_row = v7_bpermute_u32(w_a, row_in);
            const uint32_t w_b_row = v7_bpermute_u32(w_b, row_in);
            const uint32_t w_row = (kh == 0u) ? w_a_row : w_b_row;
            const uint32_t x_col = (kt_a + kh) << 2;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t qv = v7_decode_draft_u2_4(w_row, q << 3);
                const uint32_t xv = x_u32[x_col + q];
                dot_qx = hix2_kir::kir_dot4_i8(qv, xv, dot_qx);
                sum_x = hix2_kir::kir_dot4_i8(0x01010101u, xv, sum_x);
            }
        }
        dot_qx += hix2_shfl_xor_i32<16>(dot_qx);
        sum_x += hix2_shfl_xor_i32<16>(sum_x);
        if (kh == 0u && r < r_total) {
            const float sc_f = hix2_h_bits2f(draft_sc[static_cast<size_t>(r) * n_grp + g]);
            const float zp_f = hix2_h_bits2f(draft_zp[static_cast<size_t>(r) * n_grp + g]);
            acc_f32 += zp_f * static_cast<float>(sum_x) + sc_f * static_cast<float>(dot_qx);
        }
    }

    if (kh == 0u && r < r_total) {
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        float val = acc_f32 * x_sc[m] * v7_qad_scale_mult(desc, r);
        val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
        v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
    }
}

// ---------------------------------------------------------------------------
// 3. M-Tiled GEMMs (4 tokens per Wave32, 4x weight reuse, zero LDS)
//    Grid: (r_total / 16, ceil(m_tokens / 4), 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_w4nl_perm(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_w4nl_impl<HIX2_HI2V7_CID_W4NL_PERM, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_mxfp_e2m1_k2(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_mxfp_impl<16u, 8u, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_mxfp_e2m1_k3(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_mxfp_impl<24u, 12u, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_v6_tri(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_v6_impl<0, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_v6_p3sum(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_v6_impl<1, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_plain8(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_v6_impl<2, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_v6_tri(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_v6_impl<0, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_v6_p3sum(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_v6_impl<1, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_plain8(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_v6_impl<2, 4>(args);
}

// ---------------------------------------------------------------------------
// 4. Standalone Fused OutlierStrip + QadDeltaOverlay Epilogue
//    Grid: (ceil(r_total / 32), m_tokens, 1), Block: (32, 1, 1), zero LDS
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32) void hix2_v7_apply_epilogue(Hix2Hi2V7EpilogueArgs args) {
    const uint32_t r = blockIdx.x * 32u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = desc->r_total;
    if (r >= r_total || m >= args.m_tokens) return;

    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : desc->k_cols;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const size_t out_idx = static_cast<size_t>(m) * out_stride + r;

    float val = out_f32
        ? reinterpret_cast<G_CPTR(float)>(args.inout_va)[out_idx]
        : hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(args.inout_va)[out_idx]);
    val *= v7_qad_scale_mult(desc, r);
    val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
    v7_store_out_elem(args.inout_va, out_idx, val, out_f32);
}

// ---------------------------------------------------------------------------
// 5. OutlierStrip Activation Column Stripper (`hix2_v7_strip_outliers`)
//    Zeroes Tier-1 `out_idx` columns before FWHT + quant_act_i4 so massive
//    outlier spikes never inflate runtime `sa[m, g]`.
//    - Out-of-place (`x_clean_va != x_raw_va`):
//        Grid: (ceil(k_cols / 256), m_tokens, 1), Block: (256, 1, 1)
//    - In-place (`x_clean_va == x_raw_va`):
//        Grid: (1, m_tokens, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void hix2_v7_strip_outliers(Hix2Hi2V7StripOutliersArgs args) {
    const uint32_t m = blockIdx.y;
    if (m >= args.m_tokens || args.x_raw_va == 0ull || args.x_clean_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_out = static_cast<uint32_t>(desc->k_out);
    const uint32_t stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const bool x_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    G_CPTR(uint16_t) out_idx = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);

    const bool has_strip = (k_out > 0u && desc->out_idx_va != 0ull);
    const size_t row_off = static_cast<size_t>(m) * stride;

    if (blockIdx.x == 0u && has_strip && args.out_vals_va != 0ull) {
        for (uint32_t j = threadIdx.x; j < k_out; j += blockDim.x) {
            const uint32_t col = static_cast<uint32_t>(out_idx[j]);
            if (col < k_cols) {
                const size_t s_idx = row_off + col;
                const size_t d_idx = static_cast<size_t>(m) * k_out + j;
                if (x_f32) {
                    reinterpret_cast<G_PTR(uint32_t)>(args.out_vals_va)[d_idx] =
                        reinterpret_cast<G_CPTR(uint32_t)>(args.x_raw_va)[s_idx];
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(args.out_vals_va)[d_idx] =
                        reinterpret_cast<G_CPTR(uint16_t)>(args.x_raw_va)[s_idx];
                }
            }
        }
    }

    if (args.x_clean_va == args.x_raw_va) {
        if (blockIdx.x == 0u && has_strip) {
            for (uint32_t j = threadIdx.x; j < k_out; j += blockDim.x) {
                const uint32_t col = static_cast<uint32_t>(out_idx[j]);
                if (col < k_cols) {
                    const size_t d_idx = row_off + col;
                    if (x_f32) {
                        reinterpret_cast<G_PTR(uint32_t)>(args.x_clean_va)[d_idx] = 0u;
                    } else {
                        reinterpret_cast<G_PTR(uint16_t)>(args.x_clean_va)[d_idx] = 0u;
                    }
                }
            }
        }
        return;
    }

    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k_cols) return;
    bool is_outlier = false;
    if (has_strip) {
        for (uint32_t j = 0u; j < k_out; ++j) {
            if (col == static_cast<uint32_t>(out_idx[j])) is_outlier = true;
        }
    }
    const size_t idx = row_off + col;
    if (x_f32) {
        reinterpret_cast<G_PTR(uint32_t)>(args.x_clean_va)[idx] =
            is_outlier ? 0u : reinterpret_cast<G_CPTR(uint32_t)>(args.x_raw_va)[idx];
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(args.x_clean_va)[idx] =
            is_outlier ? 0u : reinterpret_cast<G_CPTR(uint16_t)>(args.x_raw_va)[idx];
    }
}
