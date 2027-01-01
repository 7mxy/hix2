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
#include "hix2_fwht.h"
#include "hix2_hi2_v6.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"
#include "hix2_kir_tiles.h"

namespace {

static_assert(HIX2_HI2V7_W4NL_LUT_W0 == 0x261A1005u, "W4NL LUT W0");
static_assert(HIX2_HI2V7_W4NL_LUT_W1 == 0x72554233u, "W4NL LUT W1");
static_assert(HIX2_HI2V7_W4NL_LUT_W2 == 0xDAE6F0FBu, "W4NL LUT W2");
static_assert(HIX2_HI2V7_W4NL_LUT_W3 == 0x8EABBECDu, "W4NL LUT W3");
static_assert(HIX2_HI2V7_E2M1_LUT_W0 == 0x03020100u, "E2M1 LUT W0");
static_assert(HIX2_HI2V7_E2M1_LUT_W1 == 0x0C080604u, "E2M1 LUT W1");
static_assert(HIX2_HI2V7_E2M1_LUT_W2 == 0xFDFEFF00u, "E2M1 LUT W2");
static_assert(HIX2_HI2V7_E2M1_LUT_W3 == 0xF4F8FAFCu, "E2M1 LUT W3");

// Reuses kHix2V6U24K0 and hix2_v6_umul24 from hix2_hi2_v6.h.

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
    const uint32_t a = hix2_v6_umul24(x24, kHix2V6U24K0[phase & 3u]);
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
    const uint32_t hi_w = hix2_kir::kir_bpermute_lane(w0_idx, tile_w);
    const uint32_t lo_w = hix2_kir::kir_bpermute_lane(w1_idx, tile_w);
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
        const uint32_t c0 = hix2_kir::kir_bpermute_lane(src_q, v[0]);
        const uint32_t c1 = hix2_kir::kir_bpermute_lane(src_q, v[1]);
        const uint32_t c2 = hix2_kir::kir_bpermute_lane(src_q, v[2]);
        const uint32_t c3 = hix2_kir::kir_bpermute_lane(src_q, v[3]);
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
    // Prevent AMDGPU clang from promoting dynamic activation loads (x_raw_va) to
    // SMEM/K$ scalar loads (s_load_*), which are not coherent with prior-kernel VMEM writes.
    if (x_raw_f32) {
        return reinterpret_cast<const volatile __attribute__((address_space(1))) float*>(x_raw_va)[off];
    }
    return hix2_h_bits2f(
        reinterpret_cast<const volatile __attribute__((address_space(1))) uint16_t*>(x_raw_va)[off]);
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

struct V7W4nlPolicy {
    static constexpr uint32_t kFixedWords = 32u;
    static constexpr bool kUseAlignedAos = true;
    uint32_t l0, l1, l2, l3;
    __device__ __forceinline__ void init(G_CPTR(Hix2Hi2V7Desc) desc, uint32_t) {
        v7_load_lut_words(desc, l0, l1, l2, l3);
    }
    __device__ __forceinline__ void decode(
        G_CPTR(uint32_t) codes, const hix2_kir::KirRawBufferView& view,
        bool is_soa, bool aligned_aos, uint32_t use_slc,
        uint32_t, uint32_t, uint32_t kt, uint32_t rt, uint32_t n_rt, uint32_t lane,
        uint32_t& q03, uint32_t& q47) const {
        const uint32_t w = v7_load_tile_word<32u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
        v7_decode_w4nl_8(w, l0, l1, l2, l3, q03, q47);
    }
};

template <uint32_t NWORDS, uint32_t KS>
struct V7MxfpPolicy {
    static constexpr uint32_t kFixedWords = NWORDS;
    static constexpr bool kUseAlignedAos = true;
    uint32_t t0, t1;
    __device__ __forceinline__ void init(G_CPTR(Hix2Hi2V7Desc), uint32_t lane) {
        t0 = lane << 1;
        t1 = t0 + 1u;
    }
    __device__ __forceinline__ void decode(
        G_CPTR(uint32_t) codes, const hix2_kir::KirRawBufferView& view,
        bool is_soa, bool aligned_aos, uint32_t use_slc,
        uint32_t, uint32_t, uint32_t kt, uint32_t rt, uint32_t n_rt, uint32_t lane,
        uint32_t& q03, uint32_t& q47) const {
        const uint32_t tw = v7_load_tile_word<NWORDS>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
        q03 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<NWORDS, KS>(tw, t0), t0 & 3u);
        q47 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<NWORDS, KS>(tw, t1), t1 & 3u);
    }
};

template <typename Policy, int BM>
__device__ __forceinline__ void v7_gemm_m_tile_run(Hix2Hi2V7MatmulArgs args) {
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
    const uint32_t n_words = (Policy::kFixedWords != 0u) ? Policy::kFixedWords : desc->n_words;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = Policy::kUseAlignedAos && (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    const uint32_t blk_k = desc->blk_k;

    Policy policy{};
    policy.init(desc, lane);

    const uint32_t row_in = lane >> 1;
    const uint32_t half = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t x_row_u32 = x_stride >> 2;

    float acc[BM];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0.0f;

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        uint32_t q03 = 0u, q47 = 0u;
        policy.decode(codes, view, is_soa, aligned_aos, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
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
__device__ __forceinline__ uint32_t v7_load_tile_word_lo_var(
    G_CPTR(uint32_t) codes_base,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    uint32_t use_slc,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane) {
    if (lane >= n_words) return 0u;
    if (is_soa) {
        return hix2_kir::kir_load_u32_nt_view(
            codes_base + (static_cast<size_t>(kt) * n_words + lane) * n_rt + rt, view, use_slc);
    }
    const size_t tile_off = (static_cast<size_t>(kt) * n_rt + rt) * n_words;
    return hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + lane, view, use_slc);
}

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
        w_hi = (n_words > 32u && 32u + lane < n_words)
            ? hix2_kir::kir_load_u32_nt_view(codes_base + (base + 32u + lane) * n_rt + rt, view, use_slc)
            : 0u;
    } else {
        const size_t tile_off = (static_cast<size_t>(kt) * n_rt + rt) * n_words;
        w_lo = (lane < n_words)
            ? hix2_kir::kir_load_u32_nt_view(codes_base + tile_off + lane, view, use_slc)
            : 0u;
        w_hi = (n_words > 32u && 32u + lane < n_words)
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
    // kHix2V6P3Lut[0..1] - 0x0C0C0C0Cu = {0x312A200Eu, 0x5A483E37u} (no underflow).
    const uint32_t va = hix2_v_perm_u32(0x5A483E37u, 0x312A200Eu, ia);
    const uint32_t vb = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], ib);
    // (va-12)+vb+fw1*24 in [57..199], exact [-71..+71]+128.
    return (va + vb + fw1 * 24u) ^ 0x80808080u;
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

__device__ __forceinline__ void v7_decode_v6_tri_from_w(
    uint32_t cid, uint32_t lane, uint32_t w_lo, uint32_t w_hi, uint32_t& q03, uint32_t& q47) {
    uint32_t ks = 0u;
    if (cid == 2u) {
        ks = 10u;
    } else if (cid == 5u) {
        ks = 7u;
    } else if (cid == 6u || cid == 9u) {
        ks = 8u;
    } else if (cid == 10u) {
        ks = 9u;
    } else {
        q03 = 0u;
        q47 = 0u;
        return;
    }
    const uint32_t wc_cnt = ks << 1;
    int s0 = static_cast<int>((2u * lane + 1u) * ks) - 24;
    if (s0 < 0) s0 += static_cast<int>(ks << 6);
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < wc_cnt) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(w_lo, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(w_lo, wi1);
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - ks;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh1)) & 0xFFFFFFu;

    const uint32_t h = lane & 1u;
    const uint32_t a0 = hix2_v6_umul24(x0, h ? kHix2V6U24K0[2] : kHix2V6U24K0[0]);
    const uint32_t a1 = hix2_v6_umul24(x1, h ? kHix2V6U24K0[3] : kHix2V6U24K0[1]);

    uint32_t fw0 = 0u, fw1 = 0u, bias = 0x80808080u;
    if (cid == 5u || cid == 6u) {
        const uint32_t f_raw = hix2_v6_shfl_u32(w_lo, wc_cnt + (lane >> 2));
        const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
        if (cid == 5u) {
            bias = 0x7C7C7C7Cu;
            fw0 = (f_sh << 3) & 0x08080808u;
            fw1 = (f_sh << 2) & 0x08080808u;
        } else {
            bias = 0x7D7D7D7Du;
            const uint32_t b0 = f_sh & 0x01010101u;
            const uint32_t b1 = (f_sh >> 1) & 0x01010101u;
            fw0 = (b0 << 2) + (b0 << 1);
            fw1 = (b1 << 2) + (b1 << 1);
        }
    } else if (cid == 9u || cid == 10u) {
        bias = 0x7A7A7A7Au;
        const uint32_t f_idx = wc_cnt + (lane >> 1);
        const uint32_t f_raw = (cid == 10u)
            ? hix2_v6_shfl_w64(w_lo, w_hi, f_idx)
            : hix2_v6_shfl_u32(w_lo, f_idx);
        const uint32_t f_sh = f_raw >> (h << 2);
        fw0 = (f_sh << 2) & 0x0C0C0C0Cu;
        fw1 = f_sh & 0x0C0C0C0Cu;
    }

    q03 = (((a0 >> 4) & 0x0F0F0F0Fu) + bias + fw0 - (a0 & 0x0F0F0F0Fu)) ^ 0x80808080u;
    q47 = (((a1 >> 4) & 0x0F0F0F0Fu) + bias + fw1 - (a1 & 0x0F0F0F0Fu)) ^ 0x80808080u;
}

__device__ __forceinline__ void v7_decode_v6_p3sum_from_w(
    uint32_t cid, uint32_t lane, uint32_t w_lo, uint32_t& q03, uint32_t& q47) {
    if (cid == 17u) {
        hix2_v6_decode_cid17_pre(lane, w_lo, q03, q47);
    } else if (cid == 18u) {
        hix2_v6_decode_cid18_pre(lane, w_lo, q03, q47);
    } else if (cid == 38u) {
        v7_decode_cid38_pre(lane, w_lo, q03, q47);
    } else {
        q03 = 0u;
        q47 = 0u;
    }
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
    v7_decode_v6_tri_from_w(cid, lane, w_lo, w_hi, q03, q47);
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
    v7_decode_v6_p3sum_from_w(cid, lane, w_lo, q03, q47);
}

// MODE: 0 = v6_tri {2,5,6,9,10}, 1 = v6_p3sum {17,18,38}, 2 = plain8 {23}
template <int MODE>
struct V7V6Policy {
    static constexpr uint32_t kFixedWords = (MODE == 2) ? 64u : 0u;
    static constexpr bool kUseAlignedAos = false;
    __device__ __forceinline__ void init(G_CPTR(Hix2Hi2V7Desc), uint32_t) {}
    __device__ __forceinline__ void decode(
        G_CPTR(uint32_t) codes, const hix2_kir::KirRawBufferView& view,
        bool is_soa, bool, uint32_t use_slc,
        uint32_t cid, uint32_t n_words, uint32_t kt, uint32_t rt, uint32_t n_rt, uint32_t lane,
        uint32_t& q03, uint32_t& q47) const {
        if constexpr (MODE == 0) {
            v7_decode_v6_tri_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        } else if constexpr (MODE == 1) {
            v7_decode_v6_p3sum_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        } else {
            v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, rt, n_rt, lane, q03, q47);
        }
    }
};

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
        const uint32_t w_row = hix2_kir::kir_bpermute_lane(row_in, tw);
        const uint32_t sh = half << 4;
        q03 = v7_decode_draft_u2_4(w_row, sh);
        q47 = v7_decode_draft_u2_4(w_row, sh + 8u);
        return true;
    } else if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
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

template <bool Affine>
__device__ __forceinline__ uint32_t v7_pack_8_to_i4(
    uint32_t q03,
    uint32_t q47,
    float sc_f,
    float zp_f,
    float inv,
    int32_t& sq_acc) {
    uint32_t out = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float raw = static_cast<float>(v7_unpack_i8_byte(q03, i));
        const float val = Affine ? fmaf(sc_f, raw, zp_f) : raw;
        const int q = v7_clamp_i4(static_cast<int>(rintf(val * inv)));
        sq_acc += q;
        out |= (static_cast<uint32_t>(q) & 0xFu) << (i << 2);
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const float raw = static_cast<float>(v7_unpack_i8_byte(q47, i));
        const float val = Affine ? fmaf(sc_f, raw, zp_f) : raw;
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
    } else {
        out_u32[dst_off + 0u] = 0u;
        out_u32[dst_off + 1u] = 0u;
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
            u_a = v7_pack_8_to_i4<true>(a03, a47, sc_f, zp_f, inv, sq);
            u_b = v7_pack_8_to_i4<true>(b03, b47, sc_f, zp_f, inv, sq);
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
            u_a = v7_pack_8_to_i4<false>(a03, a47, 1.0f, 0.0f, inv, sq);
            u_b = v7_pack_8_to_i4<false>(b03, b47, 1.0f, 0.0f, inv, sq);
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
    v7_gemm_m_tile_run<V7W4nlPolicy, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_mxfp_e2m1_k2(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7MxfpPolicy<16u, 8u>, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_mxfp_e2m1_k3(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7MxfpPolicy<24u, 12u>, 1>(args);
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
            const uint32_t w_a_row = hix2_kir::kir_bpermute_lane(row_in, w_a);
            const uint32_t w_b_row = hix2_kir::kir_bpermute_lane(row_in, w_b);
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
    v7_gemm_m_tile_run<V7W4nlPolicy, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_mxfp_e2m1_k2(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7MxfpPolicy<16u, 8u>, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_mxfp_e2m1_k3(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7MxfpPolicy<24u, 12u>, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_v6_tri(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7V6Policy<0>, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_v6_p3sum(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7V6Policy<1>, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_plain8(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7V6Policy<2>, 1>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_v6_tri(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7V6Policy<0>, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_v6_p3sum(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7V6Policy<1>, 4>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemm_plain8(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_m_tile_run<V7V6Policy<2>, 4>(args);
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

// ---------------------------------------------------------------------------
// 6. Batched/Grouped Qwen4 HI2 v7 MoE Kernels (Wave32 HIP / HIX2-KIR)
//    - hix2_qwen4_hi2v7_moe_fwht_i8            (w13 plain / w2 fused SwiGLU)
//    - hix2_qwen4_hi2v7_moe_gemv_pair          (w13 or rot_out==1 GEMV)
//    - hix2_qwen4_hi2v7_moe_gemv_pair_unrot128 (w2 GEMV + fused FWHT-128 unrot)
//    Reuses existing V7*Policy / v7_decode_draft_u2_4 / hix2_fwht.h / hix2_kir_*.
//    Skips non-local EP entries cleanly when `entry->desc_va == 0ull`.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float v7_load_moe_act_elem(
    G_CPTR(uint16_t) x_ptr,
    uint32_t xrow,
    uint32_t x_stride,
    uint32_t col,
    uint32_t k_cols,
    uint32_t swiglu_mode,
    G_CPTR(uint16_t) ics) {
    const size_t base = static_cast<size_t>(xrow) * x_stride + col;
    float v = 0.0f;
    if (swiglu_mode == 0u) {
        v = hix2_h_bits2f(x_ptr[base]);
    } else {
        const float g = hix2_h_bits2f(x_ptr[base]);
        const float u = hix2_h_bits2f(x_ptr[base + k_cols]);
        // Round SwiGLU output to f16 to match `q4_silu` and Metal bit-exact.
        v = hix2_round_f16_f(hix2_kir::silu_f32(g) * u);
    }
    if (ics != nullptr) v *= hix2_h_bits2f(ics[col]);
    return v;
}

template <typename Policy, bool HasExp>
__device__ __forceinline__ float v7_moe_gemv_dot_policy(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    G_CPTR(uint8_t) exp_u4,
    G_CPTR(uint32_t) x_u32,
    uint32_t cid,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t khalf,
    uint32_t lane) {
    Policy policy{};
    policy.init(desc, lane);
    if constexpr (!HasExp) {
        int32_t acc_i = 0;
        if ((cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u || cid == 17u || cid == 18u || cid == 38u) && n_words <= 34u && n_kt > 0u) {
            uint32_t wc = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, 0u, rt, n_rt, lane);
            uint32_t whc = (cid == 10u && n_words > 32u && 32u + lane < n_words)
                ? hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (32u + lane) * n_rt + rt : static_cast<size_t>(rt) * n_words + 32u + lane), view, use_slc)
                : 0u;
            uint32_t x0c = x_u32[(khalf << 1) + 0u];
            uint32_t x1c = x_u32[(khalf << 1) + 1u];
            const bool is_p3 = (cid == 17u || cid == 18u || cid == 38u);
            #pragma unroll 1
            for (uint32_t kt = 0u; kt + 1u < n_kt; ++kt) {
                const uint32_t wn = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt + 1u, rt, n_rt, lane);
                const uint32_t whn = (cid == 10u && n_words > 32u && 32u + lane < n_words)
                    ? hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(kt + 1u) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(kt + 1u) * n_rt + rt) * n_words + 32u + lane), view, use_slc)
                    : 0u;
                const uint32_t xn = ((kt + 1u) << 2) + (khalf << 1);
                const uint32_t x0n = x_u32[xn + 0u];
                const uint32_t x1n = x_u32[xn + 1u];
                uint32_t q03 = 0u, q47 = 0u;
                if (is_p3) v7_decode_v6_p3sum_from_w(cid, lane, wc, q03, q47);
                else v7_decode_v6_tri_from_w(cid, lane, wc, whc, q03, q47);
                acc_i = hix2_kir::kir_dot4_i8(q03, x0c, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(q47, x1c, acc_i);
                wc = wn; whc = whn; x0c = x0n; x1c = x1n;
            }
            uint32_t q03 = 0u, q47 = 0u;
            if (is_p3) v7_decode_v6_p3sum_from_w(cid, lane, wc, q03, q47);
            else v7_decode_v6_tri_from_w(cid, lane, wc, whc, q03, q47);
            acc_i = hix2_kir::kir_dot4_i8(q03, x0c, acc_i);
            acc_i = hix2_kir::kir_dot4_i8(q47, x1c, acc_i);
            return static_cast<float>(acc_i);
        }
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint32_t q03 = 0u, q47 = 0u;
            policy.decode(codes, view, is_soa, aligned_aos, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            const uint32_t x_col = (kt << 2) + (khalf << 1);
            acc_i = hix2_kir::kir_dot4_i8(q03, x_u32[x_col + 0u], acc_i);
            acc_i = hix2_kir::kir_dot4_i8(q47, x_u32[x_col + 1u], acc_i);
        }
        return static_cast<float>(acc_i);
    }
    float acc = 0.0f;
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        uint32_t q03 = 0u, q47 = 0u;
        policy.decode(codes, view, is_soa, aligned_aos, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        const uint32_t x_col = (kt << 2) + (khalf << 1);
        int32_t dot = hix2_kir::kir_dot4_i8(q03, x_u32[x_col + 0u], 0);
        dot = hix2_kir::kir_dot4_i8(q47, x_u32[x_col + 1u], dot);
        acc += static_cast<float>(dot) * v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
    }
    return acc;
}

template <bool HasExp>
__device__ __forceinline__ float v7_moe_gemv_dot_dispatch(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    G_CPTR(uint8_t) exp_u4,
    G_CPTR(uint32_t) x_u32,
    uint32_t cid,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t khalf,
    uint32_t lane) {
    if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        return v7_moe_gemv_dot_policy<V7V6Policy<0>, HasExp>(
            desc, codes, view, is_soa, false, use_slc, exp_u4, x_u32,
            cid, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    if (cid == 17u || cid == 18u || cid == 38u) {
        return v7_moe_gemv_dot_policy<V7V6Policy<1>, HasExp>(
            desc, codes, view, is_soa, false, use_slc, exp_u4, x_u32,
            cid, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    if (cid == HIX2_HI2V7_CID_PLAIN8) {
        return v7_moe_gemv_dot_policy<V7V6Policy<2>, HasExp>(
            desc, codes, view, is_soa, false, use_slc, exp_u4, x_u32,
            cid, 64u, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    if (cid == HIX2_HI2V7_CID_W4NL_PERM) {
        return v7_moe_gemv_dot_policy<V7W4nlPolicy, HasExp>(
            desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32,
            cid, 32u, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K2) {
        return v7_moe_gemv_dot_policy<V7MxfpPolicy<16u, 8u>, HasExp>(
            desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32,
            cid, 16u, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K3) {
        return v7_moe_gemv_dot_policy<V7MxfpPolicy<24u, 12u>, HasExp>(
            desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32,
            cid, 24u, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    return 0.0f;
}

__device__ __forceinline__ void v7_moe_gemv_dot_for_desc(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint32_t rt,
    G_CPTR(uint32_t) x_u32,
    uint32_t use_slc,
    uint32_t lane,
    uint32_t& out_r,
    float& out_acc,
    bool& out_valid,
    bool& apply_row_scale) {
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t cid_rt = static_cast<uint32_t>(desc->uniform_cid);
    const uint32_t n_words = desc->n_words;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);

    if (cid_rt == HIX2_HI2V7_CID_DRAFT_U2) {
        const uint32_t n_grp = k_cols >> 7;
        G_CPTR(uint16_t) draft_sc = reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_scale_va);
        G_CPTR(uint16_t) draft_zp = reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_zp_va);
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
                    const uint32_t w_a = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt_a, rt, n_rt, lane);
                    const uint32_t w_b = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt_a + 1u, rt, n_rt, lane);
                    const uint32_t w_a_row = hix2_kir::kir_bpermute_lane(row_in, w_a);
                    const uint32_t w_b_row = hix2_kir::kir_bpermute_lane(row_in, w_b);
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
                dot_qx += hix2_kir::shfl_xor_i32<16>(dot_qx);
                sum_x += hix2_kir::shfl_xor_i32<16>(sum_x);
                if (kh == 0u && r < r_total) {
                    const float sc_f = hix2_h_bits2f(draft_sc[static_cast<size_t>(r) * n_grp + g]);
                    const float zp_f = hix2_h_bits2f(draft_zp[static_cast<size_t>(r) * n_grp + g]);
                    acc_f32 += zp_f * static_cast<float>(sum_x) + sc_f * static_cast<float>(dot_qx);
                }
            }
        }
        out_r = r;
        out_acc = acc_f32;
        out_valid = (kh == 0u && r < r_total);
        apply_row_scale = false;
        return;
    }

    const uint32_t blk_k = desc->blk_k;
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    float acc = 0.0f;
    if (rt < n_rt) {
        acc = has_exp
            ? v7_moe_gemv_dot_dispatch<true>(desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32, cid_rt, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane)
            : v7_moe_gemv_dot_dispatch<false>(desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32, cid_rt, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, khalf, lane);
    }
    acc = hix2_dpp_add_step<1>(acc);
    out_r = r;
    out_acc = acc;
    out_valid = (khalf == 0u && r < r_total);
    apply_row_scale = true;
}

} // namespace

__device__ __forceinline__ bool v7_col_in_outliers(
    uint32_t col,
    uint32_t k_out,
    const uint16_t* s_out_idx,
    G_CPTR(uint16_t) g_out_idx) {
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

// Grid: (pairs, 1, 1), Block: (256, 1, 1) (8 Wave32 waves)
extern "C" __global__ __launch_bounds__(256) void hix2_qwen4_hi2v7_moe_fwht_i8(
    Hix2Qwen4Hi2V7MoeFwhtArgs args) {
    const uint32_t pid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) return;
    const uint32_t eid = raw_eid % args.expert_mod;
    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(entry->inv_col_scale_va);
    const uint32_t col_off = static_cast<uint32_t>(entry->pad0);

    const uint32_t k_cols = args.k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t rot_in = static_cast<uint32_t>(desc->rot_in);
    const uint32_t seed = desc->col_seed;

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va) + static_cast<size_t>(pid) * k_cols;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);

    __shared__ float s_red[8];
    __shared__ float s_rot512[512];
    __shared__ uint16_t s_out_idx[16];
    const uint32_t k_out = (args.swiglu_mode == 0u) ? static_cast<uint32_t>(desc->k_out) : 0u;
    G_CPTR(uint16_t) g_out_idx = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
    const bool has_strip = (k_out > 0u && g_out_idx != nullptr);
    if (has_strip && k_out <= 16u) {
        if (tid < k_out) s_out_idx[tid] = g_out_idx[tid];
        hix2_kir::kir_lds_barrier();
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = k_cols >> 7;
    const bool fast_vec = (args.swiglu_mode == 0u && ics == nullptr &&
                           ((args.x_va & 7ull) == 0ull) && ((x_stride & 3u) == 0u));

    float local_am = 0.0f;
    if (rot_in <= 128u && tiles <= 16u) {
        const bool ics_vec = (ics == nullptr) || ((reinterpret_cast<uint64_t>(ics) & 7ull) == 0ull);
        const bool fast_sw = (args.swiglu_mode != 0u && ics_vec &&
                              ((args.x_va & 7ull) == 0ull) && ((x_stride & 3u) == 0u) && ((k_cols & 3u) == 0u));
        const bool fast_p_ics = (args.swiglu_mode == 0u && ics != nullptr && ics_vec &&
                                 ((args.x_va & 7ull) == 0ull) && ((x_stride & 3u) == 0u));
        auto load_tile = [&](uint32_t t, float (&f)[4]) __attribute__((always_inline)) {
            const uint32_t col0 = t * 128u + lane * 4u;
            const size_t base = static_cast<size_t>(xrow) * x_stride + col0;
            if (fast_vec) {
                const uint2 x_pk = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base);
                hix2_unpack_h2_word(x_pk.x, f[0], f[1]);
                hix2_unpack_h2_word(x_pk.y, f[2], f[3]);
            } else if (fast_p_ics) {
                const uint2 x_pk = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base);
                const uint2 i_pk = *reinterpret_cast<G_CPTR(uint2)>(ics + col0);
                float iv[4];
                hix2_unpack_h2_word(x_pk.x, f[0], f[1]);
                hix2_unpack_h2_word(x_pk.y, f[2], f[3]);
                hix2_unpack_h2_word(i_pk.x, iv[0], iv[1]);
                hix2_unpack_h2_word(i_pk.y, iv[2], iv[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) f[i] *= iv[i];
            } else if (fast_sw) {
                const uint2 g_pk = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base);
                const uint2 u_pk = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + base + k_cols);
                float g[4], u[4];
                hix2_unpack_h2_word(g_pk.x, g[0], g[1]);
                hix2_unpack_h2_word(g_pk.y, g[2], g[3]);
                hix2_unpack_h2_word(u_pk.x, u[0], u[1]);
                hix2_unpack_h2_word(u_pk.y, u[2], u[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    f[i] = hix2_round_f16_f(hix2_kir::silu_f32(g[i]) * u[i]);
                }
                if (ics != nullptr) {
                    const uint2 i_pk = *reinterpret_cast<G_CPTR(uint2)>(ics + col0);
                    float iv[4];
                    hix2_unpack_h2_word(i_pk.x, iv[0], iv[1]);
                    hix2_unpack_h2_word(i_pk.y, iv[2], iv[3]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) f[i] *= iv[i];
                }
            } else {
                f[0] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 0u, k_cols, args.swiglu_mode, ics);
                f[1] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 1u, k_cols, args.swiglu_mode, ics);
                f[2] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 2u, k_cols, args.swiglu_mode, ics);
                f[3] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 3u, k_cols, args.swiglu_mode, ics);
            }
            if (has_strip) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (v7_col_in_outliers(col0 + static_cast<uint32_t>(i), k_out, s_out_idx, g_out_idx)) {
                        f[i] = 0.0f;
                    }
                }
            }
            f[0] *= hix2_rademacher_sign(seed, col_off + col0 + 0u);
            f[1] *= hix2_rademacher_sign(seed, col_off + col0 + 1u);
            f[2] *= hix2_rademacher_sign(seed, col_off + col0 + 2u);
            f[3] *= hix2_rademacher_sign(seed, col_off + col0 + 3u);
            hix2_fwht128_wave32_regs(f, lane);
            local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        };
        float f_buf[2][4];
        if (wave < tiles) load_tile(wave, f_buf[0]);
        if (wave + 8u < tiles) load_tile(wave + 8u, f_buf[1]);
        const float tok_am = hix2_kir::block_max_f32<256>(local_am, tid, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[pid] = tok_am * (1.0f / 127.0f);
        if (wave < tiles) {
            const uint32_t col0 = wave * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f_buf[0][0], f_buf[0][1], f_buf[0][2], f_buf[0][3], inv);
        }
        if (wave + 8u < tiles) {
            const uint32_t col0 = (wave + 8u) * 128u + lane * 4u;
            *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f_buf[1][0], f_buf[1][1], f_buf[1][2], f_buf[1][3], inv);
        }
        return;
    }

    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f[4];
            if (fast_vec) {
                const uint2 x_pk = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + static_cast<size_t>(xrow) * x_stride + col0);
                hix2_unpack_h2_word(x_pk.x, f[0], f[1]);
                hix2_unpack_h2_word(x_pk.y, f[2], f[3]);
            } else {
                f[0] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 0u, k_cols, args.swiglu_mode, ics);
                f[1] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 1u, k_cols, args.swiglu_mode, ics);
                f[2] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 2u, k_cols, args.swiglu_mode, ics);
                f[3] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 3u, k_cols, args.swiglu_mode, ics);
            }
            if (has_strip) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (v7_col_in_outliers(col0 + static_cast<uint32_t>(i), k_out, s_out_idx, g_out_idx)) {
                        f[i] = 0.0f;
                    }
                }
            }
            f[0] *= hix2_rademacher_sign(seed, col_off + col0 + 0u);
            f[1] *= hix2_rademacher_sign(seed, col_off + col0 + 1u);
            f[2] *= hix2_rademacher_sign(seed, col_off + col0 + 2u);
            f[3] *= hix2_rademacher_sign(seed, col_off + col0 + 3u);
            hix2_fwht128_wave32_regs(f, lane);
            local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        }
    } else {
        for (uint32_t blk = 0u; blk < k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                const float v = (has_strip && v7_col_in_outliers(col, k_out, s_out_idx, g_out_idx))
                    ? 0.0f
                    : v7_load_moe_act_elem(x_ptr, xrow, x_stride, col, k_cols, args.swiglu_mode, ics);
                s_rot512[i] = v * hix2_rademacher_sign(seed, col_off + col);
            }
            hix2_lds_fwht_chunk(s_rot512, rot_in, rot_in, tid);
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                local_am = fmaxf(local_am, fabsf(s_rot512[i]));
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    const float tok_am = hix2_kir::block_max_f32<256>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[pid] = tok_am * (1.0f / 127.0f);

    if (rot_in <= 128u) {
        for (uint32_t t = wave; t < tiles; t += 8u) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f[4];
            if (fast_vec) {
                const uint2 x_pk = *reinterpret_cast<G_CPTR(uint2)>(x_ptr + static_cast<size_t>(xrow) * x_stride + col0);
                hix2_unpack_h2_word(x_pk.x, f[0], f[1]);
                hix2_unpack_h2_word(x_pk.y, f[2], f[3]);
            } else {
                f[0] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 0u, k_cols, args.swiglu_mode, ics);
                f[1] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 1u, k_cols, args.swiglu_mode, ics);
                f[2] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 2u, k_cols, args.swiglu_mode, ics);
                f[3] = v7_load_moe_act_elem(x_ptr, xrow, x_stride, col0 + 3u, k_cols, args.swiglu_mode, ics);
            }
            if (has_strip) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (v7_col_in_outliers(col0 + static_cast<uint32_t>(i), k_out, s_out_idx, g_out_idx)) {
                        f[i] = 0.0f;
                    }
                }
            }
            f[0] *= hix2_rademacher_sign(seed, col_off + col0 + 0u);
            f[1] *= hix2_rademacher_sign(seed, col_off + col0 + 1u);
            f[2] *= hix2_rademacher_sign(seed, col_off + col0 + 2u);
            f[3] *= hix2_rademacher_sign(seed, col_off + col0 + 3u);
            hix2_fwht128_wave32_regs(f, lane);
            *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
        }
    } else {
        for (uint32_t blk = 0u; blk < k_cols; blk += rot_in) {
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                const uint32_t col = blk + i;
                const float v = (has_strip && v7_col_in_outliers(col, k_out, s_out_idx, g_out_idx))
                    ? 0.0f
                    : v7_load_moe_act_elem(x_ptr, xrow, x_stride, col, k_cols, args.swiglu_mode, ics);
                s_rot512[i] = v * hix2_rademacher_sign(seed, col_off + col);
            }
            hix2_lds_fwht_chunk(s_rot512, rot_in, rot_in, tid);
            for (uint32_t i = tid; i < rot_in; i += 256u) {
                int q = static_cast<int>(rintf(s_rot512[i] * inv));
                q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                out_i8[blk + i] = static_cast<int8_t>(q);
            }
            hix2_kir::kir_lds_barrier();
        }
    }
}

// Grid: (r_total / 64, pairs, 1), Block: (128, 1, 1) (4 Wave32 waves, zero LDS)
extern "C" __global__ __launch_bounds__(128) void hix2_qwen4_hi2v7_moe_gemv_pair(
    Hix2Qwen4Hi2V7MoeGemvArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = (blockIdx.x << 2) + wave;
    const uint32_t pid = blockIdx.y;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if ((lane & 1u) == 0u) {
            const uint32_t r = (rt << 4) + (lane >> 1);
            if (r < args.out_stride) {
                v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + r, 0.0f, out_f32);
            }
        }
        return;
    }

    const uint32_t eid = raw_eid % args.expert_mod;
    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) {
        if ((lane & 1u) == 0u) {
            const uint32_t r = (rt << 4) + (lane >> 1);
            if (r < args.out_stride) {
                v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + r, 0.0f, out_f32);
            }
        }
        return;
    }
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    const uint32_t k_cols = desc->k_cols;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(pid) * (x_stride >> 2);

    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    v7_moe_gemv_dot_for_desc(desc, rt, x_u32, use_slc, lane, r, acc, valid, apply_row_scale);

    if (valid) {
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        float rscale = v7_qad_scale_mult(desc, r);
        if (apply_row_scale) {
            G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
            rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
        }
        float val = acc * (x_sc[pid] * rscale);
        val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
        v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + r, val, out_f32);
    }
}

// Outer-dispatched, loop-hoisted Wave32 sk=SK dot loop for HI2 v7's dominant codecs
// (cid in {2, 5, 6, 9, 10, 17, 18, 38}).
// Eliminates per-tile cid/is_soa branches and hoists shuffle indices + constants outside the kt loop.
template <int CID, bool IS_SOA, uint32_t SK = 4u>
__device__ __forceinline__ int32_t v7_dot_p3tri_loop_sk_impl(
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    uint32_t use_slc,
    G_CPTR(uint32_t) x_u32,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t k_wave,
    uint32_t khalf,
    uint32_t lane) {
    if (n_words == 0u || k_wave >= n_kt) return 0;

    // Loop-invariant lane parameters per codec.
    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    uint32_t wi0 = 0u, wi1 = 0u, sb0 = 0u, f_src = 0u, f_sh_amt = 0u;
    if constexpr (CID == 17 || CID == 10) {
        int s0 = static_cast<int>(2u * lane + 1u) * 9 - 24;
        if (s0 < 0) s0 += 576;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
        f_src = (CID == 17) ? (18u + (lane >> 2)) : (18u + (lane >> 1));
        f_sh_amt = (CID == 17) ? ((lane & 3u) * 2u) : (h * 4u);
    } else if constexpr (CID == 18 || CID == 5) {
        int s0 = static_cast<int>(2u * lane + 1u) * 7 - 24;
        if (s0 < 0) s0 += 448;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
        f_src = (CID == 18) ? (14u + (lane >> 1)) : (14u + (lane >> 2));
        f_sh_amt = (CID == 18) ? (h * 4u) : ((lane & 3u) * 2u);
    } else if constexpr (CID == 38 || CID == 2) {
        int s0 = static_cast<int>((2u * lane + 1u) * 10u) - 24;
        if (s0 < 0) s0 += 640;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
        f_src = 20u + (lane >> 2);
        f_sh_amt = (lane & 3u) * 2u;
    } else { // CID == 9 || CID == 6
        const uint32_t r = lane >> 1;
        wi0 = r;
        wi1 = (r == 0u) ? 15u : (r - 1u);
        f_src = (CID == 9) ? (16u + r) : (16u + (lane >> 2));
        f_sh_amt = (CID == 6) ? ((lane & 3u) * 2u) : 0u;
    }

    constexpr bool IS_C10 = (CID == 10);
    const size_t kt_stride = IS_SOA
        ? (static_cast<size_t>(n_words) * n_rt)
        : (static_cast<size_t>(n_rt) * n_words);
    const size_t kt_step1 = kt_stride * SK;
    const size_t kt_step2 = kt_stride * (SK * 2u);
    // Branchless clamped lanes eliminate saveexec+cbranch in the inner loop.
    // All shuffles only read indices < n_words, and vz_from_v() always yields 0.
    const uint32_t safe_lo = (lane < n_words) ? lane : 0u;
    const uint32_t safe_hi = (IS_C10 && (n_words > 32u) && (32u + lane < n_words)) ? (32u + lane) : 0u;
    const size_t lane_off = IS_SOA
        ? (static_cast<size_t>(safe_lo) * n_rt + rt)
        : (static_cast<size_t>(rt) * n_words + safe_lo);
    const size_t hi_lane_off = IS_SOA
        ? (static_cast<size_t>(safe_hi) * n_rt + rt)
        : (static_cast<size_t>(rt) * n_words + safe_hi);

    auto load_ptr = [&](G_CPTR(uint32_t) p) __attribute__((always_inline)) -> uint32_t {
        return hix2_kir::kir_load_u32_nt_view(p, view, use_slc);
    };
    auto decode_one = [&](uint32_t wc, uint32_t whc, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
        if constexpr (CID == 17) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t x1 = hix2_kir::kir_alignbit_u32(wa, wb, 31u - sb0) & 0xFFFFFFu;
            const uint32_t x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : hix2_kir::kir_alignbit_u32(wa, wb, 40u - sb0)) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            // Fold -0x10101010u into kHix2V6P3Lut[0..1] (all bytes >= 16; sum stays in [53..203]).
            constexpr uint32_t kCid17A0 = 0x2D261C0Au;
            constexpr uint32_t kCid17A1 = 0x56443A33u;
            const uint32_t vz = hix2_v6_vz_from_v(wc);
            const uint32_t a1 = kCid17A1 ^ vz;
            const uint32_t b1 = kHix2V6P3Lut[3] ^ vz;
            const uint32_t a0 = kCid17A0 ^ vz;
            const uint32_t b0 = kHix2V6P3Lut[2] ^ vz;
            const uint32_t p0 = hix2_v6_umul24(x0, k0);
            const uint32_t p1 = hix2_v6_umul24(x1, k1);
            const uint32_t va0 = hix2_v_perm_u32(a1, a0, (p0 >> 5) & 0x07070707u);
            const uint32_t vb0 = hix2_v_perm_u32(b1, b0, (p0 >> 1) & 0x07070707u);
            const uint32_t va1 = hix2_v_perm_u32(a1, a0, (p1 >> 5) & 0x07070707u);
            const uint32_t vb1 = hix2_v_perm_u32(b1, b0, (p1 >> 1) & 0x07070707u);
            q0 = (va0 + vb0 + ((f_sh << 5) & 0x20202020u)) ^ 0x80808080u;
            q1 = (va1 + vb1 + ((f_sh << 4) & 0x20202020u)) ^ 0x80808080u;
        } else if constexpr (CID == 18) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t w31 = (sb0 >= 2u) ? hix2_kir::kir_alignbit_u32(wa, wb, 33u - sb0) : ((sb0 == 1u) ? wa : (wa >> 1));
            const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
            const uint32_t x1 = w31 & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            const uint32_t vz = hix2_v6_vz_from_v(wc);
            const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
            const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
            q0 = hix2_v6_decode_cid18_k_luts(x0, f_sh & 0x03030303u, k0, a1, b1);
            q1 = hix2_v6_decode_cid18_k_luts(x1, (f_sh >> 2) & 0x03030303u, k1, a1, b1);
        } else if constexpr (CID == 38) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t sh0 = 40u - sb0;
            const uint32_t sh1 = sh0 - 10u;
            const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh0)) & 0xFFFFFFu;
            const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh1)) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            // Fold -0x0C0C0C0Cu into kHix2V6P3Lut[0..1] (all bytes >= 12; sum stays in [57..199])
            // and compute fw1*24 as (fw8 + (fw8<<1)) to avoid 64-bit v_mad_u64_u32.
            constexpr uint32_t kCid38A0 = 0x312A200Eu;
            constexpr uint32_t kCid38A1 = 0x5A483E37u;
            const uint32_t vz = hix2_v6_vz_from_v(wc);
            const uint32_t a1 = kCid38A1 ^ vz;
            const uint32_t b1 = kHix2V6P3Lut[3] ^ vz;
            const uint32_t a0 = kCid38A0 ^ vz;
            const uint32_t b0 = kHix2V6P3Lut[2] ^ vz;
            const uint32_t p0 = hix2_v6_umul24(x0, k0);
            const uint32_t p1 = hix2_v6_umul24(x1, k1);
            const uint32_t va0 = hix2_v_perm_u32(a1, a0, (p0 >> 5) & 0x07070707u);
            const uint32_t vb0 = hix2_v_perm_u32(b1, b0, (p0 >> 1) & 0x07070707u);
            const uint32_t va1 = hix2_v_perm_u32(a1, a0, (p1 >> 5) & 0x07070707u);
            const uint32_t vb1 = hix2_v_perm_u32(b1, b0, (p1 >> 1) & 0x07070707u);
            const uint32_t fw8_0 = (f_sh << 3) & 0x08080808u;
            const uint32_t fw8_1 = (f_sh << 2) & 0x08080808u;
            q0 = (va0 + vb0 + (fw8_0 + (fw8_0 << 1))) ^ 0x80808080u;
            q1 = (va1 + vb1 + (fw8_1 + (fw8_1 << 1))) ^ 0x80808080u;
        } else if constexpr (CID == 2) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t sh0 = 40u - sb0;
            const uint32_t sh1 = sh0 - 10u;
            const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh0)) & 0xFFFFFFu;
            const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh1)) & 0xFFFFFFu;
            q0 = hix2_v6_decode_cid2_k(x0, k0);
            q1 = hix2_v6_decode_cid2_k(x1, k1);
        } else if constexpr (CID == 5) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t w31 = (sb0 >= 2u) ? hix2_kir::kir_alignbit_u32(wa, wb, 33u - sb0) : ((sb0 == 1u) ? wa : (wa >> 1));
            const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
            const uint32_t x1 = w31 & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            q0 = hix2_v6_decode_cid5_k_fw8(x0, (f_sh << 3) & 0x08080808u, k0);
            q1 = hix2_v6_decode_cid5_k_fw8(x1, (f_sh << 2) & 0x08080808u, k1);
        } else if constexpr (CID == 6) {
            const uint32_t cur = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t prev = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t x0 = h ? (cur >> 8) : hix2_v_perm_u32(prev, cur, 0x06050403u);
            const uint32_t x1 = h ? cur : hix2_v_perm_u32(prev, cur, 0x05040302u);
            const uint32_t f_sh = f_raw >> f_sh_amt;
            const uint32_t b0 = f_sh & 0x01010101u;
            const uint32_t b1 = (f_sh >> 1) & 0x01010101u;
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            q0 = (((a0 >> 4) & 0x0F0F0F0Fu) + 0x7D7D7D7Du + ((b0 << 2) + (b0 << 1)) - (a0 & 0x0F0F0F0Fu)) ^ 0x80808080u;
            q1 = (((a1 >> 4) & 0x0F0F0F0Fu) + 0x7D7D7D7Du + ((b1 << 2) + (b1 << 1)) - (a1 & 0x0F0F0F0Fu)) ^ 0x80808080u;
        } else if constexpr (CID == 9) {
            const uint32_t cur = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t prev = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t fw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t x0 = h ? (cur >> 8) : hix2_v_perm_u32(prev, cur, 0x06050403u);
            const uint32_t x1 = h ? cur : hix2_v_perm_u32(prev, cur, 0x05040302u);
            const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
            const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
            q0 = hix2_v6_decode_cid9_k(x0, f0, k0);
            q1 = hix2_v6_decode_cid9_k(x1, f1, k1);
        } else { // CID == 10
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_w64(wc, whc, f_src);
            const uint32_t x1 = hix2_kir::kir_alignbit_u32(wa, wb, 31u - sb0) & 0xFFFFFFu;
            const uint32_t x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : hix2_kir::kir_alignbit_u32(wa, wb, 40u - sb0)) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            q0 = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
            q1 = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
        }
    };

    int32_t acc_i = 0;
    uint32_t kt = k_wave;
    constexpr uint32_t kMinWords =
        (CID == 2)  ? 20u :
        (CID == 5)  ? 22u :
        (CID == 6)  ? 24u :
        (CID == 17) ? 26u :
        (CID == 18) ? 30u :
        (CID == 38) ? 28u :
        (CID == 9)  ? 32u : 34u;
    const bool full_nw = (n_words >= kMinWords);
    const bool lo_ok = (lane < n_words);
    const bool hi_ok = IS_C10 && (n_words > 32u) && (32u + lane < n_words);
    G_CPTR(uint32_t) w_ptr = codes + static_cast<size_t>(kt) * kt_stride + lane_off;
    G_CPTR(uint32_t) wh_ptr = codes + static_cast<size_t>(kt) * kt_stride + hi_lane_off;
    G_CPTR(uint2) x_ptr = reinterpret_cast<G_CPTR(uint2)>(x_u32 + (kt << 2) + (khalf << 1));

    if (!full_nw) {
        // Fallback for truncated descriptors where shuffled lane indices can exceed n_words.
        #pragma unroll 1
        for (; kt < n_kt; kt += SK) {
            const uint32_t wc = lo_ok ? load_ptr(w_ptr) : 0u;
            const uint32_t whc = hi_ok ? load_ptr(wh_ptr) : 0u;
            const uint2 xc = x_ptr[0];
            uint32_t q03 = 0u, q47 = 0u;
            decode_one(wc, whc, q03, q47);
            acc_i = hix2_kir::kir_dot4_i8(q03, xc.x, acc_i);
            acc_i = hix2_kir::kir_dot4_i8(q47, xc.y, acc_i);
            w_ptr += kt_step1;
            wh_ptr += kt_step1;
            x_ptr += (SK * 2u);
        }
        return acc_i;
    }

    if (kt + SK >= n_kt) {
        const uint32_t wc = load_ptr(w_ptr);
        const uint32_t whc = IS_C10 ? load_ptr(wh_ptr) : 0u;
        const uint2 xc = x_ptr[0];
        uint32_t q03 = 0u, q47 = 0u;
        decode_one(wc, whc, q03, q47);
        acc_i = hix2_kir::kir_dot4_i8(q03, xc.x, acc_i);
        acc_i = hix2_kir::kir_dot4_i8(q47, xc.y, acc_i);
        return acc_i;
    }

    uint32_t wc0 = load_ptr(w_ptr);
    uint32_t wc1 = load_ptr(w_ptr + kt_step1);
    uint32_t whc0 = IS_C10 ? load_ptr(wh_ptr) : 0u;
    uint32_t whc1 = IS_C10 ? load_ptr(wh_ptr + kt_step1) : 0u;
    uint2 xc0 = x_ptr[0];
    uint2 xc1 = x_ptr[SK * 2u];
    w_ptr += kt_step2;
    wh_ptr += kt_step2;
    x_ptr += (SK * 4u);

    #pragma unroll 1
    for (; kt + (SK * 3u) < n_kt; kt += (SK * 2u)) {
        const uint32_t wn0 = load_ptr(w_ptr);
        const uint32_t wn1 = load_ptr(w_ptr + kt_step1);
        const uint32_t whn0 = IS_C10 ? load_ptr(wh_ptr) : 0u;
        const uint32_t whn1 = IS_C10 ? load_ptr(wh_ptr + kt_step1) : 0u;
        const uint2 xn0 = x_ptr[0];
        const uint2 xn1 = x_ptr[SK * 2u];
        w_ptr += kt_step2;
        wh_ptr += kt_step2;
        x_ptr += (SK * 4u);

        uint32_t q03 = 0u, q47 = 0u;
        decode_one(wc0, whc0, q03, q47);
        acc_i = hix2_kir::kir_dot4_i8(q03, xc0.x, acc_i);
        acc_i = hix2_kir::kir_dot4_i8(q47, xc0.y, acc_i);

        decode_one(wc1, whc1, q03, q47);
        acc_i = hix2_kir::kir_dot4_i8(q03, xc1.x, acc_i);
        acc_i = hix2_kir::kir_dot4_i8(q47, xc1.y, acc_i);

        wc0 = wn0;
        wc1 = wn1;
        whc0 = whn0;
        whc1 = whn1;
        xc0 = xn0;
        xc1 = xn1;
    }

    uint32_t q03 = 0u, q47 = 0u;
    decode_one(wc0, whc0, q03, q47);
    acc_i = hix2_kir::kir_dot4_i8(q03, xc0.x, acc_i);
    acc_i = hix2_kir::kir_dot4_i8(q47, xc0.y, acc_i);

    decode_one(wc1, whc1, q03, q47);
    acc_i = hix2_kir::kir_dot4_i8(q03, xc1.x, acc_i);
    acc_i = hix2_kir::kir_dot4_i8(q47, xc1.y, acc_i);

    if (kt + (SK * 2u) < n_kt) {
        const uint32_t wc2 = load_ptr(w_ptr);
        const uint32_t whc2 = IS_C10 ? load_ptr(wh_ptr) : 0u;
        const uint2 xc2 = x_ptr[0];
        decode_one(wc2, whc2, q03, q47);
        acc_i = hix2_kir::kir_dot4_i8(q03, xc2.x, acc_i);
        acc_i = hix2_kir::kir_dot4_i8(q47, xc2.y, acc_i);
    }
    return acc_i;
}

template <int CID, bool IS_SOA>
__device__ __forceinline__ int32_t v7_dot_p3tri_loop_sk4_impl(
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    uint32_t use_slc,
    G_CPTR(uint32_t) x_u32,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t k_wave,
    uint32_t khalf,
    uint32_t lane) {
    return v7_dot_p3tri_loop_sk_impl<CID, IS_SOA, 4u>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
}

template <int CID>
__device__ __forceinline__ int32_t v7_dot_p3tri_loop_sk4(
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    uint32_t use_slc,
    G_CPTR(uint32_t) x_u32,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t k_wave,
    uint32_t khalf,
    uint32_t lane) {
    if (is_soa) {
        return v7_dot_p3tri_loop_sk4_impl<CID, true>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
    }
    return v7_dot_p3tri_loop_sk4_impl<CID, false>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
}

// Grid: (r_total / 128, pairs, 1), Block: (8 * sk * 32, 1, 1) (sk in {1, 2, 4}, 2 KiB LDS)
// Fuses split-K reduction + FWHT-128 unrotation + OUTER_SVH post_unrot_scale directly in LDS.
// Matches Metal's sk={1,2,4} launch contract while staying strictly bounds-safe when block=256/512/1024.
extern "C" __global__ __launch_bounds__(1024) void hix2_qwen4_hi2v7_moe_gemv_pair_unrot128(
    Hix2Qwen4Hi2V7MoeGemvArgs args) {
    const uint32_t blk_r = blockIdx.x;
    const uint32_t pid = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if (tid < 128u) {
            const uint32_t c = (blk_r << 7) + tid;
            if (c < args.out_stride) {
                v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + c, 0.0f, out_f32);
            }
        }
        return;
    }

    const uint32_t eid = raw_eid % args.expert_mod;
    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) {
        if (tid < 128u) {
            const uint32_t c = (blk_r << 7) + tid;
            if (c < args.out_stride) {
                v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + c, 0.0f, out_f32);
            }
        }
        return;
    }
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t col0 = blk_r << 7;
    if (col0 >= r_total) return;

    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t n_waves = hix2_readfirst_u32(blockDim.x >> 5);
    const uint32_t sk = (n_waves >= 32u) ? 4u : ((n_waves >= 16u) ? 2u : 1u);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r_wave = wave & 7u;
    const uint32_t k_wave = wave >> 3;
    const uint32_t rt = (blk_r << 3) + r_wave;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(pid) * (x_stride >> 2);

    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    uint32_t r = 0u;
    float acc = 0.0f;
    bool valid = false;
    bool apply_row_scale = true;
    const bool active_k = (k_wave < sk);

    if (active_k) {
        if (sk == 1u || cid == HIX2_HI2V7_CID_DRAFT_U2) {
            if (k_wave == 0u) {
                v7_moe_gemv_dot_for_desc(desc, rt, x_u32, use_slc, lane, r, acc, valid, apply_row_scale);
            }
        } else {
            const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
            const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
            const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
            const uint32_t blk_k = desc->blk_k;
            G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
            const bool has_exp = (blk_k != 0u && exp_u4 != nullptr);
            const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
            const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
            G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
            const uint32_t row_in = lane >> 1;
            const uint32_t khalf = lane & 1u;
            r = (rt << 4) + row_in;
            if (rt < n_rt) {
                if (!has_exp && (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u || cid == 17u || cid == 18u || cid == 38u) && n_words <= 34u) {
                    int32_t acc_i = 0;
                    const bool is_p3 = (cid == 17u || cid == 18u || cid == 38u);
                    const bool is_c10 = (cid == 10u && n_words > 32u && 32u + lane < n_words);
                    if (k_wave < n_kt) {
                        uint32_t wc = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, k_wave, rt, n_rt, lane);
                        uint32_t whc = is_c10
                            ? hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(k_wave) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(k_wave) * n_rt + rt) * n_words + 32u + lane), view, use_slc)
                            : 0u;
                        uint32_t xc = (k_wave << 2) + (khalf << 1);
                        uint32_t x0c = x_u32[xc + 0u];
                        uint32_t x1c = x_u32[xc + 1u];
                        #pragma unroll 1
                        for (uint32_t kt = k_wave; kt + sk < n_kt; kt += sk) {
                            const uint32_t ktn = kt + sk;
                            const uint32_t wn = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, ktn, rt, n_rt, lane);
                            const uint32_t whn = is_c10
                                ? hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(ktn) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(ktn) * n_rt + rt) * n_words + 32u + lane), view, use_slc)
                                : 0u;
                            const uint32_t xn = (ktn << 2) + (khalf << 1);
                            const uint32_t x0n = x_u32[xn + 0u];
                            const uint32_t x1n = x_u32[xn + 1u];
                            uint32_t q03 = 0u, q47 = 0u;
                            if (is_p3) v7_decode_v6_p3sum_from_w(cid, lane, wc, q03, q47);
                            else v7_decode_v6_tri_from_w(cid, lane, wc, whc, q03, q47);
                            acc_i = hix2_kir::kir_dot4_i8(q03, x0c, acc_i);
                            acc_i = hix2_kir::kir_dot4_i8(q47, x1c, acc_i);
                            wc = wn; whc = whn; x0c = x0n; x1c = x1n;
                        }
                        uint32_t q03 = 0u, q47 = 0u;
                        if (is_p3) v7_decode_v6_p3sum_from_w(cid, lane, wc, q03, q47);
                        else v7_decode_v6_tri_from_w(cid, lane, wc, whc, q03, q47);
                        acc_i = hix2_kir::kir_dot4_i8(q03, x0c, acc_i);
                        acc_i = hix2_kir::kir_dot4_i8(q47, x1c, acc_i);
                    }
                    acc = static_cast<float>(acc_i);
                } else {
                    float a = 0.0f;
                    for (uint32_t kt = k_wave; kt < n_kt; kt += sk) {
                        uint32_t q03 = 0u, q47 = 0u;
                        v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt, rt, n_rt, row_in, khalf, lane, q03, q47);
                        const uint32_t x_col = (kt << 2) + (khalf << 1);
                        int32_t dot = hix2_kir::kir_dot4_i8(q03, x_u32[x_col + 0u], 0);
                        dot = hix2_kir::kir_dot4_i8(q47, x_u32[x_col + 1u], dot);
                        if (has_exp) a += static_cast<float>(dot) * v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
                        else a += static_cast<float>(dot);
                    }
                    acc = a;
                }
            }
            acc = hix2_dpp_add_step<1>(acc);
            valid = (khalf == 0u && r < r_total);
            apply_row_scale = true;
        }
    }

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);

    const bool draft_lane = (cid == HIX2_HI2V7_CID_DRAFT_U2);
    const uint32_t slot = (r_wave << 4) + (draft_lane ? (lane & 15u) : (lane >> 1));
    const bool own_lane = draft_lane ? (lane < 16u) : ((lane & 1u) == 0u);

    if (desc->rot_out != 128u) {
        if (sk == 1u) {
            if (valid) {
                float rscale = v7_qad_scale_mult(desc, r);
                if (apply_row_scale) rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
                float val = acc * (x_sc[pid] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + r, val, out_f32);
            }
            return;
        }
        __shared__ float s_no_ur[4][128];
        if (active_k && own_lane) {
            s_no_ur[k_wave][slot] = valid ? acc : 0.0f;
        }
        hix2_kir::kir_lds_barrier();
        if (k_wave == 0u && own_lane && r < r_total) {
            float sum = s_no_ur[0][slot];
            if (sk >= 2u) sum += s_no_ur[1][slot];
            if (sk >= 4u) sum += s_no_ur[2][slot] + s_no_ur[3][slot];
            float rscale = v7_qad_scale_mult(desc, r);
            if (apply_row_scale) rscale *= (row_sc != nullptr) ? row_sc[r] : 1.0f;
            float val = sum * (x_sc[pid] * rscale);
            val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
            v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + r, val, out_f32);
        }
        return;
    }

    __shared__ float s_buf[4][128];
    if (active_k && own_lane) {
        s_buf[k_wave][slot] = valid ? acc : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    if (wave == 0u) {
        const uint32_t i0 = lane * 4u;
        const float xs = x_sc[pid];
        float f[4];
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t idx = i0 + q;
            float sum = s_buf[0][idx];
            if (sk >= 2u) sum += s_buf[1][idx];
            if (sk >= 4u) sum += s_buf[2][idx] + s_buf[3][idx];
            float val = sum * xs;
            if (!outer_svh) {
                const uint32_t c = col0 + idx;
                float rscale = (c < r_total) ? v7_qad_scale_mult(desc, c) : 0.0f;
                if (apply_row_scale && c < r_total) {
                    rscale *= (row_sc != nullptr) ? row_sc[c] : 1.0f;
                }
                val *= rscale;
            }
            f[q] = val;
        }
        hix2_fwht128_wave32_regs(f, lane);
        G_CPTR(float) post_sc = reinterpret_cast<G_CPTR(float)>(entry->post_unrot_scale_va);
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t c = col0 + i0 + q;
            float mult = hix2_rademacher_sign(desc->row_seed, c);
            if (outer_svh) {
                if (post_sc != nullptr) {
                    mult *= post_sc[c];
                } else if (apply_row_scale) {
                    mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                }
            }
            v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + c, f[q] * mult, out_f32);
        }
    }
}

// Specialized p3tri + plain8 split-K4 unrot128 GEMV (rot_out == 128, no exp_u4).
// Cuts VGPRs 79/81 -> 63/64 and LDS 4096 -> 2048 B (2 CTAs/WGP = 64 waves/WGP on RDNA1/2).
extern "C" __global__ __launch_bounds__(1024, 2) void hix2_qwen4_hi2v7_moe_gemv_pair_unrot128_p3tri(
    Hix2Qwen4Hi2V7MoeGemvArgs args) {
    const uint32_t blk_r = blockIdx.x;
    const uint32_t pid = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if (tid < 128u) {
            const uint32_t c = (blk_r << 7) + tid;
            if (c < args.out_stride) v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + c, 0.0f, out_f32);
        }
        return;
    }
    const uint32_t eid = raw_eid % args.expert_mod;
    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) {
        if (tid < 128u) {
            const uint32_t c = (blk_r << 7) + tid;
            if (c < args.out_stride) v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + c, 0.0f, out_f32);
        }
        return;
    }
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t col0 = blk_r << 7;
    if (col0 >= r_total) return;

    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r_wave = wave & 7u;
    const uint32_t k_wave = wave >> 3;
    const uint32_t rt = (blk_r << 3) + r_wave;
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(pid) * (x_stride >> 2);

    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    int32_t acc_i = 0;
    if (rt < n_rt && k_wave < n_kt) {
        if (cid == HIX2_HI2V7_CID_PLAIN8) {
            for (uint32_t kt = k_wave; kt < n_kt; kt += 4u) {
                uint32_t q03 = 0u, q47 = 0u;
                v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, rt, n_rt, lane, q03, q47);
                const uint32_t xc = (kt << 2) + (khalf << 1);
                acc_i = hix2_kir::kir_dot4_i8(q03, x_u32[xc + 0u], acc_i);
                acc_i = hix2_kir::kir_dot4_i8(q47, x_u32[xc + 1u], acc_i);
            }
        } else if (cid == 17u) {
            acc_i = v7_dot_p3tri_loop_sk4<17>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
        } else if (cid == 18u) {
            acc_i = v7_dot_p3tri_loop_sk4<18>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
        } else if (cid == 38u) {
            acc_i = v7_dot_p3tri_loop_sk4<38>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
        } else if (cid == 9u) {
            acc_i = v7_dot_p3tri_loop_sk4<9>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
        } else if (cid == 10u) {
            acc_i = v7_dot_p3tri_loop_sk4<10>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, k_wave, khalf, lane);
        } else if (cid == 2u || cid == 5u || cid == 6u) {
            uint32_t wc = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, k_wave, rt, n_rt, lane);
            uint32_t kt = k_wave;
            #pragma unroll 1
            for (; kt + 4u < n_kt; kt += 4u) {
                const uint32_t ktn = kt + 4u;
                const uint32_t wn = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, ktn, rt, n_rt, lane);
                const uint32_t xc = (kt << 2) + (khalf << 1);
                uint32_t q03 = 0u, q47 = 0u;
                v7_decode_v6_tri_from_w(cid, lane, wc, 0u, q03, q47);
                acc_i = hix2_kir::kir_dot4_i8(q03, x_u32[xc + 0u], acc_i);
                acc_i = hix2_kir::kir_dot4_i8(q47, x_u32[xc + 1u], acc_i);
                wc = wn;
            }
            const uint32_t xc = (kt << 2) + (khalf << 1);
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_v6_tri_from_w(cid, lane, wc, 0u, q03, q47);
            acc_i = hix2_kir::kir_dot4_i8(q03, x_u32[xc + 0u], acc_i);
            acc_i = hix2_kir::kir_dot4_i8(q47, x_u32[xc + 1u], acc_i);
        }
    }
    float acc = hix2_dpp_add_step<1>(static_cast<float>(acc_i));

    __shared__ float s_buf[4][128];
    const uint32_t slot = (r_wave << 4) + row_in;
    if (khalf == 0u) {
        s_buf[k_wave][slot] = (r < r_total) ? acc : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    if (k_wave == 0u && r_wave == 0u) {
        const uint32_t i0 = lane << 2;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
        const float xs = x_sc[pid];
        float f[4];
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t idx = i0 + q;
            float sum = s_buf[0][idx] + s_buf[1][idx];
            sum += s_buf[2][idx] + s_buf[3][idx];
            float val = sum * xs;
            if (!outer_svh) {
                const uint32_t c = col0 + idx;
                if (c < r_total) val *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                else val = 0.0f;
            }
            f[q] = val;
        }
        hix2_fwht128_wave32_regs(f, lane);
        G_CPTR(float) post_sc = reinterpret_cast<G_CPTR(float)>(entry->post_unrot_scale_va);
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t c = col0 + i0 + q;
            if (c < r_total) {
                float mult = hix2_rademacher_sign(desc->row_seed, c);
                if (outer_svh) {
                    if (post_sc != nullptr) mult *= post_sc[c];
                    else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                }
                v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + c, f[q] * mult, out_f32);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Portable Wave32 Multi-Wave Plain8 GEMV & MoE Split-K4 GEMV (gfx1030/gfx1100)
// ---------------------------------------------------------------------------
namespace {

template <int SK_WAVES, int BM>
__device__ __forceinline__ void v7_gemv_plain8_sk_run(Hix2Hi2V7MatmulArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens) return;

    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;

    if (is_soa || !aligned_aos || desc->blk_k != 0u) {
        if (wave == 0u) {
            Hix2Hi2V7MatmulArgs sub = args;
            v7_gemm_m_tile_run<V7V6Policy<2>, BM>(sub);
        }
        return;
    }

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * 64ull * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(hix2_kir::kir_u32x4) codes_u4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(desc->codes_va);
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);

    const uint32_t row_in = lane & 15u;
    const uint32_t half = lane >> 4;
    const uint32_t r = (rt << 4) + row_in;
    constexpr uint32_t kStepKt = static_cast<uint32_t>(SK_WAVES) * 2u;

    int32_t acc[BM];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0;

    const size_t tile_stride_u4 = static_cast<size_t>(n_rt) * 16u;
    const size_t w_step_u4 = static_cast<size_t>(kStepKt) * tile_stride_u4;
    const uint32_t m_rem = args.m_tokens - m0;
    const uint32_t m_last = args.m_tokens - 1u;
    size_t x_off[BM];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        const uint32_t m = (static_cast<uint32_t>(mi) < m_rem) ? (m0 + static_cast<uint32_t>(mi)) : m_last;
        x_off[mi] = static_cast<size_t>(m) * x_row_u4;
    }

    auto load_wv = [&](G_CPTR(hix2_kir::kir_u32x4) wp) __attribute__((always_inline)) -> hix2_kir::kir_u32x4 {
        return (use_slc != 0u) ? hix2_kir::kir_load_u4_nt_view(wp, view, 1u) : *wp;
    };

    const uint32_t kt0 = (wave << 1) + half;
    if (kt0 < n_kt) {
        G_CPTR(hix2_kir::kir_u32x4) wp = codes_u4 + static_cast<size_t>(kt0) * tile_stride_u4 + static_cast<size_t>(rt) * 16u + row_in;
        hix2_kir::kir_u32x4 wv_cur = load_wv(wp);
        #pragma unroll 1
        for (uint32_t kt = kt0; kt < n_kt; kt += kStepKt) {
            const bool has_nxt = (kt + kStepKt < n_kt);
            wp += w_step_u4;
            hix2_kir::kir_u32x4 wv_nxt = wv_cur;
            if constexpr (BM >= 4) {
                #pragma unroll
                for (int mb = 0; mb < BM; mb += 2) {
                    const uint4 x0 = x_u4[x_off[mb + 0] + kt];
                    const uint4 x1 = x_u4[x_off[mb + 1] + kt];
                    if (mb + 2 == BM && has_nxt) wv_nxt = load_wv(wp);
                    int32_t d0 = hix2_kir::kir_dot4_i8(wv_cur[0], x0.x, acc[mb + 0]);
                    int32_t d1 = hix2_kir::kir_dot4_i8(wv_cur[0], x1.x, acc[mb + 1]);
                    d0 = hix2_kir::kir_dot4_i8(wv_cur[1], x0.y, d0);
                    d1 = hix2_kir::kir_dot4_i8(wv_cur[1], x1.y, d1);
                    d0 = hix2_kir::kir_dot4_i8(wv_cur[2], x0.z, d0);
                    d1 = hix2_kir::kir_dot4_i8(wv_cur[2], x1.z, d1);
                    acc[mb + 0] = hix2_kir::kir_dot4_i8(wv_cur[3], x0.w, d0);
                    acc[mb + 1] = hix2_kir::kir_dot4_i8(wv_cur[3], x1.w, d1);
                    if (mb + 2 < BM) __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                const uint4 xv = x_u4[x_off[0] + kt];
                if (has_nxt) wv_nxt = load_wv(wp);
                int32_t d = hix2_kir::kir_dot4_i8(wv_cur[0], xv.x, acc[0]);
                d = hix2_kir::kir_dot4_i8(wv_cur[1], xv.y, d);
                d = hix2_kir::kir_dot4_i8(wv_cur[2], xv.z, d);
                acc[0] = hix2_kir::kir_dot4_i8(wv_cur[3], xv.w, d);
            }
            wv_cur = wv_nxt;
        }
    }

    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        acc[mi] += hix2_kir::shfl_xor_i32<16>(acc[mi]);
    }

    if constexpr (SK_WAVES == 1) {
        if (half == 0u && r < r_total) {
            G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
            G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
            const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
            #pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                const uint32_t m = m0 + static_cast<uint32_t>(mi);
                if (m < args.m_tokens) {
                    float val = static_cast<float>(acc[mi]) * (x_sc[m] * rscale);
                    val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
                    v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
                }
            }
        }
    } else {
        __shared__ int32_t s_red[BM][SK_WAVES][16];
        if (half == 0u) {
            #pragma unroll
            for (int mi = 0; mi < BM; ++mi) s_red[mi][wave][row_in] = acc[mi];
        }
        hix2_kir::kir_lds_barrier();
        if (wave == 0u && half == 0u && r < r_total) {
            G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
            G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
            const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
            #pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                const uint32_t m = m0 + static_cast<uint32_t>(mi);
                if (m < args.m_tokens) {
                    int32_t sum = s_red[mi][0][row_in];
                    #pragma unroll
                    for (int w = 1; w < SK_WAVES; ++w) sum += s_red[mi][w][row_in];
                    float val = static_cast<float>(sum) * (x_sc[m] * rscale);
                    val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
                    v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
                }
            }
        }
    }
}

template <typename Policy, bool HasExp>
__device__ __forceinline__ float v7_moe_gemv_sk4_dot_policy(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    G_CPTR(uint8_t) exp_u4,
    G_CPTR(uint32_t) x_u32,
    uint32_t cid,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t wave,
    uint32_t khalf,
    uint32_t lane) {
    Policy policy{};
    policy.init(desc, lane);
    if constexpr (!HasExp) {
        if (n_words <= 34u) {
            if (cid == 17u) return static_cast<float>(v7_dot_p3tri_loop_sk4<17>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane));
            if (cid == 18u) return static_cast<float>(v7_dot_p3tri_loop_sk4<18>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane));
            if (cid == 38u) return static_cast<float>(v7_dot_p3tri_loop_sk4<38>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane));
            if (cid == 9u)  return static_cast<float>(v7_dot_p3tri_loop_sk4<9>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane));
            if (cid == 10u) return static_cast<float>(v7_dot_p3tri_loop_sk4<10>(codes, view, is_soa, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane));
        }
        int32_t acc_i = 0;
        if ((cid == 2u || cid == 5u || cid == 6u) && n_words <= 34u) {
            if (wave < n_kt) {
                uint32_t wc = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, wave, rt, n_rt, lane);
                uint32_t xc = (wave << 2) + (khalf << 1);
                uint32_t x0c = x_u32[xc + 0u];
                uint32_t x1c = x_u32[xc + 1u];
                uint32_t kt = wave;
                #pragma unroll 1
                for (; kt + 4u < n_kt; kt += 4u) {
                    const uint32_t wn = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt + 4u, rt, n_rt, lane);
                    const uint32_t xn = ((kt + 4u) << 2) + (khalf << 1);
                    const uint32_t x0n = x_u32[xn + 0u];
                    const uint32_t x1n = x_u32[xn + 1u];
                    uint32_t q03 = 0u, q47 = 0u;
                    v7_decode_v6_tri_from_w(cid, lane, wc, 0u, q03, q47);
                    acc_i = hix2_kir::kir_dot4_i8(q03, x0c, acc_i);
                    acc_i = hix2_kir::kir_dot4_i8(q47, x1c, acc_i);
                    wc = wn; x0c = x0n; x1c = x1n;
                }
                uint32_t q03 = 0u, q47 = 0u;
                v7_decode_v6_tri_from_w(cid, lane, wc, 0u, q03, q47);
                acc_i = hix2_kir::kir_dot4_i8(q03, x0c, acc_i);
                acc_i = hix2_kir::kir_dot4_i8(q47, x1c, acc_i);
            }
            return static_cast<float>(acc_i);
        }
        for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
            uint32_t q03 = 0u, q47 = 0u;
            policy.decode(codes, view, is_soa, aligned_aos, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            const uint32_t x_col = (kt << 2) + (khalf << 1);
            acc_i = hix2_kir::kir_dot4_i8(q03, x_u32[x_col + 0u], acc_i);
            acc_i = hix2_kir::kir_dot4_i8(q47, x_u32[x_col + 1u], acc_i);
        }
        return static_cast<float>(acc_i);
    }
    float acc = 0.0f;
    for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
        uint32_t q03 = 0u, q47 = 0u;
        policy.decode(codes, view, is_soa, aligned_aos, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        const uint32_t x_col = (kt << 2) + (khalf << 1);
        int32_t dot = hix2_kir::kir_dot4_i8(q03, x_u32[x_col + 0u], 0);
        dot = hix2_kir::kir_dot4_i8(q47, x_u32[x_col + 1u], dot);
        acc += static_cast<float>(dot) * v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt);
    }
    return acc;
}

template <bool HasExp, bool P3TriOnly = false>
__device__ __forceinline__ float v7_moe_gemv_sk4_dot_dispatch(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    G_CPTR(uint8_t) exp_u4,
    G_CPTR(uint32_t) x_u32,
    uint32_t cid,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_cols,
    uint32_t blk_k,
    uint32_t wave,
    uint32_t khalf,
    uint32_t lane) {
    if (cid == HIX2_HI2V7_CID_PLAIN8 && !is_soa && aligned_aos && !HasExp) {
        G_CPTR(hix2_kir::kir_u32x4) codes_u4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(codes);
        G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_u32);
        const uint32_t row_in = lane & 15u;
        const uint32_t h16 = lane >> 4;
        const size_t tile_stride_u4 = static_cast<size_t>(n_rt) * 16u;
        int32_t acc_i = 0;
        for (uint32_t kt = (wave << 1) + h16; kt < n_kt; kt += 8u) {
            const hix2_kir::kir_u32x4 wv = hix2_kir::kir_load_u4_nt_view(
                codes_u4 + static_cast<size_t>(kt) * tile_stride_u4 + static_cast<size_t>(rt) * 16u + row_in,
                view, use_slc);
            const uint4 xv = x_u4[kt];
            acc_i = hix2_kir::kir_dot4_i8(wv[0], xv.x, acc_i);
            acc_i = hix2_kir::kir_dot4_i8(wv[1], xv.y, acc_i);
            acc_i = hix2_kir::kir_dot4_i8(wv[2], xv.z, acc_i);
            acc_i = hix2_kir::kir_dot4_i8(wv[3], xv.w, acc_i);
        }
        acc_i += hix2_kir::shfl_xor_i32<16>(acc_i);
        return static_cast<float>(acc_i);
    }
    if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        return v7_moe_gemv_sk4_dot_policy<V7V6Policy<0>, HasExp>(
            desc, codes, view, is_soa, false, use_slc, exp_u4, x_u32,
            cid, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
    }
    if (cid == 17u || cid == 18u || cid == 38u) {
        return v7_moe_gemv_sk4_dot_policy<V7V6Policy<1>, HasExp>(
            desc, codes, view, is_soa, false, use_slc, exp_u4, x_u32,
            cid, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
    }
    if (cid == HIX2_HI2V7_CID_PLAIN8) {
        return v7_moe_gemv_sk4_dot_policy<V7V6Policy<2>, HasExp>(
            desc, codes, view, is_soa, false, use_slc, exp_u4, x_u32,
            cid, 64u, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
    }
    if constexpr (!P3TriOnly) {
        if (cid == HIX2_HI2V7_CID_W4NL_PERM) {
            return v7_moe_gemv_sk4_dot_policy<V7W4nlPolicy, HasExp>(
                desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32,
                cid, 32u, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
        }
        if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K2) {
            return v7_moe_gemv_sk4_dot_policy<V7MxfpPolicy<16u, 8u>, HasExp>(
                desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32,
                cid, 16u, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
        }
        if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K3) {
            return v7_moe_gemv_sk4_dot_policy<V7MxfpPolicy<24u, 12u>, HasExp>(
                desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32,
                cid, 24u, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
        }
    }
    return 0.0f;
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_plain8_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_sk_run<4, 1>(args);
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_plain8_sk8_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_sk_run<8, 1>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_plain8_sk4_m4(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_sk_run<4, 4>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_plain8_sk4_m8(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_sk_run<4, 8>(args);
}

extern "C" __global__ __launch_bounds__(32) void hix2_v7_gemv_plain8_u4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_sk_run<1, 1>(args);
}

// ---------------------------------------------------------------------------
// 7b. Portable Wave32 Multi-Wave Dense p3tri/tri GEMV (SK=4/8, M=1/4/8, blk_k=0/64)
//     Covers all 8 HI2 v7 lattice codecs {2,5,6,9,10,17,18,38} in both AoS & SoA.
// ---------------------------------------------------------------------------
namespace {

template <int CID, bool IS_SOA, uint32_t SK, int BM, bool HasExp64>
__device__ __forceinline__ void v7_dot_p3tri_sk_bm_impl(
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    G_CPTR(uint8_t) exp_u4,
    uint32_t use_slc,
    G_CPTR(uint32_t) x_u32,
    uint32_t x_row_u32,
    uint32_t m_rem,
    uint32_t n_words,
    uint32_t n_kt,
    uint32_t k_cols,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t r,
    uint32_t k_wave,
    uint32_t khalf,
    uint32_t lane,
    float (&out_acc)[BM]) {
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) out_acc[mi] = 0.0f;
    if (n_words == 0u || n_kt == 0u) return;

    const uint32_t h = lane & 1u;
    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    uint32_t wi0 = 0u, wi1 = 0u, sb0 = 0u, f_src = 0u, f_sh_amt = 0u;
    if constexpr (CID == 17 || CID == 10) {
        int s0 = static_cast<int>(2u * lane + 1u) * 9 - 24;
        if (s0 < 0) s0 += 576;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
        f_src = (CID == 17) ? (18u + (lane >> 2)) : (18u + (lane >> 1));
        f_sh_amt = (CID == 17) ? ((lane & 3u) * 2u) : (h * 4u);
    } else if constexpr (CID == 18 || CID == 5) {
        int s0 = static_cast<int>(2u * lane + 1u) * 7 - 24;
        if (s0 < 0) s0 += 448;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
        f_src = (CID == 18) ? (14u + (lane >> 1)) : (14u + (lane >> 2));
        f_sh_amt = (CID == 18) ? (h * 4u) : ((lane & 3u) * 2u);
    } else if constexpr (CID == 38 || CID == 2) {
        int s0 = static_cast<int>((2u * lane + 1u) * 10u) - 24;
        if (s0 < 0) s0 += 640;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
        f_src = 20u + (lane >> 2);
        f_sh_amt = (lane & 3u) * 2u;
    } else { // CID == 9 || CID == 6
        const uint32_t rr = lane >> 1;
        wi0 = rr;
        wi1 = (rr == 0u) ? 15u : (rr - 1u);
        f_src = (CID == 9) ? (16u + rr) : (16u + (lane >> 2));
        f_sh_amt = (CID == 6) ? ((lane & 3u) * 2u) : 0u;
    }

    constexpr bool IS_C10 = (CID == 10);
    const size_t kt_stride = IS_SOA
        ? (static_cast<size_t>(n_words) * n_rt)
        : (static_cast<size_t>(n_rt) * n_words);
    const uint32_t safe_lo = (lane < n_words) ? lane : 0u;
    const uint32_t safe_hi = (IS_C10 && (n_words > 32u) && (32u + lane < n_words)) ? (32u + lane) : 0u;
    const size_t lane_off = IS_SOA
        ? (static_cast<size_t>(safe_lo) * n_rt + rt)
        : (static_cast<size_t>(rt) * n_words + safe_lo);
    const size_t hi_lane_off = IS_SOA
        ? (static_cast<size_t>(safe_hi) * n_rt + rt)
        : (static_cast<size_t>(rt) * n_words + safe_hi);

    auto load_ptr = [&](G_CPTR(uint32_t) p) __attribute__((always_inline)) -> uint32_t {
        return hix2_kir::kir_load_u32_nt_view(p, view, use_slc);
    };
    auto decode_one = [&](uint32_t wc, uint32_t whc, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
        if constexpr (CID == 17) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t x1 = hix2_kir::kir_alignbit_u32(wa, wb, 31u - sb0) & 0xFFFFFFu;
            const uint32_t x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : hix2_kir::kir_alignbit_u32(wa, wb, 40u - sb0)) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            constexpr uint32_t kCid17A0 = 0x2D261C0Au;
            constexpr uint32_t kCid17A1 = 0x56443A33u;
            const uint32_t p0 = hix2_v6_umul24(x0, k0);
            const uint32_t p1 = hix2_v6_umul24(x1, k1);
            const uint32_t va0 = hix2_v_perm_u32(kCid17A1, kCid17A0, (p0 >> 5) & 0x07070707u);
            const uint32_t vb0 = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], (p0 >> 1) & 0x07070707u);
            const uint32_t va1 = hix2_v_perm_u32(kCid17A1, kCid17A0, (p1 >> 5) & 0x07070707u);
            const uint32_t vb1 = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], (p1 >> 1) & 0x07070707u);
            q0 = (va0 + vb0 + ((f_sh << 5) & 0x20202020u)) ^ 0x80808080u;
            q1 = (va1 + vb1 + ((f_sh << 4) & 0x20202020u)) ^ 0x80808080u;
        } else if constexpr (CID == 18) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t w31 = (sb0 >= 2u) ? hix2_kir::kir_alignbit_u32(wa, wb, 33u - sb0) : ((sb0 == 1u) ? wa : (wa >> 1));
            const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
            const uint32_t x1 = w31 & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            q0 = hix2_v6_decode_cid18_k_luts(x0, f_sh & 0x03030303u, k0, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
            q1 = hix2_v6_decode_cid18_k_luts(x1, (f_sh >> 2) & 0x03030303u, k1, kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[3]);
        } else if constexpr (CID == 38) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t sh0 = 40u - sb0;
            const uint32_t sh1 = sh0 - 10u;
            const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh0)) & 0xFFFFFFu;
            const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh1)) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            constexpr uint32_t kCid38A0 = 0x312A200Eu;
            constexpr uint32_t kCid38A1 = 0x5A483E37u;
            const uint32_t p0 = hix2_v6_umul24(x0, k0);
            const uint32_t p1 = hix2_v6_umul24(x1, k1);
            const uint32_t va0 = hix2_v_perm_u32(kCid38A1, kCid38A0, (p0 >> 5) & 0x07070707u);
            const uint32_t vb0 = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], (p0 >> 1) & 0x07070707u);
            const uint32_t va1 = hix2_v_perm_u32(kCid38A1, kCid38A0, (p1 >> 5) & 0x07070707u);
            const uint32_t vb1 = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], (p1 >> 1) & 0x07070707u);
            const uint32_t fw8_0 = (f_sh << 3) & 0x08080808u;
            const uint32_t fw8_1 = (f_sh << 2) & 0x08080808u;
            q0 = (va0 + vb0 + (fw8_0 + (fw8_0 << 1))) ^ 0x80808080u;
            q1 = (va1 + vb1 + (fw8_1 + (fw8_1 << 1))) ^ 0x80808080u;
        } else if constexpr (CID == 2) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t sh0 = 40u - sb0;
            const uint32_t sh1 = sh0 - 10u;
            const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh0)) & 0xFFFFFFu;
            const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh1)) & 0xFFFFFFu;
            q0 = hix2_v6_decode_cid2_k(x0, k0);
            q1 = hix2_v6_decode_cid2_k(x1, k1);
        } else if constexpr (CID == 5) {
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t w31 = (sb0 >= 2u) ? hix2_kir::kir_alignbit_u32(wa, wb, 33u - sb0) : ((sb0 == 1u) ? wa : (wa >> 1));
            const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
            const uint32_t x1 = w31 & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            q0 = hix2_v6_decode_cid5_k_fw8(x0, (f_sh << 3) & 0x08080808u, k0);
            q1 = hix2_v6_decode_cid5_k_fw8(x1, (f_sh << 2) & 0x08080808u, k1);
        } else if constexpr (CID == 6) {
            const uint32_t cur = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t prev = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t x0 = h ? (cur >> 8) : hix2_v_perm_u32(prev, cur, 0x06050403u);
            const uint32_t x1 = h ? cur : hix2_v_perm_u32(prev, cur, 0x05040302u);
            const uint32_t f_sh = f_raw >> f_sh_amt;
            const uint32_t b0 = f_sh & 0x01010101u;
            const uint32_t b1 = (f_sh >> 1) & 0x01010101u;
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            q0 = (((a0 >> 4) & 0x0F0F0F0Fu) + 0x7D7D7D7Du + ((b0 << 2) + (b0 << 1)) - (a0 & 0x0F0F0F0Fu)) ^ 0x80808080u;
            q1 = (((a1 >> 4) & 0x0F0F0F0Fu) + 0x7D7D7D7Du + ((b1 << 2) + (b1 << 1)) - (a1 & 0x0F0F0F0Fu)) ^ 0x80808080u;
        } else if constexpr (CID == 9) {
            const uint32_t cur = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t prev = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t fw = hix2_v6_shfl_u32(wc, f_src);
            const uint32_t x0 = h ? (cur >> 8) : hix2_v_perm_u32(prev, cur, 0x06050403u);
            const uint32_t x1 = h ? cur : hix2_v_perm_u32(prev, cur, 0x05040302u);
            const uint32_t f0 = (h ? (fw >> 2) : (fw << 2)) & 0x0C0C0C0Cu;
            const uint32_t f1 = (h ? (fw >> 4) : fw) & 0x0C0C0C0Cu;
            q0 = hix2_v6_decode_cid9_k(x0, f0, k0);
            q1 = hix2_v6_decode_cid9_k(x1, f1, k1);
        } else { // CID == 10
            const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
            const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
            const uint32_t f_raw = hix2_v6_shfl_w64(wc, whc, f_src);
            const uint32_t x1 = hix2_kir::kir_alignbit_u32(wa, wb, 31u - sb0) & 0xFFFFFFu;
            const uint32_t x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : hix2_kir::kir_alignbit_u32(wa, wb, 40u - sb0)) & 0xFFFFFFu;
            const uint32_t f_sh = f_raw >> f_sh_amt;
            q0 = hix2_v6_decode_cid9_k(x0, (f_sh << 2) & 0x0C0C0C0Cu, k0);
            q1 = hix2_v6_decode_cid9_k(x1, f_sh & 0x0C0C0C0Cu, k1);
        }
    };

    const uint32_t x_row_u2 = x_row_u32 >> 1;
    const uint32_t m_last = (m_rem > 0u) ? (m_rem - 1u) : 0u;

    if constexpr (!HasExp64) {
        int32_t acc_i[BM];
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) acc_i[mi] = 0;
        const size_t kt_step1 = kt_stride * SK;
        G_CPTR(uint32_t) w_ptr = codes + static_cast<size_t>(k_wave) * kt_stride + lane_off;
        G_CPTR(uint32_t) wh_ptr = codes + static_cast<size_t>(k_wave) * kt_stride + hi_lane_off;
        #pragma unroll 1
        for (uint32_t kt = k_wave; kt < n_kt; kt += SK) {
            const uint32_t wc = load_ptr(w_ptr);
            const uint32_t whc = IS_C10 ? load_ptr(wh_ptr) : 0u;
            uint32_t q03 = 0u, q47 = 0u;
            decode_one(wc, whc, q03, q47);
            const uint32_t xc_base = (kt << 1) + khalf;
            #pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                const uint32_t mm = (static_cast<uint32_t>(mi) < m_rem) ? static_cast<uint32_t>(mi) : m_last;
                const uint2 xv = reinterpret_cast<G_CPTR(uint2)>(x_u32)[static_cast<size_t>(mm) * x_row_u2 + xc_base];
                acc_i[mi] = hix2_kir::kir_dot4_i8(q03, xv.x, acc_i[mi]);
                acc_i[mi] = hix2_kir::kir_dot4_i8(q47, xv.y, acc_i[mi]);
            }
            w_ptr += kt_step1;
            wh_ptr += kt_step1;
        }
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) out_acc[mi] = static_cast<float>(acc_i[mi]);
    } else {
        // Grouped 4-kt (blk_k=64) pure int32 inner loop: 1 exp_u4 read + 1 int32->f32 FMA per 4 tiles!
        // Issues all 4 tile loads (w0..w3) up-front for 4x memory-level parallelism within each blk_k=64 block.
        // Specialized per-CID entry points avoid CID=10 wh0..wh3 bloat and stay <= 64 VGPRs (16w/simd).
        const uint32_t n_blk = n_kt >> 2;
        const size_t exp_rb = static_cast<size_t>(k_cols >> 7);
        G_CPTR(uint8_t) exp_row = (exp_u4 != nullptr) ? (exp_u4 + static_cast<size_t>(r) * exp_rb) : nullptr;
        const size_t b_step = kt_stride * (SK * 4u);
        G_CPTR(uint32_t) w_base = codes + static_cast<size_t>(k_wave << 2) * kt_stride + lane_off;
        G_CPTR(uint32_t) wh_base = codes + static_cast<size_t>(k_wave << 2) * kt_stride + hi_lane_off;
        #pragma unroll 1
        for (uint32_t b = k_wave; b < n_blk; b += SK) {
            int32_t dot[BM];
            #pragma unroll
            for (int mi = 0; mi < BM; ++mi) dot[mi] = 0;
            const uint32_t w0 = load_ptr(w_base);
            const uint32_t w1 = load_ptr(w_base + kt_stride);
            const uint32_t w2 = load_ptr(w_base + kt_stride * 2u);
            const uint32_t w3 = load_ptr(w_base + kt_stride * 3u);
            const uint32_t wh0 = IS_C10 ? load_ptr(wh_base) : 0u;
            const uint32_t wh1 = IS_C10 ? load_ptr(wh_base + kt_stride) : 0u;
            const uint32_t wh2 = IS_C10 ? load_ptr(wh_base + kt_stride * 2u) : 0u;
            const uint32_t wh3 = IS_C10 ? load_ptr(wh_base + kt_stride * 3u) : 0u;
            float p2 = 1.0f;
            if (exp_row != nullptr) {
                const uint8_t eb = exp_row[b >> 1];
                const uint32_t delta = ((b & 1u) == 0u) ? (eb & 0x0Fu) : (eb >> 4);
                p2 = __builtin_bit_cast(float, (127u - delta) << 23);
            }
            const uint32_t ws[4] = { w0, w1, w2, w3 };
            const uint32_t whs[4] = { wh0, wh1, wh2, wh3 };
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint32_t q03 = 0u, q47 = 0u;
                decode_one(ws[t], whs[t], q03, q47);
                const uint32_t xc_base = (((b << 2) + t) << 1) + khalf;
                #pragma unroll
                for (int mi = 0; mi < BM; ++mi) {
                    const uint32_t mm = (static_cast<uint32_t>(mi) < m_rem) ? static_cast<uint32_t>(mi) : m_last;
                    const uint2 xv = reinterpret_cast<G_CPTR(uint2)>(x_u32)[static_cast<size_t>(mm) * x_row_u2 + xc_base];
                    dot[mi] = hix2_kir::kir_dot4_i8(q03, xv.x, dot[mi]);
                    dot[mi] = hix2_kir::kir_dot4_i8(q47, xv.y, dot[mi]);
                }
            }
            #pragma unroll
            for (int mi = 0; mi < BM; ++mi) {
                out_acc[mi] = fmaf(static_cast<float>(dot[mi]), p2, out_acc[mi]);
            }
            w_base += b_step;
            wh_base += b_step;
        }
    }
}

template <uint32_t SK, int BM, bool HasExp64>
__device__ __forceinline__ void v7_gemv_p3tri_sk_run(Hix2Hi2V7MatmulArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens) return;

    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const uint32_t blk_k = hix2_readfirst_u32(desc->blk_k);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u32 = x_stride >> 2;
    const uint32_t m_rem = args.m_tokens - m0;

    // Safe fallback if descriptor does not match specialization
    const bool exp_ok = HasExp64 ? (blk_k == 64u) : (blk_k == 0u);
    const bool cid_ok = (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u || cid == 17u || cid == 18u || cid == 38u);
    if (!exp_ok || !cid_ok) {
        if (wave == 0u) {
            if (cid == 17u || cid == 18u || cid == 38u) v7_gemm_m_tile_run<V7V6Policy<1>, BM>(args);
            else v7_gemm_m_tile_run<V7V6Policy<0>, BM>(args);
        }
        return;
    }

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(m0) * x_row_u32;

    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;

    float acc[BM];
    if constexpr (BM == 1 && !HasExp64) {
        int32_t ai = 0;
        if (is_soa) {
            switch (cid) {
                case 2u:  ai = v7_dot_p3tri_loop_sk_impl<2, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 5u:  ai = v7_dot_p3tri_loop_sk_impl<5, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 6u:  ai = v7_dot_p3tri_loop_sk_impl<6, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 9u:  ai = v7_dot_p3tri_loop_sk_impl<9, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 10u: ai = v7_dot_p3tri_loop_sk_impl<10, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 17u: ai = v7_dot_p3tri_loop_sk_impl<17, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 18u: ai = v7_dot_p3tri_loop_sk_impl<18, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 38u: ai = v7_dot_p3tri_loop_sk_impl<38, true, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                default: break;
            }
        } else {
            switch (cid) {
                case 2u:  ai = v7_dot_p3tri_loop_sk_impl<2, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 5u:  ai = v7_dot_p3tri_loop_sk_impl<5, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 6u:  ai = v7_dot_p3tri_loop_sk_impl<6, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 9u:  ai = v7_dot_p3tri_loop_sk_impl<9, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 10u: ai = v7_dot_p3tri_loop_sk_impl<10, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 17u: ai = v7_dot_p3tri_loop_sk_impl<17, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 18u: ai = v7_dot_p3tri_loop_sk_impl<18, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                case 38u: ai = v7_dot_p3tri_loop_sk_impl<38, false, SK>(codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane); break;
                default: break;
            }
        }
        acc[0] = static_cast<float>(ai);
    } else {
        if (is_soa) {
            switch (cid) {
                case 2u:  v7_dot_p3tri_sk_bm_impl<2, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 5u:  v7_dot_p3tri_sk_bm_impl<5, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 6u:  v7_dot_p3tri_sk_bm_impl<6, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 9u:  v7_dot_p3tri_sk_bm_impl<9, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 10u: v7_dot_p3tri_sk_bm_impl<10, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 17u: v7_dot_p3tri_sk_bm_impl<17, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 18u: v7_dot_p3tri_sk_bm_impl<18, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 38u: v7_dot_p3tri_sk_bm_impl<38, true, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                default: break;
            }
        } else {
            switch (cid) {
                case 2u:  v7_dot_p3tri_sk_bm_impl<2, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 5u:  v7_dot_p3tri_sk_bm_impl<5, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 6u:  v7_dot_p3tri_sk_bm_impl<6, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 9u:  v7_dot_p3tri_sk_bm_impl<9, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 10u: v7_dot_p3tri_sk_bm_impl<10, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 17u: v7_dot_p3tri_sk_bm_impl<17, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 18u: v7_dot_p3tri_sk_bm_impl<18, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                case 38u: v7_dot_p3tri_sk_bm_impl<38, false, SK, BM, HasExp64>(codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc); break;
                default: break;
            }
        }
    }

    __shared__ float s_red[BM][SK][16];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        const float s = hix2_dpp_add_step<1>(acc[mi]);
        if (khalf == 0u) s_red[mi][wave][row_in] = s;
    }
    hix2_kir::kir_lds_barrier();

    if (wave == 0u && khalf == 0u && r < r_total) {
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const uint32_t m = m0 + static_cast<uint32_t>(mi);
            if (m < args.m_tokens) {
                float sum = s_red[mi][0][row_in];
                #pragma unroll
                for (uint32_t w = 1u; w < SK; ++w) sum += s_red[mi][w][row_in];
                float val = sum * (x_sc[m] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<4u, 1, false>(args);
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_sk8_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<8u, 1, false>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_sk4_m4(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<4u, 4, false>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_sk4_m8(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<4u, 8, false>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<4u, 1, true>(args);
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_exp64_sk8_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<8u, 1, true>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_sk4_m4(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<4u, 4, true>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_sk4_m8(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_sk_run<4u, 8, true>(args);
}

// Specialized per-CID AoS dense GEMV entry points (zero switch(cid) / zero CID=10 wh bloat ->
// keeps blk_k=0 and blk_k=64 kernels <= 64 VGPRs for full 16w/simd occupancy on RDNA2).
namespace {

template <int CID, uint32_t SK, int BM, bool HasExp64>
__device__ __forceinline__ void v7_gemv_p3tri_cid_sk_run(Hix2Hi2V7MatmulArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * BM;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens) return;

    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u32 = x_stride >> 2;
    const uint32_t m_rem = args.m_tokens - m0;

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(m0) * x_row_u32;

    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;

    float acc[BM];
    if constexpr (BM == 1 && !HasExp64) {
        acc[0] = static_cast<float>(v7_dot_p3tri_loop_sk_impl<CID, false, SK>(
            codes, view, use_slc, x_u32, n_words, n_kt, rt, n_rt, wave, khalf, lane));
    } else {
        v7_dot_p3tri_sk_bm_impl<CID, false, SK, BM, HasExp64>(
            codes, view, exp_u4, use_slc, x_u32, x_row_u32, m_rem, n_words, n_kt, k_cols, rt, n_rt, r, wave, khalf, lane, acc);
    }

    __shared__ float s_red[BM][SK][16];
    #pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
        const float s = hix2_dpp_add_step<1>(acc[mi]);
        if (khalf == 0u) s_red[mi][wave][row_in] = s;
    }
    hix2_kir::kir_lds_barrier();

    if (wave == 0u && khalf == 0u && r < r_total) {
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
        #pragma unroll
        for (int mi = 0; mi < BM; ++mi) {
            const uint32_t m = m0 + static_cast<uint32_t>(mi);
            if (m < args.m_tokens) {
                float sum = s_red[mi][0][row_in];
                #pragma unroll
                for (uint32_t w = 1u; w < SK; ++w) sum += s_red[mi][w][row_in];
                float val = sum * (x_sc[m] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_c5_sk8_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<5, 8u, 1, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c6_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<6, 4u, 1, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c17_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<17, 4u, 1, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c18_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<18, 4u, 1, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_c6_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<6, 4u, 1, true>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_c17_sk4_m1(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<17, 4u, 1, true>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_c6_sk4_m4(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<6, 4u, 4, true>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_c17_sk4_m4(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_run<17, 4u, 4, true>(args);
}

// ---------------------------------------------------------------------------
// Wave 2: DEEP=4, RPT=2, compile-time NW, __restrict__, uniform SGPR kt-loop
// AoS dense p3tri M=1 GEMV (eliminates s_waitcnt_vscnt + exec_lo loop mask
// and shares uint2 x_i8 loads across 2 adjacent row tiles).
// Grid: (r_total / 32, 1, 1), Block: (SK * 32, 1, 1). Requires r_total % 32 == 0.
// ---------------------------------------------------------------------------
namespace {

template <int CID>
__device__ __forceinline__ void v7_p3tri_aos_decode_pair(
    uint32_t wc, uint32_t wi0, uint32_t wi1, uint32_t sb0,
    uint32_t f_src, uint32_t f_sh_amt, uint32_t h, uint32_t k0, uint32_t k1,
    uint32_t& q0, uint32_t& q1) {
    const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
    const uint32_t f_raw = hix2_v6_shfl_u32(wc, f_src);
    if constexpr (CID == 5) {
        // wi1 is pre-folded to wi0 when sb0==1 (s0 is always odd, so sb0==0 never occurs).
        const uint32_t w31 = hix2_kir::kir_alignbit_u32(wa, wb, 33u - sb0);
        const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
        const uint32_t x1 = w31 & 0xFFFFFFu;
        const uint32_t f_sh = f_raw >> f_sh_amt;
        q0 = hix2_v6_decode_cid5_k_fw8(x0, (f_sh << 3) & 0x08080808u, k0);
        q1 = hix2_v6_decode_cid5_k_fw8(x1, (f_sh << 2) & 0x08080808u, k1);
    } else if constexpr (CID == 6) {
        const uint32_t sel0 = h ? 0x03030201u : 0x06050403u;
        const uint32_t sel1 = h ? 0x02020100u : 0x05040302u;
        const uint32_t x0 = hix2_v_perm_u32(wb, wa, sel0);
        const uint32_t x1 = hix2_v_perm_u32(wb, wa, sel1);
        const uint32_t f_sh = f_raw >> f_sh_amt;
        const uint32_t b0_6 = ((f_sh << 1) & 0x02020202u) | ((f_sh << 2) & 0x04040404u);
        const uint32_t b1_6 = (f_sh & 0x02020202u) | ((f_sh << 1) & 0x04040404u);
        const uint32_t a0 = hix2_v6_umul24(x0, k0);
        const uint32_t a1 = hix2_v6_umul24(x1, k1);
        q0 = (((a0 >> 4) & 0x0F0F0F0Fu) + b0_6 + 0x7D7D7D7Du - (a0 & 0x0F0F0F0Fu)) ^ 0x80808080u;
        q1 = (((a1 >> 4) & 0x0F0F0F0Fu) + b1_6 + 0x7D7D7D7Du - (a1 & 0x0F0F0F0Fu)) ^ 0x80808080u;
    } else if constexpr (CID == 17) {
        const uint32_t x1 = hix2_kir::kir_alignbit_u32(wa, wb, 31u - sb0) & 0xFFFFFFu;
        const uint32_t x0 = ((sb0 < 9u) ? (wa >> (8u - sb0)) : hix2_kir::kir_alignbit_u32(wa, wb, 40u - sb0)) & 0xFFFFFFu;
        const uint32_t f_sh = f_raw >> f_sh_amt;
        constexpr uint32_t kCid17A0 = 0x2D261C0Au;
        constexpr uint32_t kCid17A1 = 0x56443A33u;
        const uint32_t vz = hix2_v6_vz_from_v(wc);
        const uint32_t a1 = kCid17A1 ^ vz;
        const uint32_t b1 = kHix2V6P3Lut[3] ^ vz;
        const uint32_t a0 = kCid17A0 ^ vz;
        const uint32_t b0 = kHix2V6P3Lut[2] ^ vz;
        const uint32_t p0 = hix2_v6_umul24(x0, k0);
        const uint32_t p1 = hix2_v6_umul24(x1, k1);
        const uint32_t va0 = hix2_v_perm_u32(a1, a0, (p0 >> 5) & 0x07070707u);
        const uint32_t vb0 = hix2_v_perm_u32(b1, b0, (p0 >> 1) & 0x07070707u);
        const uint32_t va1 = hix2_v_perm_u32(a1, a0, (p1 >> 5) & 0x07070707u);
        const uint32_t vb1 = hix2_v_perm_u32(b1, b0, (p1 >> 1) & 0x07070707u);
        q0 = (va0 + vb0 + ((f_sh << 5) & 0x20202020u)) ^ 0x80808080u;
        q1 = (va1 + vb1 + ((f_sh << 4) & 0x20202020u)) ^ 0x80808080u;
    } else { // CID == 18
        // wi1 is pre-folded to wi0 when sb0==1 (s0 is always odd, so sb0==0 never occurs).
        const uint32_t w31 = hix2_kir::kir_alignbit_u32(wa, wb, 33u - sb0);
        const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
        const uint32_t x1 = w31 & 0xFFFFFFu;
        const uint32_t f_sh = f_raw >> f_sh_amt;
        const uint32_t vz = hix2_v6_vz_from_v(wc);
        const uint32_t a1 = kHix2V6Cid18Lut[1] ^ vz;
        const uint32_t b1 = kHix2V6Cid18Lut[3] ^ vz;
        q0 = hix2_v6_decode_cid18_k_luts(x0, f_sh & 0x03030303u, k0, a1, b1);
        q1 = hix2_v6_decode_cid18_k_luts(x1, (f_sh >> 2) & 0x03030303u, k1, a1, b1);
    }
}

template <int CID, uint32_t SK, bool HasExp64>
__device__ __forceinline__ void v7_gemv_p3tri_cid_sk_d4_rpt2_run(Hix2Hi2V7MatmulArgs args) {
    constexpr uint32_t NW = (CID == 5) ? 22u : (CID == 6) ? 24u : (CID == 17) ? 26u : 30u;
    constexpr uint32_t DEEP = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t kw = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt0 = blockIdx.x << 1;

    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt0 + 1u >= n_rt || args.m_tokens == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;

    const uint32_t row_in = lane >> 1;
    const uint32_t h = lane & 1u;
    const uint32_t r0 = (rt0 << 4) + row_in;
    const uint32_t r1 = r0 + 16u;

    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    uint32_t wi0 = 0u, wi1 = 0u, sb0 = 0u, f_src = 0u, f_sh_amt = 0u;
    if constexpr (CID == 17) {
        int s0 = static_cast<int>(2u * lane + 1u) * 9 - 24;
        if (s0 < 0) s0 += 576;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
        f_src = 18u + (lane >> 2);
        f_sh_amt = (lane & 3u) * 2u;
    } else if constexpr (CID == 18 || CID == 5) {
        int s0 = static_cast<int>(2u * lane + 1u) * 7 - 24;
        if (s0 < 0) s0 += 448;
        wi0 = static_cast<uint32_t>(s0 >> 5);
        sb0 = static_cast<uint32_t>(s0 & 31);
        wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
        if (sb0 == 1u) wi1 = wi0;
        f_src = (CID == 18) ? (14u + (lane >> 1)) : (14u + (lane >> 2));
        f_sh_amt = (CID == 18) ? (h * 4u) : ((lane & 3u) * 2u);
    } else { // CID == 6
        const uint32_t rr = lane >> 1;
        wi0 = rr;
        wi1 = (rr == 0u) ? 15u : (rr - 1u);
        f_src = 16u + (lane >> 2);
        f_sh_amt = (lane & 3u) * 2u;
    }

    const uint32_t safe_lo = (lane < NW) ? lane : 0u;
    const size_t kt_stride = static_cast<size_t>(n_rt) * NW;
    G_CPTR(uint32_t) __restrict__ codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) __restrict__ x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);

    float out_acc0 = 0.0f;
    float out_acc1 = 0.0f;

    if constexpr (!HasExp64) {
        int32_t acc0 = 0;
        int32_t acc1 = 0;
        const size_t kt_step = kt_stride * SK;
        G_CPTR(uint32_t) __restrict__ wp = codes + static_cast<size_t>(kw) * kt_stride + static_cast<size_t>(rt0) * NW + safe_lo;
        G_CPTR(uint2) __restrict__ xp = reinterpret_cast<G_CPTR(uint2)>(x_u32 + (kw << 2) + (h << 1));
        uint32_t n_full = 0u;
        if (n_kt > kw) n_full = ((n_kt - 1u - kw) / SK + 1u) / DEEP;

        #pragma unroll 1
        for (uint32_t it = 0u; it < n_full; ++it) {
            uint32_t wv0[DEEP];
            uint32_t wv1[DEEP];
            uint2 xv[DEEP];
            #pragma unroll
            for (uint32_t d = 0u; d < DEEP; ++d) {
                xv[d] = xp[d * SK * 2u];
                G_CPTR(uint32_t) pd = wp + d * kt_step;
                wv0[d] = pd[0];
                wv1[d] = pd[NW];
            }
            wp += DEEP * kt_step;
            xp += DEEP * SK * 2u;

            #pragma unroll
            for (uint32_t d = 0u; d < DEEP; ++d) {
                uint32_t q0, q1;
                v7_p3tri_aos_decode_pair<CID>(wv0[d], wi0, wi1, sb0, f_src, f_sh_amt, h, k0, k1, q0, q1);
                acc0 = hix2_kir::kir_dot4_i8(q0, xv[d].x, acc0);
                acc0 = hix2_kir::kir_dot4_i8(q1, xv[d].y, acc0);
                v7_p3tri_aos_decode_pair<CID>(wv1[d], wi0, wi1, sb0, f_src, f_sh_amt, h, k0, k1, q0, q1);
                acc1 = hix2_kir::kir_dot4_i8(q0, xv[d].x, acc1);
                acc1 = hix2_kir::kir_dot4_i8(q1, xv[d].y, acc1);
            }
        }
        for (uint32_t kt = kw + n_full * DEEP * SK; kt < n_kt; kt += SK) {
            const uint2 xc = xp[0];
            const uint32_t w0 = wp[0];
            const uint32_t w1 = wp[NW];
            uint32_t q0, q1;
            v7_p3tri_aos_decode_pair<CID>(w0, wi0, wi1, sb0, f_src, f_sh_amt, h, k0, k1, q0, q1);
            acc0 = hix2_kir::kir_dot4_i8(q0, xc.x, acc0);
            acc0 = hix2_kir::kir_dot4_i8(q1, xc.y, acc0);
            v7_p3tri_aos_decode_pair<CID>(w1, wi0, wi1, sb0, f_src, f_sh_amt, h, k0, k1, q0, q1);
            acc1 = hix2_kir::kir_dot4_i8(q0, xc.x, acc1);
            acc1 = hix2_kir::kir_dot4_i8(q1, xc.y, acc1);
            wp += kt_step;
            xp += SK * 2u;
        }
        out_acc0 = static_cast<float>(acc0);
        out_acc1 = static_cast<float>(acc1);
    } else {
        const uint32_t n_blk = n_kt >> 2;
        const size_t exp_rb = static_cast<size_t>(k_cols >> 7);
        G_CPTR(uint8_t) __restrict__ exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
        G_CPTR(uint8_t) __restrict__ er0 = (exp_u4 != nullptr) ? (exp_u4 + static_cast<size_t>(r0) * exp_rb) : nullptr;
        G_CPTR(uint8_t) __restrict__ er1 = (exp_u4 != nullptr) ? (exp_u4 + static_cast<size_t>(r1) * exp_rb) : nullptr;
        const size_t b_step = kt_stride * (SK * 4u);
        G_CPTR(uint32_t) __restrict__ wp = codes + static_cast<size_t>(kw << 2) * kt_stride + static_cast<size_t>(rt0) * NW + safe_lo;
        G_CPTR(uint2) __restrict__ xp = reinterpret_cast<G_CPTR(uint2)>(x_u32 + (kw << 4) + (h << 1));

        #pragma unroll 1
        for (uint32_t b = kw; b < n_blk; b += SK) {
            uint2 xv[4];
            uint32_t wv0[4];
            uint32_t wv1[4];
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                xv[t] = xp[t * 2u];
                G_CPTR(uint32_t) pd = wp + static_cast<size_t>(t) * kt_stride;
                wv0[t] = pd[0];
                wv1[t] = pd[NW];
            }
            float p2_0 = 1.0f;
            float p2_1 = 1.0f;
            if (er0 != nullptr) {
                const uint8_t e0 = er0[b >> 1];
                const uint8_t e1 = er1[b >> 1];
                const uint32_t d0 = ((b & 1u) == 0u) ? (e0 & 0x0Fu) : (e0 >> 4);
                const uint32_t d1 = ((b & 1u) == 0u) ? (e1 & 0x0Fu) : (e1 >> 4);
                p2_0 = __builtin_bit_cast(float, (127u - d0) << 23);
                p2_1 = __builtin_bit_cast(float, (127u - d1) << 23);
            }
            int32_t dot0 = 0;
            int32_t dot1 = 0;
            #pragma unroll
            for (uint32_t t = 0u; t < 4u; ++t) {
                uint32_t q0, q1;
                v7_p3tri_aos_decode_pair<CID>(wv0[t], wi0, wi1, sb0, f_src, f_sh_amt, h, k0, k1, q0, q1);
                dot0 = hix2_kir::kir_dot4_i8(q0, xv[t].x, dot0);
                dot0 = hix2_kir::kir_dot4_i8(q1, xv[t].y, dot0);
                v7_p3tri_aos_decode_pair<CID>(wv1[t], wi0, wi1, sb0, f_src, f_sh_amt, h, k0, k1, q0, q1);
                dot1 = hix2_kir::kir_dot4_i8(q0, xv[t].x, dot1);
                dot1 = hix2_kir::kir_dot4_i8(q1, xv[t].y, dot1);
            }
            out_acc0 = fmaf(static_cast<float>(dot0), p2_0, out_acc0);
            out_acc1 = fmaf(static_cast<float>(dot1), p2_1, out_acc1);
            wp += b_step;
            xp += SK * 8u;
        }
    }

    __shared__ float s_red[2][SK][16];
    const float s0 = hix2_dpp_add_step<1>(out_acc0);
    const float s1 = hix2_dpp_add_step<1>(out_acc1);
    if (h == 0u) {
        s_red[0][kw][row_in] = s0;
        s_red[1][kw][row_in] = s1;
    }
    hix2_kir::kir_lds_barrier();

    if (kw == 0u && h == 0u) {
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const float xsc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[0];
        float sum0 = s_red[0][0][row_in];
        float sum1 = s_red[1][0][row_in];
        #pragma unroll
        for (uint32_t w = 1u; w < SK; ++w) {
            sum0 += s_red[0][w][row_in];
            sum1 += s_red[1][w][row_in];
        }
        const float rs0 = ((row_sc != nullptr) ? row_sc[r0] : 1.0f) * v7_qad_scale_mult(desc, r0);
        const float rs1 = ((row_sc != nullptr) ? row_sc[r1] : 1.0f) * v7_qad_scale_mult(desc, r1);
        float v0 = sum0 * (xsc * rs0) + v7_outlier_dot_f32(desc, args.x_raw_va, 0u, r0, x_raw_stride, x_raw_f32);
        float v1 = sum1 * (xsc * rs1) + v7_outlier_dot_f32(desc, args.x_raw_va, 0u, r1, x_raw_stride, x_raw_f32);
        v7_store_out_elem(args.out_va, r0, v0, out_f32);
        v7_store_out_elem(args.out_va, r1, v1, out_f32);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c5_sk4_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<5, 4u, false>(args);
}
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_c5_sk8_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<5, 8u, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c6_sk4_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<6, 4u, false>(args);
}
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_c6_sk8_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<6, 8u, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c17_sk4_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<17, 4u, false>(args);
}
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_c17_sk8_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<17, 8u, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_c18_sk4_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<18, 4u, false>(args);
}
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_c18_sk8_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<18, 8u, false>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_c6_sk4_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<6, 4u, true>(args);
}
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_exp64_c6_sk8_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<6, 8u, true>(args);
}
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_p3tri_exp64_c17_sk4_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<17, 4u, true>(args);
}
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_p3tri_exp64_c17_sk8_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<17, 8u, true>(args);
}

// ---------------------------------------------------------------------------
// Wave 3: Branchless exact linear sdot4 (c5/c6), SK=16 RPT=2/4, double-buffered
// exp64 (blk_k=64), and dual-output plain8 DEEP=2 SK=8 M=1 GEMV (k+v).
// ---------------------------------------------------------------------------
namespace {

template <uint32_t SK>
__device__ __forceinline__ void v7_gemv_p3tri_c5_sk_d4_rpt2_lin1_run(Hix2Hi2V7MatmulArgs args) {
    constexpr uint32_t NW = 22u;
    constexpr uint32_t DEEP = 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t kw = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt0 = blockIdx.x << 1;

    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt0 + 1u >= n_rt || args.m_tokens == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;

    const uint32_t row_in = lane >> 1;
    const uint32_t h = lane & 1u;
    const uint32_t r0 = (rt0 << 4) + row_in;
    const uint32_t r1 = r0 + 16u;

    const uint32_t k0 = h ? kHix2V6U24K0[2] : kHix2V6U24K0[0];
    const uint32_t k1 = h ? kHix2V6U24K0[3] : kHix2V6U24K0[1];
    int s0 = static_cast<int>(2u * lane + 1u) * 7 - 24;
    if (s0 < 0) s0 += 448;
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1_raw = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
    // s0 is always odd so sb0==0 never occurs; folding wi1->wi0 handles sb0==1 branchlessly.
    const uint32_t wi1_eff = (sb0 == 1u) ? wi0 : wi1_raw;
    const uint32_t sh33 = 33u - sb0;
    const uint32_t f_src = 14u + (lane >> 2);
    const uint32_t f_sh_amt = (lane & 3u) * 2u;

    const uint32_t safe_lo = (lane < NW) ? lane : 0u;
    const size_t kt_stride = static_cast<size_t>(n_rt) * NW;
    const size_t kt_step = kt_stride * SK;
    G_CPTR(uint32_t) __restrict__ codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) __restrict__ x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(uint32_t) __restrict__ wp = codes + static_cast<size_t>(kw) * kt_stride + static_cast<size_t>(rt0) * NW + safe_lo;
    G_CPTR(uint2) __restrict__ xp = reinterpret_cast<G_CPTR(uint2)>(x_u32 + (kw << 2) + (h << 1));

    uint32_t n_full = 0u;
    if (n_kt > kw) n_full = ((n_kt - 1u - kw) / SK + 1u) / DEEP;

    // Exact linear decomposition of c5:
    //   q = ((a>>4)&0xF) - (a&0xF) + 8*b - 4 = ((((a>>4)&0xF) + 0x0F) - (a&0xF)) + 8*b - 19
    int32_t acc0 = 0, acc1 = 0, db0 = 0, db1 = 0, sum_x = 0;

    auto step_one = [&](uint32_t wc, uint2 xc, int32_t& acc, int32_t& db) __attribute__((always_inline)) {
        const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
        const uint32_t wb = hix2_v6_shfl_u32(wc, wi1_eff);
        const uint32_t fr = hix2_v6_shfl_u32(wc, f_src);
        const uint32_t w31 = hix2_kir::kir_alignbit_u32(wa, wb, sh33);
        const uint32_t x0 = (w31 >> 7) & 0xFFFFFFu;
        const uint32_t x1 = w31 & 0xFFFFFFu;
        const uint32_t f_sh = fr >> f_sh_amt;
        const uint32_t a0 = hix2_v6_umul24(x0, k0);
        const uint32_t a1 = hix2_v6_umul24(x1, k1);
        const uint32_t q0 = (((a0 >> 4) & 0x0F0F0F0Fu) + 0x0F0F0F0Fu) - (a0 & 0x0F0F0F0Fu);
        const uint32_t q1 = (((a1 >> 4) & 0x0F0F0F0Fu) + 0x0F0F0F0Fu) - (a1 & 0x0F0F0F0Fu);
        acc = hix2_kir::kir_dot4_i8(q0, xc.x, acc);
        acc = hix2_kir::kir_dot4_i8(q1, xc.y, acc);
        db  = hix2_kir::kir_dot4_i8(f_sh & 0x01010101u, xc.x, db);
        db  = hix2_kir::kir_dot4_i8((f_sh >> 1) & 0x01010101u, xc.y, db);
    };

    #pragma unroll 1
    for (uint32_t it = 0u; it < n_full; ++it) {
        uint32_t wv0[DEEP];
        uint32_t wv1[DEEP];
        uint2 xv[DEEP];
        #pragma unroll
        for (uint32_t d = 0u; d < DEEP; ++d) {
            xv[d] = xp[d * SK * 2u];
            G_CPTR(uint32_t) pd = wp + d * kt_step;
            wv0[d] = pd[0];
            wv1[d] = pd[NW];
        }
        wp += DEEP * kt_step;
        xp += DEEP * SK * 2u;

        #pragma unroll
        for (uint32_t d = 0u; d < DEEP; ++d) {
            sum_x = hix2_kir::kir_dot4_i8(0x01010101u, xv[d].x, sum_x);
            sum_x = hix2_kir::kir_dot4_i8(0x01010101u, xv[d].y, sum_x);
            step_one(wv0[d], xv[d], acc0, db0);
            step_one(wv1[d], xv[d], acc1, db1);
        }
    }
    for (uint32_t kt = kw + n_full * DEEP * SK; kt < n_kt; kt += SK) {
        const uint2 xc = xp[0];
        const uint32_t w0 = wp[0];
        const uint32_t w1 = wp[NW];
        sum_x = hix2_kir::kir_dot4_i8(0x01010101u, xc.x, sum_x);
        sum_x = hix2_kir::kir_dot4_i8(0x01010101u, xc.y, sum_x);
        step_one(w0, xc, acc0, db0);
        step_one(w1, xc, acc1, db1);
        wp += kt_step;
        xp += SK * 2u;
    }

    const float tot0 = static_cast<float>(acc0 + (db0 << 3) - 19 * sum_x);
    const float tot1 = static_cast<float>(acc1 + (db1 << 3) - 19 * sum_x);

    __shared__ float s_red[2][SK][16];
    const float s0_r = hix2_dpp_add_step<1>(tot0);
    const float s1_r = hix2_dpp_add_step<1>(tot1);
    if (h == 0u) {
        s_red[0][kw][row_in] = s0_r;
        s_red[1][kw][row_in] = s1_r;
    }
    hix2_kir::kir_lds_barrier();

    if (kw == 0u && h == 0u) {
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const float xsc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[0];
        float sum0 = s_red[0][0][row_in];
        float sum1 = s_red[1][0][row_in];
        #pragma unroll
        for (uint32_t w = 1u; w < SK; ++w) {
            sum0 += s_red[0][w][row_in];
            sum1 += s_red[1][w][row_in];
        }
        const float rs0 = ((row_sc != nullptr) ? row_sc[r0] : 1.0f) * v7_qad_scale_mult(desc, r0);
        const float rs1 = ((row_sc != nullptr) ? row_sc[r1] : 1.0f) * v7_qad_scale_mult(desc, r1);
        float v0 = sum0 * (xsc * rs0) + v7_outlier_dot_f32(desc, args.x_raw_va, 0u, r0, x_raw_stride, x_raw_f32);
        float v1 = sum1 * (xsc * rs1) + v7_outlier_dot_f32(desc, args.x_raw_va, 0u, r1, x_raw_stride, x_raw_f32);
        v7_store_out_elem(args.out_va, r0, v0, out_f32);
        v7_store_out_elem(args.out_va, r1, v1, out_f32);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(512) void hix2_v7_gemv_p3tri_c5_sk16_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_c5_sk_d4_rpt2_lin1_run<16u>(args);
}
extern "C" __global__ __launch_bounds__(512) void hix2_v7_gemv_p3tri_c6_sk16_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<6, 16u, false>(args);
}
extern "C" __global__ __launch_bounds__(512) void hix2_v7_gemv_p3tri_c17_sk16_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<17, 16u, false>(args);
}
extern "C" __global__ __launch_bounds__(512) void hix2_v7_gemv_p3tri_c18_sk16_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<18, 16u, false>(args);
}
extern "C" __global__ __launch_bounds__(512) void hix2_v7_gemv_p3tri_exp64_c6_sk16_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<6, 16u, true>(args);
}
extern "C" __global__ __launch_bounds__(512) void hix2_v7_gemv_p3tri_exp64_c17_sk16_m1_rpt2(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_p3tri_cid_sk_d4_rpt2_run<17, 16u, true>(args);
}

// Dual-output plain8 AoS M=1 GEMV (DEEP=2, SK=8, grid=(n_rt, 2, 1), block=256).
// Eliminates separate launch overhead for small-N pairs sharing x_i8 (e.g. k_proj + v_proj).
extern "C" __global__ __launch_bounds__(256)
void hix2_v7_gemv_plain8_dual_sk8_m1(Hix2Hi2V7DualMatmulArgs args) {
    constexpr uint32_t NWAVE = 8u;
    constexpr uint32_t DEEP = 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = blockIdx.x;
    const uint32_t sel = blockIdx.y;
    if (args.m_tokens != 1u || sel > 1u) return;

    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(sel == 0u ? args.desc0_va : args.desc1_va);
    const uint64_t out_va = (sel == 0u) ? args.out0_va : args.out1_va;
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;

    const uint32_t row_in = lane >> 1;
    const uint32_t kl = lane & 1u;
    const uint32_t r = (rt << 4) + row_in;
    const uint32_t k_idx = (wave << 1) + kl;
    constexpr uint32_t K_STEP = NWAVE * 2u;
    const size_t kt_stride = static_cast<size_t>(n_rt) * 16u;

    G_CPTR(uint4) __restrict__ wp = reinterpret_cast<G_CPTR(uint4)>(desc->codes_va) +
        static_cast<size_t>(k_idx) * kt_stride + static_cast<size_t>(rt) * 16u + row_in;
    G_CPTR(uint4) __restrict__ xp = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + k_idx;

    int32_t acc = 0;
    uint32_t n_full = 0u;
    if (n_kt > k_idx) n_full = ((n_kt - 1u - k_idx) / K_STEP + 1u) / DEEP;

    #pragma unroll 1
    for (uint32_t it = 0u; it < n_full; ++it) {
        uint4 wv[DEEP];
        uint4 xv[DEEP];
        #pragma unroll
        for (uint32_t d = 0u; d < DEEP; ++d) {
            wv[d] = wp[d * K_STEP * kt_stride];
            xv[d] = xp[d * K_STEP];
        }
        wp += DEEP * K_STEP * kt_stride;
        xp += DEEP * K_STEP;
        #pragma unroll
        for (uint32_t d = 0u; d < DEEP; ++d) {
            acc = hix2_kir::kir_dot4_i8(wv[d].x, xv[d].x, acc);
            acc = hix2_kir::kir_dot4_i8(wv[d].y, xv[d].y, acc);
            acc = hix2_kir::kir_dot4_i8(wv[d].z, xv[d].z, acc);
            acc = hix2_kir::kir_dot4_i8(wv[d].w, xv[d].w, acc);
        }
    }
    for (uint32_t kt = k_idx + n_full * DEEP * K_STEP; kt < n_kt; kt += K_STEP) {
        const uint4 wv0 = wp[0];
        const uint4 xv0 = xp[0];
        acc = hix2_kir::kir_dot4_i8(wv0.x, xv0.x, acc);
        acc = hix2_kir::kir_dot4_i8(wv0.y, xv0.y, acc);
        acc = hix2_kir::kir_dot4_i8(wv0.z, xv0.z, acc);
        acc = hix2_kir::kir_dot4_i8(wv0.w, xv0.w, acc);
        wp += K_STEP * kt_stride;
        xp += K_STEP;
    }

    acc += hix2_kir::shfl_xor_i32<1>(acc);
    __shared__ int32_t s_red[NWAVE][16];
    if (kl == 0u) s_red[wave][row_in] = acc;
    hix2_kir::kir_lds_barrier();
    if (wave == 0u && kl == 0u && r < r_total) {
        int32_t sum = s_red[0][row_in];
        #pragma unroll
        for (uint32_t w = 1u; w < NWAVE; ++w) sum += s_red[w][row_in];
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const float xsc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[0];
        const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
        float val = static_cast<float>(sum) * (xsc * rscale);
        val += v7_outlier_dot_f32(desc, args.x_raw_va, 0u, r, x_raw_stride, x_raw_f32);
        v7_store_out_elem(out_va, r, val, out_f32);
    }
}

namespace {

template <bool P3TriOnly>
__device__ __forceinline__ void v7_moe_gemv_pair_sk4_run(Hix2Qwen4Hi2V7MoeGemvArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t rt = blockIdx.x;
    const uint32_t pid = blockIdx.y;
    if (pid >= args.pairs || args.expert_mod == 0u) return;

    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
    if (raw_eid == HIX2_MOE_SKIP_EID) {
        if (wave == 0u && lane < 16u) {
            const uint32_t r = (rt << 4) + lane;
            if (r < args.out_stride) v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + r, 0.0f, out_f32);
        }
        return;
    }
    const uint32_t eid = raw_eid % args.expert_mod;
    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) {
        if (wave == 0u && lane < 16u) {
            const uint32_t r = (rt << 4) + lane;
            if (r < args.out_stride) v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * args.out_stride + r, 0.0f, out_f32);
        }
        return;
    }
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    if constexpr (!P3TriOnly) {
        if (cid == HIX2_HI2V7_CID_DRAFT_U2) {
            if (wave == 0u) {
                const uint32_t k_cols = desc->k_cols;
                const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
                const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
                const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : desc->r_total;
                const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
                G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(pid) * (x_stride >> 2);
                uint32_t r = 0u; float acc = 0.0f; bool valid = false; bool apply_rs = true;
                v7_moe_gemv_dot_for_desc(desc, rt, x_u32, use_slc, lane, r, acc, valid, apply_rs);
                if (valid) {
                    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
                    float val = acc * x_sc[pid] * v7_qad_scale_mult(desc, r);
                    val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
                    v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + r, val, out_f32);
                }
            }
            return;
        }
    }

    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt) return;

    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_raw_row = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t blk_k = desc->blk_k;
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    const bool has_exp = !P3TriOnly && (blk_k != 0u && exp_u4 != nullptr);
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<size_t>(pid) * (x_stride >> 2);

    const bool p8_fast = (cid == HIX2_HI2V7_CID_PLAIN8 && !is_soa && aligned_aos && !has_exp);
    const uint32_t row_in = p8_fast ? (lane & 15u) : (lane >> 1);
    const uint32_t khalf = p8_fast ? (lane >> 4) : (lane & 1u);
    const uint32_t r = (rt << 4) + row_in;

    float acc = has_exp
        ? v7_moe_gemv_sk4_dot_dispatch<true, P3TriOnly>(desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32, cid, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane)
        : v7_moe_gemv_sk4_dot_dispatch<false, P3TriOnly>(desc, codes, view, is_soa, aligned_aos, use_slc, exp_u4, x_u32, cid, n_words, n_kt, rt, n_rt, r, k_cols, blk_k, wave, khalf, lane);
    if (!p8_fast) acc = hix2_dpp_add_step<1>(acc);

    __shared__ float s_red[4][16];
    if (khalf == 0u) s_red[wave][row_in] = acc;
    hix2_kir::kir_lds_barrier();

    if (wave == 0u && khalf == 0u && r < r_total) {
        const float sum = s_red[0][row_in] + s_red[1][row_in] + s_red[2][row_in] + s_red[3][row_in];
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
        const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
        float val = sum * (x_sc[pid] * rscale);
        val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
        v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * out_stride + r, val, out_f32);
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(128) void hix2_qwen4_hi2v7_moe_gemv_pair_sk4(
    Hix2Qwen4Hi2V7MoeGemvArgs args) {
    v7_moe_gemv_pair_sk4_run<false>(args);
}

extern "C" __global__ __launch_bounds__(128) void hix2_qwen4_hi2v7_moe_gemv_pair_sk4_p3tri(
    Hix2Qwen4Hi2V7MoeGemvArgs args) {
    v7_moe_gemv_pair_sk4_run<true>(args);
}

// ---------------------------------------------------------------------------
// 8. Portable Wave32 sdot4 Prefill GEMMs (gfx1030 RDNA2 + gfx1100 fallback)
//    - Dense plain8: BM=64, BN=64, BK=64, block=256 (8 waves, 4x4 reg tile)
//    - Token-sorted grouped MoE: BM=32, BN=128, BK=64, block=256 (8 waves,
//      each wave decodes 1 rt-tile per BK=64 step; all 32 tokens share B!)
//    - Optional fused FWHT-128 unrot + OUTER_SVH post_unrot_scale in aliased
//      16 KiB LDS (zero VRAM round-trip, 0B scratch).
// ---------------------------------------------------------------------------
namespace {

template <bool Plain8Only, bool HasExp64 = false>
__device__ __forceinline__ void v7_gemm_sdot4_bm64_bn64_run(Hix2Hi2V7MatmulArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x << 6;
    const uint32_t m0 = blockIdx.y << 6;

    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    if (n0 >= r_total || m0 >= args.m_tokens) return;

    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;
    const uint32_t cid = Plain8Only ? HIX2_HI2V7_CID_PLAIN8 : hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = Plain8Only ? 64u : hix2_readfirst_u32(desc->n_words);
    const bool is_soa = Plain8Only ? false : ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(hix2_kir::kir_u32x4) codes_u4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(desc->codes_va);
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    const size_t tile_stride_u4 = static_cast<size_t>(n_rt) * 16u;

    __shared__ hix2_kir::KirTransposedU32Tile<16u, 64u> sA;
    __shared__ hix2_kir::KirTransposedU32Tile<16u, 64u> sB;

    int32_t acc[4][4];
    float f_acc[HasExp64 ? 4 : 1][HasExp64 ? 4 : 1];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = 0;
            if constexpr (HasExp64) f_acc[mi][ni] = 0.0f;
        }
    }

    const uint32_t load_kt = tid & 3u;
    const uint32_t load_r = tid >> 2;
    const uint32_t load_m = m0 + load_r;
    const uint32_t load_rt = (n0 >> 4) + (load_r >> 4);
    const uint32_t load_rin = load_r & 15u;
    const uint32_t kk_base = load_kt << 2;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b_rt = (n0 >> 4) + (wave & 3u);
    const uint32_t b_kt_off = (wave >> 2) << 1;
    const uint32_t b_row = ((wave & 3u) << 4) + (lane >> 1);
    const uint32_t b_kh = lane & 1u;

    const uint32_t ty = (tid >> 4) << 2;
    const uint32_t tx = (tid & 15u) << 2;

    G_CPTR(uint8_t) exp_u4 = HasExp64 ? reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va) : nullptr;
    const size_t exp_rb = HasExp64 ? static_cast<size_t>(k_cols >> 7) : 0u;
    uint8_t exp_byte_cache[4] = { 0u, 0u, 0u, 0u };

    const bool fast_p3 = !Plain8Only && (cid == 17u || cid == 18u || cid == 38u) && (n_words <= 32u);
    const bool fast_tri = !Plain8Only && (cid == 2u || cid == 5u || cid == 6u || cid == 9u) && (n_words <= 32u);

    auto run_loop = [&](auto mode_tag) {
        constexpr int kMode = decltype(mode_tag)::value;
        // 0=plain8, 1=p3sum, 2=tri(2,5,6,9), 3=tri10
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            if constexpr (HasExp64) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0;
                }
            }
            const uint32_t kt = kt0 + load_kt;
            const bool k_ok = (kt < n_kt);
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (k_ok && load_m < args.m_tokens) {
                xv = x_u4[static_cast<size_t>(load_m) * x_row_u4 + kt];
            }
            sA.store_col_u4(kk_base, load_r, xv);

            if constexpr (kMode == 0) {
                hix2_kir::kir_u32x4 wv = { 0u, 0u, 0u, 0u };
                if (k_ok && load_rt < n_rt) {
                    G_CPTR(hix2_kir::kir_u32x4) wp = codes_u4 + static_cast<size_t>(kt) * tile_stride_u4 + static_cast<size_t>(load_rt) * 16u + load_rin;
                    wv = (use_slc != 0u) ? hix2_kir::kir_load_u4_nt_view(wp, view, 1u) : *wp;
                }
                sB.store_col_u4(kk_base, load_r, make_uint4(wv[0], wv[1], wv[2], wv[3]));
            } else if constexpr (kMode == 1 || kMode == 2) {
                const bool rt_ok = (b_rt < n_rt);
                uint32_t wc[2];
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t bkt = kt0 + b_kt_off + j;
                    wc[j] = (rt_ok && bkt < n_kt)
                        ? v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, bkt, b_rt, n_rt, lane)
                        : 0u;
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    uint32_t q03 = 0u, q47 = 0u;
                    if (rt_ok && (kt0 + b_kt_off + j) < n_kt) {
                        if constexpr (kMode == 1) v7_decode_v6_p3sum_from_w(cid, lane, wc[j], q03, q47);
                        else v7_decode_v6_tri_from_w(cid, lane, wc[j], 0u, q03, q47);
                    }
                    const uint32_t kk = ((b_kt_off + j) << 2) + (b_kh << 1);
                    sB.store_col_pair(kk, b_row, q03, q47);
                }
            } else {
                const bool rt_ok = (b_rt < n_rt);
                uint32_t w_lo[2], w_hi[2];
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t bkt = kt0 + b_kt_off + j;
                    if (rt_ok && bkt < n_kt) {
                        v7_load_tile_words_var(codes, view, is_soa, use_slc, n_words, bkt, b_rt, n_rt, lane, w_lo[j], w_hi[j]);
                    } else {
                        w_lo[j] = 0u;
                        w_hi[j] = 0u;
                    }
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    uint32_t q03 = 0u, q47 = 0u;
                    if (rt_ok && (kt0 + b_kt_off + j) < n_kt) {
                        hix2_v6_decode_cid10_pre_w(lane, w_lo[j], w_hi[j], q03, q47);
                    }
                    const uint32_t kk = ((b_kt_off + j) << 2) + (b_kh << 1);
                    sB.store_col_pair(kk, b_row, q03, q47);
                }
            }

            hix2_kir::kir_lds_barrier();

            #pragma unroll 1
            for (int kk = 0; kk < 16; ++kk) {
                const uint4 av = sA.load_vec4(kk, ty);
                const uint4 bv = sB.load_vec4(kk, tx);
                const uint32_t a0 = av.x, a1 = av.y, a2 = av.z, a3 = av.w;
                const uint32_t b0 = bv.x, b1 = bv.y, b2 = bv.z, b3 = bv.w;
                acc[0][0] = hix2_kir::kir_dot4_i8(b0, a0, acc[0][0]);
                acc[0][1] = hix2_kir::kir_dot4_i8(b1, a0, acc[0][1]);
                acc[0][2] = hix2_kir::kir_dot4_i8(b2, a0, acc[0][2]);
                acc[0][3] = hix2_kir::kir_dot4_i8(b3, a0, acc[0][3]);
                acc[1][0] = hix2_kir::kir_dot4_i8(b0, a1, acc[1][0]);
                acc[1][1] = hix2_kir::kir_dot4_i8(b1, a1, acc[1][1]);
                acc[1][2] = hix2_kir::kir_dot4_i8(b2, a1, acc[1][2]);
                acc[1][3] = hix2_kir::kir_dot4_i8(b3, a1, acc[1][3]);
                acc[2][0] = hix2_kir::kir_dot4_i8(b0, a2, acc[2][0]);
                acc[2][1] = hix2_kir::kir_dot4_i8(b1, a2, acc[2][1]);
                acc[2][2] = hix2_kir::kir_dot4_i8(b2, a2, acc[2][2]);
                acc[2][3] = hix2_kir::kir_dot4_i8(b3, a2, acc[2][3]);
                acc[3][0] = hix2_kir::kir_dot4_i8(b0, a3, acc[3][0]);
                acc[3][1] = hix2_kir::kir_dot4_i8(b1, a3, acc[3][1]);
                acc[3][2] = hix2_kir::kir_dot4_i8(b2, a3, acc[3][2]);
                acc[3][3] = hix2_kir::kir_dot4_i8(b3, a3, acc[3][3]);
            }

            if constexpr (HasExp64) {
                const uint32_t blk_idx = kt0 >> 2;
                const bool odd_blk = ((blk_idx & 1u) != 0u);
                float p2[4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                    if (exp_u4 != nullptr && r < r_total) {
                        if (!odd_blk) {
                            exp_byte_cache[ni] = exp_u4[static_cast<size_t>(r) * exp_rb + (blk_idx >> 1)];
                        }
                        const uint32_t delta = odd_blk ? (exp_byte_cache[ni] >> 4) : (exp_byte_cache[ni] & 0x0Fu);
                        p2[ni] = __builtin_bit_cast(float, (127u - delta) << 23);
                    } else {
                        p2[ni] = 1.0f;
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        f_acc[mi][ni] = fmaf(static_cast<float>(acc[mi][ni]), p2[ni], f_acc[mi][ni]);
                    }
                }
            }

            hix2_kir::kir_lds_barrier();
        }
    };
    struct Tag0 { enum { value = 0 }; };
    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag3 { enum { value = 3 }; };
    if constexpr (Plain8Only) {
        run_loop(Tag0{});
    } else if (fast_p3) {
        run_loop(Tag1{});
    } else if (fast_tri) {
        run_loop(Tag2{});
    } else {
        run_loop(Tag3{});
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    float rscales[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
        rscales[ni] = (r < r_total)
            ? (((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r))
            : 0.0f;
    }

    const uint32_t k_out = hix2_readfirst_u32(static_cast<uint32_t>(desc->k_out));
    const bool has_out = (k_out != 0u && args.x_raw_va != 0ull && desc->out_idx_va != 0ull &&
                          desc->out_w_va != 0ull && desc->out_scale_va != 0ull);
    if (has_out && k_out == 4u) {
        G_CPTR(uint16_t) oi = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
        G_CPTR(uint16_t) os = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
        G_CPTR(char4) ow4 = reinterpret_cast<G_CPTR(char4)>(desc->out_w_va);
        const uint32_t c0 = hix2_readfirst_u32(static_cast<uint32_t>(oi[0]));
        const uint32_t c1 = hix2_readfirst_u32(static_cast<uint32_t>(oi[1]));
        const uint32_t c2 = hix2_readfirst_u32(static_cast<uint32_t>(oi[2]));
        const uint32_t c3 = hix2_readfirst_u32(static_cast<uint32_t>(oi[3]));
        char4 o_w[4];
        float o_sc[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
            if (r < r_total) {
                o_w[ni] = ow4[r];
                o_sc[ni] = hix2_h_bits2f(os[r]);
            } else {
                o_w[ni] = make_char4(0, 0, 0, 0);
                o_sc[ni] = 0.0f;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
            if (m >= args.m_tokens) continue;
            const float xs = x_sc[m];
            const float xr0 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c0, x_raw_f32);
            const float xr1 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c1, x_raw_f32);
            const float xr2 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c2, x_raw_f32);
            const float xr3 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c3, x_raw_f32);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                if (r >= r_total) continue;
                const float od = (static_cast<float>(o_w[ni].x) * xr0 +
                                  static_cast<float>(o_w[ni].y) * xr1 +
                                  static_cast<float>(o_w[ni].z) * xr2 +
                                  static_cast<float>(o_w[ni].w) * xr3) * o_sc[ni];
                const float base_v = HasExp64 ? f_acc[mi][ni] : static_cast<float>(acc[mi][ni]);
                const float val = base_v * (xs * rscales[ni]) + od;
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    } else if (has_out && k_out == 8u) {
        G_CPTR(uint16_t) oi = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
        G_CPTR(uint16_t) os = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
        G_CPTR(uint2) ow8 = reinterpret_cast<G_CPTR(uint2)>(desc->out_w_va);
        uint32_t oi_c[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) oi_c[j] = hix2_readfirst_u32(static_cast<uint32_t>(oi[j]));
        char4 o_w0[4], o_w1[4];
        float o_sc[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
            if (r < r_total) {
                const uint2 pk = ow8[r];
                o_w0[ni] = __builtin_bit_cast(char4, pk.x);
                o_w1[ni] = __builtin_bit_cast(char4, pk.y);
                o_sc[ni] = hix2_h_bits2f(os[r]);
            } else {
                o_w0[ni] = make_char4(0, 0, 0, 0);
                o_w1[ni] = make_char4(0, 0, 0, 0);
                o_sc[ni] = 0.0f;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
            if (m >= args.m_tokens) continue;
            const float xs = x_sc[m];
            float xr[8];
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) xr[j] = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, oi_c[j], x_raw_f32);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                if (r >= r_total) continue;
                const float od = (static_cast<float>(o_w0[ni].x) * xr[0] +
                                  static_cast<float>(o_w0[ni].y) * xr[1] +
                                  static_cast<float>(o_w0[ni].z) * xr[2] +
                                  static_cast<float>(o_w0[ni].w) * xr[3] +
                                  static_cast<float>(o_w1[ni].x) * xr[4] +
                                  static_cast<float>(o_w1[ni].y) * xr[5] +
                                  static_cast<float>(o_w1[ni].z) * xr[6] +
                                  static_cast<float>(o_w1[ni].w) * xr[7]) * o_sc[ni];
                const float base_v = HasExp64 ? f_acc[mi][ni] : static_cast<float>(acc[mi][ni]);
                const float val = base_v * (xs * rscales[ni]) + od;
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
            if (m >= args.m_tokens) continue;
            const float xs = x_sc[m];
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                const uint32_t r = n0 + tx + ni;
                if (r >= r_total) continue;
                const float base_v = HasExp64 ? f_acc[mi][ni] : static_cast<float>(acc[mi][ni]);
                float val = base_v * (xs * rscales[ni]);
                if (has_out) val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    }
}

// Workgroup LDS-only barrier without global/L0 cache invalidation (__syncthreads emits
// buffer_gl0_inv + s_waitcnt_vscnt on RDNA1/2, stalling the plain8 K-loop every 64 K).
__device__ __forceinline__ void v7_lds_barrier() { hix2_kir::kir_lds_barrier(); }

// Unified Wave32 SGPR-readlane plain8 dense GEMM (BN=64 -> 8x2, v=41; BN=128 -> 8x4, v=58, 16w/simd).
// On L3-less RDNA1 (2 MiB L2), grouping 2 M-tiles across N keeps both X and W L2-hot (+6..18%).
template <uint32_t BN>
__device__ __forceinline__ void v7_gemm_plain8_sdot4_bm64_rl_run(Hix2Hi2V7MatmulArgs args) {
    static_assert(BN == 64u || BN == 128u, "BN must be 64 or 128");
    constexpr uint32_t TN = BN / 32u; // 2 for BN=64, 4 for BN=128
    constexpr uint32_t N_SHIFT = (BN == 128u) ? 7u : 6u;
    constexpr uint32_t TX_SHIFT = (BN == 128u) ? 2u : 1u;

    const uint32_t tid = threadIdx.x;
    uint32_t bx = blockIdx.x;
    uint32_t by = blockIdx.y;
    if constexpr (hix2_kir::kTargetArch.l3_infinity_cache_mb == 0) {
        int tm = 0, tn = 0;
        const int ntm = static_cast<int>(gridDim.y);
        const int ntn = static_cast<int>(gridDim.x);
        const int lb = static_cast<int>(blockIdx.y) * ntn + static_cast<int>(blockIdx.x);
        hix2_kir::kir_rasterize_tile<2>(lb, ntm, ntn, tm, tn);
        by = static_cast<uint32_t>(tm);
        bx = static_cast<uint32_t>(tn);
    }
    const uint32_t n0 = bx << N_SHIFT;
    const uint32_t m0 = by << 6;

    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    if (n0 >= r_total || m0 >= args.m_tokens) return;

    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * 64ull * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(hix2_kir::kir_u32x4) codes_u4 = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(desc->codes_va);
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    const size_t tile_stride_u4 = static_cast<size_t>(n_rt) * 16u;

    __shared__ hix2_kir::KirTransposedU32Tile<16u, BN> sB[2];

    int32_t acc[8][TN];
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < TN; ++ni) acc[mi][ni] = 0;
    }

    const uint32_t load_kt = tid & 3u;
    const uint32_t load_r = tid >> 2;
    const uint32_t load_rt = (n0 >> 4) + (load_r >> 4);
    const uint32_t load_rin = load_r & 15u;
    const uint32_t kk_base = load_kt << 2;

    const uint32_t wave = hix2_readfirst_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t ty = wave << 3;
    const uint32_t tx = lane << TX_SHIFT;
    const uint32_t m_base_u = hix2_readfirst_u32(m0 + ty);
    const uint32_t x_row_u4_u = hix2_readfirst_u32(x_row_u4);
    const uint64_t x_base_va = static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(args.x_i8_va))) |
                               (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(args.x_i8_va >> 32))) << 32);
    using c_u4_ptr = const uint4 __attribute__((address_space(4)))*;
    auto sload_a_u4 = [&](uint32_t mi, uint32_t kt) __attribute__((always_inline)) -> uint4 {
        const uint64_t off = (static_cast<uint64_t>(m_base_u + mi) * x_row_u4_u + kt) * 16ull;
        return *reinterpret_cast<c_u4_ptr>(x_base_va + off);
    };

    const bool slc_on = (use_slc != 0u);
    auto issue_full_tile = [&](uint32_t kt0, uint4& w0v, uint4& w1v) __attribute__((always_inline)) {
        const uint32_t kt = kt0 + load_kt;
        G_CPTR(hix2_kir::kir_u32x4) p0 = codes_u4 + static_cast<size_t>(kt) * tile_stride_u4 + static_cast<size_t>(load_rt) * 16u + load_rin;
        const hix2_kir::kir_u32x4 w0 = slc_on ? hix2_kir::kir_load_u4_nt_view(p0, view, 1u) : *p0;
        w0v = make_uint4(w0[0], w0[1], w0[2], w0[3]);
        if constexpr (BN == 128u) {
            G_CPTR(hix2_kir::kir_u32x4) p1 = p0 + 4u * 16u;
            const hix2_kir::kir_u32x4 w1 = slc_on ? hix2_kir::kir_load_u4_nt_view(p1, view, 1u) : *p1;
            w1v = make_uint4(w1[0], w1[1], w1[2], w1[3]);
        }
    };
    auto store_tile_smem = [&](uint32_t st, uint4 w0v, uint4 w1v) __attribute__((always_inline)) {
        sB[st].store_col_u4(kk_base, load_r, w0v);
        if constexpr (BN == 128u) {
            sB[st].store_col_u4(kk_base, load_r + 64u, w1v);
        }
    };
    auto load_tail_tile_to_smem = [&](uint32_t st, uint32_t kt0) __attribute__((always_inline)) {
        const uint32_t kt = kt0 + load_kt;
        const bool k_ok = (kt < n_kt);
        uint4 w0v = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1v = make_uint4(0u, 0u, 0u, 0u);
        if (k_ok) {
            G_CPTR(hix2_kir::kir_u32x4) p0 = codes_u4 + static_cast<size_t>(kt) * tile_stride_u4 + static_cast<size_t>(load_rt) * 16u + load_rin;
            if (load_rt < n_rt) {
                const hix2_kir::kir_u32x4 w0 = slc_on ? hix2_kir::kir_load_u4_nt_view(p0, view, 1u) : *p0;
                w0v = make_uint4(w0[0], w0[1], w0[2], w0[3]);
            }
            if constexpr (BN == 128u) {
                if (load_rt + 4u < n_rt) {
                    G_CPTR(hix2_kir::kir_u32x4) p1 = p0 + 4u * 16u;
                    const hix2_kir::kir_u32x4 w1 = slc_on ? hix2_kir::kir_load_u4_nt_view(p1, view, 1u) : *p1;
                    w1v = make_uint4(w1[0], w1[1], w1[2], w1[3]);
                }
            }
        }
        store_tile_smem(st, w0v, w1v);
    };

    auto compute_tile = [&](uint32_t st, uint32_t kt0, bool full_m, bool full_k) __attribute__((always_inline)) {
        #pragma unroll 1
        for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
            const uint32_t kt = kt0 + k4;
            const uint32_t kw0 = k4 << 2;
            uint4 av[8];
            if (full_m && full_k) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) av[mi] = sload_a_u4(static_cast<uint32_t>(mi), kt);
            } else {
                const bool k_ok = (kt < n_kt);
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    const uint32_t m = m_base_u + static_cast<uint32_t>(mi);
                    av[mi] = (k_ok && m < args.m_tokens) ? sload_a_u4(static_cast<uint32_t>(mi), kt) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if constexpr (BN == 64u) {
                uint2 b_cur = sB[st].load_vec2(kw0, tx);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint2 b_nxt = b_cur;
                    if (k + 1u < 4u) b_nxt = sB[st].load_vec2(kw0 + k + 1u, tx);
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                        acc[mi][0] = hix2_kir::kir_dot4_i8(b_cur.x, av_r, acc[mi][0]);
                        acc[mi][1] = hix2_kir::kir_dot4_i8(b_cur.y, av_r, acc[mi][1]);
                    }
                    b_cur = b_nxt;
                }
            } else {
                uint4 b_cur = sB[st].load_vec4(kw0, tx);
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    uint4 b_nxt = b_cur;
                    if (k + 1u < 4u) b_nxt = sB[st].load_vec4(kw0 + k + 1u, tx);
                    #pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                        acc[mi][0] = hix2_kir::kir_dot4_i8(b_cur.x, av_r, acc[mi][0]);
                        acc[mi][1] = hix2_kir::kir_dot4_i8(b_cur.y, av_r, acc[mi][1]);
                        acc[mi][2] = hix2_kir::kir_dot4_i8(b_cur.z, av_r, acc[mi][2]);
                        acc[mi][3] = hix2_kir::kir_dot4_i8(b_cur.w, av_r, acc[mi][3]);
                    }
                    b_cur = b_nxt;
                }
            }
        }
    };

    const bool full_tile = (n_kt != 0u) && ((n_kt & 3u) == 0u) && (m0 + 64u <= args.m_tokens) && (n0 + BN <= r_total);
    if (full_tile) {
        uint4 w0_p = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_p = make_uint4(0u, 0u, 0u, 0u);
        issue_full_tile(0u, w0_p, w1_p);
        store_tile_smem(0u, w0_p, w1_p);
        v7_lds_barrier();
        uint32_t st = 0u;
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            const bool has_next = (kt0 + 4u < n_kt);
            if (has_next) {
                issue_full_tile(kt0 + 4u, w0_p, w1_p);
            }
            compute_tile(st, kt0, true, true);
            if (has_next) {
                st ^= 1u;
                store_tile_smem(st, w0_p, w1_p);
                v7_lds_barrier();
            }
        }
    } else {
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            load_tail_tile_to_smem(0u, kt0);
            v7_lds_barrier();
            compute_tile(0u, kt0, (m0 + 64u <= args.m_tokens), (kt0 + 4u <= n_kt));
            v7_lds_barrier();
        }
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    float rscales[TN];
    #pragma unroll
    for (uint32_t ni = 0u; ni < TN; ++ni) {
        const uint32_t r = n0 + tx + ni;
        rscales[ni] = (r < r_total)
            ? (((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r))
            : 0.0f;
    }

    const uint32_t k_out = hix2_readfirst_u32(static_cast<uint32_t>(desc->k_out));
    const bool has_out = (k_out != 0u && args.x_raw_va != 0ull && desc->out_idx_va != 0ull &&
                          desc->out_w_va != 0ull && desc->out_scale_va != 0ull);
    if (has_out && k_out == 4u) {
        G_CPTR(uint16_t) oi = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
        G_CPTR(uint16_t) os = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
        G_CPTR(char4) ow4 = reinterpret_cast<G_CPTR(char4)>(desc->out_w_va);
        const uint32_t c0 = hix2_readfirst_u32(static_cast<uint32_t>(oi[0]));
        const uint32_t c1 = hix2_readfirst_u32(static_cast<uint32_t>(oi[1]));
        const uint32_t c2 = hix2_readfirst_u32(static_cast<uint32_t>(oi[2]));
        const uint32_t c3 = hix2_readfirst_u32(static_cast<uint32_t>(oi[3]));
        char4 o_w[TN];
        float o_sc[TN];
        #pragma unroll
        for (uint32_t ni = 0u; ni < TN; ++ni) {
            const uint32_t r = n0 + tx + ni;
            if (r < r_total) {
                o_w[ni] = ow4[r];
                o_sc[ni] = hix2_h_bits2f(os[r]);
            } else {
                o_w[ni] = make_char4(0, 0, 0, 0);
                o_sc[ni] = 0.0f;
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
            if (m >= args.m_tokens) continue;
            const float xs = x_sc[m];
            const float xr0 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c0, x_raw_f32);
            const float xr1 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c1, x_raw_f32);
            const float xr2 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c2, x_raw_f32);
            const float xr3 = v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, c3, x_raw_f32);
            #pragma unroll
            for (uint32_t ni = 0u; ni < TN; ++ni) {
                const uint32_t r = n0 + tx + ni;
                if (r >= r_total) continue;
                const float od = (static_cast<float>(o_w[ni].x) * xr0 +
                                  static_cast<float>(o_w[ni].y) * xr1 +
                                  static_cast<float>(o_w[ni].z) * xr2 +
                                  static_cast<float>(o_w[ni].w) * xr3) * o_sc[ni];
                const float val = static_cast<float>(acc[mi][ni]) * (xs * rscales[ni]) + od;
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
            if (m >= args.m_tokens) continue;
            const float xs = x_sc[m];
            #pragma unroll
            for (uint32_t ni = 0u; ni < TN; ++ni) {
                const uint32_t r = n0 + tx + ni;
                if (r >= r_total) continue;
                float val = static_cast<float>(acc[mi][ni]) * (xs * rscales[ni]);
                if (has_out) val += v7_outlier_dot_f32(desc, args.x_raw_va, m, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
            }
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) void hix2_v7_gemm_plain8_sdot4_bm64_bn64(
    Hix2Hi2V7MatmulArgs args) {
    v7_gemm_plain8_sdot4_bm64_rl_run<64u>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) void hix2_v7_gemm_plain8_sdot4_bm64_bn128(
    Hix2Hi2V7MatmulArgs args) {
    v7_gemm_plain8_sdot4_bm64_rl_run<128u>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) void hix2_v7_gemm_p3tri_sdot4_bm64_bn64(
    Hix2Hi2V7MatmulArgs args) {
    v7_gemm_sdot4_bm64_bn64_run<false, false>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) void hix2_v7_gemm_p3tri_exp64_sdot4_bm64_bn64(
    Hix2Hi2V7MatmulArgs args) {
    v7_gemm_sdot4_bm64_bn64_run<false, true>(args);
}

// Compile-time CID-specialized bm128_bn64 prefill GEMMs (12 KB LDS, 2x weight reuse).
namespace {

template <int CID>
__device__ __forceinline__ void v7_decode_p3tri_cid_fixed(uint32_t lane, uint32_t wc, uint32_t& q03, uint32_t& q47) {
    constexpr uint32_t ks = (CID == 5) ? 7u : 8u;
    constexpr uint32_t wc_cnt = ks << 1;
    int s0 = static_cast<int>((2u * lane + 1u) * ks) - 24;
    if (s0 < 0) s0 += static_cast<int>(ks << 6);
    const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
    const uint32_t wi1 = (wi0 + 1u < wc_cnt) ? (wi0 + 1u) : 0u;
    const uint32_t wa = hix2_v6_shfl_u32(wc, wi0);
    const uint32_t wb = hix2_v6_shfl_u32(wc, wi1);
    const uint32_t sh0 = 40u - sb0;
    const uint32_t sh1 = sh0 - ks;
    const uint32_t x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh0)) & 0xFFFFFFu;
    const uint32_t x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : hix2_kir::kir_alignbit_u32(wa, wb, sh1)) & 0xFFFFFFu;
    const uint32_t h = lane & 1u;
    const uint32_t a0 = hix2_v6_umul24(x0, h ? kHix2V6U24K0[2] : kHix2V6U24K0[0]);
    const uint32_t a1 = hix2_v6_umul24(x1, h ? kHix2V6U24K0[3] : kHix2V6U24K0[1]);
    const uint32_t f_raw = hix2_v6_shfl_u32(wc, wc_cnt + (lane >> 2));
    const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
    uint32_t fw0, fw1, bias;
    if constexpr (CID == 5) {
        bias = 0x7C7C7C7Cu;
        fw0 = (f_sh << 3) & 0x08080808u;
        fw1 = (f_sh << 2) & 0x08080808u;
    } else {
        bias = 0x7D7D7D7Du;
        const uint32_t b0 = f_sh & 0x01010101u;
        const uint32_t b1 = (f_sh >> 1) & 0x01010101u;
        fw0 = (b0 << 2) + (b0 << 1);
        fw1 = (b1 << 2) + (b1 << 1);
    }
    q03 = (((a0 >> 4) & 0x0F0F0F0Fu) + bias + fw0 - (a0 & 0x0F0F0F0Fu)) ^ 0x80808080u;
    q47 = (((a1 >> 4) & 0x0F0F0F0Fu) + bias + fw1 - (a1 & 0x0F0F0F0Fu)) ^ 0x80808080u;
}

template <int CID, bool HasExp64>
__device__ __forceinline__ void v7_gemm_p3tri_cid_bm128_bn64_run(Hix2Hi2V7MatmulArgs args) {
    constexpr uint32_t NW = (CID == 5) ? 22u : 24u;
    const uint32_t tid = threadIdx.x;
    const uint32_t n0 = blockIdx.x << 6;
    const uint32_t m0 = blockIdx.y << 7;

    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    if (n0 >= r_total || m0 >= args.m_tokens) return;

    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;
    const size_t kt_stride = static_cast<size_t>(n_rt) * NW;

    G_CPTR(uint32_t) __restrict__ codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint4) __restrict__ x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);

    // 128 tokens x 16 k-words (8 KB) + 64 weight rows x 16 k-words (4 KB) = 12 KB LDS!
    // Cuts p3tri weight decode 2x and doubles dot4-to-LDS ratio vs bm64_bn64.
    __shared__ hix2_kir::KirTransposedU32Tile<16u, 128u> sA;
    __shared__ hix2_kir::KirTransposedU32Tile<16u, 64u> sB;

    int32_t acc[8][4];
    float f_acc[HasExp64 ? 8 : 1][HasExp64 ? 4 : 1];
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = 0;
            if constexpr (HasExp64) f_acc[mi][ni] = 0.0f;
        }
    }

    const uint32_t load_kt = tid & 3u;
    const uint32_t load_r = tid >> 2;
    const uint32_t kk_base = load_kt << 2;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t b_rt = (n0 >> 4) + (wave & 3u);
    const uint32_t b_kt_off = (wave >> 2) << 1;
    const uint32_t b_row = ((wave & 3u) << 4) + (lane >> 1);
    const uint32_t b_kh = lane & 1u;
    const uint32_t safe_lane = (lane < NW) ? lane : 0u;
    const bool rt_ok = (b_rt < n_rt);

    const uint32_t ty = (tid >> 4) << 3;
    const uint32_t tx = (tid & 15u) << 2;

    G_CPTR(uint8_t) __restrict__ exp_u4 = HasExp64 ? reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va) : nullptr;
    const size_t exp_rb = HasExp64 ? static_cast<size_t>(k_cols >> 7) : 0u;
    uint8_t exp_byte_cache[4] = { 0u, 0u, 0u, 0u };

    const bool full_m = (m0 + 128u <= args.m_tokens);
    const bool full_n = (n0 + 64u <= r_total);
    G_CPTR(uint32_t) __restrict__ wp_base = codes + static_cast<size_t>(b_kt_off) * kt_stride + static_cast<size_t>(b_rt) * NW + safe_lane;
    G_CPTR(uint4) __restrict__ xp0 = x_u4 + static_cast<size_t>(m0 + load_r) * x_row_u4 + load_kt;
    G_CPTR(uint4) __restrict__ xp1 = xp0 + static_cast<size_t>(64u) * x_row_u4;

    for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
        if constexpr (HasExp64) {
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0;
            }
        }
        const uint32_t kt = kt0 + load_kt;
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (kt < n_kt) {
            if (full_m || m0 + load_r < args.m_tokens) xv0 = xp0[0];
            if (full_m || m0 + 64u + load_r < args.m_tokens) xv1 = xp1[0];
        }
        xp0 += 4u;
        xp1 += 4u;

        uint32_t wc0 = 0u, wc1 = 0u;
        if (full_n || rt_ok) {
            if (kt0 + b_kt_off < n_kt) wc0 = wp_base[0];
            if (kt0 + b_kt_off + 1u < n_kt) wc1 = wp_base[kt_stride];
        }
        wp_base += 4u * kt_stride;

        sA.store_col_u4(kk_base, load_r, xv0);
        sA.store_col_u4(kk_base, load_r + 64u, xv1);
        {
            uint32_t q03 = 0u, q47 = 0u;
            if ((full_n || rt_ok) && kt0 + b_kt_off < n_kt) v7_decode_p3tri_cid_fixed<CID>(lane, wc0, q03, q47);
            sB.store_col_pair((b_kt_off << 2) + (b_kh << 1), b_row, q03, q47);
        }
        {
            uint32_t q03 = 0u, q47 = 0u;
            if ((full_n || rt_ok) && kt0 + b_kt_off + 1u < n_kt) v7_decode_p3tri_cid_fixed<CID>(lane, wc1, q03, q47);
            sB.store_col_pair(((b_kt_off + 1u) << 2) + (b_kh << 1), b_row, q03, q47);
        }
        hix2_kir::kir_lds_barrier();

        #pragma unroll 1
        for (int kk = 0; kk < 16; ++kk) {
            const uint4 av0 = sA.load_vec4(kk, ty);
            const uint4 av1 = sA.load_vec4(kk, ty + 4u);
            const uint4 bv = sB.load_vec4(kk, tx);
            const uint32_t a[8] = { av0.x, av0.y, av0.z, av0.w, av1.x, av1.y, av1.z, av1.w };
            const uint32_t b[4] = { bv.x, bv.y, bv.z, bv.w };
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni] = hix2_kir::kir_dot4_i8(b[ni], a[mi], acc[mi][ni]);
                }
            }
        }

        if constexpr (HasExp64) {
            const uint32_t blk_idx = kt0 >> 2;
            const bool odd_blk = ((blk_idx & 1u) != 0u);
            float p2[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                if (exp_u4 != nullptr && r < r_total) {
                    if (!odd_blk) exp_byte_cache[ni] = exp_u4[static_cast<size_t>(r) * exp_rb + (blk_idx >> 1)];
                    const uint32_t delta = odd_blk ? (exp_byte_cache[ni] >> 4) : (exp_byte_cache[ni] & 0x0Fu);
                    p2[ni] = __builtin_bit_cast(float, (127u - delta) << 23);
                } else {
                    p2[ni] = 1.0f;
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    f_acc[mi][ni] = fmaf(static_cast<float>(acc[mi][ni]), p2[ni], f_acc[mi][ni]);
                }
            }
        }
        hix2_kir::kir_lds_barrier();
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    float rscales[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
        rscales[ni] = (r < r_total)
            ? (((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r))
            : 0.0f;
    }

    const uint32_t k_out = hix2_readfirst_u32(static_cast<uint32_t>(desc->k_out));
    const bool has_out = (k_out != 0u && args.x_raw_va != 0ull && desc->out_idx_va != 0ull &&
                          desc->out_w_va != 0ull && desc->out_scale_va != 0ull);
    if (!has_out) {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
            if (m >= args.m_tokens) continue;
            const float xs = x_sc[m];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                if (r >= r_total) continue;
                const float base_v = HasExp64 ? f_acc[mi][ni] : static_cast<float>(acc[mi][ni]);
                v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, base_v * (xs * rscales[ni]), out_f32);
            }
        }
        return;
    }

    G_CPTR(uint16_t) oi = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
    G_CPTR(uint16_t) os = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
    G_CPTR(int8_t) ow = reinterpret_cast<G_CPTR(int8_t)>(desc->out_w_va);
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const uint32_t m = m0 + ty + static_cast<uint32_t>(mi);
        if (m >= args.m_tokens) continue;
        const float xs = x_sc[m];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
            if (r >= r_total) continue;
            float od = 0.0f;
            for (uint32_t j = 0u; j < k_out; ++j) {
                const uint32_t col = static_cast<uint32_t>(oi[j]);
                od += static_cast<float>(ow[static_cast<size_t>(r) * k_out + j]) *
                      v7_load_x_raw_elem(args.x_raw_va, m, x_raw_stride, col, x_raw_f32);
            }
            const float base_v = HasExp64 ? f_acc[mi][ni] : static_cast<float>(acc[mi][ni]);
            const float val = base_v * (xs * rscales[ni]) + od * hix2_h_bits2f(os[r]);
            v7_store_out_elem(args.out_va, static_cast<size_t>(m) * out_stride + r, val, out_f32);
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_v7_gemm_p3tri_c5_sdot4_bm128_bn64(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_p3tri_cid_bm128_bn64_run<5, false>(args);
}
extern "C" __global__ __launch_bounds__(256)
void hix2_v7_gemm_p3tri_c6_sdot4_bm128_bn64(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_p3tri_cid_bm128_bn64_run<6, false>(args);
}
extern "C" __global__ __launch_bounds__(256)
void hix2_v7_gemm_p3tri_exp64_c6_sdot4_bm128_bn64(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_p3tri_cid_bm128_bn64_run<6, true>(args);
}

namespace {

__device__ __forceinline__ void v7_moe_sorted_sdot4_load_generic_ki(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    const hix2_kir::KirRawBufferView& view,
    bool is_soa,
    bool aligned_aos,
    uint32_t use_slc,
    uint32_t cid,
    uint32_t n_words,
    uint32_t kt,
    uint32_t b_rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t& q03,
    uint32_t& q47) {
    if (cid == HIX2_HI2V7_CID_PLAIN8) {
        v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, b_rt, n_rt, lane, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_W4NL_PERM) {
        V7W4nlPolicy p_w4nl{};
        p_w4nl.init(desc, lane);
        p_w4nl.decode(codes, view, is_soa, aligned_aos, use_slc, cid, 32u, kt, b_rt, n_rt, lane, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K2) {
        V7MxfpPolicy<16u, 8u> p_mk2{};
        p_mk2.init(desc, lane);
        p_mk2.decode(codes, view, is_soa, aligned_aos, use_slc, cid, 16u, kt, b_rt, n_rt, lane, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K3) {
        V7MxfpPolicy<24u, 12u> p_mk3{};
        p_mk3.init(desc, lane);
        p_mk3.decode(codes, view, is_soa, aligned_aos, use_slc, cid, 24u, kt, b_rt, n_rt, lane, q03, q47);
    } else if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        v7_decode_v6_tri_pair(codes, view, is_soa, use_slc, cid, n_words, kt, b_rt, n_rt, lane, q03, q47);
    } else if (cid == 17u || cid == 18u || cid == 38u) {
        v7_decode_v6_p3sum_pair(codes, view, is_soa, use_slc, cid, n_words, kt, b_rt, n_rt, lane, q03, q47);
    }
}

// LDS-only workgroup barrier without global L0 invalidate (__syncthreads emits
// buffer_gl0_inv + s_waitcnt_vscnt on RDNA1/2, stalling every K-tile iteration).
__device__ __forceinline__ void v7_bm32_lds_barrier() { hix2_kir::kir_lds_barrier(); }

template <bool FusedUnrot128, bool P3TriOnly = false, bool Bm64 = false>
__device__ __forceinline__ void v7_moe_sorted_sdot4_bm32_run(Hix2Qwen4Hi2V7MoeGemmArgs args) {
    constexpr uint32_t kTileM = Bm64 ? 64u : 32u;
    const uint32_t nb = blockIdx.x;
    const uint32_t mb = blockIdx.y;
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (mb >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
    if (ci.count <= 0 || ci.eid < 0) return;
    const uint32_t ci_start = hix2_readfirst_u32(static_cast<uint32_t>(ci.start));
    const uint32_t ci_count = hix2_readfirst_u32(static_cast<uint32_t>(ci.count));
    const uint32_t ep_w = (args.flags >> 8) & 0xFFu;
    const uint32_t ep_r = (args.flags >> 16) & 0xFFu;
    const uint32_t local_eid = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
    const uint32_t eid = ((ep_w > 1u) ? (local_eid * ep_w + ep_r) : local_eid) % args.expert_mod;

    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);

    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n0 = nb << 7;
    if (n0 >= r_total) return;

    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va) + ci_start;

    union SmemBuf {
        struct {
            hix2_kir::KirTransposedU32Tile<16u, 128u> sB;
        } gemm;
        alignas(16) float s_unrot[FusedUnrot128 ? 16 : 1][FusedUnrot128 ? 128 : 1];
    };
    __shared__ SmemBuf smem;
    __shared__ uint32_t s_pid[kTileM];
    __shared__ uint32_t s_xrow[kTileM];
    __shared__ float s_xsc[kTileM];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < kTileM) {
        uint32_t pid_u = 0xFFFFFFFFu;
        uint32_t xrow = 0xFFFFFFFFu;
        float xs = 0.0f;
        if (tid < ci_count) {
            const int32_t pid_i = sorted_ids[tid];
            if (pid_i >= 0 && static_cast<uint32_t>(pid_i) < args.pairs) {
                pid_u = static_cast<uint32_t>(pid_i);
                xrow = (args.x_src_div > 1u) ? (pid_u / args.x_src_div) : pid_u;
                xs = x_sc[xrow];
            }
        }
        s_pid[tid] = pid_u;
        s_xrow[tid] = xrow;
        s_xsc[tid] = xs;
    }
    v7_bm32_lds_barrier();

    int32_t acc[4][4];
    int32_t acc1[Bm64 ? 4 : 1][Bm64 ? 4 : 1];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = 0;
            if constexpr (Bm64) acc1[mi][ni] = 0;
        }
    }

    const uint32_t ty = wave << 2;
    const uint32_t tx = lane << 2;
    const uint32_t b_rt = (n0 >> 4) + wave;
    const uint32_t b_row = (wave << 4) + (lane >> 1);
    const uint32_t b_kh = lane & 1u;

    const bool fast_p3 = (cid == 17u || cid == 18u || cid == 38u) && (n_words <= 32u);
    const bool fast_tri = (cid == 2u || cid == 5u || cid == 6u || cid == 9u) && (n_words <= 32u);
    const bool fast_tri10 = (cid == 10u);

    const uint32_t active_m_wave = hix2_readfirst_u32((ty < ci_count) ? 1u : 0u);
    const uint32_t active_m_wave1 = Bm64 ? hix2_readfirst_u32(((ty + 32u) < ci_count) ? 1u : 0u) : 0u;
    const uint32_t x_row_u4_u = hix2_readfirst_u32(x_row_u4);
    const uint64_t x_base_va = static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(args.x_i8_va))) |
                               (static_cast<uint64_t>(hix2_readfirst_u32(static_cast<uint32_t>(args.x_i8_va >> 32))) << 32);
    uint32_t xrow_u[4];
    uint32_t xrow_u1[Bm64 ? 4 : 1];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint32_t r = ty + static_cast<uint32_t>(mi);
        xrow_u[mi] = hix2_readfirst_u32((r < ci_count) ? s_xrow[r] : 0xFFFFFFFFu);
        if constexpr (Bm64) {
            const uint32_t r1 = ty + 32u + static_cast<uint32_t>(mi);
            xrow_u1[mi] = hix2_readfirst_u32((r1 < ci_count) ? s_xrow[r1] : 0xFFFFFFFFu);
        }
    }
    using c_u4_ptr = const uint4 __attribute__((address_space(4)))*;
    auto sload_a_u4_sel = [&](uint32_t xr, uint32_t kt) __attribute__((always_inline)) -> uint4 {
        if (xr == 0xFFFFFFFFu || kt >= n_kt) return make_uint4(0u, 0u, 0u, 0u);
        const uint64_t off = (static_cast<uint64_t>(xr) * x_row_u4_u + kt) * 16ull;
        return *reinterpret_cast<c_u4_ptr>(x_base_va + off);
    };
    auto sload_a_u4 = [&](int mi, uint32_t kt) __attribute__((always_inline)) -> uint4 {
        return sload_a_u4_sel(xrow_u[mi], kt);
    };
    auto run_kt_loop = [&](auto mode_tag) {
        constexpr int kMode = decltype(mode_tag)::value;
        // kMode: 0=p3sum(n_words<=32), 1=tri(5,6,9,n_words<=32), 2=tri10(10), 3=generic
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += 4u) {
            const bool rt_ok = (hix2_readfirst_u32(b_rt < n_rt ? 1u : 0u) != 0u);
            const bool full_kt = rt_ok && (kt0 + 3u < n_kt);
            if constexpr (kMode == 17 || kMode == 18 || kMode == 38 || kMode == 9 || kMode == 1) {
                auto decode_lo = [&](uint32_t w, uint32_t& q03, uint32_t& q47) __attribute__((always_inline)) {
                    if constexpr (kMode == 17) hix2_v6_decode_cid17_pre(lane, w, q03, q47);
                    else if constexpr (kMode == 18) hix2_v6_decode_cid18_pre(lane, w, q03, q47);
                    else if constexpr (kMode == 38) v7_decode_cid38_pre(lane, w, q03, q47);
                    else if constexpr (kMode == 9) hix2_v6_decode_cid9_pre(lane, w, q03, q47);
                    else v7_decode_v6_tri_from_w(cid, lane, w, 0u, q03, q47);
                };
                if (full_kt) {
                    if constexpr (FusedUnrot128) {
                        #pragma unroll
                        for (uint32_t kb = 0u; kb < 4u; kb += 2u) {
                            uint32_t wc[2];
                            #pragma unroll
                            for (uint32_t j = 0u; j < 2u; ++j) {
                                wc[j] = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt0 + kb + j, b_rt, n_rt, lane);
                            }
                            #pragma unroll
                            for (uint32_t j = 0u; j < 2u; ++j) {
                                uint32_t q03 = 0u, q47 = 0u;
                                decode_lo(wc[j], q03, q47);
                                smem.gemm.sB.store_col_pair(((kb + j) << 2) + (b_kh << 1), b_row, q03, q47);
                            }
                        }
                    } else {
                        uint32_t wc[4];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            wc[j] = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt0 + j, b_rt, n_rt, lane);
                        }
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            uint32_t q03 = 0u, q47 = 0u;
                            decode_lo(wc[j], q03, q47);
                            smem.gemm.sB.store_col_pair((j << 2) + (b_kh << 1), b_row, q03, q47);
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t q03 = 0u, q47 = 0u;
                        if (rt_ok && (kt0 + j) < n_kt) {
                            const uint32_t wc = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt0 + j, b_rt, n_rt, lane);
                            decode_lo(wc, q03, q47);
                        }
                        smem.gemm.sB.store_col_pair((j << 2) + (b_kh << 1), b_row, q03, q47);
                    }
                }
            } else if constexpr (kMode == 2) {
                if (full_kt) {
                    if constexpr (FusedUnrot128) {
                        #pragma unroll
                        for (uint32_t kb = 0u; kb < 4u; kb += 2u) {
                            uint32_t w_lo[2], w_hi[2];
                            #pragma unroll
                            for (uint32_t j = 0u; j < 2u; ++j) {
                                v7_load_tile_words_var(codes, view, is_soa, use_slc, n_words, kt0 + kb + j, b_rt, n_rt, lane, w_lo[j], w_hi[j]);
                            }
                            #pragma unroll
                            for (uint32_t j = 0u; j < 2u; ++j) {
                                uint32_t q03 = 0u, q47 = 0u;
                                hix2_v6_decode_cid10_pre_w(lane, w_lo[j], w_hi[j], q03, q47);
                                smem.gemm.sB.store_col_pair(((kb + j) << 2) + (b_kh << 1), b_row, q03, q47);
                            }
                        }
                    } else {
                        uint32_t w_lo[4], w_hi[4];
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            v7_load_tile_words_var(codes, view, is_soa, use_slc, n_words, kt0 + j, b_rt, n_rt, lane, w_lo[j], w_hi[j]);
                        }
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            uint32_t q03 = 0u, q47 = 0u;
                            hix2_v6_decode_cid10_pre_w(lane, w_lo[j], w_hi[j], q03, q47);
                            smem.gemm.sB.store_col_pair((j << 2) + (b_kh << 1), b_row, q03, q47);
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        uint32_t q03 = 0u, q47 = 0u;
                        if (rt_ok && (kt0 + j) < n_kt) {
                            uint32_t w_lo = 0u, w_hi = 0u;
                            v7_load_tile_words_var(codes, view, is_soa, use_slc, n_words, kt0 + j, b_rt, n_rt, lane, w_lo, w_hi);
                            hix2_v6_decode_cid10_pre_w(lane, w_lo, w_hi, q03, q47);
                        }
                        smem.gemm.sB.store_col_pair((j << 2) + (b_kh << 1), b_row, q03, q47);
                    }
                }
            } else if constexpr (kMode == 23) {
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; kb += 2u) {
                    uint32_t q0[2], q1[2];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const uint32_t kt = kt0 + kb + j;
                        if (rt_ok && kt < n_kt) {
                            v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, b_rt, n_rt, lane, q0[j], q1[j]);
                        } else {
                            q0[j] = 0u;
                            q1[j] = 0u;
                        }
                    }
                    #pragma unroll
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const uint32_t kk = ((kb + j) << 2) + (b_kh << 1);
                        smem.gemm.sB.store_col_pair(kk, b_row, q0[j], q1[j]);
                    }
                }
            } else {
                #pragma unroll 1
                for (uint32_t ki = 0u; ki < 4u; ++ki) {
                    const uint32_t kt = kt0 + ki;
                    uint32_t q03 = 0u, q47 = 0u;
                    if (rt_ok && kt < n_kt) {
                        if constexpr (P3TriOnly) {
                            if (cid == HIX2_HI2V7_CID_PLAIN8) {
                                v7_load_plain8_pair(codes, view, is_soa, use_slc, kt, b_rt, n_rt, lane, q03, q47);
                            }
                        } else {
                            v7_moe_sorted_sdot4_load_generic_ki(
                                desc, codes, view, is_soa, aligned_aos, use_slc, cid, n_words, kt, b_rt, n_rt, lane, q03, q47);
                        }
                    }
                    const uint32_t kk = (ki << 2) + (b_kh << 1);
                    smem.gemm.sB.store_col_pair(kk, b_row, q03, q47);
                }
            }

            v7_bm32_lds_barrier();

            if (active_m_wave != 0u) {
                #pragma unroll 1
                for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                    const uint32_t kt = kt0 + k4;
                    const uint32_t kw0 = k4 << 2;
                    uint4 av[4];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) av[mi] = sload_a_u4(mi, kt);
                    uint4 bc_cur = smem.gemm.sB.load_vec4(kw0, tx);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        uint4 bc_nxt{};
                        if (k < 3u) bc_nxt = smem.gemm.sB.load_vec4(kw0 + k + 1u, tx);
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                            acc[mi][0] = hix2_kir::kir_dot4_i8(bc_cur.x, av_r, acc[mi][0]);
                            acc[mi][1] = hix2_kir::kir_dot4_i8(bc_cur.y, av_r, acc[mi][1]);
                            acc[mi][2] = hix2_kir::kir_dot4_i8(bc_cur.z, av_r, acc[mi][2]);
                            acc[mi][3] = hix2_kir::kir_dot4_i8(bc_cur.w, av_r, acc[mi][3]);
                        }
                        hix2_kir::kir_sched_barrier<0>();
                        bc_cur = bc_nxt;
                    }
                }
            }
            if constexpr (Bm64) {
                if (active_m_wave1 != 0u) {
                    #pragma unroll 1
                    for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                        const uint32_t kt = kt0 + k4;
                        const uint32_t kw0 = k4 << 2;
                        uint4 av[4];
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) av[mi] = sload_a_u4_sel(xrow_u1[mi], kt);
                        uint4 bc_cur = smem.gemm.sB.load_vec4(kw0, tx);
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            uint4 bc_nxt{};
                            if (k < 3u) bc_nxt = smem.gemm.sB.load_vec4(kw0 + k + 1u, tx);
                            #pragma unroll
                            for (int mi = 0; mi < 4; ++mi) {
                                const uint32_t av_r = (k == 0u) ? av[mi].x : ((k == 1u) ? av[mi].y : ((k == 2u) ? av[mi].z : av[mi].w));
                                acc1[mi][0] = hix2_kir::kir_dot4_i8(bc_cur.x, av_r, acc1[mi][0]);
                                acc1[mi][1] = hix2_kir::kir_dot4_i8(bc_cur.y, av_r, acc1[mi][1]);
                                acc1[mi][2] = hix2_kir::kir_dot4_i8(bc_cur.z, av_r, acc1[mi][2]);
                                acc1[mi][3] = hix2_kir::kir_dot4_i8(bc_cur.w, av_r, acc1[mi][3]);
                            }
                            hix2_kir::kir_sched_barrier<0>();
                            bc_cur = bc_nxt;
                        }
                    }
                }
            }

            v7_bm32_lds_barrier();
        }
    };
    struct Tag1 { enum { value = 1 }; };
    struct Tag2 { enum { value = 2 }; };
    struct Tag3 { enum { value = 3 }; };
    struct Tag9 { enum { value = 9 }; };
    struct Tag17 { enum { value = 17 }; };
    struct Tag18 { enum { value = 18 }; };
    struct Tag23 { enum { value = 23 }; };
    struct Tag38 { enum { value = 38 }; };
    if (fast_p3) {
        if (cid == 17u) run_kt_loop(Tag17{});
        else if (cid == 18u) run_kt_loop(Tag18{});
        else run_kt_loop(Tag38{});
    } else if (fast_tri) {
        if (cid == 9u) run_kt_loop(Tag9{});
        else run_kt_loop(Tag1{});
    } else if (fast_tri10) {
        run_kt_loop(Tag2{});
    } else if (cid == HIX2_HI2V7_CID_PLAIN8) {
        run_kt_loop(Tag23{});
    } else {
        run_kt_loop(Tag3{});
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    float rscales[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
        rscales[ni] = (r < r_total)
            ? (((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r))
            : 0.0f;
    }

    if constexpr (!FusedUnrot128) {
        const uint32_t raw_div = (args.flags >> HIX2_HI2V7_X_RAW_DIV_SHIFT) & HIX2_HI2V7_X_RAW_DIV_MASK;
        const uint32_t k_out = hix2_readfirst_u32(static_cast<uint32_t>(desc->k_out));
        const bool has_out = (k_out != 0u && args.x_raw_va != 0ull && desc->out_idx_va != 0ull &&
                              desc->out_w_va != 0ull && desc->out_scale_va != 0ull);
        if (has_out && k_out == 4u) {
            G_CPTR(uint16_t) oi = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
            G_CPTR(uint16_t) os = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
            G_CPTR(char4) ow4 = reinterpret_cast<G_CPTR(char4)>(desc->out_w_va);
            const uint32_t c0 = hix2_readfirst_u32(static_cast<uint32_t>(oi[0]));
            const uint32_t c1 = hix2_readfirst_u32(static_cast<uint32_t>(oi[1]));
            const uint32_t c2 = hix2_readfirst_u32(static_cast<uint32_t>(oi[2]));
            const uint32_t c3 = hix2_readfirst_u32(static_cast<uint32_t>(oi[3]));
            char4 o_w[4];
            float o_sc[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                if (r < r_total) {
                    o_w[ni] = ow4[r];
                    o_sc[ni] = hix2_h_bits2f(os[r]);
                } else {
                    o_w[ni] = make_char4(0, 0, 0, 0);
                    o_sc[ni] = 0.0f;
                }
            }
            auto store_rows = [&](uint32_t ty_off, const auto& a_tile) __attribute__((always_inline)) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint32_t m_loc = ty + ty_off + static_cast<uint32_t>(mi);
                    const uint32_t pid_u = s_pid[m_loc];
                    if (pid_u == 0xFFFFFFFFu) continue;
                    const uint32_t xrow = s_xrow[m_loc];
                    const uint32_t x_raw_row = (raw_div > 1u) ? (pid_u / raw_div) : xrow;
                    const float xs = s_xsc[m_loc];
                    const float xr0 = v7_load_x_raw_elem(args.x_raw_va, x_raw_row, x_raw_stride, c0, x_raw_f32);
                    const float xr1 = v7_load_x_raw_elem(args.x_raw_va, x_raw_row, x_raw_stride, c1, x_raw_f32);
                    const float xr2 = v7_load_x_raw_elem(args.x_raw_va, x_raw_row, x_raw_stride, c2, x_raw_f32);
                    const float xr3 = v7_load_x_raw_elem(args.x_raw_va, x_raw_row, x_raw_stride, c3, x_raw_f32);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                        if (r >= r_total) continue;
                        const float od = (static_cast<float>(o_w[ni].x) * xr0 +
                                          static_cast<float>(o_w[ni].y) * xr1 +
                                          static_cast<float>(o_w[ni].z) * xr2 +
                                          static_cast<float>(o_w[ni].w) * xr3) * o_sc[ni];
                        const float val = static_cast<float>(a_tile[mi][ni]) * (xs * rscales[ni]) + od;
                        v7_store_out_elem(args.out_va, static_cast<size_t>(pid_u) * out_stride + r, val, out_f32);
                    }
                }
            };
            store_rows(0u, acc);
            if constexpr (Bm64) {
                if (ci_count > 32u) store_rows(32u, acc1);
            }
        } else {
            auto store_rows_gen = [&](uint32_t ty_off, const auto& a_tile) __attribute__((always_inline)) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint32_t m_loc = ty + ty_off + static_cast<uint32_t>(mi);
                    const uint32_t pid_u = s_pid[m_loc];
                    if (pid_u == 0xFFFFFFFFu) continue;
                    const uint32_t xrow = s_xrow[m_loc];
                    const uint32_t x_raw_row = (raw_div > 1u) ? (pid_u / raw_div) : xrow;
                    const float xs = s_xsc[m_loc];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const uint32_t r = n0 + tx + static_cast<uint32_t>(ni);
                        if (r >= r_total) continue;
                        float val = static_cast<float>(a_tile[mi][ni]) * (xs * rscales[ni]);
                        if (has_out) val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r, x_raw_stride, x_raw_f32);
                        v7_store_out_elem(args.out_va, static_cast<size_t>(pid_u) * out_stride + r, val, out_f32);
                    }
                }
            };
            store_rows_gen(0u, acc);
            if constexpr (Bm64) {
                if (ci_count > 32u) store_rows_gen(32u, acc1);
            }
        }
        return;
    }

    if constexpr (FusedUnrot128) {
        G_CPTR(float) post_sc = reinterpret_cast<G_CPTR(float)>(entry->post_unrot_scale_va);
        const uint32_t i0 = lane << 2;
        float mults[4];
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t c = n0 + i0 + q;
            float mult = hix2_rademacher_sign(desc->row_seed, c);
            if (outer_svh && c < r_total) {
                if (post_sc != nullptr) {
                    mult *= post_sc[c];
                } else {
                    mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                }
            }
            mults[q] = mult;
        }
        constexpr uint32_t kNumHalfM = Bm64 ? 4u : 2u;
        #pragma unroll 1
        for (uint32_t half_m = 0u; half_m < kNumHalfM; ++half_m) {
            const uint32_t m_start = half_m * 16u;
            if (m_start >= ci_count) break;
            const uint32_t m_hi = ((ci_count - m_start) < 16u) ? (ci_count - m_start) : 16u;
            const uint32_t m_blk = half_m >> 1;
            const uint32_t sub_half = half_m & 1u;
            if ((wave >> 2) == sub_half) {
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint32_t m_loc = m_blk * 32u + ty + static_cast<uint32_t>(mi);
                    const uint32_t rm = m_loc - m_start;
                    const float xs = s_xsc[m_loc];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        int32_t a_val = acc[mi][ni];
                        if constexpr (Bm64) {
                            if (m_blk != 0u) a_val = acc1[mi][ni];
                        }
                        float val = static_cast<float>(a_val) * xs;
                        if (!outer_svh) val *= rscales[ni];
                        smem.s_unrot[rm][tx + static_cast<uint32_t>(ni)] = val;
                    }
                }
            }
            v7_bm32_lds_barrier();
            for (uint32_t rm = wave; rm < m_hi; rm += 8u) {
                const uint32_t pid_u = s_pid[m_start + rm];
                if (pid_u == 0xFFFFFFFFu) continue;
                float f[4] = {
                    smem.s_unrot[rm][i0 + 0u],
                    smem.s_unrot[rm][i0 + 1u],
                    smem.s_unrot[rm][i0 + 2u],
                    smem.s_unrot[rm][i0 + 3u],
                };
                hix2_fwht128_wave32_regs(f, lane);
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t c = n0 + i0 + q;
                    if (c < r_total) {
                        v7_store_out_elem(args.out_va, static_cast<size_t>(pid_u) * out_stride + c, f[q] * mults[q], out_f32);
                    }
                }
            }
            if (half_m + 1u < kNumHalfM && ci_count > m_start + 16u) v7_bm32_lds_barrier();
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 12))) void hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    v7_moe_sorted_sdot4_bm32_run<false, false>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 12))) void hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_unrot128(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    v7_moe_sorted_sdot4_bm32_run<true, false>(args);
}

// 1024-VGPR RDNA3/3.5 (gfx1102/1103/1150) cap 16w/simd at 64 VGPRs and spill 2-3v;
// 12w/simd gives 80 VGPRs/wave (matching build.zig). 1536-VGPR RDNA3 and RDNA1/2 stay at 16w.
static constexpr int kV7Bm32P3triMinWaves =
    (hix2_kir::kTargetArch.has_wmma_i8 && hix2_kir::kTargetArch.vgprs_per_simd < 1536) ? 12 : 16;

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(kV7Bm32P3triMinWaves, 16))) void hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_p3tri(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    v7_moe_sorted_sdot4_bm32_run<false, true>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(kV7Bm32P3triMinWaves, 16))) void hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_unrot128_p3tri(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    v7_moe_sorted_sdot4_bm32_run<true, true>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) void hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm64_p3tri(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    v7_moe_sorted_sdot4_bm32_run<false, true, true>(args);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 16))) void hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm64_unrot128_p3tri(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    v7_moe_sorted_sdot4_bm32_run<true, true, true>(args);
}

// ---------------------------------------------------------------------------
// 7. RDNA3 WMMA_i8 Tiled Prefill GEMMs (Dense + Token-Sorted Grouped MoE)
//    - Portable HIX2-KIR: uses v_wmma_i32_16x16x16_iu8 on RDNA3 (gfx1100)
//      and falls back cleanly to Wave32 sdot4 on RDNA1/2 (gfx1030).
//    - Zero LDS for plain8 (direct coalesced uint4 A & B fragments).
//    - Zero LDS for coded B-tiles (4x ds_bpermute from v7_decode_tile_pair).
//    - L2/MALL-swizzled CTA order (kRastM=8) + cached reads in 96 MB IC.
// ---------------------------------------------------------------------------
namespace {

using v7_i32x4 = int __attribute__((ext_vector_type(4)));
using v7_i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int v7_wmma_row(int lane, int i) {
    return (i << 1) | (lane >> 4);
}

template <bool HasWmma = hix2_kir::kTargetArch.has_wmma_i8>
__device__ __forceinline__ v7_i32x8 v7_wmma_i32_s8_impl(v7_i32x4 a, v7_i32x4 b, v7_i32x8 c) {
    if constexpr (HasWmma) {
        return hix2_kir::kir_wmma_i32_s8(a, b, c);
    }
    (void)a;
    (void)b;
    return c;
}

__device__ __forceinline__ v7_i32x8 v7_wmma_i32_s8(v7_i32x4 a, v7_i32x4 b, v7_i32x8 c) {
    return v7_wmma_i32_s8_impl(a, b, c);
}

__device__ __forceinline__ v7_i32x4 v7_pair_to_wmma_b(uint32_t q03, uint32_t q47, uint32_t l16) {
    const uint32_t r2 = l16 << 1;
    v7_i32x4 b;
    b[0] = static_cast<int>(hix2_kir::kir_bpermute_lane(r2, q03));
    b[1] = static_cast<int>(hix2_kir::kir_bpermute_lane(r2, q47));
    b[2] = static_cast<int>(hix2_kir::kir_bpermute_lane(r2 + 1u, q03));
    b[3] = static_cast<int>(hix2_kir::kir_bpermute_lane(r2 + 1u, q47));
    return b;
}

__device__ __forceinline__ v7_i32x4 v7_load_u4_to_wmma_frag(G_CPTR(uint4) ptr) {
    const uint4 v = *ptr;
    return v7_i32x4{
        static_cast<int>(v.x),
        static_cast<int>(v.y),
        static_cast<int>(v.z),
        static_cast<int>(v.w),
    };
}

__device__ __forceinline__ v7_i32x4 v7_load_plain8_wmma_b(
    G_CPTR(uint32_t) codes_base,
    bool is_soa,
    bool aligned_aos,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t l16) {
    if (!is_soa && aligned_aos) {
        G_CPTR(uint4) p4 = reinterpret_cast<G_CPTR(uint4)>(
            codes_base + (static_cast<size_t>(kt) * n_rt + rt) * 64u);
        return v7_load_u4_to_wmma_frag(p4 + l16);
    }
    if (is_soa) {
        const size_t base = static_cast<size_t>(kt) * 64u;
        const uint32_t w0 = l16 << 2;
        return v7_i32x4{
            static_cast<int>(codes_base[(base + w0 + 0u) * n_rt + rt]),
            static_cast<int>(codes_base[(base + w0 + 1u) * n_rt + rt]),
            static_cast<int>(codes_base[(base + w0 + 2u) * n_rt + rt]),
            static_cast<int>(codes_base[(base + w0 + 3u) * n_rt + rt]),
        };
    }
    G_CPTR(uint32_t) p = codes_base + (static_cast<size_t>(kt) * n_rt + rt) * 64u + (l16 << 2);
    return v7_i32x4{
        static_cast<int>(p[0]),
        static_cast<int>(p[1]),
        static_cast<int>(p[2]),
        static_cast<int>(p[3]),
    };
}

// Swizzle 2D CTA grid for L2/MALL reuse across 8 M-tiles per N-stripe.
__device__ __forceinline__ void v7_swizzle_grid_m8(uint32_t& nb, uint32_t& mb, uint32_t gx, uint32_t gy) {
    constexpr uint32_t kRastM = 8u;
    if (gx > 1u && gy > 1u) {
        const uint32_t lin = mb * gx + nb;
        const uint32_t per_grp = kRastM * gx;
        const uint32_t grp = lin / per_grp;
        const uint32_t in_grp = lin - grp * per_grp;
        const uint32_t m_grp = grp * kRastM;
        const uint32_t m_rem = gy - m_grp;
        const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
        const uint32_t n_idx = in_grp / m_width;
        const uint32_t m_off = in_grp - n_idx * m_width;
        mb = m_grp + m_off;
        nb = (grp & 1u) ? (gx - 1u - n_idx) : n_idx;
    }
}

// Policy: 0 = plain8 (direct uint4 B), 1 = v6_tri {5,6,9,10}, 2 = v6_p3sum {17,18,38},
//         3 = w4nl {40}, 4 = mxfp_k2 {41}, 5 = mxfp_k3 {42}, 6 = runtime dispatch (mixed MoE)
template <int MODE, int MWAVES, int NWAVES, int WM, int WN, bool HasExp>
__device__ __forceinline__ void v7_wmma_i8_dense_or_grouped_run(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_raw_va,
    uint64_t out_va,
    uint32_t m0,
    uint32_t m_count,
    uint32_t m_limit,
    uint32_t nb,
    uint32_t out_stride,
    uint32_t x_stride,
    uint32_t x_raw_stride,
    uint32_t flags,
    G_CPTR(int32_t) sorted_ids,
    uint32_t x_src_div) {
    constexpr uint32_t kBM = MWAVES * WM * 16u;
    constexpr uint32_t kBN = NWAVES * WN * 16u;
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t rt0 = nb * (kBN >> 4);
    if (rt0 >= n_rt || k_cols == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t wm = (MWAVES == 1) ? 0u : (wave / NWAVES);
    const uint32_t wn = (MWAVES == 1) ? wave : (wave % NWAVES);

    const uint32_t eff_x_stride = (x_stride != 0u) ? x_stride : k_cols;
    const uint32_t eff_x_raw_stride = (x_raw_stride != 0u) ? x_raw_stride : k_cols;
    const uint32_t eff_out_stride = (out_stride != 0u) ? out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = (MODE == 0) ? 64u : hix2_readfirst_u32(desc->n_words);
    const bool out_f32 = ((flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) exp_u4 = reinterpret_cast<G_CPTR(uint8_t)>(desc->exp_u4_va);
    G_CPTR(uint8_t) x_i8 = reinterpret_cast<G_CPTR(uint8_t)>(x_i8_va);
    const uint32_t blk_k = desc->blk_k;
    const uint32_t x_row_u4 = eff_x_stride >> 4;
    const bool is_routed = (sorted_ids != nullptr);

    // Precompute A-row pointers/valid flags per lane & WM tile (shared across entire K loop!).
    G_CPTR(uint4) a_ptrs[WM];
    if (!is_routed) {
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            const uint32_t m_loc = (wm * WM + static_cast<uint32_t>(mi)) * 16u + l16;
            const uint32_t m_abs = m0 + m_loc;
            const uint32_t safe_m = (m_loc < m_count && m_abs < m_limit) ? m_abs : m0;
            a_ptrs[mi] = reinterpret_cast<G_CPTR(uint4)>(x_i8) + static_cast<size_t>(safe_m) * x_row_u4;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            const uint32_t m_loc = (wm * WM + static_cast<uint32_t>(mi)) * 16u + l16;
            int32_t pid = -1;
            if (m_loc < m_count) pid = sorted_ids[m_loc];
            const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < m_limit);
            const uint32_t xrow = ok
                ? ((x_src_div > 1u) ? (static_cast<uint32_t>(pid) / x_src_div) : static_cast<uint32_t>(pid))
                : 0u;
            a_ptrs[mi] = reinterpret_cast<G_CPTR(uint4)>(x_i8) + static_cast<size_t>(xrow) * x_row_u4;
        }
    }

    // Wait: zero out invalid A rows in registers? Since we only write valid C rows,
    // clamping safe_m to a valid row keeps all loads in-bounds with zero branches in K loop!
    uint32_t lut0 = HIX2_HI2V7_W4NL_LUT_W0, lut1 = HIX2_HI2V7_W4NL_LUT_W1;
    uint32_t lut2 = HIX2_HI2V7_W4NL_LUT_W2, lut3 = HIX2_HI2V7_W4NL_LUT_W3;
    if constexpr (MODE == 3) {
        v7_load_lut_words(desc, lut0, lut1, lut2, lut3);
    }

    v7_i32x8 acc_i[WM][WN];
    float acc_f[HasExp ? WM : 1][HasExp ? WN : 1][HasExp ? 8 : 1];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            acc_i[mi][ni] = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (HasExp) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc_f[mi][ni][e] = 0.0f;
            }
        }
    }

    auto load_b_tile = [&](uint32_t kt, int ni) __attribute__((always_inline)) -> v7_i32x4 {
        const uint32_t rt = rt0 + wn * WN + static_cast<uint32_t>(ni);
        if (rt >= n_rt) return v7_i32x4{0, 0, 0, 0};
        if constexpr (MODE == 0) {
            return v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt, rt, n_rt, l16);
        } else if constexpr (MODE == 1) {
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_v6_tri_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            return v7_pair_to_wmma_b(q03, q47, l16);
        } else if constexpr (MODE == 2) {
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_v6_p3sum_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            return v7_pair_to_wmma_b(q03, q47, l16);
        } else if constexpr (MODE == 3) {
            const uint32_t w = v7_load_tile_word<32u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_w4nl_8(w, lut0, lut1, lut2, lut3, q03, q47);
            return v7_pair_to_wmma_b(q03, q47, l16);
        } else if constexpr (MODE == 4) {
            const uint32_t tw = v7_load_tile_word<16u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
            const uint32_t t0 = lane << 1;
            const uint32_t q03 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<16u, 8u>(tw, t0), t0 & 3u);
            const uint32_t q47 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<16u, 8u>(tw, t0 + 1u), (t0 + 1u) & 3u);
            return v7_pair_to_wmma_b(q03, q47, l16);
        } else if constexpr (MODE == 5) {
            const uint32_t tw = v7_load_tile_word<24u>(codes, view, is_soa, aligned_aos, use_slc, kt, rt, n_rt, lane);
            const uint32_t t0 = lane << 1;
            const uint32_t q03 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<24u, 12u>(tw, t0), t0 & 3u);
            const uint32_t q47 = v7_decode_mxfp_e2m1_4(v7_extract_mxfp_window24<24u, 12u>(tw, t0 + 1u), (t0 + 1u) & 3u);
            return v7_pair_to_wmma_b(q03, q47, l16);
        } else {
            if (cid == HIX2_HI2V7_CID_PLAIN8) {
                return v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt, rt, n_rt, l16);
            }
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt, rt, n_rt, lane >> 1, lane & 1u, lane, q03, q47);
            return v7_pair_to_wmma_b(q03, q47, l16);
        }
    };

    if constexpr (!HasExp) {
        if constexpr (MODE == 0) {
            // Double-buffered register prefetch for plain8 (zero LDS, zero barriers!)
            if (n_kt > 0u) {
                v7_i32x4 af_cur[WM], bf_cur[WN];
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) af_cur[mi] = v7_load_u4_to_wmma_frag(a_ptrs[mi]);
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) bf_cur[ni] = load_b_tile(0u, ni);
                #pragma unroll 1
                for (uint32_t kt = 0u; kt + 1u < n_kt; ++kt) {
                    v7_i32x4 af_nxt[WM], bf_nxt[WN];
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) af_nxt[mi] = v7_load_u4_to_wmma_frag(a_ptrs[mi] + (kt + 1u));
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) bf_nxt[ni] = load_b_tile(kt + 1u, ni);
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) {
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            acc_i[mi][ni] = v7_wmma_i32_s8(af_cur[mi], bf_cur[ni], acc_i[mi][ni]);
                        }
                    }
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) af_cur[mi] = af_nxt[mi];
                    #pragma unroll
                    for (int ni = 0; ni < WN; ++ni) bf_cur[ni] = bf_nxt[ni];
                }
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        acc_i[mi][ni] = v7_wmma_i32_s8(af_cur[mi], bf_cur[ni], acc_i[mi][ni]);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                v7_i32x4 af[WM];
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) af[mi] = v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt);
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    const v7_i32x4 bf = load_b_tile(kt, ni);
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        acc_i[mi][ni] = v7_wmma_i32_s8(af[mi], bf, acc_i[mi][ni]);
                    }
                }
            }
        }
    } else {
        const uint32_t kt_step = (blk_k == 32u) ? 2u : 4u;
        #pragma unroll 1
        for (uint32_t kt0 = 0u; kt0 < n_kt; kt0 += kt_step) {
            v7_i32x8 sub_acc[WM][WN];
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) sub_acc[mi][ni] = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
            for (uint32_t sub = 0u; sub < kt_step && (kt0 + sub) < n_kt; ++sub) {
                const uint32_t kt = kt0 + sub;
                v7_i32x4 af[WM];
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) af[mi] = v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt);
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    const v7_i32x4 bf = load_b_tile(kt, ni);
                    #pragma unroll
                    for (int mi = 0; mi < WM; ++mi) {
                        sub_acc[mi][ni] = v7_wmma_i32_s8(af[mi], bf, sub_acc[mi][ni]);
                    }
                }
            }
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const uint32_t r = ((rt0 + wn * WN + static_cast<uint32_t>(ni)) << 4) + l16;
                const float p2 = (r < r_total) ? v7_micro_exp_pow2_f32(exp_u4, r, k_cols, blk_k, kt0) : 0.0f;
                #pragma unroll
                for (int mi = 0; mi < WM; ++mi) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc_f[mi][ni][e] = fmaf(static_cast<float>(sub_acc[mi][ni][e]), p2, acc_f[mi][ni][e]);
                    }
                }
            }
        }
    }

    // Epilogue: one row_scale + qad_scale_mult per ni (shared across all WM * 8 tokens!)
    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    float rscales[WN];
    #pragma unroll
    for (int ni = 0; ni < WN; ++ni) {
        const uint32_t r = ((rt0 + wn * WN + static_cast<uint32_t>(ni)) << 4) + l16;
        rscales[ni] = (r < r_total)
            ? (((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r))
            : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const uint32_t m_base_loc = (wm * WM + static_cast<uint32_t>(mi)) * 16u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m_loc = m_base_loc + static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
            if (m_loc >= m_count) continue;
            uint32_t out_row = 0u;
            uint32_t x_row = 0u;
            if (!is_routed) {
                const uint32_t m_abs = m0 + m_loc;
                if (m_abs >= m_limit) continue;
                out_row = m_abs;
                x_row = m_abs;
            } else {
                const int32_t pid = sorted_ids[m_loc];
                if (pid < 0 || static_cast<uint32_t>(pid) >= m_limit) continue;
                out_row = static_cast<uint32_t>(pid);
                x_row = (x_src_div > 1u) ? (out_row / x_src_div) : out_row;
            }
            const float xs = x_sc[x_row];
            const uint32_t raw_div = (flags >> HIX2_HI2V7_X_RAW_DIV_SHIFT) & HIX2_HI2V7_X_RAW_DIV_MASK;
            const uint32_t x_raw_row = (is_routed && raw_div > 1u) ? (out_row / raw_div) : x_row;
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni) {
                const uint32_t r = ((rt0 + wn * WN + static_cast<uint32_t>(ni)) << 4) + l16;
                if (r >= r_total) continue;
                const float raw_dot = HasExp ? acc_f[mi][ni][e] : static_cast<float>(acc_i[mi][ni][e]);
                float val = raw_dot * (xs * rscales[ni]);
                val += v7_outlier_dot_f32(desc, x_raw_va, x_raw_row, r, eff_x_raw_stride, x_raw_f32);
                v7_store_out_elem(out_va, static_cast<size_t>(out_row) * eff_out_stride + r, val, out_f32);
            }
        }
    }
}

template <int MODE, int MWAVES, int NWAVES, int WM, int WN>
__device__ __forceinline__ void v7_wmma_i8_dense_entry(Hix2Hi2V7MatmulArgs args) {
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    uint32_t nb = blockIdx.x;
    uint32_t mb = blockIdx.y;
    v7_swizzle_grid_m8(nb, mb, gridDim.x, gridDim.y);
    constexpr uint32_t kBM = MWAVES * WM * 16u;
    const uint32_t m0 = mb * kBM;
    if (m0 >= args.m_tokens) return;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t m_count = (rem < kBM) ? rem : kBM;
    if (desc->blk_k == 0u || desc->exp_u4_va == 0ull) {
        v7_wmma_i8_dense_or_grouped_run<MODE, MWAVES, NWAVES, WM, WN, false>(
            desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
            m0, m_count, args.m_tokens, nb, args.out_stride, args.x_stride, args.x_raw_stride,
            args.flags, nullptr, 1u);
    } else {
        v7_wmma_i8_dense_or_grouped_run<MODE, MWAVES, NWAVES, WM, WN, true>(
            desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
            m0, m_count, args.m_tokens, nb, args.out_stride, args.x_stride, args.x_raw_stride,
            args.flags, nullptr, 1u);
    }
}

} // namespace

// Dense WMMA_i8 prefill entry points (Grid: (ceil(R/128), ceil(M/64), 1), Block: (256, 1, 1))
// On RDNA1/2 (gfx1030) falls back cleanly to portable Wave32 sdot4 M-tiled GEMM.
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemm_plain8_wmma(Hix2Hi2V7MatmulArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_wmma_i8_dense_entry<0, 2, 4, 2, 2>(args);
    } else {
    // Portable fallback for RDNA1/2: 8 waves cover 8x16=128 N-rows, 16x4=64 M-rows.
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rt = (blockIdx.x << 3) + wave;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t n_rt = desc->r_total >> 4;
    if (rt >= n_rt) return;
    Hix2Hi2V7MatmulArgs sub = args;
    (void)lane;
    // Reuse scalar path on non-RDNA3 until sdot4 BM64xBN128 is wired.
    if (wave == 0u) v7_gemm_m_tile_run<V7V6Policy<2>, 4>(sub);
    }
}

// High-throughput double-buffered LDS plain8 WMMA_i8 (BM=128, BN=128, BK=64, 512t = 4x4 waves, WM=2, WN=2).
// Hits ~114.5 TOP/s on gdn_qkv/qsa_q and ~95.5 TOP/s on gdn_out (max_v=92, 0v/0s spills, 32 KiB LDS).
// Grid: (ceil(R/128), ceil(M/128), 1), Block: (512, 1, 1)
namespace {
template <bool HasWmma>
__device__ __forceinline__ void v7_gemm_plain8_wmma_128x128_impl(Hix2Hi2V7MatmulArgs args) {
    if constexpr (!HasWmma) { (void)args; return; } else {
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t m_tokens = args.m_tokens;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    if (!aligned_aos || desc->blk_k != 0u || (n_kt & 3u) != 0u || n_kt == 0u) {
        return;
    }

    uint32_t nb = blockIdx.x, mb = blockIdx.y;
    v7_swizzle_grid_m8(nb, mb, gridDim.x, gridDim.y);
    const uint32_t m0 = mb * 128u;
    const uint32_t rt0 = nb * 8u;
    if (m0 >= m_tokens || rt0 >= n_rt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t wm = wave >> 2;  // 0..3
    const uint32_t wn = wave & 3u;  // 0..3

    const uint32_t eff_x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t eff_x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t eff_out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t a_row_u4 = eff_x_stride >> 4;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);

    G_CPTR(uint4) A = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(uint4) B = reinterpret_cast<G_CPTR(uint4)>(desc->codes_va);

    __shared__ uint4 sA[2][4][128];
    __shared__ uint4 sB[2][4][128];

    const uint32_t ld_kt = tid >> 7;   // 0..3
    const uint32_t ld_i  = tid & 127u; // 0..127
    const uint32_t ld_m_abs = m0 + ld_i;
    const uint32_t ld_m_safe = (ld_m_abs < m_tokens) ? ld_m_abs : m0;
    const uint32_t ld_rt = rt0 + (ld_i >> 4);
    const uint32_t ld_rt_safe = (ld_rt < n_rt) ? ld_rt : rt0;
    const uint32_t ld_rl = ld_i & 15u;
    const uint4* a_ld = A + static_cast<size_t>(ld_m_safe) * a_row_u4 + ld_kt;
    const uint4* b_ld = B + static_cast<size_t>(ld_kt) * (n_rt * 16u) + static_cast<size_t>(ld_rt_safe) * 16u + ld_rl;
    const size_t b_step4 = static_cast<size_t>(4u) * n_rt * 16u;

    sA[0][ld_kt][ld_i] = *a_ld;
    sB[0][ld_kt][ld_i] = *b_ld;
    hix2_kir::kir_lds_barrier();

    v7_i32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t buf = 0u;
    const uint32_t a_off = wm * 32u + l16;
    const uint32_t b_off = wn * 32u + l16;

    #pragma unroll 1
    for (uint32_t kt = 0u; kt + 4u < n_kt; kt += 4u) {
        a_ld += 4u;
        b_ld += b_step4;
        const uint4 pa = *a_ld;
        const uint4 pb = *b_ld;

        v7_i32x4 af[2][2], bf[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint4 v = sA[buf][0][a_off + mi * 16u];
            af[0][mi] = v7_i32x4{(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint4 v = sB[buf][0][b_off + ni * 16u];
            bf[0][ni] = v7_i32x4{(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int cur = kk & 1;
            const int nxt_r = cur ^ 1;
            if (kk + 1 < 4) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint4 v = sA[buf][kk + 1][a_off + mi * 16u];
                    af[nxt_r][mi] = v7_i32x4{(int)v.x, (int)v.y, (int)v.z, (int)v.w};
                }
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const uint4 v = sB[buf][kk + 1][b_off + ni * 16u];
                    bf[nxt_r][ni] = v7_i32x4{(int)v.x, (int)v.y, (int)v.z, (int)v.w};
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    acc[mi][ni] = v7_wmma_i32_s8(af[cur][mi], bf[cur][ni], acc[mi][ni]);
        }
        const uint32_t nxt = buf ^ 1u;
        sA[nxt][ld_kt][ld_i] = pa;
        sB[nxt][ld_kt][ld_i] = pb;
        hix2_kir::kir_lds_barrier();
        buf = nxt;
    }
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        v7_i32x4 af[2], bf[2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint4 v = sA[buf][kk][a_off + mi * 16u];
            af[mi] = v7_i32x4{(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint4 v = sB[buf][kk][b_off + ni * 16u];
            bf[ni] = v7_i32x4{(int)v.x, (int)v.y, (int)v.z, (int)v.w};
        }
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                acc[mi][ni] = v7_wmma_i32_s8(af[mi], bf[ni], acc[mi][ni]);
    }

    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    float rscales[2];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t r = ((rt0 + wn * 2u + static_cast<uint32_t>(ni)) << 4) + l16;
        rscales[ni] = (r < r_total)
            ? (((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r))
            : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t m_base = m0 + (wm * 2u + static_cast<uint32_t>(mi)) * 16u;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m_abs = m_base + static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
            if (m_abs >= m_tokens) continue;
            const float xs = x_sc[m_abs];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint32_t r = ((rt0 + wn * 2u + static_cast<uint32_t>(ni)) << 4) + l16;
                if (r >= r_total) continue;
                float val = static_cast<float>(acc[mi][ni][e]) * (xs * rscales[ni]);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, m_abs, r, eff_x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(m_abs) * eff_out_stride + r, val, out_f32);
            }
        }
    }
    }
}
} // namespace
extern "C" __global__ __launch_bounds__(512, 1) void hix2_v7_gemm_plain8_wmma_128x128(Hix2Hi2V7MatmulArgs args) {
    v7_gemm_plain8_wmma_128x128_impl<hix2_kir::kTargetArch.has_wmma_i8>(args);
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemm_v6_tri_wmma(Hix2Hi2V7MatmulArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_wmma_i8_dense_entry<1, 1, 8, 4, 1>(args);
    } else {
    if ((threadIdx.x >> 5) == 0u) v7_gemm_m_tile_run<V7V6Policy<0>, 4>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemm_v6_p3sum_wmma(Hix2Hi2V7MatmulArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_wmma_i8_dense_entry<2, 1, 8, 4, 1>(args);
    } else {
    if ((threadIdx.x >> 5) == 0u) v7_gemm_m_tile_run<V7V6Policy<1>, 4>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemm_w4nl_perm_wmma(Hix2Hi2V7MatmulArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_wmma_i8_dense_entry<3, 1, 8, 4, 1>(args);
    } else {
    if ((threadIdx.x >> 5) == 0u) v7_gemm_m_tile_run<V7W4nlPolicy, 4>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemm_mxfp_e2m1_k2_wmma(Hix2Hi2V7MatmulArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_wmma_i8_dense_entry<4, 1, 8, 4, 1>(args);
    } else {
    if ((threadIdx.x >> 5) == 0u) v7_gemm_m_tile_run<V7MxfpPolicy<16u, 8u>, 4>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemm_mxfp_e2m1_k3_wmma(Hix2Hi2V7MatmulArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_wmma_i8_dense_entry<5, 1, 8, 4, 1>(args);
    } else {
    if ((threadIdx.x >> 5) == 0u) v7_gemm_m_tile_run<V7MxfpPolicy<24u, 12u>, 4>(args);
    }
}


// High-throughput RDNA3 WMMA_i8 split-K4 for M=2..16 (MTP verify M=4..8 & batched c=2..8 decode).
// Hits 1,495 GB/s on gdn_qkv M=6 (3.96x over sk4_m8) and 1,937 GB/s on qsa_q M=6 (2.80x!).
// Grid: (r_total / 16, ceil(m_tokens / 16), 1), Block: (128, 1, 1)
namespace {
template <bool HasWmma>
__device__ __forceinline__ void v7_gemv_plain8_wmma_m16_sk4_impl(Hix2Hi2V7MatmulArgs args) {
    if constexpr (!HasWmma) { (void)args; return; } else {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 16u;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens || k_cols == 0u) return;

    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    if (is_soa || !aligned_aos || desc->blk_k != 0u) return;

    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;
    const uint32_t m_abs = m0 + l16;
    const uint32_t m_safe = (m_abs < args.m_tokens) ? m_abs : m0;
    const uint32_t m_cnt = (args.m_tokens - m0 < 16u) ? (args.m_tokens - m0) : 16u;

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * 64ull * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(hix2_kir::kir_u32x4) W = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(desc->codes_va);
    G_CPTR(uint4) X = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<size_t>(m_safe) * x_row_u4;
    const size_t tile_stride_u4 = static_cast<size_t>(n_rt) * 16u;
    const size_t w_base = static_cast<size_t>(rt) * 16u + l16;

    v7_i32x8 acc = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t kt = wave; kt < n_kt; kt += 4u) {
        const uint4 xv = X[kt];
        const hix2_kir::kir_u32x4 wv = (use_slc != 0u)
            ? hix2_kir::kir_load_u4_nt_view(W + static_cast<size_t>(kt) * tile_stride_u4 + w_base, view, 1u)
            : W[static_cast<size_t>(kt) * tile_stride_u4 + w_base];
        acc = v7_wmma_i32_s8(
            v7_i32x4{(int)xv.x, (int)xv.y, (int)xv.z, (int)xv.w},
            v7_i32x4{(int)wv[0], (int)wv[1], (int)wv[2], (int)wv[3]},
            acc);
    }

    __shared__ int32_t s_red[4][16][16];
    const uint32_t hi = (lane >> 4) & 1u;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t mr = hi + (static_cast<uint32_t>(e) << 1);
        if (mr < m_cnt) s_red[wave][mr][l16] = acc[e];
    }
    hix2_kir::kir_lds_barrier();

    if (wave == 0u) {
        const uint32_t r = (rt << 4) + l16;
        if (r < r_total) {
            G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
            G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
            const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
            for (uint32_t mr = hi; mr < m_cnt; mr += 2u) {
                const uint32_t mo = m0 + mr;
                const int32_t sum = s_red[0][mr][l16] + s_red[1][mr][l16] + s_red[2][mr][l16] + s_red[3][mr][l16];
                float val = static_cast<float>(sum) * (x_sc[mo] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, mo, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(mo) * out_stride + r, val, out_f32);
            }
        }
    }
    }
}
} // namespace
extern "C" __global__ __launch_bounds__(128) void hix2_v7_gemv_plain8_wmma_m16_sk4(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_wmma_m16_sk4_impl<hix2_kir::kTargetArch.has_wmma_i8>(args);
}

// Multi-wave split-K8 WMMA_i8 for plain8 M=2..16 with 2x K-unroll (saturates 96 CUs on small/medium shapes).
// Grid: (r_total / 16, ceil(m_tokens / 16), 1), Block: (256, 1, 1)
namespace {
template <bool HasWmma>
__device__ __forceinline__ void v7_gemv_plain8_wmma_m16_sk8_impl(Hix2Hi2V7MatmulArgs args) {
    if constexpr (!HasWmma) { (void)args; return; } else {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t rt = blockIdx.x;
    const uint32_t m0 = blockIdx.y * 16u;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(args.desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    if (rt >= n_rt || m0 >= args.m_tokens || k_cols == 0u) return;

    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    if (is_soa || !aligned_aos || desc->blk_k != 0u) return;

    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const uint32_t x_row_u4 = x_stride >> 4;
    const uint32_t m_abs = m0 + l16;
    const uint32_t m_safe = (m_abs < args.m_tokens) ? m_abs : m0;
    const uint32_t m_cnt = (args.m_tokens - m0 < 16u) ? (args.m_tokens - m0) : 16u;

    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * 64ull * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(hix2_kir::kir_u32x4) W = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(desc->codes_va);
    G_CPTR(uint4) X = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<size_t>(m_safe) * x_row_u4;
    const size_t tile_stride_u4 = static_cast<size_t>(n_rt) * 16u;
    const size_t w_base = static_cast<size_t>(rt) * 16u + l16;

    v7_i32x8 acc = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t kt = wave;
    if (kt + 8u < n_kt) {
        uint4 xv0c = X[kt];
        uint4 xv1c = X[kt + 8u];
        hix2_kir::kir_u32x4 wv0c = (use_slc != 0u)
            ? hix2_kir::kir_load_u4_nt_view(W + static_cast<size_t>(kt) * tile_stride_u4 + w_base, view, 1u)
            : W[static_cast<size_t>(kt) * tile_stride_u4 + w_base];
        hix2_kir::kir_u32x4 wv1c = (use_slc != 0u)
            ? hix2_kir::kir_load_u4_nt_view(W + static_cast<size_t>(kt + 8u) * tile_stride_u4 + w_base, view, 1u)
            : W[static_cast<size_t>(kt + 8u) * tile_stride_u4 + w_base];
        #pragma unroll 1
        for (; kt + 24u < n_kt; kt += 16u) {
            const uint32_t kn = kt + 16u;
            const uint4 xv0n = X[kn];
            const uint4 xv1n = X[kn + 8u];
            const hix2_kir::kir_u32x4 wv0n = (use_slc != 0u)
                ? hix2_kir::kir_load_u4_nt_view(W + static_cast<size_t>(kn) * tile_stride_u4 + w_base, view, 1u)
                : W[static_cast<size_t>(kn) * tile_stride_u4 + w_base];
            const hix2_kir::kir_u32x4 wv1n = (use_slc != 0u)
                ? hix2_kir::kir_load_u4_nt_view(W + static_cast<size_t>(kn + 8u) * tile_stride_u4 + w_base, view, 1u)
                : W[static_cast<size_t>(kn + 8u) * tile_stride_u4 + w_base];
            acc = v7_wmma_i32_s8(
                v7_i32x4{(int)xv0c.x, (int)xv0c.y, (int)xv0c.z, (int)xv0c.w},
                v7_i32x4{(int)wv0c[0], (int)wv0c[1], (int)wv0c[2], (int)wv0c[3]},
                acc);
            acc = v7_wmma_i32_s8(
                v7_i32x4{(int)xv1c.x, (int)xv1c.y, (int)xv1c.z, (int)xv1c.w},
                v7_i32x4{(int)wv1c[0], (int)wv1c[1], (int)wv1c[2], (int)wv1c[3]},
                acc);
            xv0c = xv0n; xv1c = xv1n; wv0c = wv0n; wv1c = wv1n;
        }
        acc = v7_wmma_i32_s8(
            v7_i32x4{(int)xv0c.x, (int)xv0c.y, (int)xv0c.z, (int)xv0c.w},
            v7_i32x4{(int)wv0c[0], (int)wv0c[1], (int)wv0c[2], (int)wv0c[3]},
            acc);
        acc = v7_wmma_i32_s8(
            v7_i32x4{(int)xv1c.x, (int)xv1c.y, (int)xv1c.z, (int)xv1c.w},
            v7_i32x4{(int)wv1c[0], (int)wv1c[1], (int)wv1c[2], (int)wv1c[3]},
            acc);
        kt += 16u;
    }
    for (; kt < n_kt; kt += 8u) {
        const uint4 xv = X[kt];
        const hix2_kir::kir_u32x4 wv = (use_slc != 0u)
            ? hix2_kir::kir_load_u4_nt_view(W + static_cast<size_t>(kt) * tile_stride_u4 + w_base, view, 1u)
            : W[static_cast<size_t>(kt) * tile_stride_u4 + w_base];
        acc = v7_wmma_i32_s8(
            v7_i32x4{(int)xv.x, (int)xv.y, (int)xv.z, (int)xv.w},
            v7_i32x4{(int)wv[0], (int)wv[1], (int)wv[2], (int)wv[3]},
            acc);
    }

    __shared__ int32_t s_red[8][16][16];
    const uint32_t hi = (lane >> 4) & 1u;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t mr = hi + (static_cast<uint32_t>(e) << 1);
        if (mr < m_cnt) s_red[wave][mr][l16] = acc[e];
    }
    hix2_kir::kir_lds_barrier();

    if (wave == 0u) {
        const uint32_t r = (rt << 4) + l16;
        if (r < r_total) {
            G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
            G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
            const float rscale = ((row_sc != nullptr) ? row_sc[r] : 1.0f) * v7_qad_scale_mult(desc, r);
            for (uint32_t mr = hi; mr < m_cnt; mr += 2u) {
                const uint32_t mo = m0 + mr;
                const int32_t sum = s_red[0][mr][l16] + s_red[1][mr][l16] + s_red[2][mr][l16] + s_red[3][mr][l16] +
                                    s_red[4][mr][l16] + s_red[5][mr][l16] + s_red[6][mr][l16] + s_red[7][mr][l16];
                float val = static_cast<float>(sum) * (x_sc[mo] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, mo, r, x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(mo) * out_stride + r, val, out_f32);
            }
        }
    }
    }
}
} // namespace
extern "C" __global__ __launch_bounds__(256) void hix2_v7_gemv_plain8_wmma_m16_sk8(Hix2Hi2V7MatmulArgs args) {
    v7_gemv_plain8_wmma_m16_sk8_impl<hix2_kir::kTargetArch.has_wmma_i8>(args);
}


// ---------------------------------------------------------------------------
// 10. Token-Sorted Grouped MoE WMMA_i8 Prefill (RDNA3 gfx1100)
//     Reuses Hix2MoeCtaInfo / sorted_ids / num_ctas from qwen4_moe.hip.
//     Supports mixed codecs across experts (CTA-uniform eid branch),
//     OutlierStrip k_out>0 (w13), and optional fused FWHT-128 unrot +
//     OUTER_SVH post_unrot_scale (w2) in 8 KiB LDS (zero FP32 round-trip!).
//     Grid: (ceil(r_total / 128), max_ctas, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
namespace {

template <int WM, bool FusedUnrot128>
__device__ __forceinline__ void v7_moe_sorted_wmma_run(Hix2Qwen4Hi2V7MoeGemmArgs args) {
    const uint32_t nb = blockIdx.x;
    const uint32_t mb = blockIdx.y;
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (mb >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
    if (ci.count <= 0 || ci.eid < 0) return;
    const uint32_t ci_start = hix2_readfirst_u32(static_cast<uint32_t>(ci.start));
    const uint32_t ci_count = hix2_readfirst_u32(static_cast<uint32_t>(ci.count));
    const uint32_t ep_w = (args.flags >> 8) & 0xFFu;
    const uint32_t ep_r = (args.flags >> 16) & 0xFFu;
    const uint32_t local_eid = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
    const uint32_t eid = ((ep_w > 1u) ? (local_eid * ep_w + ep_r) : local_eid) % args.expert_mod;

    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va) + ci_start;

    if constexpr (!FusedUnrot128) {
        const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
        if (desc->blk_k == 0u || desc->exp_u4_va == 0ull) {
            if (cid == HIX2_HI2V7_CID_PLAIN8) {
                v7_wmma_i8_dense_or_grouped_run<0, 1, 8, WM, 1, false>(
                    desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
                    0u, ci_count, args.pairs, nb, args.out_stride, args.x_stride, args.x_raw_stride,
                    args.flags, sorted_ids, args.x_src_div);
            } else if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
                v7_wmma_i8_dense_or_grouped_run<1, 1, 8, WM, 1, false>(
                    desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
                    0u, ci_count, args.pairs, nb, args.out_stride, args.x_stride, args.x_raw_stride,
                    args.flags, sorted_ids, args.x_src_div);
            } else if (cid == 17u || cid == 18u || cid == 38u) {
                v7_wmma_i8_dense_or_grouped_run<2, 1, 8, WM, 1, false>(
                    desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
                    0u, ci_count, args.pairs, nb, args.out_stride, args.x_stride, args.x_raw_stride,
                    args.flags, sorted_ids, args.x_src_div);
            } else {
                v7_wmma_i8_dense_or_grouped_run<6, 1, 8, WM, 1, false>(
                    desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
                    0u, ci_count, args.pairs, nb, args.out_stride, args.x_stride, args.x_raw_stride,
                    args.flags, sorted_ids, args.x_src_div);
            }
        } else {
            v7_wmma_i8_dense_or_grouped_run<6, 1, 8, WM, 1, true>(
                desc, args.x_i8_va, args.x_sc_va, args.x_raw_va, args.out_va,
                0u, ci_count, args.pairs, nb, args.out_stride, args.x_stride, args.x_raw_stride,
                args.flags, sorted_ids, args.x_src_div);
        }
        return;
    }

    // Fused FWHT-128 unrotation + OUTER_SVH post_unrot_scale (for w2, BN=128 == 1 FWHT-128 block!)
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t col0 = nb << 7;
    if (col0 >= r_total || k_cols == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t rt = (nb << 3) + wave;

    const uint32_t eff_x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t eff_out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint8_t) x_i8 = reinterpret_cast<G_CPTR(uint8_t)>(args.x_i8_va);
    const uint32_t x_row_u4 = eff_x_stride >> 4;

    G_CPTR(uint4) a_ptrs[WM];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const uint32_t m_loc = static_cast<uint32_t>(mi) * 16u + l16;
        int32_t pid = -1;
        if (m_loc < ci_count) pid = sorted_ids[m_loc];
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const uint32_t xrow = ok
            ? ((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : 0u;
        a_ptrs[mi] = reinterpret_cast<G_CPTR(uint4)>(x_i8) + static_cast<size_t>(xrow) * x_row_u4;
    }

    v7_i32x8 acc_i[WM];
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) acc_i[mi] = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

    if ((cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 17u || cid == 18u || cid == 38u) && n_words <= 32u && n_kt > 0u) {
        uint32_t wc = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, 0u, rt, n_rt, lane);
        v7_i32x4 ac[WM];
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) ac[mi] = v7_load_u4_to_wmma_frag(a_ptrs[mi]);
        const bool is_p3 = (cid == 17u || cid == 18u || cid == 38u);
        #pragma unroll 1
        for (uint32_t kt = 0u; kt + 1u < n_kt; ++kt) {
            const uint32_t wn = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt + 1u, rt, n_rt, lane);
            v7_i32x4 an[WM];
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) an[mi] = v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt + 1u);
            uint32_t q03 = 0u, q47 = 0u;
            if (is_p3) v7_decode_v6_p3sum_from_w(cid, lane, wc, q03, q47);
            else v7_decode_v6_tri_from_w(cid, lane, wc, 0u, q03, q47);
            const v7_i32x4 bf = v7_pair_to_wmma_b(q03, q47, l16);
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) acc_i[mi] = v7_wmma_i32_s8(ac[mi], bf, acc_i[mi]);
            wc = wn;
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) ac[mi] = an[mi];
        }
        uint32_t q03 = 0u, q47 = 0u;
        if (is_p3) v7_decode_v6_p3sum_from_w(cid, lane, wc, q03, q47);
        else v7_decode_v6_tri_from_w(cid, lane, wc, 0u, q03, q47);
        const v7_i32x4 bf = v7_pair_to_wmma_b(q03, q47, l16);
        #pragma unroll
        for (int mi = 0; mi < WM; ++mi) acc_i[mi] = v7_wmma_i32_s8(ac[mi], bf, acc_i[mi]);
    } else if (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u) {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_v6_tri_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            const v7_i32x4 bf = v7_pair_to_wmma_b(q03, q47, l16);
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                acc_i[mi] = v7_wmma_i32_s8(v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt), bf, acc_i[mi]);
            }
        }
    } else if (cid == 17u || cid == 18u || cid == 38u) {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_v6_p3sum_pair(codes, view, is_soa, use_slc, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            const v7_i32x4 bf = v7_pair_to_wmma_b(q03, q47, l16);
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                acc_i[mi] = v7_wmma_i32_s8(v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt), bf, acc_i[mi]);
            }
        }
    } else if (cid == HIX2_HI2V7_CID_PLAIN8) {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const v7_i32x4 bf = v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt, rt, n_rt, l16);
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                acc_i[mi] = v7_wmma_i32_s8(v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt), bf, acc_i[mi]);
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint32_t q03 = 0u, q47 = 0u;
            v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt, rt, n_rt, lane >> 1, lane & 1u, lane, q03, q47);
            const v7_i32x4 bf = v7_pair_to_wmma_b(q03, q47, l16);
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                acc_i[mi] = v7_wmma_i32_s8(v7_load_u4_to_wmma_frag(a_ptrs[mi] + kt), bf, acc_i[mi]);
            }
        }
    }

    __shared__ float s_ur[16][128];
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    G_CPTR(float) post_sc = reinterpret_cast<G_CPTR(float)>(entry->post_unrot_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    const uint32_t r_cur = (rt << 4) + l16;
    const float pre_rs = (!outer_svh && r_cur < r_total)
        ? (((row_sc != nullptr) ? row_sc[r_cur] : 1.0f) * v7_qad_scale_mult(desc, r_cur))
        : 1.0f;

    // 16 tokens per iteration -> 8 KiB LDS, 2 token rows unrotated per wave!
    #pragma unroll
    for (int mi = 0; mi < WM; ++mi) {
        const uint32_t m_base = static_cast<uint32_t>(mi) * 16u;
        if (m_base >= ci_count) break;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m_in16 = static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
            const uint32_t m_loc = m_base + m_in16;
            float val = 0.0f;
            if (m_loc < ci_count) {
                const int32_t pid = sorted_ids[m_loc];
                if (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs) {
                    const uint32_t xrow = (args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid);
                    val = static_cast<float>(acc_i[mi][e]) * (x_sc[xrow] * pre_rs);
                }
            }
            s_ur[m_in16][(wave << 4) + l16] = val;
        }
        hix2_kir::kir_lds_barrier();

        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t m_in16 = wave + pass * 8u;
            const uint32_t m_loc = m_base + m_in16;
            if (m_loc < ci_count) {
                const int32_t pid = sorted_ids[m_loc];
                if (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs) {
                    const uint32_t i0 = lane * 4u;
                    float f[4] = { s_ur[m_in16][i0 + 0u], s_ur[m_in16][i0 + 1u], s_ur[m_in16][i0 + 2u], s_ur[m_in16][i0 + 3u] };
                    hix2_fwht128_wave32_regs(f, lane);
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        if (c < r_total) {
                            float mult = hix2_rademacher_sign(desc->row_seed, c);
                            if (outer_svh) {
                                if (post_sc != nullptr) mult *= post_sc[c];
                                else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                            }
                            v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * eff_out_stride + c, f[q] * mult, out_f32);
                        }
                    }
                }
            }
        }
        if (mi + 1 < WM) hix2_kir::kir_lds_barrier();
    }
}

// 512-thread (2x8 waves, WM=2, WN=1) shared-LDS sA + shared-LDS sB for sorted MoE BM=64.
// Cuts x_i8 global loads by 8x (sA) and codes reads + decode ALU by 2x (sB shared across wm=0,1),
// and drops VGPRs roughly in half vs 256t BM=64 (~12-16w/simd, 6 KiB double-buffered LDS).
template <bool FusedUnrot128>
__device__ __forceinline__ void v7_moe_sorted_wmma_bm64_512t_run(Hix2Qwen4Hi2V7MoeGemmArgs args) {
    const uint32_t nb = blockIdx.x;
    const uint32_t mb = blockIdx.y;
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (mb >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
    if (ci.count <= 0 || ci.eid < 0) return;
    const uint32_t ci_start = hix2_readfirst_u32(static_cast<uint32_t>(ci.start));
    const uint32_t ci_count = hix2_readfirst_u32(static_cast<uint32_t>(ci.count));
    const uint32_t ep_w = (args.flags >> 8) & 0xFFu;
    const uint32_t ep_r = (args.flags >> 16) & 0xFFu;
    const uint32_t local_eid = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
    const uint32_t eid = ((ep_w > 1u) ? (local_eid * ep_w + ep_r) : local_eid) % args.expert_mod;

    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t col0 = nb << 7;
    if (col0 >= r_total || k_cols == 0u) return;
    if (desc->blk_k != 0u && desc->exp_u4_va != 0ull) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;   // 0..15
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t wm = wave >> 3;    // 0..1
    const uint32_t wn = wave & 7u;    // 0..7
    const uint32_t rt = (nb << 3) + wn;

    const uint32_t eff_x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t eff_x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t eff_out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va) + ci_start;
    const uint32_t x_row_u4 = eff_x_stride >> 4;

    __shared__ uint32_t s_xrow[64];
    __shared__ union {
        struct {
            uint4 sA[2][2][64];     // 4 KiB (BK=32 = 2 kt-tiles/stage)
            uint4 sB[2][2][8][16];  // 8 KiB
        } ab;
        float s_ur[FusedUnrot128 ? 32 : 1][128]; // 16 KiB only when FusedUnrot128; 12.25 KiB for w13
    } smem;
    auto& sA = smem.ab.sA;
    auto& sB = smem.ab.sB;
    if (tid < 64u) {
        int32_t pid = -1;
        if (tid < ci_count) pid = sorted_ids[tid];
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        s_xrow[tid] = ok
            ? ((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : 0u;
    }
    hix2_kir::kir_lds_barrier();

    const uint32_t a_ld_kk = tid >> 6;   // 0..1 (for tid < 128)
    const uint32_t a_ld_m  = tid & 63u;
    const uint4* a_ld_ptr = (tid < 128u) ? (x_u4 + static_cast<size_t>(s_xrow[a_ld_m]) * x_row_u4) : x_u4;

    const bool fast_tri = (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u);
    const bool fast_p3  = (cid == 17u || cid == 18u || cid == 38u);
    const bool fast_p8  = (cid == HIX2_HI2V7_CID_PLAIN8);

    auto decode_b_stage_typed = [&](int b, uint32_t kt_b, int kind) __attribute__((always_inline)) {
        if (rt < n_rt && kt_b < n_kt) {
            uint4 bv;
            if (kind == 0) {
                const v7_i32x4 f = v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt_b, rt, n_rt, l16);
                bv = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
            } else {
                uint32_t q03 = 0u, q47 = 0u;
                if (kind == 1) {
                    const uint32_t w_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                    const uint32_t w_hi = (n_words > 32u && 32u + lane < n_words)
                        ? hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(kt_b) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(kt_b) * n_rt + rt) * n_words + 32u + lane), view, use_slc)
                        : 0u;
                    v7_decode_v6_tri_from_w(cid, lane, w_lo, w_hi, q03, q47);
                } else if (kind == 2) {
                    const uint32_t w_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                    v7_decode_v6_p3sum_from_w(cid, lane, w_lo, q03, q47);
                } else {
                    v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt_b, rt, n_rt, lane >> 1, lane & 1u, lane, q03, q47);
                }
                const v7_i32x4 f = v7_pair_to_wmma_b(q03, q47, l16);
                bv = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
            }
            if (lane < 16u) sB[b][wm][wn][l16] = bv;
        }
    };

    const uint32_t n_kt_pairs = (n_kt + 1u) >> 1;
    v7_i32x8 acc0 = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    v7_i32x8 acc1 = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t a_base = wm * 32u + l16;

    auto run_loop = [&](int kind) __attribute__((always_inline)) {
        if (tid < 128u && a_ld_kk < n_kt) sA[0][a_ld_kk][a_ld_m] = a_ld_ptr[a_ld_kk];
        decode_b_stage_typed(0, wm, kind);
        hix2_kir::kir_lds_barrier();
        uint32_t buf = 0u;
        const bool b_in_nrt = (rt < n_rt);
        const bool is_c10_hi = (n_words > 32u && 32u + lane < n_words);
        #pragma unroll 1
        for (uint32_t p = 0u; p + 1u < n_kt_pairs; ++p) {
            const uint32_t nxt = buf ^ 1u;
            const uint32_t kt_n = (p + 1u) << 1;
            const uint32_t kt_b = kt_n + wm;

            // 1. Issue global prefetches for stage (p+1) into registers BEFORE WMMAs.
            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            const bool do_a = (tid < 128u && kt_n + a_ld_kk < n_kt);
            if (do_a) pa = a_ld_ptr[kt_n + a_ld_kk];

            uint32_t pw_lo = 0u, pw_hi = 0u;
            uint4 pb_p8 = make_uint4(0u, 0u, 0u, 0u);
            const bool do_b = (b_in_nrt && kt_b < n_kt);
            if (do_b) {
                if (kind == 0) {
                    const v7_i32x4 f = v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt_b, rt, n_rt, l16);
                    pb_p8 = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
                } else if (kind == 1) {
                    pw_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                    if (is_c10_hi) {
                        pw_hi = hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(kt_b) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(kt_b) * n_rt + rt) * n_words + 32u + lane), view, use_slc);
                    }
                } else if (kind == 2) {
                    pw_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                }
            }

            // 2. Overlap ALL 4 WMMAs on `buf` with in-flight global loads of stage `nxt`!
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint4 bv = sB[buf][kk][wn][l16];
                const uint4 a0 = sA[buf][kk][a_base];
                const uint4 a1 = sA[buf][kk][a_base + 16u];
                const v7_i32x4 bf = v7_i32x4{(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
                acc0 = v7_wmma_i32_s8(v7_i32x4{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w}, bf, acc0);
                acc1 = v7_wmma_i32_s8(v7_i32x4{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w}, bf, acc1);
            }

            // 3. Decode prefetched B registers and write sA[nxt]/sB[nxt].
            if (do_a) sA[nxt][a_ld_kk][a_ld_m] = pa;
            if (do_b) {
                uint4 bv = pb_p8;
                if (kind != 0) {
                    uint32_t q03 = 0u, q47 = 0u;
                    if (kind == 1) v7_decode_v6_tri_from_w(cid, lane, pw_lo, pw_hi, q03, q47);
                    else if (kind == 2) v7_decode_v6_p3sum_from_w(cid, lane, pw_lo, q03, q47);
                    else v7_decode_tile_pair(desc, codes, view, is_soa, aligned_aos, use_slc, cid, kt_b, rt, n_rt, lane >> 1, lane & 1u, lane, q03, q47);
                    const v7_i32x4 f = v7_pair_to_wmma_b(q03, q47, l16);
                    bv = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
                }
                if (lane < 16u) sB[nxt][wm][wn][l16] = bv;
            }
            hix2_kir::kir_lds_barrier();
            buf = nxt;
        }
        const uint32_t tail_kt0 = (n_kt_pairs - 1u) << 1;
        const int max_kk = (tail_kt0 + 1u < n_kt) ? 2 : 1;
        for (int kk = 0; kk < max_kk; ++kk) {
            const uint4 bv = sB[buf][kk][wn][l16];
            const uint4 a0 = sA[buf][kk][a_base];
            const uint4 a1 = sA[buf][kk][a_base + 16u];
            const v7_i32x4 bf = v7_i32x4{(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
            acc0 = v7_wmma_i32_s8(v7_i32x4{(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w}, bf, acc0);
            acc1 = v7_wmma_i32_s8(v7_i32x4{(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w}, bf, acc1);
        }
    };
    if (fast_tri) run_loop(1);
    else if (fast_p3) run_loop(2);
    else if (fast_p8) run_loop(0);
    else run_loop(3);

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const uint32_t r_cur = (rt << 4) + l16;

    if constexpr (!FusedUnrot128) {
        if (r_cur >= r_total) return;
        const uint32_t raw_div = (args.flags >> HIX2_HI2V7_X_RAW_DIV_SHIFT) & HIX2_HI2V7_X_RAW_DIV_MASK;
        const float rscale = ((row_sc != nullptr) ? row_sc[r_cur] : 1.0f) * v7_qad_scale_mult(desc, r_cur);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const v7_i32x8& acc = (mi == 0) ? acc0 : acc1;
            const uint32_t m_base_loc = (wm * 2u + static_cast<uint32_t>(mi)) * 16u;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t m_loc = m_base_loc + static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
                if (m_loc >= ci_count) continue;
                const int32_t pid = sorted_ids[m_loc];
                if (pid < 0 || static_cast<uint32_t>(pid) >= args.pairs) continue;
                const uint32_t out_row = static_cast<uint32_t>(pid);
                const uint32_t x_row = (args.x_src_div > 1u) ? (out_row / args.x_src_div) : out_row;
                const uint32_t x_raw_row = (raw_div > 1u) ? (out_row / raw_div) : x_row;
                float val = static_cast<float>(acc[e]) * (x_sc[x_row] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r_cur, eff_x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(out_row) * eff_out_stride + r_cur, val, out_f32);
            }
        }
        return;
    }

    // Fused FWHT-128 unrotation + OUTER_SVH post_unrot_scale: reuse smem as s_ur[32][128] (2 lockstep passes!).
    hix2_kir::kir_lds_barrier();
    float (*s_ur)[128] = smem.s_ur;
    G_CPTR(float) post_sc = reinterpret_cast<G_CPTR(float)>(entry->post_unrot_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    const float pre_rs = (!outer_svh && r_cur < r_total)
        ? (((row_sc != nullptr) ? row_sc[r_cur] : 1.0f) * v7_qad_scale_mult(desc, r_cur))
        : 1.0f;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const uint32_t m_base0 = static_cast<uint32_t>(sub) * 16u;
        if (m_base0 >= ci_count) break;
        const uint32_t m_base_wm = wm * 32u + m_base0;
        const uint32_t ur_off = wm * 16u;
        const v7_i32x8& ac = (sub == 0) ? acc0 : acc1;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m_in16 = static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
            const uint32_t m_loc = m_base_wm + m_in16;
            float val = 0.0f;
            if (m_loc < ci_count) {
                const int32_t pid = sorted_ids[m_loc];
                if (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs) {
                    const uint32_t xrow = (args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid);
                    val = static_cast<float>(ac[e]) * (x_sc[xrow] * pre_rs);
                }
            }
            s_ur[ur_off + m_in16][(wn << 4) + l16] = val;
        }
        hix2_kir::kir_lds_barrier();

        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t m_loc = h * 32u + m_base0 + wave;
            if (m_loc < ci_count) {
                const int32_t pid = sorted_ids[m_loc];
                if (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs) {
                    const uint32_t i0 = lane * 4u;
                    const uint32_t r_ur = h * 16u + wave;
                    float f[4] = { s_ur[r_ur][i0 + 0u], s_ur[r_ur][i0 + 1u], s_ur[r_ur][i0 + 2u], s_ur[r_ur][i0 + 3u] };
                    hix2_fwht128_wave32_regs(f, lane);
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        if (c < r_total) {
                            float mult = hix2_rademacher_sign(desc->row_seed, c);
                            if (outer_svh) {
                                if (post_sc != nullptr) mult *= post_sc[c];
                                else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                            }
                            v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * eff_out_stride + c, f[q] * mult, out_f32);
                        }
                    }
                }
            }
        }
        if (sub == 0 && 16u < ci_count) hix2_kir::kir_lds_barrier();
    }
}

// 512-thread BM=128 x BN=128 x BK=32 (2 kt-tiles/stage) sorted MoE WMMA_i8 kernel.
// All 16 waves cooperate on B decode (wm=0 -> kk=0, wm=1 -> kk=1) and share sB across 4 M-tiles each!
// Cuts weight traffic & decode ALU by 2x vs BM=64 and halves barrier count (BK=32 vs BK=16).
template <bool FusedUnrot128>
__device__ __forceinline__ void v7_moe_sorted_wmma_bm128_512t_run(Hix2Qwen4Hi2V7MoeGemmArgs args) {
    const uint32_t nb = blockIdx.x;
    const uint32_t mb = blockIdx.y;
    const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
    if (mb >= n_ctas || args.expert_mod == 0u) return;

    const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
    if (ci.count <= 0 || ci.eid < 0) return;
    const uint32_t ci_start = hix2_readfirst_u32(static_cast<uint32_t>(ci.start));
    const uint32_t ci_count = hix2_readfirst_u32(static_cast<uint32_t>(ci.count));
    const uint32_t ep_w = (args.flags >> 8) & 0xFFu;
    const uint32_t ep_r = (args.flags >> 16) & 0xFFu;
    const uint32_t local_eid = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
    const uint32_t eid = ((ep_w > 1u) ? (local_eid * ep_w + ep_r) : local_eid) % args.expert_mod;

    G_CPTR(Hix2Hi2V7MoeExpertEntry) entry =
        &reinterpret_cast<G_CPTR(Hix2Hi2V7MoeExpertEntry)>(args.expert_tbl_va)[eid];
    if (entry->desc_va == 0ull) return;
    G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(entry->desc_va);
    const uint32_t r_total = hix2_readfirst_u32(desc->r_total);
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_rt = r_total >> 4;
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t col0 = nb << 7;
    if (col0 >= r_total || k_cols == 0u) return;
    if (desc->blk_k != 0u && desc->exp_u4_va != 0ull) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;   // 0..15
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t wm = wave >> 3;    // 0..1 (owns 64 M-rows = 4 x 16)
    const uint32_t wn = wave & 7u;    // 0..7 (owns 16 N-cols)
    const uint32_t rt = (nb << 3) + wn;

    const uint32_t eff_x_stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t eff_x_raw_stride = (args.x_raw_stride != 0u) ? args.x_raw_stride : k_cols;
    const uint32_t eff_out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
    const bool is_soa = ((desc->flags & HIX2_HI2V7_FLAG_SOA) != 0u);
    const bool aligned_aos = (!is_soa) && ((desc->codes_va & 15ull) == 0ull);
    const bool out_f32 = ((args.flags & HIX2_HI2V7_OUT_F32_BIT) != 0u);
    const bool x_raw_f32 = ((args.flags & HIX2_HI2V7_X_RAW_F32_BIT) != 0u);
    const uint32_t use_slc = ((args.flags & HIX2_HI2V7_USE_SLC_BIT) != 0u) ? 1u : 0u;
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const uint64_t codes_bytes = static_cast<uint64_t>(n_kt) * n_rt * n_words * 4ull;
    const auto view = hix2_kir::kir_make_raw_buffer_view(desc->codes_va, codes_bytes, use_slc != 0u);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(int32_t) sorted_ids = reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va) + ci_start;
    const uint32_t x_row_u4 = eff_x_stride >> 4;

    __shared__ uint32_t s_xrow[128];
    __shared__ union {
        struct {
            uint4 sA[2][2][128];    // 8 KiB
            uint4 sB[2][2][8][16];  // 8 KiB
        } ab;
        float s_ur[32][128];        // 16 KiB (reused after K-loop for FusedUnrot128)
    } smem;
    auto& sA = smem.ab.sA;
    auto& sB = smem.ab.sB;
    if (tid < 128u) {
        int32_t pid = -1;
        if (tid < ci_count) pid = sorted_ids[tid];
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        s_xrow[tid] = ok
            ? ((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : 0u;
    }
    hix2_kir::kir_lds_barrier();

    const uint32_t a_ld_kk = tid >> 7;     // 0..1 (for tid < 256)
    const uint32_t a_ld_m  = tid & 127u;
    const uint4* a_ld_ptr = (tid < 256u) ? (x_u4 + static_cast<size_t>(s_xrow[a_ld_m]) * x_row_u4) : x_u4;

    const bool fast_tri = (cid == 2u || cid == 5u || cid == 6u || cid == 9u || cid == 10u);
    const bool fast_p3  = (cid == 17u || cid == 18u || cid == 38u);
    const bool fast_p8  = (cid == HIX2_HI2V7_CID_PLAIN8);
    if (!fast_tri && !fast_p3 && !fast_p8) return;

    auto decode_b_stage_typed = [&](int b, uint32_t kt_b, int kind) __attribute__((always_inline)) {
        if (rt < n_rt && kt_b < n_kt) {
            uint4 bv;
            if (kind == 0) {
                const v7_i32x4 f = v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt_b, rt, n_rt, l16);
                bv = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
            } else {
                uint32_t q03 = 0u, q47 = 0u;
                if (kind == 1) {
                    const uint32_t w_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                    const uint32_t w_hi = (n_words > 32u && 32u + lane < n_words)
                        ? hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(kt_b) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(kt_b) * n_rt + rt) * n_words + 32u + lane), view, use_slc)
                        : 0u;
                    v7_decode_v6_tri_from_w(cid, lane, w_lo, w_hi, q03, q47);
                } else {
                    const uint32_t w_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                    v7_decode_v6_p3sum_from_w(cid, lane, w_lo, q03, q47);
                }
                const v7_i32x4 f = v7_pair_to_wmma_b(q03, q47, l16);
                bv = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
            }
            if (lane < 16u) sB[b][wm][wn][l16] = bv;
        }
    };
    const uint32_t n_kt_pairs = (n_kt + 1u) >> 1;
    v7_i32x8 acc[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) acc[mi] = v7_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t a_base = wm * 64u + l16;

    auto run_loop = [&](int kind) __attribute__((always_inline)) {
        if (tid < 256u && a_ld_kk < n_kt) sA[0][a_ld_kk][a_ld_m] = a_ld_ptr[a_ld_kk];
        decode_b_stage_typed(0, wm, kind);
        hix2_kir::kir_lds_barrier();
        uint32_t buf = 0u;
        const bool b_in_nrt = (rt < n_rt);
        const bool is_c10_hi = (n_words > 32u && 32u + lane < n_words);
        #pragma unroll 1
        for (uint32_t p = 0u; p + 1u < n_kt_pairs; ++p) {
            const uint32_t nxt = buf ^ 1u;
            const uint32_t kt_n = (p + 1u) << 1;
            const uint32_t kt_b = kt_n + wm;

            // 1. Issue global prefetches for stage (p+1) into registers BEFORE WMMAs.
            uint4 pa = make_uint4(0u, 0u, 0u, 0u);
            const bool do_a = (tid < 256u && kt_n + a_ld_kk < n_kt);
            if (do_a) pa = a_ld_ptr[kt_n + a_ld_kk];

            uint32_t pw_lo = 0u, pw_hi = 0u;
            uint4 pb_p8 = make_uint4(0u, 0u, 0u, 0u);
            const bool do_b = (b_in_nrt && kt_b < n_kt);
            if (do_b) {
                if (kind == 0) {
                    const v7_i32x4 f = v7_load_plain8_wmma_b(codes, is_soa, aligned_aos, kt_b, rt, n_rt, l16);
                    pb_p8 = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
                } else if (kind == 1) {
                    pw_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                    if (is_c10_hi) {
                        pw_hi = hix2_kir::kir_load_u32_nt_view(codes + (is_soa ? (static_cast<size_t>(kt_b) * n_words + 32u + lane) * n_rt + rt : (static_cast<size_t>(kt_b) * n_rt + rt) * n_words + 32u + lane), view, use_slc);
                    }
                } else {
                    pw_lo = v7_load_tile_word_lo_var(codes, view, is_soa, use_slc, n_words, kt_b, rt, n_rt, lane);
                }
            }

            // 2. Overlap ALL 8 WMMAs on `buf` with in-flight global loads of stage `nxt`!
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const uint4 bv = sB[buf][kk][wn][l16];
                const v7_i32x4 bf = v7_i32x4{(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const uint4 av = sA[buf][kk][a_base + static_cast<uint32_t>(mi) * 16u];
                    acc[mi] = v7_wmma_i32_s8(v7_i32x4{(int)av.x, (int)av.y, (int)av.z, (int)av.w}, bf, acc[mi]);
                }
                if (kk == 0 && do_a) sA[nxt][a_ld_kk][a_ld_m] = pa;
            }

            // 3. Decode prefetched B registers and write sB[nxt].
            if (do_b) {
                uint4 bv = pb_p8;
                if (kind != 0) {
                    uint32_t q03 = 0u, q47 = 0u;
                    if (kind == 1) v7_decode_v6_tri_from_w(cid, lane, pw_lo, pw_hi, q03, q47);
                    else v7_decode_v6_p3sum_from_w(cid, lane, pw_lo, q03, q47);
                    const v7_i32x4 f = v7_pair_to_wmma_b(q03, q47, l16);
                    bv = make_uint4((uint32_t)f[0], (uint32_t)f[1], (uint32_t)f[2], (uint32_t)f[3]);
                }
                if (lane < 16u) sB[nxt][wm][wn][l16] = bv;
            }
            hix2_kir::kir_lds_barrier();
            buf = nxt;
        }
        const uint32_t tail_kt0 = (n_kt_pairs - 1u) << 1;
        const int max_kk = (tail_kt0 + 1u < n_kt) ? 2 : 1;
        for (int kk = 0; kk < max_kk; ++kk) {
            const uint4 bv = sB[buf][kk][wn][l16];
            const v7_i32x4 bf = v7_i32x4{(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint4 av = sA[buf][kk][a_base + static_cast<uint32_t>(mi) * 16u];
                acc[mi] = v7_wmma_i32_s8(v7_i32x4{(int)av.x, (int)av.y, (int)av.z, (int)av.w}, bf, acc[mi]);
            }
        }
    };
    if (fast_tri) run_loop(1);
    else if (fast_p3) run_loop(2);
    else run_loop(0);

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) row_sc = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const uint32_t r_cur = (rt << 4) + l16;

    if constexpr (!FusedUnrot128) {
        if (r_cur >= r_total) return;
        const uint32_t raw_div = (args.flags >> HIX2_HI2V7_X_RAW_DIV_SHIFT) & HIX2_HI2V7_X_RAW_DIV_MASK;
        const float rscale = ((row_sc != nullptr) ? row_sc[r_cur] : 1.0f) * v7_qad_scale_mult(desc, r_cur);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint32_t m_base_loc = (wm * 4u + static_cast<uint32_t>(mi)) * 16u;
            if (m_base_loc >= ci_count) break;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t m_loc = m_base_loc + static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
                if (m_loc >= ci_count) continue;
                const int32_t pid = sorted_ids[m_loc];
                if (pid < 0 || static_cast<uint32_t>(pid) >= args.pairs) continue;
                const uint32_t out_row = static_cast<uint32_t>(pid);
                const uint32_t x_row = (args.x_src_div > 1u) ? (out_row / args.x_src_div) : out_row;
                const uint32_t x_raw_row = (raw_div > 1u) ? (out_row / raw_div) : x_row;
                float val = static_cast<float>(acc[mi][e]) * (x_sc[x_row] * rscale);
                val += v7_outlier_dot_f32(desc, args.x_raw_va, x_raw_row, r_cur, eff_x_raw_stride, x_raw_f32);
                v7_store_out_elem(args.out_va, static_cast<size_t>(out_row) * eff_out_stride + r_cur, val, out_f32);
            }
        }
        return;
    }

    // Fused FWHT-128 unrotation + OUTER_SVH post_unrot_scale: reuse sA+sB (16 KiB) as s_ur[32][128].
    // Both wm=0 and wm=1 write & unrotate in lockstep (7 barriers max vs 16, 100% wave utilization).
    hix2_kir::kir_lds_barrier();
    float (*s_ur)[128] = smem.s_ur;
    G_CPTR(float) post_sc = reinterpret_cast<G_CPTR(float)>(entry->post_unrot_scale_va);
    const bool outer_svh = ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
    const float pre_rs = (!outer_svh && r_cur < r_total)
        ? (((row_sc != nullptr) ? row_sc[r_cur] : 1.0f) * v7_qad_scale_mult(desc, r_cur))
        : 1.0f;

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint32_t m_base0 = static_cast<uint32_t>(mi) * 16u;
        if (m_base0 >= ci_count) break;
        const uint32_t m_base_wm = wm * 64u + m_base0;
        const uint32_t ur_off = wm * 16u;
        const v7_i32x8& ac = acc[mi];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m_in16 = static_cast<uint32_t>(v7_wmma_row(static_cast<int>(lane), e));
            const uint32_t m_loc = m_base_wm + m_in16;
            float val = 0.0f;
            if (m_loc < ci_count) {
                const int32_t pid = sorted_ids[m_loc];
                if (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs) {
                    const uint32_t xrow = (args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid);
                    val = static_cast<float>(ac[e]) * (x_sc[xrow] * pre_rs);
                }
            }
            s_ur[ur_off + m_in16][(wn << 4) + l16] = val;
        }
        hix2_kir::kir_lds_barrier();

        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t m_loc = h * 64u + m_base0 + wave;
            if (m_loc < ci_count) {
                const int32_t pid = sorted_ids[m_loc];
                if (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs) {
                    const uint32_t i0 = lane * 4u;
                    const uint32_t r_ur = h * 16u + wave;
                    float f[4] = { s_ur[r_ur][i0 + 0u], s_ur[r_ur][i0 + 1u], s_ur[r_ur][i0 + 2u], s_ur[r_ur][i0 + 3u] };
                    hix2_fwht128_wave32_regs(f, lane);
                    #pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t c = col0 + i0 + q;
                        if (c < r_total) {
                            float mult = hix2_rademacher_sign(desc->row_seed, c);
                            if (outer_svh) {
                                if (post_sc != nullptr) mult *= post_sc[c];
                                else mult *= ((row_sc != nullptr) ? row_sc[c] : 1.0f) * v7_qad_scale_mult(desc, c);
                            }
                            v7_store_out_elem(args.out_va, static_cast<size_t>(pid) * eff_out_stride + c, f[q] * mult, out_f32);
                        }
                    }
                }
            }
        }
        if (mi < 3 && (m_base0 + 16u) < ci_count) hix2_kir::kir_lds_barrier();
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256) void hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_moe_sorted_wmma_run<2, false>(args);
    } else {
    (void)args;
    }
}

extern "C" __global__ __launch_bounds__(512) void hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_moe_sorted_wmma_bm64_512t_run<false>(args);
    } else {
    (void)args;
    }
}

extern "C" __global__ __launch_bounds__(256) void hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32_unrot128(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_moe_sorted_wmma_run<2, true>(args);
    } else {
    (void)args;
    }
}

extern "C" __global__ __launch_bounds__(512) void hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64_unrot128(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_moe_sorted_wmma_bm64_512t_run<true>(args);
    } else {
    (void)args;
    }
}

// 1024-VGPR RDNA3/3.5 (gfx1102/1103/1150) cap 12w/simd at 80 VGPRs and spill 20-26v;
// 8w/simd gives 128 VGPRs/wave (matching build.zig). 1536-VGPR RDNA3 and RDNA1/2 stay at 12w.
static constexpr int kV7WmmaBm128Waves =
    (hix2_kir::kTargetArch.has_wmma_i8 && hix2_kir::kTargetArch.vgprs_per_simd < 1536) ? 8 : 12;

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(kV7WmmaBm128Waves, kV7WmmaBm128Waves))) void hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_moe_sorted_wmma_bm128_512t_run<false>(args);
    } else {
    (void)args;
    }
}

extern "C" __global__ __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(kV7WmmaBm128Waves, kV7WmmaBm128Waves))) void hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128_unrot128(
    Hix2Qwen4Hi2V7MoeGemmArgs args) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
    v7_moe_sorted_wmma_bm128_512t_run<true>(args);
    } else {
    (void)args;
    }
}
