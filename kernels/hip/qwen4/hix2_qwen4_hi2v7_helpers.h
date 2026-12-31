#pragma once
// Shared HI2 v7.0 Wave32 helpers for Qwen4 split verify & MoE verify megakernels.
// Reuses hix2_hi2_v6.h for v6 lattice codecs {5,6,9,10,17,18,38} and implements
// input_major addressing + v7 codecs {23,40,41,42,43} directly over Hix2Hi2V7Desc.
//
// Post-unrotation scale contract (matches src/quant/hi2_v7_loader.zig):
//   When `rot_out == 128 && (flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0`, the engine
//   provides mega-only Hix2Hi2V7Desc copies with `row_scale_va = post_unrot_scale_va`
//   (pre-multiplied by qad_scale_mult if present). Dot epilogues skip row_scale in
//   that case and pre-scale FP16 intermediates by `kHi2V7OuterSvhFp16Scale` (2^-6)
//   so unscaled dot products (>65504 before post_unrot_scale) never overflow FP16;
//   `qwen4_unrot128_rows` / `qwen4_verify_moe` multiply back by 64.0f in FP32
//   before applying `post_unrot_scale_va` (zero mantissa loss).
static constexpr float kHi2V7OuterSvhFp16Scale = 1.0f / 64.0f;
static constexpr float kHi2V7OuterSvhFp16InvScale = 64.0f;

#include "hix2_qwen4_verify_helpers.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_sched.h"

__device__ __forceinline__ bool qwen4_v7_is_outer_svh_post_unrot(G_CPTR(Hix2Hi2V7Desc) desc) {
    return (desc->rot_out == 128u) && ((desc->flags & HIX2_HI2V7_FLAG_OUTER_SVH) != 0u);
}

__device__ __forceinline__ float qwen4_v7_eff_row_scale(G_CPTR(Hix2Hi2V7Desc) desc, uint32_t row) {
    if (qwen4_v7_is_outer_svh_post_unrot(desc)) return 1.0f;
    float rs = (desc->row_scale_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row]
        : 1.0f;
    if (desc->qad_scale_mult_va != 0ull) {
        rs *= reinterpret_cast<G_CPTR(float)>(desc->qad_scale_mult_va)[row];
    }
    return rs;
}

__device__ __forceinline__ uint32_t qwen4_v7_lut16_decode4(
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

__device__ __forceinline__ void qwen4_v7_decode_w4nl_8(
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

__device__ __forceinline__ uint32_t qwen4_v7_decode_mxfp_e2m1_4(uint32_t x24, uint32_t phase) {
    const uint32_t a = hix2_v6_umul24(x24, kHix2V6U24K0[phase & 3u]);
    return qwen4_v7_lut16_decode4(
        HIX2_HI2V7_E2M1_LUT_W0,
        HIX2_HI2V7_E2M1_LUT_W1,
        HIX2_HI2V7_E2M1_LUT_W2,
        HIX2_HI2V7_E2M1_LUT_W3,
        a >> 4);
}

template <uint32_t NWORDS, uint32_t KS>
__device__ __forceinline__ uint32_t qwen4_v7_extract_mxfp_window24(uint32_t tile_w, uint32_t t) {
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

__device__ __forceinline__ uint32_t qwen4_v7_decode_p3_f1_d12(
    uint32_t x_win,
    uint32_t fw1,
    uint32_t k) {
    const uint32_t a = hix2_v6_umul24(x_win, k);
    const uint32_t ia = (a >> 5) & 0x07070707u;
    const uint32_t ib = (a >> 1) & 0x07070707u;
    const uint32_t va = hix2_v_perm_u32(kHix2V6P3Lut[1], kHix2V6P3Lut[0], ia);
    const uint32_t vb = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], ib);
    return ((va + vb + fw1 * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
}

__device__ __forceinline__ void qwen4_v7_decode_cid38_pre(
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
    q0_out = qwen4_v7_decode_p3_f1_d12(x0, fw0, h ? kHix2V6U24K0[2] : kHix2V6U24K0[0]);
    q1_out = qwen4_v7_decode_p3_f1_d12(x1, fw1, h ? kHix2V6U24K0[3] : kHix2V6U24K0[1]);
}

__device__ __forceinline__ uint32_t qwen4_v7_load_u32_var(
    G_CPTR(uint32_t) codes,
    bool is_soa,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane) {
    if (lane >= n_words) return 0u;
    const size_t off = is_soa
        ? ((static_cast<size_t>(kt) * n_words + lane) * n_rt + rt)
        : ((static_cast<size_t>(kt) * n_rt + rt) * n_words + lane);
    return hix2_load_u32_slc<true>(codes + off);
}

__device__ __forceinline__ void qwen4_v7_load_decode_pair(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    bool is_soa,
    uint32_t cid,
    uint32_t n_words,
    uint32_t kt,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t lane,
    uint32_t& q03,
    uint32_t& q47) {
    if (cid == HIX2_HI2V7_CID_PLAIN8) {
        const uint32_t i0 = lane << 1;
        if (is_soa) {
            const size_t base = static_cast<size_t>(kt) * 64u;
            q03 = hix2_load_u32_slc<true>(codes + (base + i0) * n_rt + rt);
            q47 = hix2_load_u32_slc<true>(codes + (base + i0 + 1u) * n_rt + rt);
        } else {
            const size_t off = (static_cast<size_t>(kt) * n_rt + rt) * 64u + i0;
            q03 = hix2_load_u32_slc<true>(codes + off);
            q47 = hix2_load_u32_slc<true>(codes + off + 1u);
        }
        return;
    }
    const uint32_t w_lo = qwen4_v7_load_u32_var(codes, is_soa, n_words, kt, rt, n_rt, lane);
    if (cid == 2u) {
        hix2_v6_decode_cid2_pre(lane, w_lo, q03, q47);
    } else if (cid == 5u) {
        hix2_v6_decode_cid5_pre(lane, w_lo, q03, q47);
    } else if (cid == 6u) {
        hix2_v6_decode_cid6_pre(lane, w_lo, q03, q47);
    } else if (cid == 9u) {
        hix2_v6_decode_cid9_pre(lane, w_lo, q03, q47);
    } else if (cid == 10u) {
        const uint32_t w_hi = (n_words > 32u && 32u + lane < n_words)
            ? hix2_load_u32_slc<true>(codes + (is_soa
                ? ((static_cast<size_t>(kt) * n_words + 32u + lane) * n_rt + rt)
                : ((static_cast<size_t>(kt) * n_rt + rt) * n_words + 32u + lane)))
            : 0u;
        hix2_v6_decode_cid10_pre_w(lane, w_lo, w_hi, q03, q47);
    } else if (cid == 17u) {
        hix2_v6_decode_cid17_pre(lane, w_lo, q03, q47);
    } else if (cid == 18u) {
        hix2_v6_decode_cid18_pre(lane, w_lo, q03, q47);
    } else if (cid == 38u) {
        qwen4_v7_decode_cid38_pre(lane, w_lo, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_W4NL_PERM) {
        uint32_t l0 = HIX2_HI2V7_W4NL_LUT_W0;
        uint32_t l1 = HIX2_HI2V7_W4NL_LUT_W1;
        uint32_t l2 = HIX2_HI2V7_W4NL_LUT_W2;
        uint32_t l3 = HIX2_HI2V7_W4NL_LUT_W3;
        if ((desc->flags & HIX2_HI2V7_FLAG_HAS_W4NL_LUT) != 0u) {
            l0 = desc->w4nl_lut_words[0];
            l1 = desc->w4nl_lut_words[1];
            l2 = desc->w4nl_lut_words[2];
            l3 = desc->w4nl_lut_words[3];
        }
        qwen4_v7_decode_w4nl_8(w_lo, l0, l1, l2, l3, q03, q47);
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K2) {
        const uint32_t t0 = lane << 1;
        q03 = qwen4_v7_decode_mxfp_e2m1_4(qwen4_v7_extract_mxfp_window24<16u, 8u>(w_lo, t0), t0 & 3u);
        q47 = qwen4_v7_decode_mxfp_e2m1_4(qwen4_v7_extract_mxfp_window24<16u, 8u>(w_lo, t0 + 1u), (t0 + 1u) & 3u);
    } else if (cid == HIX2_HI2V7_CID_MXFP_E2M1_K3) {
        const uint32_t t0 = lane << 1;
        q03 = qwen4_v7_decode_mxfp_e2m1_4(qwen4_v7_extract_mxfp_window24<24u, 12u>(w_lo, t0), t0 & 3u);
        q47 = qwen4_v7_decode_mxfp_e2m1_4(qwen4_v7_extract_mxfp_window24<24u, 12u>(w_lo, t0 + 1u), (t0 + 1u) & 3u);
    } else {
        q03 = 0u;
        q47 = 0u;
    }
}

__device__ __forceinline__ void qwen4_v7_store_out(
    uint64_t out_va,
    uint64_t idx,
    float val,
    bool out_f32) {
    if (out_f32) {
        reinterpret_cast<G_PTR(float)>(out_va)[idx] = val;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[idx] = hix2_f2h_bits(val);
    }
}

__device__ __forceinline__ float qwen4_v7_outlier_dot_f32(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint64_t x_raw_va,
    uint32_t x_raw_row,
    uint32_t r,
    uint32_t x_raw_stride) {
    const uint32_t k_out = static_cast<uint32_t>(desc->k_out);
    if (k_out == 0u || x_raw_va == 0ull || desc->out_idx_va == 0ull ||
        desc->out_w_va == 0ull || desc->out_scale_va == 0ull) {
        return 0.0f;
    }
    G_CPTR(uint16_t) out_idx = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_idx_va);
    G_CPTR(int8_t) out_w = reinterpret_cast<G_CPTR(int8_t)>(desc->out_w_va) + static_cast<size_t>(r) * k_out;
    G_CPTR(uint16_t) out_sc = reinterpret_cast<G_CPTR(uint16_t)>(desc->out_scale_va);
    G_CPTR(uint16_t) xr = reinterpret_cast<G_CPTR(uint16_t)>(x_raw_va) + static_cast<size_t>(x_raw_row) * x_raw_stride;
    float acc = 0.0f;
    for (uint32_t j = 0u; j < k_out; ++j) {
        acc += static_cast<float>(out_w[j]) * hix2_h_bits2f(xr[static_cast<uint32_t>(out_idx[j])]);
    }
    return acc * hix2_h_bits2f(out_sc[r]);
}

// Single-wave 16-row x 16-token WMMA_i8 fast path for AoS MoE lattice codecs {9,10,17,18,38}
// (and aligned AoS PLAIN8, cid=23). Guarded by kTargetArch.has_wmma_i8 (zero raw arch #ifdef).
// Replaces 6x uint2 global loads + 12x sdot4 per kt with 1x uint4 X load + 1x WMMA_i8 for all m_act<=16!
template <uint32_t CodecCid, uint32_t MaxM, bool IdentityRows>
__device__ __forceinline__ void qwen4_v7_aos_wmma_loop(
    G_CPTR(uint32_t) codes,
    uint32_t n_words,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t k_cols,
    uint32_t m_act,
    uint64_t xrp,
    uint64_t x_i8_va,
    uint32_t lane,
    uint32_t sk_part,
    uint32_t sk_splits,
    int32_t (&acc_out)[(MaxM + 1u) >> 1]) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        using i32x8 = int __attribute__((ext_vector_type(8)));
        constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
        constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;
        const uint32_t l16 = lane & 15u;
        const uint32_t xr_safe = (l16 < m_act)
            ? (IdentityRows ? l16 : static_cast<uint32_t>((xrp >> (l16 * kPackBits)) & kPackMask))
            : (IdentityRows ? 0u : static_cast<uint32_t>(xrp & kPackMask));
        G_CPTR(uint4) X = reinterpret_cast<G_CPTR(uint4)>(x_i8_va) + static_cast<size_t>(xr_safe) * (k_cols >> 4);
        const size_t stride_kt = static_cast<size_t>(sk_splits) * static_cast<size_t>(n_words) * static_cast<size_t>(n_rt);
        const size_t w_base = (static_cast<size_t>(sk_part) * n_rt + rt) * n_words + lane;
        const bool lo_ok = (lane < n_words);
        const bool hi_ok = (CodecCid == 10u) && (n_words > 32u) && (32u + lane < n_words);
        const uint32_t src_e = l16 << 1;
        const uint32_t src_o = src_e + 1u;

        i32x8 acc = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        if (sk_part < n_kt) {
            uint32_t w_lo_c = lo_ok ? hix2_load_u32_slc<true>(codes + w_base) : 0u;
            uint32_t w_hi_c = hi_ok ? hix2_load_u32_slc<true>(codes + w_base + 32u) : 0u;
            uint4 xv_c = X[sk_part];
            size_t c_off = w_base + stride_kt;
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
                const bool has_nxt = (kt + sk_splits < n_kt);
                const uint32_t w_lo_n = (has_nxt && lo_ok) ? hix2_load_u32_slc<true>(codes + c_off) : 0u;
                const uint32_t w_hi_n = (has_nxt && hi_ok) ? hix2_load_u32_slc<true>(codes + c_off + 32u) : 0u;
                uint4 xv_n;
                if (has_nxt) xv_n = X[kt + sk_splits];
                uint32_t q03 = 0u, q47 = 0u;
                if constexpr (CodecCid == 9u) {
                    hix2_v6_decode_cid9_pre(lane, w_lo_c, q03, q47);
                } else if constexpr (CodecCid == 10u) {
                    hix2_v6_decode_cid10_pre_w(lane, w_lo_c, w_hi_c, q03, q47);
                } else if constexpr (CodecCid == 17u) {
                    hix2_v6_decode_cid17_pre(lane, w_lo_c, q03, q47);
                } else if constexpr (CodecCid == 18u) {
                    hix2_v6_decode_cid18_pre(lane, w_lo_c, q03, q47);
                } else {
                    qwen4_v7_decode_cid38_pre(lane, w_lo_c, q03, q47);
                }
                const int w0 = static_cast<int>(hix2_kir::kir_bpermute_lane(src_e, q03));
                const int w1 = static_cast<int>(hix2_kir::kir_bpermute_lane(src_e, q47));
                const int w2 = static_cast<int>(hix2_kir::kir_bpermute_lane(src_o, q03));
                const int w3 = static_cast<int>(hix2_kir::kir_bpermute_lane(src_o, q47));
                acc = hix2_kir::kir_wmma_i32_s8(
                    i32x4{static_cast<int>(xv_c.x), static_cast<int>(xv_c.y), static_cast<int>(xv_c.z), static_cast<int>(xv_c.w)},
                    i32x4{w0, w1, w2, w3},
                    acc);
                w_lo_c = w_lo_n;
                w_hi_c = w_hi_n;
                if (has_nxt) xv_c = xv_n;
                c_off += stride_kt;
            }
        }
        constexpr uint32_t kMaxE = (MaxM + 1u) >> 1;
        #pragma unroll
        for (uint32_t e = 0u; e < kMaxE; ++e) acc_out[e] = acc[e];
    } else {
        (void)codes; (void)n_words; (void)rt; (void)n_rt; (void)n_kt; (void)k_cols;
        (void)m_act; (void)xrp; (void)x_i8_va; (void)lane; (void)sk_part; (void)sk_splits; (void)acc_out;
    }
}

template <uint32_t MaxM, bool IdentityRows>
__device__ __forceinline__ void qwen4_v7_store_wmma_epilogue(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint32_t rt,
    uint32_t k_cols,
    uint32_t m_act,
    uint64_t xrp,
    uint64_t orp,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint64_t out_off,
    bool out_f32,
    uint32_t lane,
    float* partial_out,
    uint64_t x_raw_va,
    uint32_t x_raw_div,
    const int32_t (&acc)[(MaxM + 1u) >> 1]) {
    constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
    constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;
    const uint32_t l16 = lane & 15u;
    const uint32_t hi = (lane >> 4) & 1u;
    const uint32_t row = (rt << 4) + l16;
    const float rscale = (partial_out != nullptr) ? 1.0f : qwen4_v7_eff_row_scale(desc, row);
    const bool scale_svh = (partial_out == nullptr) && (!out_f32) && qwen4_v7_is_outer_svh_post_unrot(desc);
    G_CPTR(float) x_sc_base = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    constexpr uint32_t kMaxE = (MaxM + 1u) >> 1;
    #pragma unroll
    for (uint32_t e = 0u; e < kMaxE; ++e) {
        const uint32_t m = hi + (e << 1);
        if (m < m_act) {
            const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
            const float val = static_cast<float>(acc[e]) * x_sc_base[xr];
            if (partial_out != nullptr) {
                partial_out[m * 32u + l16] = val;
            } else {
                const uint32_t orow = IdentityRows ? m : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                const uint32_t raw_row = (x_raw_div > 1u) ? (xr / x_raw_div) : xr;
                float out_val = val * rscale;
                if (x_raw_va != 0ull && desc->k_out != 0u) {
                    out_val += qwen4_v7_outlier_dot_f32(desc, x_raw_va, raw_row, row, k_cols);
                }
                if (scale_svh) {
                    out_val *= kHi2V7OuterSvhFp16Scale;
                }
                qwen4_v7_store_out(
                    out_va,
                    static_cast<uint64_t>(orow) * out_stride + out_off + row,
                    out_val,
                    out_f32);
            }
        }
    }
}

// Single-wave 16-row x 16-token WMMA_i8 fast path for aligned AoS PLAIN8 (cid=23, blk_k=0).
// Matches hi2_v7.hip::v7_gemv_plain8_wmma_m16_sk8_impl layout 1:1 (16x16x16 = 1 WMMA per kt!).
// Guarded by kTargetArch.has_wmma_i8 (zero raw arch #ifdef; compiles out on RDNA1/2).
template <uint32_t MaxM, bool IdentityRows, bool AllowLds = false>
__device__ __forceinline__ void qwen4_v7_plain8_aos_wmma_wave(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t k_cols,
    uint32_t m_act,
    uint64_t xrp,
    uint64_t orp,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint64_t out_off,
    bool out_f32,
    uint32_t lane,
    uint32_t sk_part,
    uint32_t sk_splits,
    float* partial_out,
    uint64_t x_raw_va,
    uint32_t x_raw_div,
    const uint4* lds_x_buf = nullptr,
    uint32_t staged_kt = 0u,
    const uint8_t* lds_rmap = nullptr,
    uint32_t partial_stride = 32u) {
    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
        using i32x4 = int __attribute__((ext_vector_type(4)));
        using i32x8 = int __attribute__((ext_vector_type(8)));
        constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
        constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;

        const uint32_t l16 = lane & 15u;
        const uint32_t hi = (lane >> 4) & 1u;
        const uint32_t xr_safe = (l16 < m_act)
            ? (IdentityRows ? l16 : static_cast<uint32_t>((xrp >> (l16 * kPackBits)) & kPackMask))
            : (IdentityRows ? 0u : static_cast<uint32_t>(xrp & kPackMask));

        G_CPTR(hix2_kir::kir_u32x4) W = reinterpret_cast<G_CPTR(hix2_kir::kir_u32x4)>(desc->codes_va);
        G_CPTR(uint4) X = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
        const uint32_t x_base_u4 = xr_safe * (k_cols >> 4);
        const uint32_t tile_stride_u4 = n_rt * 16u * sk_splits;
        uint32_t w_off = (sk_part * n_rt + rt) * 16u + l16;

    // Single-buffer WMMA loop when register-tight (e.g., slice megakernel keeps <=144v),
    // saving 8 VGPRs vs holding xv_n + wv_n simultaneously.
        i32x8 acc = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        if (sk_part < n_kt) {
#if defined(HIX2_QWEN4_HI2V7_VERIFY_MOE)
            uint4 xv_c = X[x_base_u4 + sk_part];
            hix2_kir::kir_u32x4 wv_c = hix2_kir::kir_load_u32x4_slc(W + w_off);
            w_off += tile_stride_u4;
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
                uint4 xv_n;
                hix2_kir::kir_u32x4 wv_n;
                const bool has_nxt = (kt + sk_splits < n_kt);
                if (has_nxt) {
                    xv_n = X[x_base_u4 + kt + sk_splits];
                    wv_n = hix2_kir::kir_load_u32x4_slc(W + w_off);
                }
                acc = hix2_kir::kir_wmma_i32_s8(
                    i32x4{static_cast<int>(xv_c.x), static_cast<int>(xv_c.y), static_cast<int>(xv_c.z), static_cast<int>(xv_c.w)},
                    i32x4{static_cast<int>(wv_c[0]), static_cast<int>(wv_c[1]), static_cast<int>(wv_c[2]), static_cast<int>(wv_c[3])},
                    acc);
                if (has_nxt) {
                    xv_c = xv_n;
                    wv_c = wv_n;
                }
                w_off += tile_stride_u4;
            }
#else
            const bool use_lds = AllowLds && (lds_x_buf != nullptr);
            if (use_lds) {
                const uint32_t lds_base_u4 = xr_safe * staged_kt;
                #pragma unroll 1
                for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
                    const uint4 xv_c = lds_x_buf[lds_base_u4 + kt];
                    const hix2_kir::kir_u32x4 wv_c = hix2_kir::kir_load_u32x4_slc(W + w_off);
                    acc = hix2_kir::kir_wmma_i32_s8(
                        i32x4{static_cast<int>(xv_c.x), static_cast<int>(xv_c.y), static_cast<int>(xv_c.z), static_cast<int>(xv_c.w)},
                        i32x4{static_cast<int>(wv_c[0]), static_cast<int>(wv_c[1]), static_cast<int>(wv_c[2]), static_cast<int>(wv_c[3])},
                        acc);
                    w_off += tile_stride_u4;
                }
            } else {
                #pragma unroll 1
                for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
                    const uint4 xv_c = X[x_base_u4 + kt];
                    const hix2_kir::kir_u32x4 wv_c = hix2_kir::kir_load_u32x4_slc(W + w_off);
                    acc = hix2_kir::kir_wmma_i32_s8(
                        i32x4{static_cast<int>(xv_c.x), static_cast<int>(xv_c.y), static_cast<int>(xv_c.z), static_cast<int>(xv_c.w)},
                        i32x4{static_cast<int>(wv_c[0]), static_cast<int>(wv_c[1]), static_cast<int>(wv_c[2]), static_cast<int>(wv_c[3])},
                        acc);
                    w_off += tile_stride_u4;
                }
            }
#endif
        }

        // Keep rscale/scale_svh recomputed inside epilogue when slice-tight to trim live VGPRs.
        G_CPTR(float) x_sc_base = reinterpret_cast<G_CPTR(float)>(x_sc_va);
        constexpr uint32_t kMaxE = (MaxM + 1u) >> 1;
        #pragma unroll
        for (uint32_t e = 0u; e < kMaxE; ++e) {
            const uint32_t m = hi + (e << 1);
            if (m < m_act) {
                const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                const float val = static_cast<float>(acc[e]) * x_sc_base[xr];
                if (partial_out != nullptr) {
                    partial_out[m * 32u + l16] = val;
                } else {
                    const uint32_t row = (rt << 4) + l16;
                    const uint32_t orow = IdentityRows ? m : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                    const uint32_t raw_row = (x_raw_div > 1u) ? (xr / x_raw_div) : xr;
                    float out_val = val * qwen4_v7_eff_row_scale(desc, row);
                    if (x_raw_va != 0ull && desc->k_out != 0u) {
                        out_val += qwen4_v7_outlier_dot_f32(desc, x_raw_va, raw_row, row, k_cols);
                    }
                    if (!out_f32 && qwen4_v7_is_outer_svh_post_unrot(desc)) {
                        out_val *= kHi2V7OuterSvhFp16Scale;
                    }
                    qwen4_v7_store_out(
                        out_va,
                        static_cast<uint64_t>(orow) * out_stride + out_off + row,
                        out_val,
                        out_f32);
                }
            }
        }
        return;
    }
    (void)desc; (void)rt; (void)n_rt; (void)n_kt; (void)k_cols; (void)m_act;
    (void)xrp; (void)orp; (void)x_i8_va; (void)x_sc_va; (void)out_va;
    (void)out_stride; (void)out_off; (void)out_f32; (void)lane;
    (void)sk_part; (void)sk_splits; (void)partial_out; (void)x_raw_va; (void)x_raw_div;
}

// Hoisted single-codec inner loop (zero runtime cid/is_soa branches or xrp shifts inside kt loop).
template <uint32_t CodecCid, bool IsSoa, uint32_t MaxM, bool IdentityRows, bool UseLds = false>
__device__ __forceinline__ void qwen4_v7_dot_loop(
    G_CPTR(Hix2Hi2V7Desc) desc,
    G_CPTR(uint32_t) codes,
    uint32_t n_words,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t sk_part,
    uint32_t sk_splits,
    uint32_t lane,
    uint32_t m_act,
    G_CPTR(uint32_t) x_u32_base,
    const uint32_t (&x_row_offs)[MaxM],
    int32_t (&acc)[MaxM],
    const uint32_t* lds_x_u32 = nullptr) {
    auto load_xv = [&](uint32_t m, uint32_t x_off) __attribute__((always_inline)) -> uint2 {
        if constexpr (UseLds) {
            return *reinterpret_cast<const uint2*>(lds_x_u32 + x_row_offs[m] + x_off);
        } else {
            return *reinterpret_cast<G_CPTR(uint2)>(x_u32_base + x_row_offs[m] + x_off);
        }
    };
    const uint32_t k_step = sk_splits;
    const uint32_t x_step = sk_splits << 2;
    const size_t stride_kt = static_cast<size_t>(k_step) * static_cast<size_t>(n_words) * static_cast<size_t>(n_rt);
    const size_t base_off = IsSoa
        ? (static_cast<size_t>(sk_part) * n_words * n_rt + rt)
        : (static_cast<size_t>(sk_part) * n_rt + rt) * n_words;

    if constexpr (CodecCid == HIX2_HI2V7_CID_PLAIN8) {
        const uint32_t i0 = lane << 1;
        const size_t p8_stride_kt = static_cast<size_t>(k_step) * 64u * static_cast<size_t>(n_rt);
        const size_t p8_base = IsSoa
            ? ((static_cast<size_t>(sk_part) * 64u + i0) * n_rt + rt)
            : ((static_cast<size_t>(sk_part) * n_rt + rt) * 64u + i0);
        uint32_t x_off = sk_part << 2;
        if (sk_part < n_kt) {
            uint32_t q03_cur, q47_cur;
            if constexpr (IsSoa) {
                q03_cur = hix2_load_u32_slc<true>(codes + p8_base);
                q47_cur = hix2_load_u32_slc<true>(codes + p8_base + n_rt);
            } else {
                const hix2_kir::kir_u32x2 qv = hix2_kir::kir_load_u32x2_slc(reinterpret_cast<G_CPTR(hix2_kir::kir_u32x2)>(codes + p8_base));
                q03_cur = qv[0];
                q47_cur = qv[1];
            }
            size_t c_off = p8_base + p8_stride_kt;
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += k_step) {
                uint32_t q03_nxt = 0u, q47_nxt = 0u;
                const bool has_nxt = (kt + k_step < n_kt);
                if (has_nxt) {
                    if constexpr (IsSoa) {
                        q03_nxt = hix2_load_u32_slc<true>(codes + c_off);
                        q47_nxt = hix2_load_u32_slc<true>(codes + c_off + n_rt);
                    } else {
                        const hix2_kir::kir_u32x2 qv = hix2_kir::kir_load_u32x2_slc(reinterpret_cast<G_CPTR(hix2_kir::kir_u32x2)>(codes + c_off));
                        q03_nxt = qv[0];
                        q47_nxt = qv[1];
                    }
                }
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    const uint2 xv = load_xv(m, x_off);
                    acc[m] = hix2_kir::kir_dot4_i8(q03_cur, xv.x, acc[m]);
                    acc[m] = hix2_kir::kir_dot4_i8(q47_cur, xv.y, acc[m]);
                }
                q03_cur = q03_nxt;
                q47_cur = q47_nxt;
                c_off += p8_stride_kt;
                x_off += x_step;
            }
        }
        return;
    }

    if constexpr (CodecCid == 9u || CodecCid == 17u || CodecCid == 18u || CodecCid == 38u) {
        const bool lane_ok = (lane < n_words);
        const size_t w_base = IsSoa
            ? ((static_cast<size_t>(sk_part) * n_words + lane) * n_rt + rt)
            : ((static_cast<size_t>(sk_part) * n_rt + rt) * n_words + lane);
        uint32_t x_off = sk_part << 2;
        if (sk_part < n_kt) {
            uint32_t w_cur = lane_ok ? hix2_load_u32_slc<true>(codes + w_base) : 0u;
            size_t c_off = w_base + stride_kt;
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += k_step) {
                const bool has_nxt = (kt + k_step < n_kt);
                const uint32_t w_nxt = (has_nxt && lane_ok) ? hix2_load_u32_slc<true>(codes + c_off) : 0u;
                uint32_t q03 = 0u, q47 = 0u;
                if constexpr (CodecCid == 9u) {
                    hix2_v6_decode_cid9_pre(lane, w_cur, q03, q47);
                } else if constexpr (CodecCid == 17u) {
                    hix2_v6_decode_cid17_pre(lane, w_cur, q03, q47);
                } else if constexpr (CodecCid == 18u) {
                    hix2_v6_decode_cid18_pre(lane, w_cur, q03, q47);
                } else {
                    qwen4_v7_decode_cid38_pre(lane, w_cur, q03, q47);
                }
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    const uint2 xv = load_xv(m, x_off);
                    acc[m] = hix2_kir::kir_dot4_i8(q03, xv.x, acc[m]);
                    acc[m] = hix2_kir::kir_dot4_i8(q47, xv.y, acc[m]);
                }
                w_cur = w_nxt;
                c_off += stride_kt;
                x_off += x_step;
            }
        }
        return;
    }

    if constexpr (CodecCid == 10u) {
        const bool lo_ok = (lane < n_words);
        const bool hi_ok = (n_words > 32u) && (32u + lane < n_words);
        const size_t w_base = IsSoa
            ? ((static_cast<size_t>(sk_part) * n_words + lane) * n_rt + rt)
            : ((static_cast<size_t>(sk_part) * n_rt + rt) * n_words + lane);
        const size_t hi_delta = IsSoa ? (static_cast<size_t>(32u) * n_rt) : 32u;
        uint32_t x_off = sk_part << 2;
        if (sk_part < n_kt) {
            uint32_t w_lo_cur = lo_ok ? hix2_load_u32_slc<true>(codes + w_base) : 0u;
            uint32_t w_hi_cur = hi_ok ? hix2_load_u32_slc<true>(codes + w_base + hi_delta) : 0u;
            size_t c_off = w_base + stride_kt;
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += k_step) {
                const bool has_nxt = (kt + k_step < n_kt);
                const uint32_t w_lo_nxt = (has_nxt && lo_ok) ? hix2_load_u32_slc<true>(codes + c_off) : 0u;
                const uint32_t w_hi_nxt = (has_nxt && hi_ok) ? hix2_load_u32_slc<true>(codes + c_off + hi_delta) : 0u;
                uint32_t q03 = 0u, q47 = 0u;
                hix2_v6_decode_cid10_pre_w(lane, w_lo_cur, w_hi_cur, q03, q47);
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    const uint2 xv = load_xv(m, x_off);
                    acc[m] = hix2_kir::kir_dot4_i8(q03, xv.x, acc[m]);
                    acc[m] = hix2_kir::kir_dot4_i8(q47, xv.y, acc[m]);
                }
                w_lo_cur = w_lo_nxt;
                w_hi_cur = w_hi_nxt;
                c_off += stride_kt;
                x_off += x_step;
            }
        }
        return;
    }

    (void)base_off;
    const uint32_t cid = static_cast<uint32_t>(desc->uniform_cid);
    uint32_t x_off = sk_part << 2;
    #pragma unroll 1
    for (uint32_t kt = sk_part; kt < n_kt; kt += k_step) {
        uint32_t q03 = 0u, q47 = 0u;
        qwen4_v7_load_decode_pair(desc, codes, IsSoa, cid, n_words, kt, rt, n_rt, lane, q03, q47);
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (m >= m_act) break;
            const uint2 xv = load_xv(m, x_off);
            acc[m] = hix2_kir::kir_dot4_i8(q03, xv.x, acc[m]);
            acc[m] = hix2_kir::kir_dot4_i8(q47, xv.y, acc[m]);
        }
        x_off += x_step;
    }
}

template <uint32_t MaxM, bool IdentityRows, bool AllowLds = false>
__device__ __forceinline__ void qwen4_hi2v7_gemm_wave_m_fallback(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint32_t rt,
    uint32_t n_rt,
    uint32_t n_kt,
    uint32_t k_cols,
    uint32_t cid,
    uint32_t n_words,
    bool is_soa,
    uint32_t m_act,
    uint64_t xrp,
    uint64_t orp,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint64_t out_off,
    bool out_f32,
    uint32_t lane,
    uint32_t sk_part,
    uint32_t sk_splits,
    float* partial_out,
    uint64_t x_raw_va,
    uint32_t x_raw_div,
    const uint4* lds_x_buf = nullptr,
    uint32_t staged_kt = 0u,
    const uint8_t* lds_rmap = nullptr,
    uint32_t partial_stride = 32u) {
    const uint32_t k_u32 = k_cols >> 2;
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) x_u32_base = reinterpret_cast<G_CPTR(uint32_t)>(x_i8_va);
    G_CPTR(float) x_sc_base = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
    constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;
    const uint32_t row_in = lane >> 1;
    const uint32_t khalf = lane & 1u;
    const uint32_t row = (rt << 4) + row_in;

    int32_t acc[MaxM];
    #pragma unroll
    for (uint32_t m = 0u; m < MaxM; ++m) acc[m] = 0;

#if !defined(HIX2_QWEN4_HI2V7_VERIFY_MOE)
    if (cid == HIX2_HI2V7_CID_DRAFT_U2) {
        const uint32_t dr_in = lane & 15u;
        const uint32_t dr_half = lane >> 4;
        const uint32_t dr_row = (rt << 4) + dr_in;
        const uint32_t n_grp = k_cols >> 7;
        float dacc[MaxM];
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) dacc[m] = 0.0f;
        #pragma unroll 1
        for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
            const uint32_t tw = qwen4_v7_load_u32_var(codes, is_soa, 16u, kt, rt, n_rt, lane);
            const uint32_t w_row = hix2_kir::kir_bpermute_lane(dr_in, tw);
            const uint32_t sh = dr_half << 4;
            const uint32_t grp = (kt << 4) >> 7;
            const uint32_t gidx = dr_row * n_grp + grp;
            const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_scale_va)[gidx]);
            const float zp = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(desc->draft_zp_va)[gidx]);
            const uint32_t x_col = (kt << 2) + (dr_half << 1);
            #pragma unroll 1
            for (uint32_t qh = 0u; qh < 2u; ++qh) {
                const uint32_t b = (w_row >> (sh + (qh << 3))) & 0xFFu;
                const uint32_t qw = (b & 0x03u) | ((b & 0x0Cu) << 6) |
                    ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                    const uint32_t xv = x_u32_base[static_cast<size_t>(xr) * k_u32 + x_col + qh];
                    const int32_t dq = hix2_kir::kir_dot4_i8(qw, xv, 0);
                    const int32_t sx = hix2_kir::kir_dot4_i8(0x01010101u, xv, 0);
                    dacc[m] += static_cast<float>(dq) * sc + static_cast<float>(sx) * zp;
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (m >= m_act) break;
            const float other = __shfl_xor(dacc[m], 16, 32);
            if (dr_half == 0u) {
                const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                const float val = (dacc[m] + other) * x_sc_base[xr];
                if (partial_out != nullptr) {
                    partial_out[m * 32u + dr_in] = val;
                } else {
                    const uint32_t orow = IdentityRows ? m : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                    float out_val = val * ((desc->qad_scale_mult_va != 0ull)
                        ? reinterpret_cast<G_CPTR(float)>(desc->qad_scale_mult_va)[dr_row]
                        : 1.0f);
                    if (x_raw_va != 0ull && desc->k_out != 0u) {
                        const uint32_t raw_row = (x_raw_div > 1u) ? (xr / x_raw_div) : xr;
                        out_val += qwen4_v7_outlier_dot_f32(desc, x_raw_va, raw_row, dr_row, k_cols);
                    }
                    qwen4_v7_store_out(out_va, static_cast<uint64_t>(orow) * out_stride + out_off + dr_row, out_val, out_f32);
                }
            }
        }
        return;
    }
#endif

    // Save VGPRs on register-tight slice megakernel (<=144v on gfx1100, <=128v on gfx1030/1011).
    if constexpr (!hix2_kir::kTargetArch.has_wmma_i8) {
#if defined(HIX2_QWEN4_HI2V7_VERIFY_MOE)
        auto dispatch_dot = [&](auto use_lds_tag, const uint32_t (&x_offs)[MaxM], const uint32_t* lx) __attribute__((always_inline)) {
            constexpr bool kUseLds = decltype(use_lds_tag)::value;
            if (!is_soa) {
                switch (cid) {
                case HIX2_HI2V7_CID_PLAIN8:
                    qwen4_v7_dot_loop<HIX2_HI2V7_CID_PLAIN8, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                case 9u:
                    qwen4_v7_dot_loop<9u, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                case 10u:
                    qwen4_v7_dot_loop<10u, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                case 17u:
                    qwen4_v7_dot_loop<17u, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                case 18u:
                    qwen4_v7_dot_loop<18u, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                case 38u:
                    qwen4_v7_dot_loop<38u, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                default:
                    qwen4_v7_dot_loop<0u, false, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
                    break;
                }
            } else {
                qwen4_v7_dot_loop<0u, true, MaxM, IdentityRows, kUseLds>(desc, codes, n_words, rt, n_rt, n_kt, sk_part, sk_splits, lane, m_act, x_u32_base, x_offs, acc, lx);
            }
        };
        struct UseLdsFalse { enum { value = 0 }; };
        struct UseLdsTrue { enum { value = 1 }; };
        uint32_t x_offs[MaxM];
        if (lds_x_buf != nullptr) {
            const uint32_t* lds_u32 = reinterpret_cast<const uint32_t*>(lds_x_buf);
            const uint32_t lds_k_u32 = staged_kt << 2;
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m < m_act) {
                    const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                    const uint32_t r_loc = (lds_rmap != nullptr) ? static_cast<uint32_t>(lds_rmap[xr]) : xr;
                    x_offs[m] = r_loc * lds_k_u32 + (khalf << 1);
                } else {
                    x_offs[m] = 0u;
                }
            }
            dispatch_dot(UseLdsTrue{}, x_offs, lds_u32);
        } else {
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m < m_act) {
                    const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                    x_offs[m] = xr * k_u32 + (khalf << 1);
                } else {
                    x_offs[m] = 0u;
                }
            }
            dispatch_dot(UseLdsFalse{}, x_offs, nullptr);
        }
#else
        uint32_t x_off = sk_part << 2;
        const uint32_t x_step = sk_splits << 2;
        const bool use_lds = AllowLds && (lds_x_buf != nullptr);
        const uint32_t* lds_u32 = reinterpret_cast<const uint32_t*>(lds_x_buf);
        const uint32_t lds_k_u32 = staged_kt << 2;
        if (use_lds) {
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
                uint32_t q03 = 0u, q47 = 0u;
                qwen4_v7_load_decode_pair(desc, codes, is_soa, cid, n_words, kt, rt, n_rt, lane, q03, q47);
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                    const uint2 xv = *reinterpret_cast<const uint2*>(lds_u32 + static_cast<size_t>(xr) * lds_k_u32 + x_off + (khalf << 1));
                    acc[m] = hix2_kir::kir_dot4_i8(q03, xv.x, acc[m]);
                    acc[m] = hix2_kir::kir_dot4_i8(q47, xv.y, acc[m]);
                }
                x_off += x_step;
            }
        } else {
            #pragma unroll 1
            for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
                uint32_t q03 = 0u, q47 = 0u;
                qwen4_v7_load_decode_pair(desc, codes, is_soa, cid, n_words, kt, rt, n_rt, lane, q03, q47);
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                    const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_u32_base + static_cast<size_t>(xr) * k_u32 + x_off + (khalf << 1));
                    acc[m] = hix2_kir::kir_dot4_i8(q03, xv.x, acc[m]);
                    acc[m] = hix2_kir::kir_dot4_i8(q47, xv.y, acc[m]);
                }
                x_off += x_step;
            }
        }
#endif
    } else {
        uint32_t x_off = sk_part << 2;
        const uint32_t x_step = sk_splits << 2;
        #pragma unroll 1
        for (uint32_t kt = sk_part; kt < n_kt; kt += sk_splits) {
            uint32_t q03 = 0u, q47 = 0u;
            qwen4_v7_load_decode_pair(desc, codes, is_soa, cid, n_words, kt, rt, n_rt, lane, q03, q47);
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m >= m_act) break;
                const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_u32_base + static_cast<size_t>(xr) * k_u32 + x_off + (khalf << 1));
                acc[m] = hix2_kir::kir_dot4_i8(q03, xv.x, acc[m]);
                acc[m] = hix2_kir::kir_dot4_i8(q47, xv.y, acc[m]);
            }
            x_off += x_step;
        }
    }

    const float rscale = (partial_out != nullptr) ? 1.0f : qwen4_v7_eff_row_scale(desc, row);
    #pragma unroll
    for (uint32_t m = 0u; m < MaxM; ++m) {
        if (m >= m_act) break;
        const int32_t peer = __shfl_xor(acc[m], 1, 32);
        if (khalf == 0u) {
            const uint32_t xr = IdentityRows ? m : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
            const float val = static_cast<float>(acc[m] + peer) * x_sc_base[xr];
            if (partial_out != nullptr) {
                partial_out[m * partial_stride + ((partial_stride == 1u) ? 0u : row_in)] = val;
            } else {
                const uint32_t orow = IdentityRows ? m : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                const uint32_t raw_row = (x_raw_div > 1u) ? (xr / x_raw_div) : xr;
                float out_val = val * rscale;
                if (x_raw_va != 0ull && desc->k_out != 0u) {
                    out_val += qwen4_v7_outlier_dot_f32(desc, x_raw_va, raw_row, row, k_cols);
                }
                if (!out_f32 && qwen4_v7_is_outer_svh_post_unrot(desc)) {
                    out_val *= kHi2V7OuterSvhFp16Scale;
                }
                qwen4_v7_store_out(
                    out_va,
                    static_cast<uint64_t>(orow) * out_stride + out_off + row,
                    out_val,
                    out_f32);
            }
        }
    }
}

// Single-wave 16-row HI2 v7 GEMM (MaxM token weight reuse, optional split-K).
// Lane mapping matches hi2_v7.hip: row_in = lane >> 1 (0..15), khalf = lane & 1 (0..1).
// When partial_out != nullptr, wave writes float[MaxM][32] partials (unscaled by row_scale)
// into partial_out[m * 32 + row_in] (caller handles __syncthreads() + row_scale epilogue).
template <uint32_t MaxM, bool IdentityRows, bool AllowLds = false>
__device__ __forceinline__ void qwen4_hi2v7_gemm_wave_m(
    G_CPTR(Hix2Hi2V7Desc) desc,
    uint32_t rt,
    uint32_t m_act,
    uint64_t xrp,
    uint64_t orp,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t out_va,
    uint32_t out_stride,
    uint64_t out_off,
    bool out_f32,
    uint32_t lane,
    uint32_t sk_part = 0u,
    uint32_t sk_splits = 1u,
    float* partial_out = nullptr,
    uint64_t x_raw_va = 0ull,
    uint32_t x_raw_div = 1u,
    const uint4* lds_x_buf = nullptr,
    uint32_t staged_kt = 0u,
    const uint8_t* lds_rmap = nullptr,
    uint32_t partial_stride = 32u) {
    const uint32_t n_rt = hix2_readfirst_u32(desc->r_total) >> 4;
    if (rt >= n_rt || m_act == 0u) return;
    const uint32_t k_cols = hix2_readfirst_u32(desc->k_cols);
    const uint32_t n_kt = k_cols >> 4;
    const uint32_t cid = hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid));
    const uint32_t n_words = hix2_readfirst_u32(desc->n_words);
    const bool is_soa = ((hix2_readfirst_u32(desc->flags) & HIX2_HI2V7_FLAG_SOA) != 0u);

    if constexpr (hix2_kir::kTargetArch.has_wmma_i8) {
        if (!is_soa && hix2_readfirst_u32(desc->blk_k) == 0u) {
            if (cid == HIX2_HI2V7_CID_PLAIN8 && ((hix2_readfirst_u32(static_cast<uint32_t>(desc->codes_va)) & 15u) == 0u)) {
                qwen4_v7_plain8_aos_wmma_wave<MaxM, IdentityRows, AllowLds>(
                    desc, rt, n_rt, n_kt, k_cols, m_act, xrp, orp,
                    x_i8_va, x_sc_va, out_va, out_stride, out_off, out_f32,
                    lane, sk_part, sk_splits, partial_out, x_raw_va, x_raw_div,
                    lds_x_buf, staged_kt);
                return;
            }
#if defined(HIX2_QWEN4_HI2V7_VERIFY_MOE)
            if (cid == 9u || cid == 10u || cid == 17u || cid == 18u || cid == 38u) {
                G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
                int32_t wacc[(MaxM + 1u) >> 1];
                switch (cid) {
                case 9u:
                    qwen4_v7_aos_wmma_loop<9u, MaxM, IdentityRows>(codes, n_words, rt, n_rt, n_kt, k_cols, m_act, xrp, x_i8_va, lane, sk_part, sk_splits, wacc);
                    break;
                case 10u:
                    qwen4_v7_aos_wmma_loop<10u, MaxM, IdentityRows>(codes, n_words, rt, n_rt, n_kt, k_cols, m_act, xrp, x_i8_va, lane, sk_part, sk_splits, wacc);
                    break;
                case 17u:
                    qwen4_v7_aos_wmma_loop<17u, MaxM, IdentityRows>(codes, n_words, rt, n_rt, n_kt, k_cols, m_act, xrp, x_i8_va, lane, sk_part, sk_splits, wacc);
                    break;
                case 18u:
                    qwen4_v7_aos_wmma_loop<18u, MaxM, IdentityRows>(codes, n_words, rt, n_rt, n_kt, k_cols, m_act, xrp, x_i8_va, lane, sk_part, sk_splits, wacc);
                    break;
                default:
                    qwen4_v7_aos_wmma_loop<38u, MaxM, IdentityRows>(codes, n_words, rt, n_rt, n_kt, k_cols, m_act, xrp, x_i8_va, lane, sk_part, sk_splits, wacc);
                    break;
                }
                qwen4_v7_store_wmma_epilogue<MaxM, IdentityRows>(
                    desc, rt, k_cols, m_act, xrp, orp, x_sc_va, out_va, out_stride, out_off,
                    out_f32, lane, partial_out, x_raw_va, x_raw_div, wacc);
                return;
            }
#endif
        }
    }

    qwen4_hi2v7_gemm_wave_m_fallback<MaxM, IdentityRows, AllowLds>(
        desc, rt, n_rt, n_kt, k_cols, cid, n_words, is_soa, m_act, xrp, orp,
        x_i8_va, x_sc_va, out_va, out_stride, out_off, out_f32,
        lane, sk_part, sk_splits, partial_out, x_raw_va, x_raw_div,
        lds_x_buf, staged_kt, lds_rmap, partial_stride);
}

template <typename Fn>
__device__ __forceinline__ bool qwen4_hi2v7_try_stage_x_lds(
    uint32_t tot_tasks,
    uint32_t wave,
    uint32_t lane,
    uint4* lds_x_buf,
    uint32_t lds_x_cap_u4,
    bool uniform_x_i8,
    Fn&& resolve_m_task,
    uint32_t& out_kt) {
    out_kt = 0u;
    if (!uniform_x_i8 || lds_x_buf == nullptr || tot_tasks == 0u) return false;
    uint64_t d0 = 0ull, xi0 = 0ull, xs0 = 0ull, ov0 = 0ull, oo0 = 0ull, xr0 = 0ull, or0 = 0ull;
    uint32_t os0 = 0u, b0 = 0u, m0 = 0u;
    bool f0 = false;
    resolve_m_task(0u, d0, xi0, xs0, ov0, os0, oo0, f0, b0, m0, xr0, or0);
    const uint32_t kt0 = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(d0)->k_cols >> 4;
    const uint32_t tot_x4 = m0 * kt0;
    if (xi0 == 0ull || kt0 == 0u || tot_x4 > lds_x_cap_u4) return false;
    G_CPTR(uint4) src_x4 = reinterpret_cast<G_CPTR(uint4)>(xi0);
    const uint32_t tid = wave * 32u + lane;
    for (uint32_t i = tid; i < tot_x4; i += static_cast<uint32_t>(kQwen4MegaWaves) * 32u) {
        lds_x_buf[i] = src_x4[i];
    }
    __syncthreads();
    out_kt = kt0;
    return true;
}

template <uint32_t MaxM, bool IdentityRows, bool AllowLds = false, typename Fn>
__device__ __forceinline__ void qwen4_hi2v7_gemm_wave_m_dispatch(
    uint32_t tot_rt,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_m_task,
    uint4* lds_x_buf = nullptr,
    uint32_t lds_x_cap_u4 = 0u,
    bool uniform_x_i8 = false) {
    constexpr bool kDoLds = IdentityRows && AllowLds && (MaxM <= 6u);
    uint32_t out_kt = 0u;
    const bool use_staged_x = kDoLds && qwen4_hi2v7_try_stage_x_lds(
        tot_rt, wave, lane, lds_x_buf, lds_x_cap_u4, uniform_x_i8, resolve_m_task, out_kt);
    const uint4* const use_lds = (kDoLds && use_staged_x) ? lds_x_buf : nullptr;
    const uint32_t staged_kt = (kDoLds && use_staged_x) ? out_kt : 0u;
    const uint32_t total_waves = mega_ctas * static_cast<uint32_t>(kQwen4MegaWaves);
    const uint32_t g_wave = cta * static_cast<uint32_t>(kQwen4MegaWaves) + wave;
    #pragma unroll 1
    for (uint32_t rt = g_wave; rt < tot_rt; rt += total_waves) {
        uint64_t d_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull, xrp = 0ull, orp = 0ull;
        uint32_t blk = 0u, ostride = 0u, m_act = 0u;
        bool f32 = false;
        resolve_m_task(rt, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
        G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(d_va);
        qwen4_hi2v7_gemm_wave_m<MaxM, IdentityRows, kDoLds>(
            desc, blk, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
            0u, 1u, nullptr, 0ull, 1u, use_lds, staged_kt);
    }
}

// Split-K=StaticSplits (2 or 4) wave dispatch for small dense HI2 v7 projections.
// Uses tile_f32[wave][m][0..15] inside smem.sk.v6_non_soa.tile_f32 (already 8 * MaxM * 32 floats!).
// Optionally stages quantized activations into smem.sk.v6_non_soa.x_i8 (0 extra LDS bytes).
template <uint32_t MaxM, bool IdentityRows, uint32_t StaticSplits = 4u, typename Fn>
__device__ __forceinline__ void qwen4_hi2v7_gemm_sk_slice_dispatch(
    float (*tile_f32)[MaxM][32],
    uint32_t tot_rt,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_m_task,
    uint4* lds_x_buf = nullptr,
    uint32_t lds_x_cap_u4 = 0u,
    bool uniform_x_i8 = false) {
    static_assert(StaticSplits == 2u || StaticSplits == 4u, "StaticSplits must be 2 or 4");
    constexpr bool kAllowSkLds = IdentityRows && (MaxM <= 6u);
    uint32_t out_kt = 0u;
    const bool use_staged_x = kAllowSkLds && qwen4_hi2v7_try_stage_x_lds(
        tot_rt, wave, lane, lds_x_buf, lds_x_cap_u4, uniform_x_i8, resolve_m_task, out_kt);
    const uint4* const use_lds = (kAllowSkLds && use_staged_x) ? lds_x_buf : nullptr;
    const uint32_t staged_kt = (kAllowSkLds && use_staged_x) ? out_kt : 0u;
    constexpr uint32_t kShift = (StaticSplits == 4u) ? 2u : 1u;
    constexpr uint32_t kTasksPerCta = static_cast<uint32_t>(kQwen4MegaWaves) / StaticSplits;
    constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
    constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;

    const uint32_t sk_part = wave & (StaticSplits - 1u);
    const uint32_t cta_stride = mega_ctas * kTasksPerCta;
    const uint32_t n_iters = (tot_rt + cta_stride - 1u) / cta_stride;

    #pragma unroll 1
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t unit = (it * mega_ctas + cta) * kTasksPerCta + (wave >> kShift);
        const bool active = (unit < tot_rt);
        if (active) {
            uint64_t d_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull, xrp = 0ull, orp = 0ull;
            uint32_t blk = 0u, ostride = 0u, m_act = 0u;
            bool f32 = false;
            resolve_m_task(unit, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
            G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(d_va);
            qwen4_hi2v7_gemm_wave_m<MaxM, IdentityRows, kAllowSkLds>(
                desc, blk, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                sk_part, StaticSplits, &tile_f32[wave][0][0], 0ull, 1u, use_lds, staged_kt);
        }
        __syncthreads();
        if (active && sk_part == 0u && lane < 16u) {
            uint64_t d_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull, xrp = 0ull, orp = 0ull;
            uint32_t blk = 0u, ostride = 0u, m_act = 0u;
            bool f32 = false;
            resolve_m_task(unit, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
            G_CPTR(Hix2Hi2V7Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V7Desc)>(d_va);
            const uint32_t row = (blk << 4) + lane;
            if (row < desc->r_total) {
                const float rscale = (desc->uniform_cid == HIX2_HI2V7_CID_DRAFT_U2)
                    ? ((desc->qad_scale_mult_va != 0ull)
                        ? reinterpret_cast<G_CPTR(float)>(desc->qad_scale_mult_va)[row]
                        : 1.0f)
                    : qwen4_v7_eff_row_scale(desc, row);
                const uint32_t grp_base = wave & ~(StaticSplits - 1u);
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (m >= m_act) break;
                    float sum = 0.0f;
                    #pragma unroll
                    for (uint32_t p = 0u; p < StaticSplits; ++p) {
                        sum += tile_f32[grp_base + p][m][lane];
                    }
                    const uint32_t orow = IdentityRows ? m : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                    float out_val = sum * rscale;
                    if (!f32 && qwen4_v7_is_outer_svh_post_unrot(desc)) {
                        out_val *= kHi2V7OuterSvhFp16Scale;
                    }
                    qwen4_v7_store_out(
                        ova,
                        static_cast<uint64_t>(orow) * ostride + ooff + row,
                        out_val,
                        f32);
                }
            }
        }
        __syncthreads();
    }
}
