#pragma once
// Shared FITQ 2.0 Wave32 helpers for Qwen4 megakernels (decode, sliced verify, MoE verify).
// Zero duplicated decode logic: delegates all weight decoding, dot products, FWHT, and
// blk128 activation quantization to kernels/hip/quant/hix2_kir_fitq2.h.

#include "../quant/hix2_kir_fitq2.h"
#include "hix2_qwen4_verify_helpers.h"

__device__ __forceinline__ void qwen4_fitq2_quant_blk128_packed_row(
    uint64_t x_va,
    uint32_t x_stride_elems,
    uint32_t pid_in,
    uint32_t pid_out,
    uint64_t sign_in_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t k_cols,
    uint32_t rot_in,
    uint32_t sw_mode) {
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(pid_in) * x_stride_elems;
    G_CPTR(uint16_t) up = (sw_mode == HIX2_ACT_SWIGLU_PLAIN) ? (gp + k_cols) : nullptr;
    G_CPTR(uint32_t) sig = (rot_in > 1u && sign_in_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(sign_in_va) : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(out_i8_va) + (static_cast<uint64_t>(pid_out) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(out_sc_va) + static_cast<uint64_t>(pid_out) * (2u * k_blk);
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(out_sc_row + k_blk);
    const uint32_t eff_rot = (rot_in > 1u) ? rot_in : 1u;

    for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
        const uint32_t col = kb * 128u + lane * 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (col + 3u < k_cols) {
            const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + col);
            hix2_unpack_h2_word(gv.x, v[0], v[1]);
            hix2_unpack_h2_word(gv.y, v[2], v[3]);
            if (up != nullptr) {
                float u[4];
                const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + col);
                hix2_unpack_h2_word(uv.x, u[0], u[1]);
                hix2_unpack_h2_word(uv.y, u[2], u[3]);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    v[i] = (v[i] / (1.0f + expf(-v[i]))) * u[i];
                }
            }
            if (sig != nullptr) {
                const uint32_t sw = sig[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
            }
        }
        if (eff_rot > 1u) {
            hix2_fwht_block_wave32_regs(v, lane, eff_rot);
        }
        hix2_kir::kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
    }
}

__device__ __forceinline__ void qwen4_fitq2_unrot_rows_desc(
    uint64_t va,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t row_stride_elems,
    uint64_t desc_va,
    bool is_f32,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(desc_va);
    const uint32_t rot_out = desc->rot_out;
    if (rot_out <= 1u) return;
    G_CPTR(uint32_t) osig = (desc->out_signs_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(desc->out_signs_va)
        : nullptr;
    const uint32_t tiles = (n_cols + 127u) >> 7;
    const uint32_t tot_tiles = m_rows * tiles;
    for (uint32_t tr = global_wave; tr < tot_tiles; tr += total_waves) {
        const uint32_t t_row = tr / tiles;
        const uint32_t t = tr - t_row * tiles;
        const uint32_t col = t * 128u + lane * 4u;
        const uint64_t elem_off = static_cast<uint64_t>(t_row) * row_stride_elems + col;
        const bool valid = (col + 3u < n_cols);
        hix2_kir::kir_unrot_out_128_tile<false, hix2_kir::KirSignMode::SignWordPtr>(
            va, va, nullptr, elem_off, col, 0u, 0u, is_f32 ? 1u : 0u, lane, rot_out, osig, valid);
    }
}

__device__ __forceinline__ void qwen4_fitq2_fused_m3_m4_row(
    uint64_t x_va,
    uint32_t x_stride_elems,
    uint32_t row_idx,
    uint32_t g_rot,
    uint64_t g_osig_va,
    uint32_t u_rot,
    uint64_t u_osig_va,
    uint64_t in_sig_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t k_cols,
    uint32_t in_rot) {
    const uint32_t tid = hix2_phase_u32(static_cast<uint32_t>(threadIdx.x));
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(row_idx) * x_stride_elems;
    G_CPTR(uint16_t) up = gp + k_cols;
    G_CPTR(uint32_t) g_osig = (g_rot > 1u && g_osig_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(g_osig_va) : nullptr;
    G_CPTR(uint32_t) u_osig = (u_rot > 1u && u_osig_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(u_osig_va) : nullptr;
    G_CPTR(uint32_t) in_sig = (in_rot > 1u && in_sig_va != 0ull) ? reinterpret_cast<G_CPTR(uint32_t)>(in_sig_va) : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(out_i8_va) + (static_cast<uint64_t>(row_idx) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(out_sc_va) + static_cast<uint64_t>(row_idx) * (2u * k_blk);
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(out_sc_row + k_blk);

    for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
        const uint32_t col = kb * 128u + lane * 4u;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (col + 3u < k_cols) {
            float gf[4], uf[4];
            const uint2 gv = *reinterpret_cast<G_CPTR(uint2)>(gp + col);
            hix2_unpack_h2_word(gv.x, gf[0], gf[1]);
            hix2_unpack_h2_word(gv.y, gf[2], gf[3]);
            if (g_rot > 1u) {
                hix2_fwht_block_wave32_regs(gf, lane, g_rot);
                if (g_osig != nullptr) {
                    const uint32_t sw = g_osig[col >> 5];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) gf[i] = hix2_round_f16_f(hix2_apply_sign_word(gf[i], sw, col + i));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) gf[i] = hix2_round_f16_f(gf[i]);
                }
            }
            const uint2 uv = *reinterpret_cast<G_CPTR(uint2)>(up + col);
            hix2_unpack_h2_word(uv.x, uf[0], uf[1]);
            hix2_unpack_h2_word(uv.y, uf[2], uf[3]);
            if (u_rot > 1u) {
                hix2_fwht_block_wave32_regs(uf, lane, u_rot);
                if (u_osig != nullptr) {
                    const uint32_t sw = u_osig[col >> 5];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) uf[i] = hix2_round_f16_f(hix2_apply_sign_word(uf[i], sw, col + i));
                } else {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) uf[i] = hix2_round_f16_f(uf[i]);
                }
            }
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                v[i] = (gf[i] / (1.0f + expf(-gf[i]))) * uf[i];
            }
            if (in_sig != nullptr) {
                const uint32_t sw = in_sig[col >> 5];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) v[i] = hix2_apply_sign_word(v[i], sw, col + i);
            }
        }
        if (in_rot > 1u) {
            hix2_fwht_block_wave32_regs(v, lane, in_rot);
        }
        hix2_kir::kir_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
    }
}

template <uint32_t CodeId, uint32_t MaxM, bool IdentityRows = false, uint32_t OutAccStride = 1u, bool PrefetchV4Lo = false, bool AllowLds = true>
__device__ __forceinline__ void qwen4_fitq2_gemm_wave_accum_m(
    G_CPTR(Hix2FitqDesc) desc,
    uint32_t code,
    uint32_t rt,
    uint32_t half,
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
    const uint4* __restrict__ lds_xi = nullptr,
    uint32_t lds_row_u4 = 0u,
    uint32_t sk_part = 0u,
    uint32_t s_splits = 1u,
    float* out_acc = nullptr,
    const uint8_t* __restrict__ lds_row_map = nullptr) {
    constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
    constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t r = lane & 15u;
    const uint32_t half_base = lane & 16u;
    const uint32_t tile_r = rt * 4u + half * 2u + (lane >> 4);
    const uint32_t col = rt * 64u + half * 32u + lane;
    const uint32_t n_rt_16 = r_total >> 4;
    if (tile_r >= n_rt_16 || col >= r_total) return;

    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t xsc_stride = 2u * k_blk;
    const float unit = hix2_kir::fitq2_desc_unit<CodeId>(desc);
    const bool is_v4 = hix2_kir::fitq2_is_v4_template<CodeId>();
    const hix2_kir::Fitq2V4Dyn dyn = is_v4
        ? hix2_kir::fitq2_make_v4_dyn<CodeId>(code)
        : hix2_kir::Fitq2V4Dyn{0u, 0.0f};
    const hix2_kir::Fitq2LanePlan plan = is_v4
        ? hix2_kir::fitq2_make_lane_plan_v4(r, half_base, dyn)
        : hix2_kir::fitq2_make_lane_plan<CodeId>(r, half_base);

    G_CPTR(uint32_t) qdata_u32 = reinterpret_cast<G_CPTR(uint32_t)>(desc->qdata_va);
    G_CPTR(float) eff_scale_p = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
    G_CPTR(uint4) xi_base = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(x_sc_va);

    // Keep row stride in VGPR to prevent LLVM from hoisting MaxM 64-bit SGPR pointers.
    uint32_t k_tiles_v = k_tiles;
    uint32_t xsc_stride_v = xsc_stride;
    asm volatile("" : "+v"(k_tiles_v), "+v"(xsc_stride_v));

    float acc_f32[MaxM];
    #pragma unroll
    for (uint32_t m = 0u; m < MaxM; ++m) acc_f32[m] = 0.0f;

    constexpr bool kUsePfV4Lo = PrefetchV4Lo && (CodeId == hix2_kir::kFitq2V4LoId);
    const uint64_t w_stride = static_cast<uint64_t>(n_rt_16) * dyn.w();
    #pragma unroll 1
    for (uint32_t kb = sk_part; kb < k_blk; kb += s_splits) {
        const uint32_t kt_begin = kb * 8u;
        const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
        int32_t blk_dot[MaxM];
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) blk_dot[m] = 0;
        G_CPTR(uint32_t) pf_ptr = nullptr;
        hix2_kir::Fitq2LoWords pf_next = {};
        if constexpr (kUsePfV4Lo) {
            if (kt_begin < kt_end) {
                pf_ptr = qdata_u32 + static_cast<uint64_t>(kt_begin) * w_stride + static_cast<uint64_t>(tile_r) * dyn.w();
                pf_next = hix2_kir::fitq2_next_lo(pf_ptr, r, dyn);
            }
        }
        #pragma unroll 1
        for (uint32_t kt_cur = kt_begin; kt_cur < kt_end; ++kt_cur) {
            uint32_t q[4];
            if constexpr (kUsePfV4Lo) {
                const hix2_kir::Fitq2LoWords pf_cur = pf_next;
                if (kt_cur + 1u < kt_end) {
                    pf_ptr += w_stride;
                    pf_next = hix2_kir::fitq2_next_lo(pf_ptr, r, dyn);
                }
                hix2_kir::fitq2_decode_tile_row_v4<CodeId, false, false, true, true>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, r, half_base, plan, dyn, 0u, q, pf_cur);
            } else if constexpr (hix2_kir::fitq2_is_v4_template<CodeId>()) {
                hix2_kir::fitq2_decode_tile_row_v4<CodeId, false, false, (MaxM <= 6u) || !IdentityRows>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, r, half_base, plan, dyn, 0u, q);
            } else {
                hix2_kir::fitq2_decode_tile_row<CodeId, false, false>(
                    qdata_u32, tile_r, n_rt_16, kt_cur, k_cols, r, half_base, plan, q);
            }
            constexpr uint32_t kBatch = (MaxM <= 6u) ? (IdentityRows ? 2u : 4u) : (IdentityRows ? 1u : 2u);
            #pragma unroll
            for (uint32_t m0 = 0u; m0 < MaxM; m0 += kBatch) {
                uint4 xv[kBatch];
            if constexpr (AllowLds) {
                if (lds_xi != nullptr) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < kBatch; ++j) {
                        const uint32_t m = m0 + j;
                        if (m < MaxM && m < m_act) {
                            const uint32_t xr = IdentityRows
                                ? m
                                : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                            const uint32_t lr = (!IdentityRows && lds_row_map != nullptr)
                                ? static_cast<uint32_t>(lds_row_map[xr])
                                : xr;
                            xv[j] = lds_xi[lr * lds_row_u4 + kt_cur];
                        }
                    }
                } else if constexpr (IdentityRows) {
                    const uint4* __restrict__ xi_p = reinterpret_cast<const uint4* __restrict__>(xi_base + kt_cur);
                    #pragma unroll
                    for (uint32_t j = 0u; j < kBatch; ++j) {
                        const uint32_t m = m0 + j;
                        if (m < MaxM && m < m_act) xv[j] = xi_p[static_cast<uint64_t>(m) * k_tiles_v];
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < kBatch; ++j) {
                        const uint32_t m = m0 + j;
                        if (m < MaxM && m < m_act) {
                            uint32_t xr_v = static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                            asm volatile("" : "+v"(xr_v));
                            xv[j] = xi_base[static_cast<uint64_t>(xr_v) * k_tiles_v + kt_cur];
                        }
                    }
                }
            } else if constexpr (IdentityRows) {
                const uint4* __restrict__ xi_p = reinterpret_cast<const uint4* __restrict__>(xi_base + kt_cur);
                #pragma unroll
                for (uint32_t j = 0u; j < kBatch; ++j) {
                    const uint32_t m = m0 + j;
                    if (m < MaxM && m < m_act) xv[j] = xi_p[static_cast<uint64_t>(m) * k_tiles_v];
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < kBatch; ++j) {
                    const uint32_t m = m0 + j;
                    if (m < MaxM && m < m_act) {
                        uint32_t xr_v = static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                        asm volatile("" : "+v"(xr_v));
                        xv[j] = xi_base[static_cast<uint64_t>(xr_v) * k_tiles_v + kt_cur];
                    }
                }
            }
                #pragma unroll
                for (uint32_t j = 0u; j < kBatch; ++j) {
                    const uint32_t m = m0 + j;
                    if (m < MaxM && m < m_act) {
                        blk_dot[m] += hix2_kir::fitq_dot16_u4(q, xv[j]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (m < m_act) {
                uint32_t xr_v = IdentityRows
                    ? m
                    : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                asm volatile("" : "+v"(xr_v));
                G_CPTR(float) sc_row = xsc_base + static_cast<uint64_t>(xr_v) * xsc_stride_v;
                const float xsc = sc_row[kb];
                const int32_t xsum = reinterpret_cast<G_CPTR(int32_t)>(sc_row + k_blk)[kb];
                acc_f32[m] += hix2_kir::fitq2_blk_contrib<CodeId>(blk_dot[m], unit, xsc, xsum, dyn.kShiftC);
            }
        }
    }

    if (s_splits > 1u && out_acc != nullptr) {
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) out_acc[m * OutAccStride] = acc_f32[m];
    } else {
        const float s_row = eff_scale_p[col];
        uint32_t out_stride_v = out_stride;
        asm volatile("" : "+v"(out_stride_v));
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (m < m_act) {
                const uint32_t orow = IdentityRows
                    ? m
                    : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                const uint64_t dst_i = static_cast<uint64_t>(orow) * out_stride_v + out_off + col;
                const float prod = acc_f32[m] * s_row;
                if (out_f32) {
                    reinterpret_cast<G_PTR(float)>(out_va)[dst_i] = prod;
                } else {
                    reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_i] = hix2_f2h_bits(prod);
                }
            }
        }
    }
}

template <uint32_t MaxM, bool IdentityRows = false, bool AllowLds = true>
__device__ __forceinline__ void qwen4_fitq2_plain8_gemm_wave_m(
    G_CPTR(Hix2FitqDesc) desc,
    uint32_t rt,
    uint32_t half,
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
    uint32_t row_part = 0u,
    uint32_t row_splits = 1u,
    const uint4* __restrict__ lds_xi = nullptr,
    uint32_t lds_row_u4 = 0u) {
    constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
    constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t xsc_stride = 2u * k_blk;
    const uint32_t lane16 = lane & 15u;
    const uint32_t pair_r = lane16 >> 3;
    const uint32_t kt_sub = lane16 & 7u;
    const uint32_t w_row_half = lane >> 4;
    const uint32_t row_base = rt * 64u + half * 32u + w_row_half * 16u;
    const bool want_self = (pair_r == (lane16 & 1u));
    const uint32_t col = rt * 64u + half * 32u + lane;

    G_CPTR(uint4) qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(desc->qdata_va);
    G_CPTR(float) eff_scale_p = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
    G_CPTR(uint4) xi_base = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(x_sc_va);

    uint32_t k_tiles_v = k_tiles;
    uint32_t xsc_stride_v = xsc_stride;
    uint32_t out_stride_v = out_stride;
    asm volatile("" : "+v"(k_tiles_v), "+v"(xsc_stride_v), "+v"(out_stride_v));

    constexpr uint32_t kRowPairs = (IdentityRows && MaxM > 6u) ? 1u : 2u;
    uint32_t rr_start = row_part * kRowPairs;
    uint32_t rr_step = row_splits * kRowPairs;
    asm volatile("" : "+v"(rr_start), "+v"(rr_step));
    #pragma unroll 1
    for (uint32_t rr0 = rr_start; rr0 < 8u; rr0 += rr_step) {
        float acc_f32[kRowPairs][MaxM];
        #pragma unroll
        for (uint32_t j = 0u; j < kRowPairs; ++j) {
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) acc_f32[j][m] = 0.0f;
        }
        const uint32_t r0 = row_base + (rr0 + 0u) * 2u + pair_r;
        const uint32_t r1 = row_base + (rr0 + 1u) * 2u + pair_r;
        const bool v0 = (r0 < r_total);
        const bool v1 = (kRowPairs > 1u) && (r1 < r_total);
        G_CPTR(uint4) w_row0 = qdata_v4 + static_cast<uint64_t>(r0) * k_tiles;
        G_CPTR(uint4) w_row1 = qdata_v4 + static_cast<uint64_t>(r1) * k_tiles;
        #pragma unroll 1
        for (uint32_t kb = 0u; kb < k_blk; ++kb) {
            const uint32_t kt = kb * 8u + kt_sub;
            if (kt < k_tiles) {
                uint32_t qw0[4] = {0u, 0u, 0u, 0u};
                uint32_t qw1[4] = {0u, 0u, 0u, 0u};
                if (v0) {
                    const uint4 wv = w_row0[kt];
                    qw0[0] = wv.x ^ 0x80808080u; qw0[1] = wv.y ^ 0x80808080u;
                    qw0[2] = wv.z ^ 0x80808080u; qw0[3] = wv.w ^ 0x80808080u;
                }
                if constexpr (kRowPairs > 1u) {
                    if (v1) {
                        const uint4 wv = w_row1[kt];
                        qw1[0] = wv.x ^ 0x80808080u; qw1[1] = wv.y ^ 0x80808080u;
                        qw1[2] = wv.z ^ 0x80808080u; qw1[3] = wv.w ^ 0x80808080u;
                    }
                }
                constexpr uint32_t kBatch = (MaxM <= 6u) ? (IdentityRows ? 2u : 4u) : (IdentityRows ? 1u : 2u);
                #pragma unroll
                for (uint32_t m0 = 0u; m0 < MaxM; m0 += kBatch) {
                    uint4 xv_b[kBatch];
                    float xsc_b[kBatch];
                    #pragma unroll
                    for (uint32_t j = 0u; j < kBatch; ++j) {
                        const uint32_t m = m0 + j;
                        if (m < MaxM && m < m_act) {
                            uint32_t xr_v = IdentityRows
                                ? m
                                : static_cast<uint32_t>((xrp >> (m * kPackBits)) & kPackMask);
                            if constexpr (AllowLds) {
                                if (lds_xi != nullptr) {
                                    xv_b[j] = lds_xi[xr_v * lds_row_u4 + kt];
                                } else {
                                    asm volatile("" : "+v"(xr_v));
                                    xv_b[j] = xi_base[static_cast<uint64_t>(xr_v) * k_tiles_v + kt];
                                }
                            } else {
                                asm volatile("" : "+v"(xr_v));
                                xv_b[j] = xi_base[static_cast<uint64_t>(xr_v) * k_tiles_v + kt];
                            }
                            xsc_b[j] = xsc_base[static_cast<uint64_t>(xr_v) * xsc_stride_v + kb];
                        }
                    }
                    #pragma unroll
                    for (uint32_t j = 0u; j < kBatch; ++j) {
                        const uint32_t m = m0 + j;
                        if (m < MaxM && m < m_act) {
                            if (v0) acc_f32[0][m] += static_cast<float>(hix2_kir::fitq_dot16_u4(qw0, xv_b[j])) * xsc_b[j];
                            if constexpr (kRowPairs > 1u) {
                                if (v1) acc_f32[1][m] += static_cast<float>(hix2_kir::fitq_dot16_u4(qw1, xv_b[j])) * xsc_b[j];
                            }
                        }
                    }
                }
            }
        }
        const float s_row = (col < r_total) ? eff_scale_p[col] : 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < kRowPairs; ++j) {
            const uint32_t rr_pair = rr0 + j;
            #pragma unroll
            for (uint32_t m = 0u; m < MaxM; ++m) {
                if (m < m_act) {
                    float s = acc_f32[j][m];
                    s += hix2_shfl_xor_f32<4>(s);
                    s += hix2_shfl_xor_f32<2>(s);
                    s += hix2_shfl_xor_f32<1>(s);
                    const float other = hix2_shfl_xor_f32<8>(s);
                    if ((lane16 >> 1) == rr_pair && col < r_total) {
                        const uint32_t orow = IdentityRows
                            ? m
                            : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                        const uint64_t dst_i = static_cast<uint64_t>(orow) * out_stride_v + out_off + col;
                        const float prod = (want_self ? s : other) * s_row;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(out_va)[dst_i] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(out_va)[dst_i] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
}

template <typename Fn>
__device__ __forceinline__ bool qwen4_fitq2_try_stage_x_lds(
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
    const uint32_t kt0 = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(d0)->k_cols >> 4;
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

template <uint32_t MaxM, bool IdentityRows = false, bool AllowLds = true, typename Fn>
__device__ __forceinline__ void qwen4_fitq2_gemm_wave_m_dispatch(
    uint32_t tot_tasks,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_m_task,
    uint4* lds_x_buf = nullptr,
    uint32_t lds_x_cap_u4 = 0u,
    bool uniform_x_i8 = false) {
    constexpr bool kDoLds = IdentityRows && AllowLds;
    uint32_t out_kt = 0u;
    const bool use_staged_x = kDoLds && qwen4_fitq2_try_stage_x_lds(
        tot_tasks, wave, lane, lds_x_buf, lds_x_cap_u4, uniform_x_i8, resolve_m_task, out_kt);
    const uint4* const use_lds = (kDoLds && use_staged_x) ? lds_x_buf : nullptr;
    const uint32_t staged_kt = (kDoLds && use_staged_x) ? out_kt : 0u;
    const uint32_t tot_halves = tot_tasks * 2u;
    const uint32_t total_waves = mega_ctas * static_cast<uint32_t>(kQwen4MegaWaves);
    const uint32_t g_wave = cta * static_cast<uint32_t>(kQwen4MegaWaves) + wave;
    #pragma unroll 1
    for (uint32_t gh = g_wave; gh < tot_halves; gh += total_waves) {
        const uint32_t unit = gh >> 1;
        const uint32_t half = gh & 1u;
        uint64_t d_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull, xrp = 0ull, orp = 0ull;
        uint32_t ostride = 0u, blk = 0u, m_act = 0u;
        bool f32 = false;
        resolve_m_task(unit, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
        G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(d_va);
        const uint32_t code = desc->code;
        if (code == HIX2_FITQ_CODE_V2_PLAIN8) {
            qwen4_fitq2_plain8_gemm_wave_m<MaxM, IdentityRows, kDoLds>(
                desc, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                0u, 1u, use_lds, staged_kt);
        } else if (code == HIX2_FITQ_CODE_FQ6) {
            qwen4_fitq2_gemm_wave_accum_m<HIX2_FITQ_CODE_FQ6, MaxM, IdentityRows, 1u, false, kDoLds>(
                desc, code, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                use_lds, staged_kt);
        } else if (hix2_kir::fitq2_matches_code<hix2_kir::kFitq2V4LoId>(code)) {
            qwen4_fitq2_gemm_wave_accum_m<hix2_kir::kFitq2V4LoId, MaxM, IdentityRows, 1u, false, kDoLds>(
                desc, code, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                use_lds, staged_kt);
        } else if (hix2_kir::fitq2_matches_code<hix2_kir::kFitq2V4HiId>(code)) {
            qwen4_fitq2_gemm_wave_accum_m<hix2_kir::kFitq2V4HiId, MaxM, IdentityRows, 1u, false, kDoLds>(
                desc, code, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                use_lds, staged_kt);
        }
    }
}

// Same-CTA Split-K dispatcher for FITQ 2.0 sliced megakernels (gdn_qkv/z, qsa_q/k/v, o_proj, lm_head).
// Writes partials directly into caller-provided tile_f32[kQwen4MegaWaves][MaxM][32] LDS (zero extra VGPRs, 1 barrier).
// Optionally stages quantized activations into caller-provided lds_x_buf (smem.sk.v6_non_soa.x_i8, 0 extra LDS).
// Use StaticSplits=0 for adaptive 8/4/2/1, StaticSplits=4 or 8 to keep GDN/QSA slices compact (<128 KiB, 0 s_getpc).
template <uint32_t MaxM, bool IdentityRows = true, bool AllowPlain8 = true, uint32_t StaticSplits = 0u, typename Fn>
__device__ __forceinline__ void qwen4_fitq2_gemm_sk_slice_dispatch(
    float (*tile_f32)[MaxM][32],
    uint32_t tot_tasks,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    Fn&& resolve_m_task,
    uint4* lds_x_buf = nullptr,
    uint32_t lds_x_cap_u4 = 0u,
    bool uniform_x_i8 = false) {
    constexpr bool kAllowSkLds = IdentityRows && (MaxM <= 6u);
    uint32_t staged_kt = 0u;
    const bool use_staged_x = kAllowSkLds && qwen4_fitq2_try_stage_x_lds(
        tot_tasks, wave, lane, lds_x_buf, lds_x_cap_u4, uniform_x_i8, resolve_m_task, staged_kt);
    const uint32_t tot_halves = tot_tasks * 2u;
    const uint32_t s_shift = (StaticSplits == 8u) ? 3u
        : ((StaticSplits == 4u) ? 2u
        : ((tot_halves <= mega_ctas) ? 3u
        : ((tot_halves <= mega_ctas * 2u) ? 2u
        : ((tot_halves <= mega_ctas * 4u) ? 1u : 0u))));
    const uint32_t s_splits = (StaticSplits > 0u) ? StaticSplits : (1u << s_shift);
    const uint32_t tasks_per_cta = (StaticSplits > 0u)
        ? (static_cast<uint32_t>(kQwen4MegaWaves) / StaticSplits)
        : (static_cast<uint32_t>(kQwen4MegaWaves) >> s_shift);
    const uint32_t sk_part = wave & (s_splits - 1u);
    const uint32_t cta_stride = mega_ctas * tasks_per_cta;
    const uint32_t n_iters = (tot_halves + cta_stride - 1u) / cta_stride;
    constexpr uint32_t kPackBits = (MaxM > 6u) ? 8u : 10u;
    constexpr uint64_t kPackMask = (1ull << kPackBits) - 1ull;

    #pragma unroll 1
    for (uint32_t it_k = 0u; it_k < n_iters; ++it_k) {
        const uint32_t gh = (it_k * mega_ctas + cta) * tasks_per_cta + (wave >> s_shift);
        const bool active_gh = (gh < tot_halves);
        bool do_red = false;
        if (active_gh) {
            const uint32_t unit = gh >> 1;
            const uint32_t half = gh & 1u;
            uint64_t d_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull, xrp = 0ull, orp = 0ull;
            uint32_t blk = 0u, ostride = 0u, m_act = 0u;
            bool f32 = false;
            resolve_m_task(unit, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
            G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(d_va);
            const uint32_t code = desc->code;
            const uint4* use_lds = (kAllowSkLds && use_staged_x) ? lds_x_buf : nullptr;
            const uint32_t use_kt = kAllowSkLds ? staged_kt : 0u;
            if (AllowPlain8 && code == HIX2_FITQ_CODE_V2_PLAIN8) {
                qwen4_fitq2_plain8_gemm_wave_m<MaxM, IdentityRows, kAllowSkLds>(
                    desc, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                    sk_part, s_splits, use_lds, use_kt);
            } else {
                float* my_acc = (StaticSplits > 1u || s_shift > 0u) ? &tile_f32[wave][0][lane] : nullptr;
                if (code == HIX2_FITQ_CODE_FQ6) {
                    qwen4_fitq2_gemm_wave_accum_m<HIX2_FITQ_CODE_FQ6, MaxM, IdentityRows, 32u, false, kAllowSkLds>(
                        desc, code, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                        use_lds, use_kt, sk_part, s_splits, my_acc, nullptr);
                } else if (hix2_kir::fitq2_matches_code<hix2_kir::kFitq2V4LoId>(code)) {
                    qwen4_fitq2_gemm_wave_accum_m<hix2_kir::kFitq2V4LoId, MaxM, IdentityRows, 32u, false, kAllowSkLds>(
                        desc, code, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                        use_lds, use_kt, sk_part, s_splits, my_acc, nullptr);
                } else if (hix2_kir::fitq2_matches_code<hix2_kir::kFitq2V4HiId>(code)) {
                    qwen4_fitq2_gemm_wave_accum_m<hix2_kir::kFitq2V4HiId, MaxM, IdentityRows, 32u, false, kAllowSkLds>(
                        desc, code, blk, half, m_act, xrp, orp, xi8, xsc, ova, ostride, ooff, f32, lane,
                        use_lds, use_kt, sk_part, s_splits, my_acc, nullptr);
                }
                do_red = ((StaticSplits > 1u || s_shift > 0u) && sk_part == 0u);
            }
        }
        if (StaticSplits > 1u || s_shift > 0u) {
            __syncthreads();
            if (do_red) {
                const uint32_t unit = gh >> 1;
                const uint32_t half = gh & 1u;
                uint64_t d_va = 0ull, xi8 = 0ull, xsc = 0ull, ova = 0ull, ooff = 0ull, xrp = 0ull, orp = 0ull;
                uint32_t blk = 0u, ostride = 0u, m_act = 0u;
                bool f32 = false;
                resolve_m_task(unit, d_va, xi8, xsc, ova, ostride, ooff, f32, blk, m_act, xrp, orp);
                G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(d_va);
                const uint32_t col = blk * 64u + half * 32u + lane;
                if (col < desc->r_total) {
                    const float s_row = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va)[col];
                    const uint32_t grp_base = wave & ~(s_splits - 1u);
                    #pragma unroll
                    for (uint32_t m = 0u; m < MaxM; ++m) {
                        if (m < m_act) {
                            float sum = 0.0f;
                            for (uint32_t p = 0u; p < s_splits; ++p) {
                                sum += tile_f32[grp_base + p][m][lane];
                            }
                            const uint32_t orow = IdentityRows
                                ? m
                                : static_cast<uint32_t>((orp >> (m * kPackBits)) & kPackMask);
                            const uint64_t dst_i = static_cast<uint64_t>(orow) * ostride + ooff + col;
                            const float prod = sum * s_row;
                            if (f32) {
                                reinterpret_cast<G_PTR(float)>(ova)[dst_i] = prod;
                            } else {
                                reinterpret_cast<G_PTR(uint16_t)>(ova)[dst_i] = hix2_f2h_bits(prod);
                            }
                        }
                    }
                }
            }
            if (it_k + 1u < n_iters) __syncthreads();
        }
    }
}
