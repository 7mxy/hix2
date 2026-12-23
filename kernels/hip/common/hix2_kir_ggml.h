#pragma once
// HIX2-KIR Header-Only Unified GGML Quantized Kernels
// Supports IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0 in R_GROUP=64 K-first SoA layout
// with per-32 activation int8 quantization (sdot4_i8 on RDNA2, wmma_i32_s8 on RDNA3).

#include "../../../abi/common/hix2_quant_abi.h"
#include "../quant/hix2_hi2_v5.h"
#include "hix2_common.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_sched.h"
#include "hix2_wmma.h"

namespace hix2_kir {

__device__ __forceinline__ float ggml_i8_at(uint32_t w, uint32_t byte_idx) {
    const int8_t s = static_cast<int8_t>((w >> (byte_idx * 8u)) & 0xFFu);
    return static_cast<float>(s);
}

__device__ __forceinline__ float ggml_u8_at(uint32_t w, uint32_t byte_idx) {
    return static_cast<float>((w >> (byte_idx * 8u)) & 0xFFu);
}

__device__ __forceinline__ uint32_t ggml_sub_u32_32(uint32_t q6_packed_bytes) {
    // Unsigned bytes in [0..63] + 0x60 stays <= 0x9F (no byte carry); ^0x80 yields signed int8 [-32..+31].
    return (q6_packed_bytes + 0x60606060u) ^ 0x80808080u;
}

template <uint32_t Kind>
struct GgmlTrait {
    static constexpr uint32_t blk_k =
        (Kind == HIX2_GGML_KIND_IQ4_NL || Kind == HIX2_GGML_KIND_Q8_0) ? 32u : 256u;
    static constexpr uint32_t sb_per_blk = blk_k >> 5;
    static constexpr uint32_t qs_words_per_blk =
        (Kind == HIX2_GGML_KIND_IQ4_NL) ? 4u :
        (Kind == HIX2_GGML_KIND_Q8_0)   ? 8u : 32u;
    static constexpr bool has_dmin =
        (Kind == HIX2_GGML_KIND_Q4_K || Kind == HIX2_GGML_KIND_Q5_K);
    static constexpr bool split_sc_16 = (Kind == HIX2_GGML_KIND_Q6_K);
};

// Loads 32-element sub-block ib (0 .. sb_per_blk-1) of super-block kb for row (rg, r64)
// as two 16-element halves q_lo[0..3], q_hi[0..3] (packed int8x4), plus weights scales.
template <uint32_t Kind, bool UseSlc>
__device__ __forceinline__ void ggml_load_sub32(
    G_CPTR(uint32_t) qs_p,
    G_CPTR(uint32_t) d32_p,
    G_CPTR(uint16_t) d16_p,
    G_CPTR(uint32_t) sc_p,
    G_CPTR(uint32_t) aux_p,
    uint64_t blk_idx,
    uint32_t r64,
    uint32_t ib,
    uint32_t (&q_lo)[4],
    uint32_t (&q_hi)[4],
    float& w_sc0,
    float& w_sc1,
    float& w_mn) {
    constexpr uint32_t W = GgmlTrait<Kind>::qs_words_per_blk;
    const uint64_t blk_r64 = blk_idx * 64ull + r64;

    if constexpr (Kind == HIX2_GGML_KIND_IQ4_NL || Kind == HIX2_GGML_KIND_IQ4_XS) {
        const float d = hix2_h_bits2f(d16_p[blk_r64]);
        if constexpr (Kind == HIX2_GGML_KIND_IQ4_XS) {
            const uint32_t sc_w = sc_p[(blk_idx * 2ull + (ib >> 2)) * 64ull + r64];
            w_sc0 = d * ggml_i8_at(sc_w, ib & 3u);
        } else {
            w_sc0 = d;
        }
        w_sc1 = w_sc0;
        w_mn = 0.0f;
        const uint64_t q_base = (blk_idx * W + static_cast<uint64_t>(ib) * 4u) * 64ull + r64;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j) * 64ull);
            hix2_v5_unpack_i4_2(
                w, HIX2_IQ4_CB0, HIX2_IQ4_CB1, HIX2_IQ4_CB2, HIX2_IQ4_CB3, q_lo[j], q_hi[j]);
        }
    } else if constexpr (Kind == HIX2_GGML_KIND_Q8_0) {
        w_sc0 = hix2_h_bits2f(d16_p[blk_r64]);
        w_sc1 = w_sc0;
        w_mn = 0.0f;
        const uint64_t q_base = blk_idx * 8ull * 64ull + r64;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_lo[j] = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j) * 64ull);
            q_hi[j] = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j + 4) * 64ull);
        }
    } else if constexpr (Kind == HIX2_GGML_KIND_Q4_K || Kind == HIX2_GGML_KIND_Q5_K) {
        float d = 0.0f, dmin = 0.0f;
        hix2_unpack_h2_word(d32_p[blk_r64], d, dmin);
        const uint32_t sc_w = sc_p[(blk_idx * 4ull + (ib >> 2)) * 64ull + r64];
        const uint32_t mn_w = sc_p[(blk_idx * 4ull + 2ull + (ib >> 2)) * 64ull + r64];
        w_sc0 = d * ggml_u8_at(sc_w, ib & 3u);
        w_sc1 = w_sc0;
        w_mn = dmin * ggml_u8_at(mn_w, ib & 3u);

        const uint32_t chunk = ib >> 1;
        const bool hi_nib = (ib & 1u) != 0u;
        const uint32_t nib_shift = hi_nib ? 4u : 0u;
        const uint64_t q_base = (blk_idx * 32ull + static_cast<uint64_t>(chunk) * 8ull) * 64ull + r64;
        const uint64_t a_base = blk_idx * 8ull * 64ull + r64;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t w0 = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j) * 64ull);
            const uint32_t w1 = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j + 4) * 64ull);
            uint32_t ql0 = (w0 >> nib_shift) & 0x0F0F0F0Fu;
            uint32_t ql1 = (w1 >> nib_shift) & 0x0F0F0F0Fu;
            if constexpr (Kind == HIX2_GGML_KIND_Q5_K) {
                const uint32_t h0 = aux_p[a_base + static_cast<uint64_t>(j) * 64ull];
                const uint32_t h1 = aux_p[a_base + static_cast<uint64_t>(j + 4) * 64ull];
                ql0 |= ((h0 >> ib) & 0x01010101u) << 4;
                ql1 |= ((h1 >> ib) & 0x01010101u) << 4;
            }
            q_lo[j] = ql0;
            q_hi[j] = ql1;
        }
    } else {
        // HIX2_GGML_KIND_Q6_K: 8 sub-blocks indexed by (hc=ib>>2, q_hi=(ib>>1)&1, p=ib&1)
        const float d = hix2_h_bits2f(d16_p[blk_r64]);
        const uint32_t hc = ib >> 2;
        const uint32_t q_hi_nib = (ib >> 1) & 1u;
        const uint32_t p = ib & 1u;
        const uint32_t sc_word = sc_p[(blk_idx * 4ull + hc * 2u + q_hi_nib) * 64ull + r64];
        w_sc0 = d * ggml_i8_at(sc_word, p * 2u + 0u);
        w_sc1 = d * ggml_i8_at(sc_word, p * 2u + 1u);
        w_mn = 0.0f;

        const uint32_t nib_shift = q_hi_nib ? 4u : 0u;
        const uint32_t hbit_idx = (ib & 3u) * 2u;
        const uint64_t q_base = (blk_idx * 32ull + hc * 16ull + p * 8ull) * 64ull + r64;
        const uint64_t a_base = (blk_idx * 16ull + hc * 8ull) * 64ull + r64;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t ql0 = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j) * 64ull);
            const uint32_t ql1 = hix2_load_u32_slc<UseSlc>(qs_p + q_base + static_cast<uint64_t>(j + 4) * 64ull);
            const uint32_t qh0 = aux_p[a_base + static_cast<uint64_t>(j) * 64ull];
            const uint32_t qh1 = aux_p[a_base + static_cast<uint64_t>(j + 4) * 64ull];
            const uint32_t u0 = ((ql0 >> nib_shift) & 0x0F0F0F0Fu) | (((qh0 >> hbit_idx) & 0x03030303u) << 4);
            const uint32_t u1 = ((ql1 >> nib_shift) & 0x0F0F0F0Fu) | (((qh1 >> hbit_idx) & 0x03030303u) << 4);
            q_lo[j] = ggml_sub_u32_32(u0);
            q_hi[j] = ggml_sub_u32_32(u1);
        }
    }
}

__device__ __forceinline__ int32_t ggml_dot16_u4(const uint32_t (&q)[4], uint4 xv) {
    int32_t d = sdot4_i8(static_cast<int32_t>(q[0]), static_cast<int32_t>(xv.x), 0);
    d = sdot4_i8(static_cast<int32_t>(q[1]), static_cast<int32_t>(xv.y), d);
    d = sdot4_i8(static_cast<int32_t>(q[2]), static_cast<int32_t>(xv.z), d);
    d = sdot4_i8(static_cast<int32_t>(q[3]), static_cast<int32_t>(xv.w), d);
    return d;
}

__device__ __forceinline__ int32_t ggml_dot16(const uint32_t (&q)[4], G_CPTR(uint32_t) xp) {
    const uint4 xv = *reinterpret_cast<G_CPTR(uint4)>(xp);
    return ggml_dot16_u4(q, xv);
}

template <uint32_t Kind>
__device__ __forceinline__ float ggml_accum_sub32(
    float acc,
    int32_t d_lo,
    int32_t d_hi,
    float w_sc0,
    float w_sc1,
    float w_mn,
    float x_sc,
    float x_sum) {
    if constexpr (GgmlTrait<Kind>::split_sc_16) {
        return acc + (static_cast<float>(d_lo) * w_sc0 + static_cast<float>(d_hi) * w_sc1) * x_sc;
    } else if constexpr (GgmlTrait<Kind>::has_dmin) {
        return acc + static_cast<float>(d_lo + d_hi) * (w_sc0 * x_sc) - w_mn * x_sum;
    } else {
        return acc + static_cast<float>(d_lo + d_hi) * (w_sc0 * x_sc);
    }
}

__device__ __forceinline__ uint2 ggml_load_h4_bits(G_CPTR(uint16_t) p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7ull) == 0ull) {
        return *reinterpret_cast<G_CPTR(uint2)>(p);
    }
    const uint32_t lo = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
    const uint32_t hi = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void ggml_quant_a8_impl(const Hix2GgmlQuantA8Args& args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t col_base = (static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) + tid) * 4u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.y);
    if (row >= args.n_rows || col_base >= args.k_cols) return;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (args.swiglu_mode == HIX2_ACT_SWIGLU_NONE) {
        const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : args.k_cols;
        G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride + col_base;
        const uint2 xv = ggml_load_h4_bits(xp);
        hix2_unpack_h2_word(xv.x, v0, v1);
        hix2_unpack_h2_word(xv.y, v2, v3);
    } else {
        const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : (2u * args.k_cols);
        G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride + col_base;
        G_CPTR(uint16_t) up = gp + args.k_cols;
        const uint2 gv = ggml_load_h4_bits(gp);
        const uint2 uv = ggml_load_h4_bits(up);
        float g[4], u[4];
        hix2_unpack_h2_word(gv.x, g[0], g[1]);
        hix2_unpack_h2_word(gv.y, g[2], g[3]);
        hix2_unpack_h2_word(uv.x, u[0], u[1]);
        hix2_unpack_h2_word(uv.y, u[2], u[3]);
        float out[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g[i]));
            float prod = (g[i] * sig) * u[i];
            asm volatile("" : "+v"(prod));
            out[i] = hix2_round_f16_f(prod);
        }
        v0 = out[0]; v1 = out[1]; v2 = out[2]; v3 = out[3];
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, hix2_shfl_xor_f32<4>(amax));
    amax = fmaxf(amax, hix2_shfl_xor_f32<2>(amax));
    amax = fmaxf(amax, hix2_shfl_xor_f32<1>(amax));

    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t q4 = hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
    reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va)[(static_cast<uint64_t>(row) * args.k_cols + col_base) >> 2] = q4;

    int32_t s4 = sdot4_i8(static_cast<int32_t>(q4), 0x01010101, 0);
    s4 += hix2_shfl_xor_i32<4>(s4);
    s4 += hix2_shfl_xor_i32<2>(s4);
    s4 += hix2_shfl_xor_i32<1>(s4);

    if ((tid & 7u) == 0u) {
        const uint32_t n_k32 = args.k_cols >> 5;
        const uint64_t sb_idx = static_cast<uint64_t>(row) * n_k32 + (col_base >> 5);
        reinterpret_cast<G_PTR(float)>(args.out_sc_va)[sb_idx] = sc;
        if (args.out_sum_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_sum_va)[sb_idx] = static_cast<float>(s4) * sc;
        }
    }
}

__device__ __forceinline__ void ggml_store_elem(
    uint64_t out_va,
    uint64_t off,
    uint32_t out_f32,
    float v) {
    if (out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(out_va)[off] = v;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(out_va)[off] = hix2_f2h_bits(v);
    }
}

template <uint32_t Kind, bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void ggml_gemv_a8_single_body(
    const Hix2GgmlGemvA8Args& args,
    G_CPTR(Hix2GgmlDesc) desc,
    uint32_t rt,
    uint32_t pid,
    uint32_t xrow,
    uint32_t wave,
    uint32_t lane,
    uint32_t n_kb) {
    constexpr uint32_t SB = GgmlTrait<Kind>::sb_per_blk;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t r64 = half * 32u + lane;

    G_CPTR(uint32_t) qs_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->qs_va);
    G_CPTR(uint32_t) d32_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->d_va);
    G_CPTR(uint16_t) d16_p = reinterpret_cast<G_CPTR(uint16_t)>(desc->d_va);
    G_CPTR(uint32_t) sc_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->scales_va);
    G_CPTR(uint32_t) aux_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->aux_va);

    const uint32_t k_cols = desc->k_cols;
    const uint32_t n_k32 = k_cols >> 5;
    G_CPTR(uint32_t) xi_row = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * (k_cols >> 2);
    G_CPTR(float) xsc_row = reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(xrow) * n_k32;
    G_CPTR(float) xsum_row = (GgmlTrait<Kind>::has_dmin && args.x_sum_va != 0ull)
        ? (reinterpret_cast<G_CPTR(float)>(args.x_sum_va) + static_cast<uint64_t>(xrow) * n_k32)
        : nullptr;

    float acc = 0.0f;
    const uint64_t rg_blk_base = static_cast<uint64_t>(rt) * n_kb;

    for (uint32_t kb = sk_part; kb < n_kb; kb += CtaSk) {
        const uint64_t blk_idx = rg_blk_base + kb;
        const uint64_t blk_r64 = blk_idx * 64ull + r64;
        if constexpr (Kind == HIX2_GGML_KIND_Q4_K) {
            float d = 0.0f, dmin = 0.0f;
            hix2_unpack_h2_word(d32_p[blk_r64], d, dmin);
            const uint64_t a_base = blk_idx * 8ull * 64ull + r64;
            #pragma unroll 1
            for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
                const uint32_t b0 = chunk * 2u;
                const uint32_t b1 = b0 + 1u;
                const uint32_t sc_w = sc_p[(blk_idx * 4ull + (chunk >> 1)) * 64ull + r64];
                const uint32_t mn_w = sc_p[(blk_idx * 4ull + 2ull + (chunk >> 1)) * 64ull + r64];
                const uint64_t q_base = (blk_idx * 32ull + static_cast<uint64_t>(chunk) * 8ull) * 64ull + r64;
                const uint32_t k32_0 = kb * SB + b0;
                const uint32_t k32_1 = k32_0 + 1u;
                G_CPTR(uint32_t) xp0 = xi_row + static_cast<uint64_t>(k32_0) * 8u;
                G_CPTR(uint32_t) xp1 = xi_row + static_cast<uint64_t>(k32_1) * 8u;

                int32_t d0_sum = 0, d1_sum = 0;
                #pragma unroll 1
                for (int half_sub = 0; half_sub < 2; ++half_sub) {
                    const uint64_t qp = q_base + static_cast<uint64_t>(half_sub) * 4ull * 64ull;
                    const uint64_t ap = a_base + static_cast<uint64_t>(half_sub) * 4ull * 64ull;
                    const uint32_t xoff = static_cast<uint32_t>(half_sub) * 4u;
                    const uint4 xv0 = *reinterpret_cast<G_CPTR(uint4)>(xp0 + xoff);
                    const uint4 xv1 = *reinterpret_cast<G_CPTR(uint4)>(xp1 + xoff);
                    const uint32_t x0[4] = { xv0.x, xv0.y, xv0.z, xv0.w };
                    const uint32_t x1[4] = { xv1.x, xv1.y, xv1.z, xv1.w };
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t w = hix2_load_u32_slc<UseSlc>(qs_p + qp + static_cast<uint64_t>(j) * 64ull);
                        uint32_t a = w & 0x0F0F0F0Fu;
                        uint32_t b = (w >> 4) & 0x0F0F0F0Fu;
                        if constexpr (Kind == HIX2_GGML_KIND_Q5_K) {
                            const uint32_t h = aux_p[ap + static_cast<uint64_t>(j) * 64ull];
                            a |= ((h >> b0) & 0x01010101u) << 4;
                            b |= ((h >> b1) & 0x01010101u) << 4;
                        }
                        d0_sum = sdot4_i8(static_cast<int32_t>(a), static_cast<int32_t>(x0[j]), d0_sum);
                        d1_sum = sdot4_i8(static_cast<int32_t>(b), static_cast<int32_t>(x1[j]), d1_sum);
                    }
                }
                const float w_sc0 = d * ggml_u8_at(sc_w, b0 & 3u);
                const float w_mn0 = dmin * ggml_u8_at(mn_w, b0 & 3u);
                acc = ggml_accum_sub32<Kind>(
                    acc, d0_sum, 0, w_sc0, w_sc0, w_mn0, xsc_row[k32_0], (xsum_row != nullptr) ? xsum_row[k32_0] : 0.0f);
                const float w_sc1 = d * ggml_u8_at(sc_w, b1 & 3u);
                const float w_mn1 = dmin * ggml_u8_at(mn_w, b1 & 3u);
                acc = ggml_accum_sub32<Kind>(
                    acc, d1_sum, 0, w_sc1, w_sc1, w_mn1, xsc_row[k32_1], (xsum_row != nullptr) ? xsum_row[k32_1] : 0.0f);
            }
        } else {
            #pragma unroll 1
            for (uint32_t ib = 0u; ib < SB; ++ib) {
                const uint32_t k32 = kb * SB + ib;
                uint32_t q_lo[4], q_hi[4];
                float w_sc0, w_sc1, w_mn;
                ggml_load_sub32<Kind, UseSlc>(qs_p, d32_p, d16_p, sc_p, aux_p, blk_idx, r64, ib, q_lo, q_hi, w_sc0, w_sc1, w_mn);
                G_CPTR(uint32_t) xp = xi_row + static_cast<uint64_t>(k32) * 8u;
                const int32_t d_lo = ggml_dot16(q_lo, xp);
                const int32_t d_hi = ggml_dot16(q_hi, xp + 4u);
                const float x_sc = xsc_row[k32];
                const float x_sum = (xsum_row != nullptr) ? xsum_row[k32] : 0.0f;
                acc = ggml_accum_sub32<Kind>(acc, d_lo, d_hi, w_sc0, w_sc1, w_mn, x_sc, x_sum);
            }
        }
    }

    const uint32_t col = rt * HIX2_GGML_R_GROUP + r64;
    if constexpr (CtaSk > 1u) {
        __shared__ float lds_red[CtaSk - 1u][2][32];
        if (sk_part > 0u) {
            lds_red[sk_part - 1u][half][lane] = acc;
        }
        __syncthreads();
        if (sk_part == 0u && col < args.out_stride) {
            float tot = acc;
            #pragma unroll
            for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                tot += lds_red[s][half][lane];
            }
            const uint64_t out_off = static_cast<uint64_t>(pid) * args.out_stride + col;
            ggml_store_elem(args.out_va, out_off, args.out_f32, tot);
        }
    } else {
        if (col < args.out_stride) {
            const uint64_t out_off = static_cast<uint64_t>(pid) * args.out_stride + col;
            ggml_store_elem(args.out_va, out_off, args.out_f32, acc);
        }
    }
}

template <uint32_t Kind, uint32_t CtaSk>
__device__ __forceinline__ void ggml_gemv_a8_impl(const Hix2GgmlGemvA8Args& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    if (pid >= args.m_tokens) return;

    G_CPTR(Hix2GgmlDesc) desc = reinterpret_cast<G_CPTR(Hix2GgmlDesc)>(args.desc_va);
    uint32_t xrow = pid;
    if (args.router_ids_va != 0ull) {
        const uint32_t raw_eid = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va)[pid];
        if (raw_eid == HIX2_MOE_SKIP_EID) return;
        const uint32_t eid = raw_eid % args.expert_mod;
        desc = &desc[eid];
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }
    const uint32_t n_rt = desc->r_total / HIX2_GGML_R_GROUP;
    if (rt >= n_rt) return;

    const uint32_t n_kb = desc->k_cols / GgmlTrait<Kind>::blk_k;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (args.use_slc != 0u) {
        ggml_gemv_a8_single_body<Kind, true, CtaSk>(args, desc, rt, pid, xrow, wave, lane, n_kb);
    } else {
        ggml_gemv_a8_single_body<Kind, false, CtaSk>(args, desc, rt, pid, xrow, wave, lane, n_kb);
    }
}

template <uint32_t Kind, bool UseSlc, uint32_t CtaSk>
__device__ __forceinline__ void ggml_gemv_a8_grouped_body(
    const Hix2GgmlGemvA8GroupedArgs& args,
    G_CPTR(Hix2GgmlDesc) desc,
    uint32_t rt,
    uint32_t m_cnt,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t op_lo,
    uint32_t op_hi,
    uint32_t wave,
    uint32_t lane,
    uint32_t n_kb) {
    constexpr uint32_t SB = GgmlTrait<Kind>::sb_per_blk;
    const uint32_t half = wave & 1u;
    const uint32_t sk_part = (CtaSk > 1u) ? (wave >> 1) : 0u;
    const uint32_t r64 = half * 32u + lane;

    G_CPTR(uint32_t) qs_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->qs_va);
    G_CPTR(uint32_t) d32_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->d_va);
    G_CPTR(uint16_t) d16_p = reinterpret_cast<G_CPTR(uint16_t)>(desc->d_va);
    G_CPTR(uint32_t) sc_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->scales_va);
    G_CPTR(uint32_t) aux_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->aux_va);

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t n_k32 = k_cols >> 5;
    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) xsum_base = (GgmlTrait<Kind>::has_dmin && args.x_sum_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(args.x_sum_va)
        : nullptr;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t rg_blk_base = static_cast<uint64_t>(rt) * n_kb;

    for (uint32_t kb = sk_part; kb < n_kb; kb += CtaSk) {
        const uint64_t blk_idx = rg_blk_base + kb;
        #pragma unroll 1
        for (uint32_t ib = 0u; ib < SB; ++ib) {
            const uint32_t k32 = kb * SB + ib;
            uint32_t q_lo[4], q_hi[4];
            float w_sc0, w_sc1, w_mn;
            ggml_load_sub32<Kind, UseSlc>(qs_p, d32_p, d16_p, sc_p, aux_p, blk_idx, r64, ib, q_lo, q_hi, w_sc0, w_sc1, w_mn);
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    uint32_t xr = (((m < 4u) ? xr_lo : xr_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    // Keep per-token offset arithmetic out of SGPRs so LICM cannot spill SGPRs across m=0..7.
                    asm volatile("" : "+v"(xr));
                    G_CPTR(uint32_t) xp = xi_base + static_cast<uint64_t>(xr) * k_words + static_cast<uint64_t>(k32) * 8u;
                    const int32_t d_lo = ggml_dot16(q_lo, xp);
                    const int32_t d_hi = ggml_dot16(q_hi, xp + 4u);
                    const uint64_t xsb_off = static_cast<uint64_t>(xr) * n_k32 + k32;
                    const float x_sc = xsc_base[xsb_off];
                    const float x_sum = (xsum_base != nullptr) ? xsum_base[xsb_off] : 0.0f;
                    acc[m] = ggml_accum_sub32<Kind>(acc[m], d_lo, d_hi, w_sc0, w_sc1, w_mn, x_sc, x_sum);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    const uint32_t col = rt * HIX2_GGML_R_GROUP + r64;
    if constexpr (CtaSk > 1u) {
        __shared__ float lds_red[8][CtaSk - 1u][2][32];
        if (sk_part > 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) lds_red[m][sk_part - 1u][half][lane] = acc[m];
            }
        }
        __syncthreads();
        if (sk_part == 0u && col < args.out_stride) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                    const uint64_t out_off = static_cast<uint64_t>(op) * args.out_stride + col;
                    float tot = acc[m];
                    #pragma unroll
                    for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
                        tot += lds_red[m][s][half][lane];
                    }
                    ggml_store_elem(args.out_va, out_off, args.out_f32, tot);
                }
            }
        }
    } else if (col < args.out_stride) {
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const uint32_t op = (((m < 4u) ? op_lo : op_hi) >> ((m & 3u) * 8u)) & 0xFFu;
                const uint64_t out_off = static_cast<uint64_t>(op) * args.out_stride + col;
                ggml_store_elem(args.out_va, out_off, args.out_f32, acc[m]);
            }
        }
    }
}

template <uint32_t Kind, uint32_t CtaSk>
__device__ __forceinline__ void ggml_gemv_a8_grouped_impl(const Hix2GgmlGemvA8GroupedArgs& args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t g_idx = static_cast<uint32_t>(blockIdx.y);
    const uint32_t n_uniq = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    if (g_idx >= n_uniq) return;

    G_CPTR(Hix2MoeUniqueGroup) grp = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g_idx;
    const uint32_t eid = hix2_readfirst_u32(grp->eid);
    const uint32_t raw_cnt = hix2_readfirst_u32(grp->count);
    if (raw_cnt == 0u || static_cast<int32_t>(eid) < 0) return;
    const uint32_t m_cnt = (raw_cnt <= 8u) ? raw_cnt : 8u;

    G_CPTR(Hix2GgmlDesc) desc = reinterpret_cast<G_CPTR(Hix2GgmlDesc)>(args.desc_va) + eid;
    const uint32_t n_rt = desc->r_total / HIX2_GGML_R_GROUP;
    if (rt >= n_rt) return;

    const uint32_t xr_lo_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[0]));
    const uint32_t xr_hi_raw = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->xrow[4]));
    const uint32_t op_lo = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[0]));
    const uint32_t op_hi = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(&grp->out_pid[4]));
    const uint32_t xr_lo = (args.x_is_pid != 0u) ? op_lo : xr_lo_raw;
    const uint32_t xr_hi = (args.x_is_pid != 0u) ? op_hi : xr_hi_raw;

    const uint32_t n_kb = desc->k_cols / GgmlTrait<Kind>::blk_k;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (args.use_slc != 0u) {
        ggml_gemv_a8_grouped_body<Kind, true, CtaSk>(args, desc, rt, m_cnt, xr_lo, xr_hi, op_lo, op_hi, wave, lane, n_kb);
    } else {
        ggml_gemv_a8_grouped_body<Kind, false, CtaSk>(args, desc, rt, m_cnt, xr_lo, xr_hi, op_lo, op_hi, wave, lane, n_kb);
    }
}

template <uint32_t Kind, bool SplitK, uint32_t BM = 32u>
__device__ __forceinline__ void ggml_gemm_a8_impl(const Hix2GgmlGemmA8Args& args) {
    static_assert(BM == 16u || BM == 32u || BM == 64u, "ggml_gemm_a8_impl requires BM in {16, 32, 64}");
    constexpr uint32_t SB = GgmlTrait<Kind>::sb_per_blk;
    constexpr uint32_t BN = (BM == 16u) ? 128u : 64u;
    constexpr uint32_t CTA_THREADS = (BM == 64u) ? 256u : 128u;
    const uint32_t split_k = SplitK ? ((args.split_k > 1u) ? args.split_k : 1u) : 1u;
    const uint32_t z = SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u;
    if (SplitK && z >= split_k) return;

    const bool is_moe = (args.sorted_ids_va != 0ull);
    uint32_t eid = 0u;
    uint32_t start = 0u;
    uint32_t count = 0u;
    uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    if (is_moe) {
        const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va));
        if (static_cast<uint32_t>(blockIdx.x) >= n_ctas) return;
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[blockIdx.x];
        eid = static_cast<uint32_t>(ci.eid) % args.expert_mod;
        start = static_cast<uint32_t>(ci.start);
        count = static_cast<uint32_t>(ci.count);
        if (count == 0u) return;
        if (count > BM) count = BM;
    } else {
        uint32_t bm = static_cast<uint32_t>(blockIdx.x);
        const uint32_t ntm = (BM == 16u) ? ((args.pairs + 15u) >> 4)
            : ((BM == 32u) ? ((args.pairs + 31u) >> 5) : ((args.pairs + 63u) >> 6));
        const uint32_t ntn = static_cast<uint32_t>(gridDim.y);
        kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, rt, ntm, ntn);
        const uint32_t m0 = bm * BM;
        if (m0 >= args.pairs) return;
        start = m0;
        const uint32_t rem = args.pairs - m0;
        count = (rem < BM) ? rem : BM;
    }

    G_CPTR(Hix2GgmlDesc) desc = reinterpret_cast<G_CPTR(Hix2GgmlDesc)>(args.descs_va) + eid;
    const uint32_t n_rt = desc->r_total / HIX2_GGML_R_GROUP;
    const uint32_t n_rt_cta = (BM == 16u) ? ((n_rt + 1u) >> 1) : n_rt;
    if (rt >= n_rt_cta) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

#if !defined(HIX2_RDNA3)
    if constexpr (BM == 64u) {
        constexpr bool kSplitSc16 = GgmlTrait<Kind>::split_sc_16;
        constexpr bool kHasDmin = GgmlTrait<Kind>::has_dmin;
        __shared__ __attribute__((aligned(16))) uint32_t s_a[2][16][64];
        __shared__ __attribute__((aligned(16))) uint32_t lds_w[2][16][68];
        __shared__ float sh_w_sc0[2][2][64];
        __shared__ float sh_w_sc1[kSplitSc16 ? 2 : 1][kSplitSc16 ? 2 : 1][kSplitSc16 ? 64 : 1];
        __shared__ float sh_w_mn[kHasDmin ? 2 : 1][kHasDmin ? 2 : 1][kHasDmin ? 64 : 1];
        __shared__ float sh_x_sc[2][2][64];
        __shared__ float sh_x_sum[kHasDmin ? 2 : 1][kHasDmin ? 2 : 1][kHasDmin ? 64 : 1];
        __shared__ uint32_t src_row_lds[64];

        if (tid < 64u) {
            if (tid < count) {
                const uint32_t pid = is_moe
                    ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + tid]
                    : (start + tid);
                src_row_lds[tid] = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
            } else {
                src_row_lds[tid] = 0u;
            }
        }
        __syncthreads();

        const uint32_t k_cols = desc->k_cols;
        const uint32_t k_words = k_cols >> 2;
        const uint32_t n_k32 = k_cols >> 5;
        const uint32_t n_kb = k_cols / GgmlTrait<Kind>::blk_k;
        const uint32_t kb_begin = SplitK ? ((n_kb * z) / split_k) : 0u;
        const uint32_t kb_end = SplitK ? ((n_kb * (z + 1u)) / split_k) : n_kb;
        const uint64_t rg_blk_base = static_cast<uint64_t>(rt) * n_kb;

        G_CPTR(uint32_t) qs_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->qs_va);
        G_CPTR(uint32_t) d32_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->d_va);
        G_CPTR(uint16_t) d16_p = reinterpret_cast<G_CPTR(uint16_t)>(desc->d_va);
        G_CPTR(uint32_t) sc_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->scales_va);
        G_CPTR(uint32_t) aux_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->aux_va);
        G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
        G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) xsum_base = (kHasDmin && args.x_sum_va != 0ull)
            ? reinterpret_cast<G_CPTR(float)>(args.x_sum_va)
            : nullptr;

        const uint32_t x_tm = tid >> 2;
        const uint32_t x_kw4 = (tid & 3u) * 4u;
        const uint32_t x_sr = src_row_lds[x_tm];
        const uint32_t w_sub = (tid >> 6) & 1u;
        const uint32_t w_r64 = tid & 63u;
        const uint32_t w_kw0 = w_sub * 8u;
        const bool rg_valid = (rt < n_rt);

        float acc[8][2] = {
            {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
            {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
        };

        auto stage_stage = [&](uint32_t st, uint32_t step_base, uint32_t n_sub) __attribute__((always_inline)) {
            const uint32_t k32_0 = kb_begin * SB + step_base;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (x_tm < count && x_kw4 < n_sub * 8u) {
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(x_sr) * k_words + static_cast<uint64_t>(k32_0) * 8u + x_kw4);
            }
            s_a[st][x_kw4 + 0u][x_tm] = xv.x;
            s_a[st][x_kw4 + 1u][x_tm] = xv.y;
            s_a[st][x_kw4 + 2u][x_tm] = xv.z;
            s_a[st][x_kw4 + 3u][x_tm] = xv.w;

            if (tid < 128u) {
                const uint32_t tm = tid >> 1;
                const uint32_t sub = tid & 1u;
                if (tm < count && sub < n_sub) {
                    const uint64_t xsb = static_cast<uint64_t>(src_row_lds[tm]) * n_k32 + k32_0 + sub;
                    sh_x_sc[st][sub][tm] = xsc_base[xsb];
                    if constexpr (kHasDmin) {
                        sh_x_sum[st][sub][tm] = (xsum_base != nullptr) ? xsum_base[xsb] : 0.0f;
                    }
                } else {
                    sh_x_sc[st][sub][tm] = 0.0f;
                    if constexpr (kHasDmin) {
                        sh_x_sum[st][sub][tm] = 0.0f;
                    }
                }
            }

            if (tid < 128u) {
                uint32_t q_lo[4], q_hi[4];
                float w_sc0 = 0.0f, w_sc1 = 0.0f, w_mn = 0.0f;
                if (rg_valid && w_sub < n_sub) {
                    const uint32_t cur_step = step_base + w_sub;
                    const uint32_t kb = kb_begin + (cur_step / SB);
                    const uint32_t ib = cur_step % SB;
                    ggml_load_sub32<Kind, false>(
                        qs_p, d32_p, d16_p, sc_p, aux_p, rg_blk_base + kb, w_r64, ib, q_lo, q_hi, w_sc0, w_sc1, w_mn);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        q_lo[j] = 0u;
                        q_hi[j] = 0u;
                    }
                }
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    lds_w[st][w_kw0 + j][w_r64] = q_lo[j];
                    lds_w[st][w_kw0 + 4u + j][w_r64] = q_hi[j];
                }
                sh_w_sc0[st][w_sub][w_r64] = w_sc0;
                if constexpr (kSplitSc16) sh_w_sc1[st][w_sub][w_r64] = w_sc1;
                if constexpr (kHasDmin) sh_w_mn[st][w_sub][w_r64] = w_mn;
            }
        };

        const uint32_t total_steps = (kb_end - kb_begin) * SB;
        uint32_t st = 0u;
        if (total_steps > 0u) {
            const uint32_t n0 = (total_steps >= 2u) ? 2u : 1u;
            stage_stage(0u, 0u, n0);
            __syncthreads();
        }
        const uint32_t m_base_wave = wave * 8u;
        const uint32_t a_m_lane = m_base_wave + (lane & 7u);
        const uint32_t c_col2 = lane * 2u;

        #pragma unroll 1
        for (uint32_t step = 0u; step < total_steps; step += 2u) {
            const uint32_t n_sub = ((total_steps - step) >= 2u) ? 2u : 1u;
            const uint32_t next_step = step + 2u;
            const uint32_t next_st = st ^ 1u;
            if (next_step < total_steps) {
                const uint32_t n_next = ((total_steps - next_step) >= 2u) ? 2u : 1u;
                stage_stage(next_st, next_step, n_next);
            }

            #pragma unroll 1
            for (uint32_t sub = 0u; sub < n_sub; ++sub) {
                const uint32_t kw_off = sub * 8u;
                const float sc0_0 = sh_w_sc0[st][sub][c_col2];
                const float sc0_1 = sh_w_sc0[st][sub][c_col2 + 1u];
                const float sc1_0 = kSplitSc16 ? sh_w_sc1[st][sub][c_col2] : sc0_0;
                const float sc1_1 = kSplitSc16 ? sh_w_sc1[st][sub][c_col2 + 1u] : sc0_1;
                const float mn_0 = kHasDmin ? sh_w_mn[st][sub][c_col2] : 0.0f;
                const float mn_1 = kHasDmin ? sh_w_mn[st][sub][c_col2 + 1u] : 0.0f;

                int32_t d_sub[8][2] = {
                    {0, 0}, {0, 0}, {0, 0}, {0, 0},
                    {0, 0}, {0, 0}, {0, 0}, {0, 0},
                };
                kir_sdot_8x2_k4(lds_w[st], s_a[st], kw_off, a_m_lane, c_col2, d_sub);
                #pragma unroll
                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                    const float xm = sh_x_sc[st][sub][m_base_wave + mi];
                    acc[mi][0] += static_cast<float>(d_sub[mi][0]) * (sc0_0 * xm);
                    acc[mi][1] += static_cast<float>(d_sub[mi][1]) * (sc0_1 * xm);
                }

                #pragma unroll
                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                    d_sub[mi][0] = 0;
                    d_sub[mi][1] = 0;
                }
                kir_sdot_8x2_k4(lds_w[st], s_a[st], kw_off + 4u, a_m_lane, c_col2, d_sub);
                #pragma unroll
                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                    const float xm = sh_x_sc[st][sub][m_base_wave + mi];
                    acc[mi][0] += static_cast<float>(d_sub[mi][0]) * (sc1_0 * xm);
                    acc[mi][1] += static_cast<float>(d_sub[mi][1]) * (sc1_1 * xm);
                    if constexpr (kHasDmin) {
                        const float xsum = sh_x_sum[st][sub][m_base_wave + mi];
                        acc[mi][0] -= mn_0 * xsum;
                        acc[mi][1] -= mn_1 * xsum;
                    }
                }
            }

            if (next_step < total_steps) {
                __syncthreads();
                st = next_st;
            }
        }

        if (!rg_valid) return;
        const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * args.pairs * args.out_stride) : 0ull;
        const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
        const uint32_t col0 = rt * HIX2_GGML_R_GROUP + lane * 2u;
        const uint32_t col1 = col0 + 1u;
        const bool st0 = (SplitK || col0 < args.out_stride);
        const bool st1 = (SplitK || col1 < args.out_stride);
        if (!st0 && !st1) return;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 8u; ++mi) {
            const uint32_t m_loc = m_base_wave + mi;
            if (m_loc < count) {
                const uint32_t pid = is_moe
                    ? reinterpret_cast<G_CPTR(uint32_t)>(args.sorted_ids_va)[start + m_loc]
                    : (start + m_loc);
                const uint64_t row_off = plane_off + static_cast<uint64_t>(pid) * args.out_stride;
                if (st0) ggml_store_elem(args.out_va, row_off + col0, eff_f32, acc[mi][0]);
                if (st1) ggml_store_elem(args.out_va, row_off + col1, eff_f32, acc[mi][1]);
            }
        }
        return;
    }
#endif

    constexpr uint32_t STAGES = 2u;
    __shared__ __attribute__((aligned(16))) uint32_t x_lds[STAGES][BM][20];
    __shared__ float x_sc_lds[STAGES][BM][2];
    __shared__ float x_sum_lds[STAGES][BM][2];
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
    __syncthreads();

    const uint32_t k_cols = desc->k_cols;
    const uint32_t k_words = k_cols >> 2;
    const uint32_t n_k32 = k_cols >> 5;
    const uint32_t n_kb = k_cols / GgmlTrait<Kind>::blk_k;
    const uint32_t kb_begin = SplitK ? ((n_kb * z) / split_k) : 0u;
    const uint32_t kb_end = SplitK ? ((n_kb * (z + 1u)) / split_k) : n_kb;

    G_CPTR(uint32_t) qs_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->qs_va);
    G_CPTR(uint32_t) d32_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->d_va);
    G_CPTR(uint16_t) d16_p = reinterpret_cast<G_CPTR(uint16_t)>(desc->d_va);
    G_CPTR(uint32_t) sc_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->scales_va);
    G_CPTR(uint32_t) aux_p = reinterpret_cast<G_CPTR(uint32_t)>(desc->aux_va);
    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(float) xsc_base = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) xsum_base = (GgmlTrait<Kind>::has_dmin && args.x_sum_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(args.x_sum_va)
        : nullptr;

    const uint32_t wm = (BM == 16u) ? 0u : (wave >> 1);
    const uint32_t wn = (BM == 16u) ? wave : (wave & 1u);
    const uint32_t rg = (BM == 16u) ? (rt * 2u + (wave >> 1)) : rt;
    const bool rg_valid = (rg < n_rt);
    const uint32_t r64 = (wave & 1u) * 32u + lane;
    const uint32_t m_wave_off = wm * 16u;

#if defined(HIX2_RDNA3)
    float f_lo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float f_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t l16 = lane & 15u;
#else
    float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                     0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#endif

    const uint64_t rg_blk_base = static_cast<uint64_t>(rg) * n_kb;
    const uint32_t k32_begin = kb_begin * SB;
    const uint32_t total_steps = (kb_end - kb_begin) * SB;

    auto load_x_pair = [&](uint32_t st, uint32_t k32_0, uint32_t n_sub) {
        if constexpr (BM == 16u) {
            // 128 threads x 2 reps = 256 words = 16 rows x 16 words (2 x k32)
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const uint32_t idx = tid + static_cast<uint32_t>(rep) * 128u;
                const uint32_t tm = idx >> 4;
                const uint32_t kw = idx & 15u;
                if (tm < count && kw < n_sub * 8u) {
                    const uint32_t sr = src_row_lds[tm];
                    x_lds[st][tm][kw] = xi_base[static_cast<uint64_t>(sr) * k_words + static_cast<uint64_t>(k32_0) * 8u + kw];
                } else {
                    x_lds[st][tm][kw] = 0u;
                }
            }
        } else {
            // BM=32 (128 thr) & BM=64 (256 thr): 4 threads per M-row x 1 uint4 each = 16 words (2 x k32)
            const uint32_t tm = tid >> 2;
            const uint32_t kw4 = (tid & 3u) * 4u;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (tm < count && kw4 < n_sub * 8u) {
                const uint32_t sr = src_row_lds[tm];
                xv = *reinterpret_cast<G_CPTR(uint4)>(
                    xi_base + static_cast<uint64_t>(sr) * k_words + static_cast<uint64_t>(k32_0) * 8u + kw4);
            }
            *reinterpret_cast<uint4*>(&x_lds[st][tm][kw4]) = xv;
        }
        if (tid < BM * 2u) {
            const uint32_t tm = tid >> 1;
            const uint32_t sub = tid & 1u;
            if (tm < count && sub < n_sub) {
                const uint64_t xsb = static_cast<uint64_t>(src_row_lds[tm]) * n_k32 + k32_0 + sub;
                x_sc_lds[st][tm][sub] = xsc_base[xsb];
                x_sum_lds[st][tm][sub] = (xsum_base != nullptr) ? xsum_base[xsb] : 0.0f;
            } else {
                x_sc_lds[st][tm][sub] = 0.0f;
                x_sum_lds[st][tm][sub] = 0.0f;
            }
        }
        (void)CTA_THREADS;
    };

    uint32_t st = 0u;
    if (total_steps > 0u) {
        const uint32_t n0 = (total_steps >= 2u) ? 2u : 1u;
        load_x_pair(0u, k32_begin, n0);
        __syncthreads();
    }

    #pragma unroll 1
    for (uint32_t step = 0u; step < total_steps; step += 2u) {
        const uint32_t n_sub = ((total_steps - step) >= 2u) ? 2u : 1u;
        const uint32_t next_step = step + 2u;
        const uint32_t next_st = st ^ 1u;
        if (next_step < total_steps) {
            const uint32_t n_next = ((total_steps - next_step) >= 2u) ? 2u : 1u;
            load_x_pair(next_st, k32_begin + next_step, n_next);
        }

        #pragma unroll 1
        for (uint32_t sub = 0u; sub < n_sub; ++sub) {
            const uint32_t cur_step = step + sub;
            const uint32_t kb = kb_begin + (cur_step / SB);
            const uint32_t ib = cur_step % SB;
            const uint64_t blk_idx = rg_blk_base + kb;

            uint32_t q_lo[4], q_hi[4];
            float w_sc0 = 0.0f, w_sc1 = 0.0f, w_mn = 0.0f;
            if (rg_valid) {
                ggml_load_sub32<Kind, false>(qs_p, d32_p, d16_p, sc_p, aux_p, blk_idx, r64, ib, q_lo, q_hi, w_sc0, w_sc1, w_mn);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    q_lo[j] = 0u;
                    q_hi[j] = 0u;
                }
            }

            const uint32_t x_off = sub * 8u;
            #if defined(HIX2_RDNA3)
            const float w_sc0_p = hix2_shfl_xor_f32<16>(w_sc0);
            const float w_sc0_lo = (lane < 16u) ? w_sc0 : w_sc0_p;
            const float w_sc0_hi = (lane < 16u) ? w_sc0_p : w_sc0;
            const float w_sc1_p = hix2_shfl_xor_f32<16>(w_sc1);
            const float w_sc1_lo = (lane < 16u) ? w_sc1 : w_sc1_p;
            const float w_sc1_hi = (lane < 16u) ? w_sc1_p : w_sc1;
            const float w_mn_p = hix2_shfl_xor_f32<16>(w_mn);
            const float w_mn_lo = (lane < 16u) ? w_mn : w_mn_p;
            const float w_mn_hi = (lane < 16u) ? w_mn_p : w_mn;

            hix2_i32x4 b0_lo, b0_hi, b1_lo, b1_hi;
            hix2_wmma_split32_i8(q_lo, lane, b0_lo, b0_hi);
            hix2_wmma_split32_i8(q_hi, lane, b1_lo, b1_hi);
            const uint4 av0 = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + l16][x_off]);
            const uint4 av1 = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + l16][x_off + 4u]);
            const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
            const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};

            if constexpr (GgmlTrait<Kind>::split_sc_16) {
                hix2_i32x8 c0_lo = {0, 0, 0, 0, 0, 0, 0, 0};
                hix2_i32x8 c0_hi = {0, 0, 0, 0, 0, 0, 0, 0};
                hix2_i32x8 c1_lo = {0, 0, 0, 0, 0, 0, 0, 0};
                hix2_i32x8 c1_hi = {0, 0, 0, 0, 0, 0, 0, 0};
                c0_lo = hix2_wmma_i32_s8(a0, b0_lo, c0_lo);
                c0_hi = hix2_wmma_i32_s8(a0, b0_hi, c0_hi);
                c1_lo = hix2_wmma_i32_s8(a1, b1_lo, c1_lo);
                c1_hi = hix2_wmma_i32_s8(a1, b1_hi, c1_hi);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t m_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                    const float xm = x_sc_lds[st][m_wave_off + m_loc][sub];
                    f_lo[i] += (static_cast<float>(c0_lo[i]) * w_sc0_lo + static_cast<float>(c1_lo[i]) * w_sc1_lo) * xm;
                    f_hi[i] += (static_cast<float>(c0_hi[i]) * w_sc0_hi + static_cast<float>(c1_hi[i]) * w_sc1_hi) * xm;
                }
            } else {
                hix2_i32x8 c_lo = {0, 0, 0, 0, 0, 0, 0, 0};
                hix2_i32x8 c_hi = {0, 0, 0, 0, 0, 0, 0, 0};
                c_lo = hix2_wmma_i32_s8(a0, b0_lo, c_lo);
                c_hi = hix2_wmma_i32_s8(a0, b0_hi, c_hi);
                c_lo = hix2_wmma_i32_s8(a1, b1_lo, c_lo);
                c_hi = hix2_wmma_i32_s8(a1, b1_hi, c_hi);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t m_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                    const float xm = x_sc_lds[st][m_wave_off + m_loc][sub];
                    f_lo[i] += static_cast<float>(c_lo[i]) * (w_sc0_lo * xm);
                    f_hi[i] += static_cast<float>(c_hi[i]) * (w_sc0_hi * xm);
                    if constexpr (GgmlTrait<Kind>::has_dmin) {
                        const float xsum = x_sum_lds[st][m_wave_off + m_loc][sub];
                        f_lo[i] -= w_mn_lo * xsum;
                        f_hi[i] -= w_mn_hi * xsum;
                    }
                }
            }
            #else
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                const uint4 xv0 = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + tm][x_off]);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(&x_lds[st][m_wave_off + tm][x_off + 4u]);
                const int32_t d_lo = ggml_dot16_u4(q_lo, xv0);
                const int32_t d_hi = ggml_dot16_u4(q_hi, xv1);
                const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
                acc[tm] = ggml_accum_sub32<Kind>(
                    acc[tm], d_lo, d_hi, w_sc0, w_sc1, w_mn, x_sc_lds[st][m_loc][sub], x_sum_lds[st][m_loc][sub]);
                if ((tm & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
            #endif
        }

        if (next_step < total_steps) {
            __syncthreads();
            st = next_st;
        }
    }

    if (!rg_valid) return;
    const uint64_t plane_off = SplitK ? (static_cast<uint64_t>(z) * args.pairs * args.out_stride) : 0ull;
    const uint32_t eff_f32 = SplitK ? 1u : args.out_f32;
#if defined(HIX2_RDNA3)
    const uint32_t col_lo = rt * BN + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t col_hi = col_lo + 16u;
    const bool store_lo = SplitK || (col_lo < args.out_stride);
    const bool store_hi = SplitK || (col_hi < args.out_stride);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
        if (m_loc < count) {
            const uint32_t op = out_pid_lds[m_loc];
            const uint64_t row_off = plane_off + static_cast<uint64_t>(op) * args.out_stride;
            if (store_lo) ggml_store_elem(args.out_va, row_off + col_lo, eff_f32, f_lo[i]);
            if (store_hi) ggml_store_elem(args.out_va, row_off + col_hi, eff_f32, f_hi[i]);
        }
    }
#else
    const uint32_t col = rg * HIX2_GGML_R_GROUP + r64;
    if (SplitK || col < args.out_stride) {
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
            if (m_loc < count) {
                const uint32_t op = out_pid_lds[m_loc];
                const uint64_t out_off = plane_off + static_cast<uint64_t>(op) * args.out_stride + col;
                ggml_store_elem(args.out_va, out_off, eff_f32, acc[tm]);
            }
        }
    }
#endif
}

} // namespace hix2_kir
