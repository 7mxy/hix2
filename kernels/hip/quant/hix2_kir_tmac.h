#pragma once

// HIX2-KIR T-MAC Bit-Serial Wave32 Register-LUT GEMV/GEMM (`gfx1011` / `gfx1030` / `gfx1100`).
//
// Zero LDS writes/reads on GEMV (`k2`, `k3`, `k4`): builds 16-entry partial activation LUTs
// across Wave32 lanes in VGPRs and indexes via `v_perm_b32` + `ds_bpermute_b32`.
// Weight layout matches `src/cpu/tmac_lut.zig` identically (`[N, bits, K/32]` u32 words).

#include "../common/hix2_common.h"
#include <stdint.h>

struct Hix2TmacGemvArgs {
    uint64_t x_va;       // const uint16_t[m_tokens, K] (f16)
    uint64_t planes_va;  // const uint32_t[N, bits, K/32]
    uint64_t scales_va;  // const uint16_t[N, K/G] (f16)
    uint64_t zeros_va;   // optional const uint16_t[N, K/G] (f16), 0 => 2^(bits-1)
    uint64_t out_va;     // uint16_t[m_tokens, N] (f16)
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;     // multiple of 32
    uint32_t group_size; // multiple of 32 (32 or 64)
    uint32_t bits;       // 2, 3, or 4
    uint32_t use_slc;
};

namespace hix2_kir {

template <bool UseSlc>
__device__ __forceinline__ uint32_t tmac_load_u32(G_CPTR(uint32_t) __restrict__ p) {
    if constexpr (UseSlc) {
        uint32_t v = __builtin_nontemporal_load(p);
        asm volatile("" : "+v"(v));
        return v;
    }
    return *p;
}

__device__ __forceinline__ uint32_t tmac_build_lane_lut(float x0, float x1, float x2, float x3, uint32_t m4) {
    const float v = ((m4 & 1u) ? x0 : 0.0f) +
                    ((m4 & 2u) ? x1 : 0.0f) +
                    ((m4 & 4u) ? x2 : 0.0f) +
                    ((m4 & 8u) ? x3 : 0.0f);
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ float tmac_lookup_quad_pair(
    uint32_t packed_even_odd_bytes,
    uint32_t shift_bits,
    uint32_t lut_reg) {
    const uint32_t nib_even = (packed_even_odd_bytes >> shift_bits) & 0xFu;
    const uint32_t nib_odd = (packed_even_odd_bytes >> (shift_bits + 8u)) & 0xFu;
    const float ve = __builtin_bit_cast(
        float,
        static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>(nib_even << 2), static_cast<int>(lut_reg))));
    const float vo = __builtin_bit_cast(
        float,
        static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(static_cast<int>((16u + nib_odd) << 2), static_cast<int>(lut_reg))));
    return ve + vo;
}

__device__ __forceinline__ float tmac_eval_word32_plane(uint32_t w, const uint32_t lut_reg[4]) {
    // `__builtin_amdgcn_perm(src0, src1, sel)` places `src1` in bytes 0..3 and `src0` in bytes 4..7,
    // so `0x05010400` interleaves [evens[0], odds[0], evens[1], odds[1]] (matching `fq4_unpack8_s8`).
    const uint32_t evens = w & 0x0F0F0F0Fu;
    const uint32_t odds = (w >> 4u) & 0x0F0F0F0Fu;
    const uint32_t p_lo = __builtin_amdgcn_perm(odds, evens, 0x05010400u);
    const uint32_t p_hi = __builtin_amdgcn_perm(odds, evens, 0x07030602u);

    float s = tmac_lookup_quad_pair(p_lo, 0u, lut_reg[0]);
    s += tmac_lookup_quad_pair(p_lo, 16u, lut_reg[1]);
    s += tmac_lookup_quad_pair(p_hi, 0u, lut_reg[2]);
    s += tmac_lookup_quad_pair(p_hi, 16u, lut_reg[3]);
    return s;
}

__device__ __forceinline__ void tmac_build_lut32(
    G_CPTR(uint16_t) __restrict__ x_ptr,
    uint32_t k0,
    uint32_t lane,
    uint32_t lut_reg[4],
    float& sum_x32_out) {
    const uint32_t m4 = lane & 15u;
    const uint32_t hi_half = lane >> 4; // 0 => even quad, 1 => odd quad
    float sum32 = 0.0f;

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t base = k0 + r * 8u + hi_half * 4u;
        const float x0 = hix2_h_bits2f(x_ptr[base + 0u]);
        const float x1 = hix2_h_bits2f(x_ptr[base + 1u]);
        const float x2 = hix2_h_bits2f(x_ptr[base + 2u]);
        const float x3 = hix2_h_bits2f(x_ptr[base + 3u]);
        lut_reg[r] = tmac_build_lane_lut(x0, x1, x2, x3, m4);
        const float s_even = __builtin_bit_cast(
            float,
            static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(15 << 2, static_cast<int>(lut_reg[r]))));
        const float s_odd = __builtin_bit_cast(
            float,
            static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(31 << 2, static_cast<int>(lut_reg[r]))));
        sum32 += s_even + s_odd;
    }
    sum_x32_out = sum32;
}

template <uint32_t Bits, bool UseSlc>
__device__ __forceinline__ void tmac_gemv_wave32_impl(Hix2TmacGemvArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = (blockIdx.x * 4u + wave) * 32u + lane;
    const bool row_valid = (row < args.n_rows);

    const uint32_t k_cols = args.k_cols;
    const uint32_t n_words = k_cols >> 5;
    const uint32_t g_sz = (args.group_size >= 32u) ? args.group_size : 32u;
    const uint32_t words_per_grp = g_sz >> 5;
    const uint32_t n_grps = k_cols / g_sz;
    const float def_zp = static_cast<float>(1u << (Bits - 1u));

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(uint32_t) planes = reinterpret_cast<G_CPTR(uint32_t)>(args.planes_va);
    G_CPTR(uint16_t) scales = reinterpret_cast<G_CPTR(uint16_t)>(args.scales_va);
    G_CPTR(uint16_t) zeros = (args.zeros_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.zeros_va) : nullptr;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const uint64_t row_plane_off = static_cast<uint64_t>(row) * Bits * n_words;
    float acc = 0.0f;

    for (uint32_t gi = 0u; gi < n_grps; ++gi) {
        float grp_dot = 0.0f;
        float grp_sum_x = 0.0f;
        for (uint32_t wsub = 0u; wsub < words_per_grp; ++wsub) {
            const uint32_t w_idx = gi * words_per_grp + wsub;
            uint32_t lut_reg[4];
            float sum32 = 0.0f;
            tmac_build_lut32(x_row, w_idx * 32u, lane, lut_reg, sum32);
            grp_sum_x += sum32;

            if (row_valid) {
                float p_pow = 1.0f;
                #pragma unroll
                for (uint32_t p = 0u; p < Bits; ++p) {
                    const uint32_t w = tmac_load_u32<UseSlc>(planes + row_plane_off + static_cast<uint64_t>(p) * n_words + w_idx);
                    grp_dot += tmac_eval_word32_plane(w, lut_reg) * p_pow;
                    p_pow *= 2.0f;
                }
            }
        }
        if (row_valid) {
            const uint64_t sc_idx = static_cast<uint64_t>(row) * n_grps + gi;
            const float sc = hix2_h_bits2f(scales[sc_idx]);
            const float zp = (zeros != nullptr) ? hix2_h_bits2f(zeros[sc_idx]) : def_zp;
            acc += sc * (grp_dot - zp * grp_sum_x);
        }
    }

    if (row_valid) {
        out_p[row] = hix2_f2h_bits(acc);
    }
}

template <bool UseSlc>
__device__ __forceinline__ void tmac_gemm_m8_impl(Hix2TmacGemvArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = (blockIdx.x * 4u + wave) * 32u + lane;
    const bool row_valid = (row < args.n_rows);

    const uint32_t k_cols = args.k_cols;
    const uint32_t n_words = k_cols >> 5;
    const uint32_t g_sz = (args.group_size >= 32u) ? args.group_size : 32u;
    const uint32_t words_per_grp = g_sz >> 5;
    const uint32_t n_grps = k_cols / g_sz;
    const uint32_t bits = args.bits;
    const float def_zp = static_cast<float>(1u << (bits - 1u));
    const uint32_t m_tot = (args.m_tokens <= 8u) ? args.m_tokens : 8u;

    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va);
    G_CPTR(uint32_t) planes = reinterpret_cast<G_CPTR(uint32_t)>(args.planes_va);
    G_CPTR(uint16_t) scales = reinterpret_cast<G_CPTR(uint16_t)>(args.scales_va);
    G_CPTR(uint16_t) zeros = (args.zeros_va != 0ull) ? reinterpret_cast<G_CPTR(uint16_t)>(args.zeros_va) : nullptr;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint64_t row_plane_off = static_cast<uint64_t>(row) * bits * n_words;

    for (uint32_t m0 = 0u; m0 < m_tot; m0 += 4u) {
        const uint32_t m_n = ((m_tot - m0) >= 4u) ? 4u : (m_tot - m0);
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint32_t gi = 0u; gi < n_grps; ++gi) {
            float grp_dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float grp_sum_x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            for (uint32_t wsub = 0u; wsub < words_per_grp; ++wsub) {
                const uint32_t w_idx = gi * words_per_grp + wsub;
                uint32_t lut_m[4][4] = {};
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    if (mi < m_n) {
                        float s32 = 0.0f;
                        tmac_build_lut32(x_base + static_cast<uint64_t>(m0 + mi) * k_cols, w_idx * 32u, lane, lut_m[mi], s32);
                        grp_sum_x[mi] += s32;
                    }
                }
                if (row_valid) {
                    float p_pow = 1.0f;
                    for (uint32_t p = 0u; p < bits; ++p) {
                        const uint32_t w = tmac_load_u32<UseSlc>(planes + row_plane_off + static_cast<uint64_t>(p) * n_words + w_idx);
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 4u; ++mi) {
                            if (mi < m_n) {
                                grp_dot[mi] += tmac_eval_word32_plane(w, lut_m[mi]) * p_pow;
                            }
                        }
                        p_pow *= 2.0f;
                    }
                }
            }

            if (row_valid) {
                const uint64_t sc_idx = static_cast<uint64_t>(row) * n_grps + gi;
                const float sc = hix2_h_bits2f(scales[sc_idx]);
                const float zp = (zeros != nullptr) ? hix2_h_bits2f(zeros[sc_idx]) : def_zp;
                #pragma unroll
                for (uint32_t mi = 0u; mi < 4u; ++mi) {
                    if (mi < m_n) {
                        acc[mi] += sc * (grp_dot[mi] - zp * grp_sum_x[mi]);
                    }
                }
            }
        }

        if (row_valid) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                if (mi < m_n) {
                    out_base[static_cast<uint64_t>(m0 + mi) * args.n_rows + row] = hix2_f2h_bits(acc[mi]);
                }
            }
        }
    }
}

} // namespace hix2_kir
