#pragma once
// Shared HIX2-KIR RDNA2/RDNA3 centered-U8 (W8A16) decode, dot, and GEMV primitives.
// Weights are stored as u8 = int8 + 128 and decoded in-register to packed FP16x2
// via v_perm_b32(0x64646464, w_u8_4, sel) + v_pk_add_f16(-1152.0f) (0xE480E480u).

#include "hix2_common.h"

namespace hix2_kir_w8 {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
}

__device__ __forceinline__ uint4 load_u4_slc(G_CPTR(uint4) __restrict__ p) {
    const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint32_t dec_u8_pair_f16(uint32_t w_u8_4, uint32_t sel) {
    constexpr uint32_t neg1152 = 0xE480E480u;
    const __half2 h = __hadd2(
        __builtin_bit_cast(__half2, hix2_v_perm_u32(0x64646464u, w_u8_4, sel)),
        __builtin_bit_cast(__half2, neg1152));
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ void dec_u8_u4_f16x8(uint4 w4, uint32_t (&d)[8]) {
    d[0] = dec_u8_pair_f16(w4.x, 0x04010400u);
    d[1] = dec_u8_pair_f16(w4.x, 0x04030402u);
    d[2] = dec_u8_pair_f16(w4.y, 0x04010400u);
    d[3] = dec_u8_pair_f16(w4.y, 0x04030402u);
    d[4] = dec_u8_pair_f16(w4.z, 0x04010400u);
    d[5] = dec_u8_pair_f16(w4.z, 0x04030402u);
    d[6] = dec_u8_pair_f16(w4.w, 0x04010400u);
    d[7] = dec_u8_pair_f16(w4.w, 0x04030402u);
}

__device__ __forceinline__ float dot_f16x8_u4_x2(const uint32_t (&d)[8], uint4 xa, uint4 xb, float acc) {
    acc = hix2_dot2_u32(xa.x, d[0], acc);
    acc = hix2_dot2_u32(xa.y, d[1], acc);
    acc = hix2_dot2_u32(xa.z, d[2], acc);
    acc = hix2_dot2_u32(xa.w, d[3], acc);
    acc = hix2_dot2_u32(xb.x, d[4], acc);
    acc = hix2_dot2_u32(xb.y, d[5], acc);
    acc = hix2_dot2_u32(xb.z, d[6], acc);
    acc = hix2_dot2_u32(xb.w, d[7], acc);
    return acc;
}

__device__ __forceinline__ float dot_w8_u4_x2(uint4 w4, uint4 xa, uint4 xb, float acc) {
    acc = hix2_dot2_u32(xa.x, dec_u8_pair_f16(w4.x, 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.y, dec_u8_pair_f16(w4.x, 0x04030402u), acc);
    acc = hix2_dot2_u32(xa.z, dec_u8_pair_f16(w4.y, 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.w, dec_u8_pair_f16(w4.y, 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.x, dec_u8_pair_f16(w4.z, 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.y, dec_u8_pair_f16(w4.z, 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.z, dec_u8_pair_f16(w4.w, 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.w, dec_u8_pair_f16(w4.w, 0x04030402u), acc);
    return acc;
}

__device__ __forceinline__ float dot_w8_v4_x2(v4u32 w4, uint4 xa, uint4 xb, float acc) {
    acc = hix2_dot2_u32(xa.x, dec_u8_pair_f16(w4[0], 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.y, dec_u8_pair_f16(w4[0], 0x04030402u), acc);
    acc = hix2_dot2_u32(xa.z, dec_u8_pair_f16(w4[1], 0x04010400u), acc);
    acc = hix2_dot2_u32(xa.w, dec_u8_pair_f16(w4[1], 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.x, dec_u8_pair_f16(w4[2], 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.y, dec_u8_pair_f16(w4[2], 0x04030402u), acc);
    acc = hix2_dot2_u32(xb.z, dec_u8_pair_f16(w4[3], 0x04010400u), acc);
    acc = hix2_dot2_u32(xb.w, dec_u8_pair_f16(w4[3], 0x04030402u), acc);
    return acc;
}

__device__ __forceinline__ float dot_f16_u4(uint4 w4, uint4 x4, float acc) {
    acc = hix2_dot2_u32(x4.x, w4.x, acc);
    acc = hix2_dot2_u32(x4.y, w4.y, acc);
    acc = hix2_dot2_u32(x4.z, w4.z, acc);
    acc = hix2_dot2_u32(x4.w, w4.w, acc);
    return acc;
}

__device__ __forceinline__ void dense_w8_stage_and_gemv(
    uint64_t x_va,
    uint32_t k_cols,
    uint64_t w_u8_va,
    uint64_t w_sc_va,
    uint64_t out_va,
    uint32_t n_rows,
    uint32_t g_wave,
    uint32_t g_waves,
    uint32_t tid,
    uint32_t lane,
    uint4* lds_x4,
    uint32_t lds_u4_cap) {
    const uint32_t xv4 = k_cols >> 3;
    const uint32_t kw4 = k_cols >> 4;
    const bool use_lds = ((k_cols & 15u) == 0u) && (((x_va | w_u8_va) & 15ull) == 0ull) && (xv4 <= lds_u4_cap);
    if (use_lds) {
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_va);
        for (uint32_t i = tid; i < xv4; i += 256u) lds_x4[i] = x4[i];
        __syncthreads();
        G_CPTR(float) sc_p = reinterpret_cast<G_CPTR(float)>(w_sc_va);
        G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        for (uint32_t r = g_wave; r < n_rows; r += g_waves) {
            G_CPTR(uint4) w4 = reinterpret_cast<G_CPTR(uint4)>(w_u8_va + static_cast<uint64_t>(r) * k_cols);
            float acc = 0.0f;
            for (uint32_t kw = lane; kw < kw4; kw += 32u) {
                acc = dot_w8_u4_x2(load_u4_slc(w4 + kw), lds_x4[kw * 2u + 0u], lds_x4[kw * 2u + 1u], acc);
            }
            acc = hix2_wave_sum_f32(acc) * sc_p[r];
            if (lane == 0u) out_p[r] = hix2_f2h_bits(acc);
        }
        return;
    }
    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(x_va);
    G_CPTR(uint8_t) wp = reinterpret_cast<G_CPTR(uint8_t)>(w_u8_va);
    G_CPTR(float) scp = reinterpret_cast<G_CPTR(float)>(w_sc_va);
    G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    for (uint32_t r = g_wave; r < n_rows; r += g_waves) {
        G_CPTR(uint8_t) wr = wp + static_cast<uint64_t>(r) * k_cols;
        float acc = 0.0f;
        for (uint32_t k = lane; k < k_cols; k += 32u) {
            acc += hix2_h_bits2f(xp[k]) * static_cast<float>(static_cast<int32_t>(wr[k]) - 128);
        }
        acc = hix2_wave_sum_f32(acc) * scp[r];
        if (lane == 0u) op[r] = hix2_f2h_bits(acc);
    }
}

template <bool IsSwiglu>
__device__ __forceinline__ void dense_w8_small_m(
    uint32_t m_tokens,
    uint32_t n_rows,
    uint32_t k_cols,
    uint64_t x_va,
    uint64_t wg_u8_va,
    uint64_t wg_scale_va,
    uint64_t wu_u8_va,
    uint64_t wu_scale_va,
    uint64_t out_va) {
    const uint32_t m_base = static_cast<uint32_t>(blockIdx.y) * 4u;
    if (m_base >= m_tokens || n_rows == 0u || k_cols == 0u) return;
    const uint32_t rem_m = m_tokens - m_base;
    const uint32_t n_m = (rem_m < 4u) ? rem_m : 4u;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const bool row_valid = (row < n_rows);

    const uint32_t K = k_cols;
    G_CPTR(uint16_t) x_base = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(m_base) * K;
    G_CPTR(uint8_t) wg_row = reinterpret_cast<G_CPTR(uint8_t)>(wg_u8_va) + static_cast<uint64_t>(row) * K;
    G_CPTR(uint8_t) wu_row = IsSwiglu ? (reinterpret_cast<G_CPTR(uint8_t)>(wu_u8_va) + static_cast<uint64_t>(row) * K) : nullptr;
    G_CPTR(float) g_scales = reinterpret_cast<G_CPTR(float)>(wg_scale_va);
    G_CPTR(float) u_scales = IsSwiglu ? reinterpret_cast<G_CPTR(float)>(wu_scale_va) : nullptr;
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(out_va);

    const bool vec_ok = ((K & 15u) == 0u) &&
        (((x_va | wg_u8_va | (IsSwiglu ? wu_u8_va : 0ull)) & 15ull) == 0ull);

    if (m_tokens == 1u) {
        if (!row_valid) return;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        if (vec_ok) {
            G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x_base);
            G_CPTR(uint4) wg4 = reinterpret_cast<G_CPTR(uint4)>(wg_row);
            G_CPTR(uint4) wu4 = IsSwiglu ? reinterpret_cast<G_CPTR(uint4)>(wu_row) : nullptr;
            const uint32_t n_v4_w = K >> 4;
            uint32_t kw = lane;
            for (; kw + 32u < n_v4_w; kw += 64u) {
                const uint4 gv0 = load_u4_slc(wg4 + kw);
                const uint4 gv1 = load_u4_slc(wg4 + kw + 32u);
                const uint4 xa0 = x4[kw * 2u + 0u];
                const uint4 xb0 = x4[kw * 2u + 1u];
                const uint4 xa1 = x4[(kw + 32u) * 2u + 0u];
                const uint4 xb1 = x4[(kw + 32u) * 2u + 1u];
                acc_g = dot_w8_u4_x2(gv0, xa0, xb0, acc_g);
                acc_g = dot_w8_u4_x2(gv1, xa1, xb1, acc_g);
                if constexpr (IsSwiglu) {
                    const uint4 uv0 = load_u4_slc(wu4 + kw);
                    const uint4 uv1 = load_u4_slc(wu4 + kw + 32u);
                    acc_u = dot_w8_u4_x2(uv0, xa0, xb0, acc_u);
                    acc_u = dot_w8_u4_x2(uv1, xa1, xb1, acc_u);
                }
            }
            for (; kw < n_v4_w; kw += 32u) {
                const uint4 gv = load_u4_slc(wg4 + kw);
                const uint4 xa = x4[kw * 2u + 0u];
                const uint4 xb = x4[kw * 2u + 1u];
                acc_g = dot_w8_u4_x2(gv, xa, xb, acc_g);
                if constexpr (IsSwiglu) {
                    const uint4 uv = load_u4_slc(wu4 + kw);
                    acc_u = dot_w8_u4_x2(uv, xa, xb, acc_u);
                }
            }
        } else {
            for (uint32_t k = lane; k < K; k += 32u) {
                const float xv = hix2_h_bits2f(x_base[k]);
                acc_g += xv * static_cast<float>(static_cast<int32_t>(wg_row[k]) - 128);
                if constexpr (IsSwiglu) {
                    acc_u += xv * static_cast<float>(static_cast<int32_t>(wu_row[k]) - 128);
                }
            }
        }
        if constexpr (IsSwiglu) {
            hix2_wave_sum2_f32(acc_g, acc_u);
            if (lane == 0u) {
                const float g = acc_g * g_scales[row];
                const float u = acc_u * u_scales[row];
                out_base[row] = hix2_f2h_bits(silu_f32(g) * u);
            }
        } else {
            const float tot = hix2_wave_sum_f32(acc_g) * g_scales[row];
            if (lane == 0u) {
                out_base[row] = hix2_f2h_bits(tot);
            }
        }
        return;
    }

    __shared__ uint4 x_lds[4][256];
    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (vec_ok) {
        const uint32_t n_v4_w = K >> 4;
        const uint32_t n_v4_x = K >> 3;
        G_CPTR(uint4) wg4 = reinterpret_cast<G_CPTR(uint4)>(wg_row);
        G_CPTR(uint4) wu4 = IsSwiglu ? reinterpret_cast<G_CPTR(uint4)>(wu_row) : nullptr;
        for (uint32_t k_v4_base = 0u; k_v4_base < n_v4_w; k_v4_base += 128u) {
            const uint32_t x_v4_base = k_v4_base * 2u;
            const uint32_t chunk_x = (n_v4_x > x_v4_base) ? ((n_v4_x - x_v4_base < 256u) ? (n_v4_x - x_v4_base) : 256u) : 0u;
            const uint32_t total_items = n_m * 256u;
            for (uint32_t idx = tid; idx < total_items; idx += 128u) {
                const uint32_t b = idx >> 8;
                const uint32_t lv4 = idx & 255u;
                if (lv4 < chunk_x) {
                    x_lds[b][lv4] = reinterpret_cast<G_CPTR(uint4)>(x_base + static_cast<uint64_t>(b) * K)[x_v4_base + lv4];
                }
            }
            __syncthreads();

            if (row_valid) {
                const uint32_t chunk_w = ((n_v4_w - k_v4_base) < 128u) ? (n_v4_w - k_v4_base) : 128u;
                for (uint32_t lkw = lane; lkw < chunk_w; lkw += 32u) {
                    uint32_t dg[8];
                    dec_u8_u4_f16x8(load_u4_slc(wg4 + k_v4_base + lkw), dg);
                    uint32_t du[8];
                    if constexpr (IsSwiglu) {
                        dec_u8_u4_f16x8(load_u4_slc(wu4 + k_v4_base + lkw), du);
                    }
                    for (uint32_t b = 0u; b < n_m; ++b) {
                        const uint4 xa = x_lds[b][lkw * 2u + 0u];
                        const uint4 xb = x_lds[b][lkw * 2u + 1u];
                        acc_g[b] = dot_f16x8_u4_x2(dg, xa, xb, acc_g[b]);
                        if constexpr (IsSwiglu) {
                            acc_u[b] = dot_f16x8_u4_x2(du, xa, xb, acc_u[b]);
                        }
                    }
                }
            }
            if (k_v4_base + 128u < n_v4_w) __syncthreads();
        }
    } else if (row_valid) {
        for (uint32_t k = lane; k < K; k += 32u) {
            const float wg = static_cast<float>(static_cast<int32_t>(wg_row[k]) - 128);
            const float wu = IsSwiglu ? static_cast<float>(static_cast<int32_t>(wu_row[k]) - 128) : 0.0f;
            for (uint32_t b = 0u; b < n_m; ++b) {
                const float xv = hix2_h_bits2f(x_base[static_cast<uint64_t>(b) * K + k]);
                acc_g[b] += xv * wg;
                if constexpr (IsSwiglu) {
                    acc_u[b] += xv * wu;
                }
            }
        }
    }

    if (row_valid) {
        const float sc_g = g_scales[row];
        const float sc_u = IsSwiglu ? u_scales[row] : 0.0f;
        for (uint32_t b = 0u; b < n_m; ++b) {
            if constexpr (IsSwiglu) {
                hix2_wave_sum2_f32(acc_g[b], acc_u[b]);
                if (lane == 0u) {
                    out_base[static_cast<uint64_t>(m_base + b) * n_rows + row] =
                        hix2_f2h_bits(silu_f32(acc_g[b] * sc_g) * (acc_u[b] * sc_u));
                }
            } else {
                const float tot = hix2_wave_sum_f32(acc_g[b]) * sc_g;
                if (lane == 0u) {
                    out_base[static_cast<uint64_t>(m_base + b) * n_rows + row] = hix2_f2h_bits(tot);
                }
            }
        }
    }
}

}  // namespace hix2_kir_w8
