#pragma once

// Native HIX2-KIR fractional_q4 (fq4) Quantized Kernels.
// Weight layout:
//   weight_packed: uint8_t[N, K/2]   low_nibble_even_col (q_even = p & 0xF, q_odd = p >> 4), q in [0..15]
//   weight_scale:  f16[N, K/256]
//   weight_offset: f16[N, K/256]
// Exact dequant: w = (q + offset_g) * scale_g
// Group-sum identity:
//   sum_{k in g} x_k * (q_k + offset_g) * scale_g
//     = scale_g * (a_scale * sum_{k in g} (a_k * q_k) + offset_g * group_sum_x[m, g])
// where q_k in [0..15] fits in signed int8 for both Wave32 sdot4 and RDNA3 wmma_i32_16x16x16_iu8.

#include "../../../abi/common/hix2_fq4_abi.h"
#include "../common/hix2_common.h"
#include "../common/hix2_kir_sched.h"
#include "../common/hix2_wmma.h"
#include "hix2_fq4_quant_util.h"

namespace hix2_kir {

template <bool UseSlc>
__device__ __forceinline__ uint32_t fq4_read_u32(G_CPTR(uint32_t) __restrict__ p) {
    if constexpr (UseSlc) {
        uint32_t v = __builtin_nontemporal_load(p);
        asm volatile("" : "+v"(v));
        return v;
    }
    return *p;
}

template <bool UseSlc>
__device__ __forceinline__ uint2 fq4_read_u64(G_CPTR(uint2) __restrict__ p) {
    if constexpr (UseSlc) {
        const uint64_t v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(uint64_t)>(p));
        uint32_t lo = static_cast<uint32_t>(v);
        uint32_t hi = static_cast<uint32_t>(v >> 32);
        asm volatile("" : "+v"(lo), "+v"(hi));
        return make_uint2(lo, hi);
    }
    return *p;
}

template <bool UseSlc>
__device__ __forceinline__ uint4 fq4_read_u128(G_CPTR(uint4) __restrict__ p) {
    if constexpr (UseSlc) {
        using v4i = uint32_t __attribute__((ext_vector_type(4)));
        v4i v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4i)>(p));
        asm volatile("" : "+v"(v));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *p;
}

__device__ __forceinline__ void fq4_unpack8_s8(uint32_t pk, uint32_t& q0123, uint32_t& q4567) {
    const uint32_t q_even = pk & 0x0F0F0F0Fu;
    const uint32_t q_odd = (pk >> 4) & 0x0F0F0F0Fu;
    q0123 = __builtin_amdgcn_perm(q_odd, q_even, 0x05010400u);
    q4567 = __builtin_amdgcn_perm(q_odd, q_even, 0x07030602u);
}

__device__ __forceinline__ int32_t fq4_wave_sum_i32(int32_t v) {
    v += hix2_shfl_xor_i32<16>(v);
    v += hix2_shfl_xor_i32<8>(v);
    v += hix2_shfl_xor_i32<4>(v);
    v += hix2_shfl_xor_i32<2>(v);
    v += hix2_shfl_xor_i32<1>(v);
    return v;
}

__device__ __forceinline__ float fq4_block_max_256_f32(float v, float* lds_red) {
    v = hix2_wave_max_f32(v);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    hix2_kir::kir_lds_barrier();
    if (lane == 0u) lds_red[wave] = v;
    hix2_kir::kir_lds_barrier();
    float mx = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        mx = fmaxf(mx, lds_red[w]);
    }
    return mx;
}

__device__ __forceinline__ void fq4_store_elem(uint64_t base_va, uint64_t off, uint32_t out_f32, float v) {
    if (out_f32 != 0u) {
        reinterpret_cast<G_PTR(float)>(base_va)[off] = v;
    } else {
        reinterpret_cast<G_PTR(uint16_t)>(base_va)[off] = hix2_f2h_bits(v);
    }
}

// ---------------------------------------------------------------------------
// 1. Direct fractional_q4 embedding row lookup + dequant -> f16
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fq4_embed_lookup_impl(const Hix2Fq4EmbedLookupArgs& args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.hidden_size == 0u || args.group_size == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(args.ids_va)[t];
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(args.out_va) +
                          static_cast<uint64_t>(t) * args.hidden_size;

    if (tok >= args.vocab_size) {
        for (uint32_t d = tid; d < args.hidden_size; d += 256u) {
            out[d] = 0u;
        }
        return;
    }

    const uint32_t gs = args.group_size;
    const uint32_t n_groups = args.hidden_size / gs;
    const uint64_t pk_row = static_cast<uint64_t>(tok) * (args.hidden_size >> 1);
    const uint64_t sc_row = static_cast<uint64_t>(tok) * n_groups;
    G_CPTR(uint8_t) packed = reinterpret_cast<G_CPTR(uint8_t)>(args.packed_va) + pk_row;
    G_CPTR(uint16_t) scale = reinterpret_cast<G_CPTR(uint16_t)>(args.scale_va) + sc_row;
    G_CPTR(uint16_t) offset = reinterpret_cast<G_CPTR(uint16_t)>(args.offset_va) + sc_row;

    for (uint32_t d = tid; d < args.hidden_size; d += 256u) {
        const uint32_t g = (gs == HIX2_FQ4_GROUP_SIZE) ? (d >> 8) : (d / gs);
        const uint8_t pk = packed[d >> 1];
        const uint32_t q = ((d & 1u) != 0u) ? ((pk >> 4) & 0xFu) : (pk & 0xFu);
        const float sc = hix2_h_bits2f(scale[g]);
        const float off = hix2_h_bits2f(offset[g]);
        const float w = (static_cast<float>(q) + off) * sc * args.scale_out;
        out[d] = hix2_f2h_bits(w);
    }
}

// ---------------------------------------------------------------------------
// 2. Dynamic per-token symmetric INT8 quantizer + 256-elem group sum
//    Outputs: out_i8[n_rows, k_cols], out_sc[n_rows], out_gsum[n_rows, k_cols/256]
//    Grid: (n_rows, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fq4_quant_a8_impl(const Hix2Fq4QuantA8Args& args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.n_rows || args.k_cols == 0u || (args.k_cols % HIX2_FQ4_GROUP_SIZE) != 0u) return;

    __shared__ float s_red[8];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t x_stride = (args.x_stride != 0u) ? args.x_stride : args.k_cols;
    const uint32_t n_groups = args.k_cols >> 8;

    G_CPTR(uint4) x_row = reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(t) * x_stride);
    G_PTR(uint8_t) out_i8 = reinterpret_cast<G_PTR(uint8_t)>(args.out_i8_va) +
                            static_cast<uint64_t>(t) * args.k_cols;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);
    G_PTR(float) out_gsum = reinterpret_cast<G_PTR(float)>(args.out_gsum_va) +
                            static_cast<uint64_t>(t) * n_groups;

    float max_abs = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        float v[8];
        fq4_unpack_8_f16(x_row[static_cast<uint64_t>(g) * 32u + lane], v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            max_abs = fmaxf(max_abs, fabsf(v[i]));
        }
    }
    const float row_max = fq4_block_max_256_f32(max_abs, s_red);
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        float v[8];
        fq4_unpack_8_f16(x_row[static_cast<uint64_t>(g) * 32u + lane], v);
        fq4_emit_group256_wave32(v, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 3. Wave32 sdot4 Decode GEMV (m = 1..8)
//    CtaSk == 1: block=(128), grid=(ceil(n_rows/4), 1, 1) — 1 wave per row
//    CtaSk == 4: block=(256), grid=(ceil(n_rows/2), 1, 1) — 4 waves per row split groups
// ---------------------------------------------------------------------------
template <uint32_t CtaSk, bool UseSlc>
__device__ __forceinline__ void fq4_gemv_a8_run(const Hix2Fq4GemvA8Args& args) {
    static_assert(CtaSk == 1u || CtaSk == 4u, "CtaSk must be 1 or 4");
    const uint32_t m_cnt = args.m_tokens;
    if (m_cnt == 0u || m_cnt > 8u || args.k_cols == 0u || (args.k_cols % HIX2_FQ4_GROUP_SIZE) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = (CtaSk == 1u)
        ? (static_cast<uint32_t>(blockIdx.x) * 4u + wave)
        : (static_cast<uint32_t>(blockIdx.x) * 2u + (wave >> 2));
    const uint32_t sk_idx = (CtaSk == 1u) ? 0u : (wave & 3u);
    const uint32_t row_slot = (CtaSk == 1u) ? 0u : (wave >> 2);
    if (row >= args.n_rows) return;

    const uint32_t n_groups = args.k_cols >> 8;
    const uint32_t k_pk_u32 = args.k_cols >> 3;
    const uint32_t k_x_u64 = args.k_cols >> 3;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;

    G_CPTR(uint32_t) w_pk = reinterpret_cast<G_CPTR(uint32_t)>(args.packed_va) + static_cast<uint64_t>(row) * k_pk_u32;
    G_CPTR(uint16_t) w_sc = reinterpret_cast<G_CPTR(uint16_t)>(args.scale_va) + static_cast<uint64_t>(row) * n_groups;
    G_CPTR(uint16_t) w_off = reinterpret_cast<G_CPTR(uint16_t)>(args.offset_va) + static_cast<uint64_t>(row) * n_groups;
    G_CPTR(uint2) x_i8 = reinterpret_cast<G_CPTR(uint2)>(args.x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) x_gsum = reinterpret_cast<G_CPTR(float)>(args.x_gsum_va);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t g = sk_idx; g < n_groups; g += CtaSk) {
        const uint32_t pk = fq4_read_u32<UseSlc>(w_pk + g * 32u + lane);
        uint32_t q0123 = 0u, q4567 = 0u;
        fq4_unpack8_s8(pk, q0123, q4567);

        const float ws = hix2_h_bits2f(w_sc[g]);
        const float wo = hix2_h_bits2f(w_off[g]);

        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const uint2 xv = x_i8[static_cast<uint64_t>(m) * k_x_u64 + g * 32u + lane];
                int32_t d = sdot4_i8(static_cast<int32_t>(q0123), static_cast<int32_t>(xv.x), 0);
                d = sdot4_i8(static_cast<int32_t>(q4567), static_cast<int32_t>(xv.y), d);
                d = fq4_wave_sum_i32(d);
                if (lane == 0u) {
                    const float xs = x_sc[m];
                    const float xg = x_gsum[static_cast<uint64_t>(m) * n_groups + g];
                    acc[m] += ws * (xs * static_cast<float>(d) + wo * xg);
                }
            }
        }
    }

    if constexpr (CtaSk == 4u) {
        __shared__ float s_red[2][4][8];
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                s_red[row_slot][sk_idx][m] = (m < m_cnt) ? acc[m] : 0.0f;
            }
        }
        hix2_kir::kir_lds_barrier();
        if (sk_idx == 0u && lane < m_cnt) {
            const uint32_t m = lane;
            const float tot =
                (s_red[row_slot][0][m] + s_red[row_slot][1][m] +
                 s_red[row_slot][2][m] + s_red[row_slot][3][m]) * args.out_mult;
            fq4_store_elem(args.out_va, static_cast<uint64_t>(m) * row_stride + row, args.out_f32, tot);
        }
    } else {
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const float tot = acc[m] * args.out_mult;
                    fq4_store_elem(args.out_va, static_cast<uint64_t>(m) * row_stride + row, args.out_f32, tot);
                }
            }
        }
    }
}

template <uint32_t CtaSk>
__device__ __forceinline__ void fq4_gemv_a8_impl(const Hix2Fq4GemvA8Args& args) {
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        fq4_gemv_a8_run<CtaSk, true>(args);
    } else {
        fq4_gemv_a8_run<CtaSk, false>(args);
    }
}

// Coalesced ktile32 Wave32 sdot4 Decode GEMV (m = 1..8)
// Grid: (n_rows / 32, 1, 1), Block: (256, 1, 1) — 8 waves split K groups across 1 t32 block;
// each lane owns 1 row (zero intra-wave reductions, 512B coalesced uint4 loads, scalar x_i8 broadcast).
// Shared ktile32 GEMV core specialized on MaxM in {1, 4, 8} so m=1/4 avoid dead accumulators
// and uniform scalar SMEM loads feed v_dot4_i32_i8 directly while VMEM streams weights.
template <bool UseSlc, uint32_t MaxM>
__device__ __forceinline__ void fq4_gemv_a8_k32_core_m(
    uint64_t packed_va,
    uint64_t scale_va,
    uint64_t offset_va,
    uint64_t out_va,
    uint32_t local_t32_u,
    uint32_t row_stride_u,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_gsum_va,
    uint32_t m_lim,
    uint32_t n_groups_u,
    uint32_t k_u4_u,
    uint32_t out_f32_u,
    float out_mult,
    float (&s_red)[8][8][32]) {
    static_assert(MaxM == 1u || MaxM == 4u || MaxM == 8u, "MaxM must be 1, 4, or 8");
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave_u = hix2_readfirst_u32(tid >> 5);
    const uint32_t lane = tid & 31u;
    const uint32_t row = local_t32_u * 32u + lane;

    G_CPTR(uint4) __restrict__ pk_u4 = reinterpret_cast<G_CPTR(uint4)>(packed_va) + static_cast<uint64_t>(local_t32_u) * n_groups_u * 256u;
    G_CPTR(uint16_t) __restrict__ w_sc = reinterpret_cast<G_CPTR(uint16_t)>(scale_va) + static_cast<uint64_t>(local_t32_u) * n_groups_u * 32u;
    G_CPTR(uint16_t) __restrict__ w_off = reinterpret_cast<G_CPTR(uint16_t)>(offset_va) + static_cast<uint64_t>(local_t32_u) * n_groups_u * 32u;
    G_CPTR(uint4) __restrict__ x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(float) __restrict__ x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    G_CPTR(float) __restrict__ x_gsum = reinterpret_cast<G_CPTR(float)>(x_gsum_va);

    float f_acc[MaxM];
    #pragma unroll
    for (uint32_t m = 0u; m < MaxM; ++m) {
        f_acc[m] = 0.0f;
    }

    for (uint32_t g_u = wave_u; g_u < n_groups_u; g_u += 8u) {
        int32_t acc[MaxM];
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            acc[m] = 0;
        }
        const uint64_t g_pk_off = static_cast<uint64_t>(g_u) * 256u + lane;
        const uint32_t g_x_off = g_u * 16u;

        constexpr bool kPrefetch = (MaxM == 1u);
        uint4 cur_pk4 = kPrefetch
            ? fq4_read_u128<UseSlc>(pk_u4 + g_pk_off)
            : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll 1
        for (uint32_t kt2 = 0u; kt2 < 8u; ++kt2) {
            const uint32_t kt2_u = hix2_readfirst_u32(kt2);
            uint4 nxt_pk4;
            if constexpr (kPrefetch) {
                nxt_pk4 = (kt2_u + 1u < 8u)
                    ? fq4_read_u128<UseSlc>(pk_u4 + g_pk_off + (kt2_u + 1u) * 32u)
                    : make_uint4(0u, 0u, 0u, 0u);
            } else {
                nxt_pk4 = make_uint4(0u, 0u, 0u, 0u);
                cur_pk4 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_off + kt2_u * 32u);
            }
            const uint32_t pkw[4] = {cur_pk4.x, cur_pk4.y, cur_pk4.z, cur_pk4.w};
            #pragma unroll
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t q0, q1, q2, q3;
                fq4_unpack8_s8(pkw[s * 2u + 0u], q0, q1);
                fq4_unpack8_s8(pkw[s * 2u + 1u], q2, q3);
                const uint32_t x_k_off = g_x_off + kt2_u * 2u + s;
                #pragma unroll
                for (uint32_t m = 0u; m < MaxM; ++m) {
                    if (MaxM == 1u || m < m_lim) {
                        const uint32_t xm_off = m * k_u4_u + x_k_off;
                        const uint4 xv = x_u4[xm_off];
                        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), acc[m]);
                        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                        d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                        acc[m] = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                        if constexpr (MaxM == 8u) {
                            __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
            }
            if constexpr (kPrefetch) {
                cur_pk4 = nxt_pk4;
            }
        }

        const uint64_t m_off = static_cast<uint64_t>(g_u) * 32u + lane;
        const float ws = hix2_h_bits2f(w_sc[m_off]);
        const float wo = hix2_h_bits2f(w_off[m_off]);
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (MaxM == 1u || m < m_lim) {
                const float xs = x_sc[m];
                const float xg = x_gsum[m * n_groups_u + g_u];
                f_acc[m] += ws * (xs * static_cast<float>(acc[m]) + wo * xg);
            }
        }
    }

    #pragma unroll
    for (uint32_t m = 0u; m < MaxM; ++m) {
        if (MaxM == 1u || m < m_lim) {
            s_red[m][wave_u][lane] = f_acc[m];
        }
    }
    hix2_kir::kir_lds_barrier();
    if (wave_u == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < MaxM; ++m) {
            if (MaxM == 1u || m < m_lim) {
                const float tot =
                    (s_red[m][0][lane] + s_red[m][1][lane] + s_red[m][2][lane] + s_red[m][3][lane] +
                     s_red[m][4][lane] + s_red[m][5][lane] + s_red[m][6][lane] + s_red[m][7][lane]) * out_mult;
                fq4_store_elem(out_va, static_cast<uint64_t>(m) * row_stride_u + row, out_f32_u, tot);
            }
        }
    }
}

template <bool UseSlc>
__device__ __forceinline__ void fq4_gemv_a8_k32_core(
    uint64_t packed_va,
    uint64_t scale_va,
    uint64_t offset_va,
    uint64_t out_va,
    uint32_t local_t32,
    uint32_t row_stride,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_gsum_va,
    uint32_t m_cnt,
    uint32_t k_cols,
    uint32_t out_f32,
    float out_mult,
    float (&s_red)[8][8][32]) {
    const uint32_t m_lim = hix2_readfirst_u32(m_cnt);
    const uint32_t local_t32_u = hix2_readfirst_u32(local_t32);
    const uint32_t row_stride_u = hix2_readfirst_u32(row_stride);
    const uint32_t n_groups_u = hix2_readfirst_u32(k_cols >> 8);
    const uint32_t k_u4_u = hix2_readfirst_u32(k_cols >> 4);
    const uint32_t out_f32_u = hix2_readfirst_u32(out_f32);
    if (m_lim == 1u) {
        fq4_gemv_a8_k32_core_m<UseSlc, 1u>(
            packed_va, scale_va, offset_va, out_va, local_t32_u, row_stride_u,
            x_i8_va, x_sc_va, x_gsum_va, m_lim, n_groups_u, k_u4_u, out_f32_u, out_mult, s_red);
    } else if (m_lim <= 4u) {
        fq4_gemv_a8_k32_core_m<UseSlc, 4u>(
            packed_va, scale_va, offset_va, out_va, local_t32_u, row_stride_u,
            x_i8_va, x_sc_va, x_gsum_va, m_lim, n_groups_u, k_u4_u, out_f32_u, out_mult, s_red);
    } else {
        fq4_gemv_a8_k32_core_m<UseSlc, 8u>(
            packed_va, scale_va, offset_va, out_va, local_t32_u, row_stride_u,
            x_i8_va, x_sc_va, x_gsum_va, m_lim, n_groups_u, k_u4_u, out_f32_u, out_mult, s_red);
    }
}

template <bool UseSlc>
__device__ __forceinline__ void fq4_gemv_a8_k32_run(const Hix2Fq4GemvA8Args& args, float (&s_red)[8][8][32]) {
    const uint32_t m_cnt = args.m_tokens;
    if (m_cnt == 0u || m_cnt > 8u || args.k_cols == 0u || (args.k_cols & 255u) != 0u || (args.n_rows & 31u) != 0u) return;
    const uint32_t t32 = static_cast<uint32_t>(blockIdx.x);
    if (t32 >= (args.n_rows >> 5)) return;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;
    fq4_gemv_a8_k32_core<UseSlc>(
        args.packed_va, args.scale_va, args.offset_va, args.out_va,
        t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
        m_cnt, args.k_cols, args.out_f32, args.out_mult, s_red);
}

__device__ __forceinline__ void fq4_resolve_multi4_t32(
    const Hix2Fq4Multi4Args& args,
    uint32_t t32_g,
    uint32_t& out_mi,
    uint32_t& out_local_t32,
    uint32_t& out_row_stride) {
    uint32_t mi = 0u;
    uint32_t base = 0u;
    if (t32_g >= args.t32_end[0]) {
        mi = 1u;
        base = args.t32_end[0];
        if (t32_g >= args.t32_end[1]) {
            mi = 2u;
            base = args.t32_end[1];
            if (t32_g >= args.t32_end[2]) {
                mi = 3u;
                base = args.t32_end[2];
            }
        }
    }
    out_mi = mi;
    out_local_t32 = t32_g - base;
    out_row_stride = (args.t32_end[mi] - base) * 32u;
}

__device__ __forceinline__ void fq4_gemv_a8_multi4_k32_impl(const Hix2Fq4Multi4Args& args) {
    __shared__ float s_red[8][8][32];
    const uint32_t m_cnt = args.m_tokens;
    const uint32_t t32_g = static_cast<uint32_t>(blockIdx.x);
    if (m_cnt == 0u || m_cnt > 8u || args.k_cols == 0u || (args.k_cols & 255u) != 0u || t32_g >= args.t32_end[3]) return;
    uint32_t mi = 0u, local_t32 = 0u, row_stride = 0u;
    fq4_resolve_multi4_t32(args, t32_g, mi, local_t32, row_stride);
    if constexpr (kTargetArch.has_mall()) {
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemv_a8_k32_core<true>(
                args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                m_cnt, args.k_cols, args.out_f32, args.out_mult, s_red);
            return;
        }
    }
    fq4_gemv_a8_k32_core<false>(
        args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
        local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
        m_cnt, args.k_cols, args.out_f32, args.out_mult, s_red);
}

__device__ __forceinline__ void fq4_gemv_a8_k32_impl(const Hix2Fq4GemvA8Args& args) {
    __shared__ float s_red[8][8][32];
    if constexpr (kTargetArch.has_mall()) {
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemv_a8_k32_run<true>(args, s_red);
        } else {
            fq4_gemv_a8_k32_run<false>(args, s_red);
        }
    } else {
        fq4_gemv_a8_k32_run<false>(args, s_red);
    }
}

// ---------------------------------------------------------------------------
// Consolidated RDNA3+ WMMA implementations (single #if defined(HIX2_RDNA3))
// All dispatch sites below use `if constexpr (kTargetArch.has_wmma_i8)`.
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA3)
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_run(const Hix2Fq4GemmA8Args& args) {
    uint32_t bm = static_cast<uint32_t>(blockIdx.x);
    uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    const uint32_t ntm = (args.m_tokens + 63u) >> 6;
    const uint32_t ntn = (args.n_rows + 63u) >> 6;
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, rt, ntm, ntn);
    const uint32_t m0 = bm * 64u;
    if (m0 >= args.m_tokens || args.k_cols == 0u || (args.k_cols % HIX2_FQ4_GROUP_SIZE) != 0u) return;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t count = (rem < 64u) ? rem : 64u;
    if (rt * 64u >= args.n_rows) return;

    __shared__ __attribute__((aligned(16))) uint32_t x_lds[64][20];
    __shared__ float x_sc_lds[64];
    __shared__ float x_gsum_lds[64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < 64u) {
        x_sc_lds[tid] = (tid < count) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m0 + tid] : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    const uint32_t n_groups = args.k_cols >> 8;
    const uint32_t k_words = args.k_cols >> 2;
    const uint32_t k_pk_bytes = args.k_cols >> 1;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;

    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(uint8_t) pk_base = reinterpret_cast<G_CPTR(uint8_t)>(args.packed_va);
    G_CPTR(uint16_t) w_sc_base = reinterpret_cast<G_CPTR(uint16_t)>(args.scale_va);
    G_CPTR(uint16_t) w_off_base = reinterpret_cast<G_CPTR(uint16_t)>(args.offset_va);
    G_CPTR(float) x_gsum_ptr = reinterpret_cast<G_CPTR(float)>(args.x_gsum_va);

    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t m_wave_off = wm * 16u;
    const uint32_t w_row = rt * 64u + wn * 32u + lane;
    const bool w_row_valid = (w_row < args.n_rows);

    float f_lo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float f_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t l16 = lane & 15u;
    const uint32_t col_lo = rt * 64u + wn * 32u + static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t col_hi = col_lo + 16u;

    for (uint32_t g = 0u; g < n_groups; ++g) {
        if (tid < 64u) {
            x_gsum_lds[tid] = (tid < count)
                ? x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups + g]
                : 0.0f;
        }
        hix2_i32x8 c_lo = {0, 0, 0, 0, 0, 0, 0, 0};
        hix2_i32x8 c_hi = {0, 0, 0, 0, 0, 0, 0, 0};

        const uint32_t kt_group_base = g * 16u;
        #pragma unroll 1
        for (uint32_t kt_chunk = 0u; kt_chunk < 16u; kt_chunk += 4u) {
            #pragma unroll
            for (int rep = 0; rep < 4; ++rep) {
                const uint32_t idx = tid + static_cast<uint32_t>(rep) * 256u;
                const uint32_t tm = idx >> 4;
                const uint32_t kw = idx & 15u;
                if (tm < count) {
                    x_lds[tm][kw] = xi_base[static_cast<uint64_t>(m0 + tm) * k_words +
                                            static_cast<uint64_t>(kt_group_base + kt_chunk) * 4u + kw];
                } else {
                    x_lds[tm][kw] = 0u;
                }
            }
            hix2_kir::kir_lds_barrier();

            #pragma unroll 1
            for (uint32_t kt_loc = 0u; kt_loc < 4u; ++kt_loc) {
                uint32_t q[4] = {0u, 0u, 0u, 0u};
                if (w_row_valid) {
                    const uint64_t byte_off =
                        static_cast<uint64_t>(w_row) * k_pk_bytes +
                        static_cast<uint64_t>(kt_group_base + kt_chunk + kt_loc) * 8u;
                    const uint2 pk2 = fq4_read_u64<UseSlc>(reinterpret_cast<G_CPTR(uint2)>(pk_base + byte_off));
                    fq4_unpack8_s8(pk2.x, q[0], q[1]);
                    fq4_unpack8_s8(pk2.y, q[2], q[3]);
                }
                hix2_i32x4 b_lo, b_hi;
                hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
                const uint4 av = *reinterpret_cast<const uint4*>(&x_lds[m_wave_off + l16][kt_loc * 4u]);
                const hix2_i32x4 a = {
                    static_cast<int>(av.x), static_cast<int>(av.y),
                    static_cast<int>(av.z), static_cast<int>(av.w)
                };
                c_lo = hix2_wmma_i32_s8(a, b_lo, c_lo);
                c_hi = hix2_wmma_i32_s8(a, b_hi, c_hi);
            }
            hix2_kir::kir_lds_barrier();
        }

        const float ws_lo = (col_lo < args.n_rows) ? hix2_h_bits2f(w_sc_base[static_cast<uint64_t>(col_lo) * n_groups + g]) : 0.0f;
        const float wo_lo = (col_lo < args.n_rows) ? hix2_h_bits2f(w_off_base[static_cast<uint64_t>(col_lo) * n_groups + g]) : 0.0f;
        const float ws_hi = (col_hi < args.n_rows) ? hix2_h_bits2f(w_sc_base[static_cast<uint64_t>(col_hi) * n_groups + g]) : 0.0f;
        const float wo_hi = (col_hi < args.n_rows) ? hix2_h_bits2f(w_off_base[static_cast<uint64_t>(col_hi) * n_groups + g]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            const float xm = x_sc_lds[m_loc];
            const float xg = x_gsum_lds[m_loc];
            f_lo[i] += ws_lo * (xm * static_cast<float>(c_lo[i]) + wo_lo * xg);
            f_hi[i] += ws_hi * (xm * static_cast<float>(c_hi[i]) + wo_hi * xg);
        }
        hix2_kir::kir_lds_barrier();
    }

    const bool store_lo = (col_lo < args.n_rows);
    const bool store_hi = (col_hi < args.n_rows);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
        if (m_loc < count) {
            const uint64_t row_off = static_cast<uint64_t>(m0 + m_loc) * row_stride;
            if (store_lo) fq4_store_elem(args.out_va, row_off + col_lo, args.out_f32, f_lo[i] * args.out_mult);
            if (store_hi) fq4_store_elem(args.out_va, row_off + col_hi, args.out_f32, f_hi[i] * args.out_mult);
        }
    }
}

// High-AI RDNA3 WMMA 64x128x64 kernel on coalesced `ktile32` layout:
// - Grid: (tiles_m * tiles_n, 1, 1), Block: (256, 1, 1)
// - 8 waves = 2 M-waves x 4 N-waves; each wave owns 32x32 (2x2 WMMA tiles = 16 WMMAs/K64)
// - Double-buffered sA_w[2][64][16] + x_gsum_lds[2][64] (1 syncthreads/K64) + 2D serpentine rasterization
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_k32_core(
    uint64_t pk_va,
    uint64_t sc_va,
    uint64_t off_va,
    uint64_t out_va,
    uint32_t local_t32,
    uint32_t row_stride,
    bool t32_valid,
    uint32_t m0,
    uint32_t count,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_gsum_va,
    uint32_t k_cols,
    uint32_t out_f32,
    float out_mult) {
    __shared__ __attribute__((aligned(16))) uint32_t sA_w[2][64][16];
    __shared__ float x_sc_lds[64];
    __shared__ float x_gsum_lds[2][64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < 64u) {
        x_sc_lds[tid] = (tid < count) ? reinterpret_cast<G_CPTR(float)>(x_sc_va)[m0 + tid] : 0.0f;
    }

    const uint32_t n_groups = k_cols >> 8;
    const uint32_t k_u4 = k_cols >> 4;

    G_CPTR(uint4) xi_u4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(uint4) pk_u4 = reinterpret_cast<G_CPTR(uint4)>(pk_va);
    G_CPTR(uint16_t) w_sc_base = reinterpret_cast<G_CPTR(uint16_t)>(sc_va);
    G_CPTR(uint16_t) w_off_base = reinterpret_cast<G_CPTR(uint16_t)>(off_va);
    G_CPTR(float) x_gsum_ptr = reinterpret_cast<G_CPTR(float)>(x_gsum_va);

    const uint32_t wm = wave >> 2;
    const uint32_t m_wave_off = wm * 32u;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_k4 = tid & 3u;
    const bool a_valid = (a_row < count);
    const uint32_t sa_off = (a_k4 ^ (a_row & 3u)) << 2;

    auto load_x_k64 = [&](uint32_t step_idx) __attribute__((always_inline)) {
        if (!a_valid) return make_uint4(0u, 0u, 0u, 0u);
        return xi_u4[static_cast<uint64_t>(m0 + a_row) * k_u4 + static_cast<uint64_t>(step_idx) * 4u + a_k4];
    };

    const uint32_t total_steps = n_groups * 4u;
    uint4 a_pref = load_x_k64(0u);
    *reinterpret_cast<uint4*>(&sA_w[0][a_row][sa_off]) = a_pref;
    if (tid < 64u) {
        x_gsum_lds[0][tid] = (tid < count) ? x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups] : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    float facc[2][2][8];
    hix2_i32x8 c[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            c[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
        }
    }

    const uint32_t l16 = lane & 15u;
    const uint32_t sw_l16 = l16 & 3u;
    const uint32_t m0_w = m_wave_off + l16;
    const uint32_t n_lo_32 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t n_hi_32 = n_lo_32 + 16u;
    const uint32_t col_lo = local_t32 * 32u + n_lo_32;
    const uint32_t col_hi = local_t32 * 32u + n_hi_32;

    const uint64_t t32_pk_base = static_cast<uint64_t>(local_t32) * n_groups * 256u;
    const uint64_t t32_meta_base = static_cast<uint64_t>(local_t32) * n_groups * 32u;

    auto wmma_k16_step = [&](uint32_t cur_buf, uint32_t kk, uint32_t pk_lo, uint32_t pk_hi) __attribute__((always_inline)) {
        uint32_t q[4];
        fq4_unpack8_s8(pk_lo, q[0], q[1]);
        fq4_unpack8_s8(pk_hi, q[2], q[3]);
        hix2_i32x4 b_lo, b_hi;
        hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
        const uint32_t k_off = (kk ^ sw_l16) << 2;
        const uint4 av0 = *reinterpret_cast<const uint4*>(&sA_w[cur_buf][m0_w + 0u][k_off]);
        const uint4 av1 = *reinterpret_cast<const uint4*>(&sA_w[cur_buf][m0_w + 16u][k_off]);
        const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
        const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
        c[0][0] = hix2_wmma_i32_s8(a0, b_lo, c[0][0]);
        c[0][1] = hix2_wmma_i32_s8(a0, b_hi, c[0][1]);
        c[1][0] = hix2_wmma_i32_s8(a1, b_lo, c[1][0]);
        c[1][1] = hix2_wmma_i32_s8(a1, b_hi, c[1][1]);
    };

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t g = step >> 2;
        const uint32_t sub = step & 3u;
        const uint32_t cur = step & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (step + 1u < total_steps);

        if (has_next) {
            a_pref = load_x_k64(step + 1u);
        }
        float next_gsum = 0.0f;
        if (has_next && sub == 3u && tid < 64u && tid < count) {
            next_gsum = x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups + (g + 1u)];
        }

        #pragma unroll
        for (uint32_t kt2_sub = 0u; kt2_sub < 2u; ++kt2_sub) {
            // Issue both 128B pk4 loads upfront so DRAM latency overlaps WMMA
        }
        {
            uint4 pk4_0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pk4_1 = make_uint4(0u, 0u, 0u, 0u);
            if (t32_valid) {
                const uint64_t g_pk_base = t32_pk_base + (static_cast<uint64_t>(g) * 8u + sub * 2u) * 32u + lane;
                pk4_0 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_base);
                pk4_1 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_base + 32u);
            }
            wmma_k16_step(cur, 0u, pk4_0.x, pk4_0.y);
            wmma_k16_step(cur, 1u, pk4_0.z, pk4_0.w);
            wmma_k16_step(cur, 2u, pk4_1.x, pk4_1.y);
            wmma_k16_step(cur, 3u, pk4_1.z, pk4_1.w);
        }

        if (sub == 3u) {
            if (t32_valid) {
                const uint64_t m_base = t32_meta_base + static_cast<uint64_t>(g) * 32u;
                const float ws_lo = hix2_h_bits2f(w_sc_base[m_base + n_lo_32]);
                const float wo_lo = hix2_h_bits2f(w_off_base[m_base + n_lo_32]);
                const float ws_hi = hix2_h_bits2f(w_sc_base[m_base + n_hi_32]);
                const float wo_hi = hix2_h_bits2f(w_off_base[m_base + n_hi_32]);
                const uint32_t gbuf = g & 1u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t m_loc0 = m_wave_off + static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                    const uint32_t m_loc1 = m_loc0 + 16u;
                    const float xm0 = x_sc_lds[m_loc0];
                    const float xg0 = x_gsum_lds[gbuf][m_loc0];
                    const float xm1 = x_sc_lds[m_loc1];
                    const float xg1 = x_gsum_lds[gbuf][m_loc1];
                    facc[0][0][i] += ws_lo * (xm0 * static_cast<float>(c[0][0][i]) + wo_lo * xg0);
                    facc[0][1][i] += ws_hi * (xm0 * static_cast<float>(c[0][1][i]) + wo_hi * xg0);
                    facc[1][0][i] += ws_lo * (xm1 * static_cast<float>(c[1][0][i]) + wo_lo * xg1);
                    facc[1][1][i] += ws_hi * (xm1 * static_cast<float>(c[1][1][i]) + wo_hi * xg1);
                }
            }
            c[0][0] = {0, 0, 0, 0, 0, 0, 0, 0};
            c[0][1] = {0, 0, 0, 0, 0, 0, 0, 0};
            c[1][0] = {0, 0, 0, 0, 0, 0, 0, 0};
            c[1][1] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&sA_w[nxt][a_row][sa_off]) = a_pref;
            if (sub == 3u && tid < 64u) {
                x_gsum_lds[(g + 1u) & 1u][tid] = next_gsum;
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    if (t32_valid) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(mi) * 16u +
                                       static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                if (m_loc < count) {
                    const uint64_t row_off = static_cast<uint64_t>(m0 + m_loc) * row_stride;
                    fq4_store_elem(out_va, row_off + col_lo, out_f32, facc[mi][0][i] * out_mult);
                    fq4_store_elem(out_va, row_off + col_hi, out_f32, facc[mi][1][i] * out_mult);
                }
            }
        }
    }
}

template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_k32_run(const Hix2Fq4GemmA8Args& args) {
    const int M = static_cast<int>(args.m_tokens);
    const int N = static_cast<int>(args.n_rows);
    const int K = static_cast<int>(args.k_cols);
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0 || (N & 31) != 0) return;

    const uint32_t tiles_m = (args.m_tokens + 63u) >> 6;
    const uint32_t tiles_n = (args.n_rows + 127u) >> 7;
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    if (bid >= tiles_m * tiles_n) return;

    uint32_t bm = bid / tiles_n;
    uint32_t bn = bid - bm * tiles_n;
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, tiles_m, tiles_n);
    const uint32_t m0 = bm * 64u;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t count = (rem < 64u) ? rem : 64u;
    const uint32_t wn = (static_cast<uint32_t>(threadIdx.x) >> 5) & 3u;
    const uint32_t t32 = bn * 4u + wn;
    const uint32_t nt32 = args.n_rows >> 5;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;
    fq4_gemm_a8_wmma_k32_core<UseSlc>(
        args.packed_va, args.scale_va, args.offset_va, args.out_va,
        t32, row_stride, t32 < nt32, m0, count,
        args.x_i8_va, args.x_sc_va, args.x_gsum_va,
        args.k_cols, args.out_f32, args.out_mult);
}

// Higher-AI RDNA3 WMMA 128x128x64 kernel on coalesced `ktile32` layout:
// - Grid: (tiles_m_128 * tiles_n_128, 1, 1), Block: (256, 1, 1)
// - 8 waves = 2 M-waves x 4 N-waves; each wave owns 64x32 (4x2 WMMA tiles = 8 WMMAs/K16)
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_128x128_k32_run(const Hix2Fq4GemmA8Args& args) {
    const int M = static_cast<int>(args.m_tokens);
    const int N = static_cast<int>(args.n_rows);
    const int K = static_cast<int>(args.k_cols);
    if (M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0 || (N & 31) != 0) return;

    const uint32_t tiles_m = (args.m_tokens + 127u) >> 7;
    const uint32_t tiles_n = (args.n_rows + 127u) >> 7;
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    if (bid >= tiles_m * tiles_n) return;

    uint32_t bm = bid / tiles_n;
    uint32_t bn = bid - bm * tiles_n;
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, tiles_m, tiles_n);
    const uint32_t m0 = bm * 128u;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t count = (rem < 128u) ? rem : 128u;

    __shared__ __attribute__((aligned(16))) uint32_t sA_w[2][128][16];
    __shared__ float x_sc_lds[128];
    __shared__ float x_gsum_lds[2][128];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < 128u) {
        x_sc_lds[tid] = (tid < count) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m0 + tid] : 0.0f;
    }

    const uint32_t n_groups = args.k_cols >> 8;
    const uint32_t k_u4 = args.k_cols >> 4;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;
    const uint32_t nt32 = args.n_rows >> 5;

    G_CPTR(uint4) xi_u4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
    G_CPTR(uint4) pk_u4 = reinterpret_cast<G_CPTR(uint4)>(args.packed_va);
    G_CPTR(uint16_t) w_sc_base = reinterpret_cast<G_CPTR(uint16_t)>(args.scale_va);
    G_CPTR(uint16_t) w_off_base = reinterpret_cast<G_CPTR(uint16_t)>(args.offset_va);
    G_CPTR(float) x_gsum_ptr = reinterpret_cast<G_CPTR(float)>(args.x_gsum_va);

    const uint32_t wm = wave >> 2;
    const uint32_t wn = wave & 3u;
    const uint32_t m_wave_off = wm * 64u;
    const uint32_t t32 = static_cast<uint32_t>(bn) * 4u + wn;
    const bool t32_valid = (t32 < nt32);

    const uint32_t a_row0 = tid >> 2;
    const uint32_t a_row1 = (tid + 256u) >> 2;
    const uint32_t a_k4 = tid & 3u;
    const bool a_valid0 = (a_row0 < count);
    const bool a_valid1 = (a_row1 < count);
    const uint32_t sa_off0 = (a_k4 ^ (a_row0 & 3u)) << 2;
    const uint32_t sa_off1 = (a_k4 ^ (a_row1 & 3u)) << 2;

    uint4 a_pref0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 a_pref1 = make_uint4(0u, 0u, 0u, 0u);
    if (a_valid0) a_pref0 = xi_u4[static_cast<uint64_t>(m0 + a_row0) * k_u4 + a_k4];
    if (a_valid1) a_pref1 = xi_u4[static_cast<uint64_t>(m0 + a_row1) * k_u4 + a_k4];
    *reinterpret_cast<uint4*>(&sA_w[0][a_row0][sa_off0]) = a_pref0;
    *reinterpret_cast<uint4*>(&sA_w[0][a_row1][sa_off1]) = a_pref1;
    if (tid < 128u) {
        x_gsum_lds[0][tid] = (tid < count) ? x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups] : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    float facc[4][2][8];
    hix2_i32x8 c[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            c[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
        }
    }

    const uint32_t l16 = lane & 15u;
    const uint32_t sw_l16 = l16 & 3u;
    const uint32_t m0_w = m_wave_off + l16;
    const uint32_t n_lo_32 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t n_hi_32 = n_lo_32 + 16u;
    const uint32_t col_lo = t32 * 32u + n_lo_32;
    const uint32_t col_hi = t32 * 32u + n_hi_32;

    const uint64_t t32_pk_base = static_cast<uint64_t>(t32) * n_groups * 256u;
    const uint64_t t32_meta_base = static_cast<uint64_t>(t32) * n_groups * 32u;

    auto wmma_k16_step_4x2 = [&](uint32_t cur_buf, uint32_t kk, uint32_t pk_lo, uint32_t pk_hi) __attribute__((always_inline)) {
        uint32_t q[4];
        fq4_unpack8_s8(pk_lo, q[0], q[1]);
        fq4_unpack8_s8(pk_hi, q[2], q[3]);
        hix2_i32x4 b_lo, b_hi;
        hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
        const uint32_t k_off = (kk ^ sw_l16) << 2;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint4 av = *reinterpret_cast<const uint4*>(&sA_w[cur_buf][m0_w + static_cast<uint32_t>(mi) * 16u][k_off]);
            const hix2_i32x4 a = {static_cast<int>(av.x), static_cast<int>(av.y), static_cast<int>(av.z), static_cast<int>(av.w)};
            c[mi][0] = hix2_wmma_i32_s8(a, b_lo, c[mi][0]);
            c[mi][1] = hix2_wmma_i32_s8(a, b_hi, c[mi][1]);
        }
    };

    const uint32_t total_steps = n_groups * 4u;
    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t g = step >> 2;
        const uint32_t sub = step & 3u;
        const uint32_t cur = step & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (step + 1u < total_steps);

        if (has_next) {
            const uint64_t next_k = static_cast<uint64_t>(step + 1u) * 4u + a_k4;
            a_pref0 = make_uint4(0u, 0u, 0u, 0u);
            a_pref1 = make_uint4(0u, 0u, 0u, 0u);
            if (a_valid0) a_pref0 = xi_u4[static_cast<uint64_t>(m0 + a_row0) * k_u4 + next_k];
            if (a_valid1) a_pref1 = xi_u4[static_cast<uint64_t>(m0 + a_row1) * k_u4 + next_k];
        }
        float next_gsum = 0.0f;
        if (has_next && sub == 3u && tid < 128u && tid < count) {
            next_gsum = x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups + (g + 1u)];
        }

        uint4 pk4_0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pk4_1 = make_uint4(0u, 0u, 0u, 0u);
        if (t32_valid) {
            const uint64_t g_pk_base = t32_pk_base + (static_cast<uint64_t>(g) * 8u + sub * 2u) * 32u + lane;
            pk4_0 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_base);
            pk4_1 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_base + 32u);
        }
        wmma_k16_step_4x2(cur, 0u, pk4_0.x, pk4_0.y);
        wmma_k16_step_4x2(cur, 1u, pk4_0.z, pk4_0.w);
        wmma_k16_step_4x2(cur, 2u, pk4_1.x, pk4_1.y);
        wmma_k16_step_4x2(cur, 3u, pk4_1.z, pk4_1.w);

        if (sub == 3u) {
            if (t32_valid) {
                const uint64_t m_base = t32_meta_base + static_cast<uint64_t>(g) * 32u;
                const float ws_lo = hix2_h_bits2f(w_sc_base[m_base + n_lo_32]);
                const float wo_lo = hix2_h_bits2f(w_off_base[m_base + n_lo_32]);
                const float ws_hi = hix2_h_bits2f(w_sc_base[m_base + n_hi_32]);
                const float wo_hi = hix2_h_bits2f(w_off_base[m_base + n_hi_32]);
                const uint32_t gbuf = g & 1u;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(mi) * 16u +
                                               static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                        const float xm = x_sc_lds[m_loc];
                        const float xg = x_gsum_lds[gbuf][m_loc];
                        facc[mi][0][i] += ws_lo * (xm * static_cast<float>(c[mi][0][i]) + wo_lo * xg);
                        facc[mi][1][i] += ws_hi * (xm * static_cast<float>(c[mi][1][i]) + wo_hi * xg);
                    }
                    c[mi][0] = {0, 0, 0, 0, 0, 0, 0, 0};
                    c[mi][1] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&sA_w[nxt][a_row0][sa_off0]) = a_pref0;
            *reinterpret_cast<uint4*>(&sA_w[nxt][a_row1][sa_off1]) = a_pref1;
            if (sub == 3u && tid < 128u) {
                x_gsum_lds[(g + 1u) & 1u][tid] = next_gsum;
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    if (t32_valid) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(mi) * 16u +
                                       static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                if (m_loc < count) {
                    const uint64_t row_off = static_cast<uint64_t>(m0 + m_loc) * row_stride;
                    fq4_store_elem(args.out_va, row_off + col_lo, args.out_f32, facc[mi][0][i] * args.out_mult);
                    fq4_store_elem(args.out_va, row_off + col_hi, args.out_f32, facc[mi][1][i] * args.out_mult);
                }
            }
        }
    }
}

template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_m16_k32_core(
    uint64_t packed_va,
    uint64_t scale_va,
    uint64_t offset_va,
    uint64_t out_va,
    uint32_t local_t32,
    uint32_t row_stride,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_gsum_va,
    uint32_t m_cnt,
    uint32_t k_cols,
    uint32_t out_f32,
    float out_mult) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t l16 = lane & 15u;
    const uint32_t hi16 = lane >> 4;
    const uint32_t m_lim = hix2_readfirst_u32(m_cnt);

    const uint32_t n_groups = k_cols >> 8;
    const uint32_t k_u4 = k_cols >> 4;
    G_CPTR(uint4) pk_u4 = reinterpret_cast<G_CPTR(uint4)>(packed_va) + static_cast<uint64_t>(local_t32) * n_groups * 256u;
    G_CPTR(uint16_t) w_sc = reinterpret_cast<G_CPTR(uint16_t)>(scale_va) + static_cast<uint64_t>(local_t32) * n_groups * 32u;
    G_CPTR(uint16_t) w_off = reinterpret_cast<G_CPTR(uint16_t)>(offset_va) + static_cast<uint64_t>(local_t32) * n_groups * 32u;
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    G_CPTR(float) x_gsum = reinterpret_cast<G_CPTR(float)>(x_gsum_va);

    __shared__ float x_sc_lds[16];
    if (tid < 16u) {
        x_sc_lds[tid] = (tid < m_lim) ? x_sc[tid] : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    float f_lo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float f_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t n_lo_32 = static_cast<uint32_t>(hix2_wmma_col(static_cast<int>(lane)));
    const uint32_t n_hi_32 = n_lo_32 + 16u;

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        hix2_i32x8 c_lo = {0, 0, 0, 0, 0, 0, 0, 0};
        hix2_i32x8 c_hi = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint64_t g_pk_off = static_cast<uint64_t>(g) * 256u + lane;
        const uint64_t g_x_off = static_cast<uint64_t>(g) * 16u;

        #pragma unroll 1
        for (uint32_t kt2 = 0u; kt2 < 8u; ++kt2) {
            const uint4 pk4 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_off + kt2 * 32u);
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (l16 < m_lim) {
                xv = x_u4[static_cast<uint64_t>(l16) * k_u4 + g_x_off + kt2 * 2u + hi16];
            }
            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
            hix2_i32x4 a0, a1;
            hix2_wmma_split32_i8(xw, lane, a0, a1);

            uint32_t q[4];
            fq4_unpack8_s8(pk4.x, q[0], q[1]);
            fq4_unpack8_s8(pk4.y, q[2], q[3]);
            hix2_i32x4 b_lo, b_hi;
            hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
            c_lo = hix2_wmma_i32_s8(a0, b_lo, c_lo);
            c_hi = hix2_wmma_i32_s8(a0, b_hi, c_hi);

            fq4_unpack8_s8(pk4.z, q[0], q[1]);
            fq4_unpack8_s8(pk4.w, q[2], q[3]);
            hix2_wmma_split32_i8(q, lane, b_lo, b_hi);
            c_lo = hix2_wmma_i32_s8(a1, b_lo, c_lo);
            c_hi = hix2_wmma_i32_s8(a1, b_hi, c_hi);
        }

        const uint64_t m_base = static_cast<uint64_t>(g) * 32u;
        const float ws_lo = hix2_h_bits2f(w_sc[m_base + n_lo_32]);
        const float wo_lo = hix2_h_bits2f(w_off[m_base + n_lo_32]);
        const float ws_hi = hix2_h_bits2f(w_sc[m_base + n_hi_32]);
        const float wo_hi = hix2_h_bits2f(w_off[m_base + n_hi_32]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t m_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
            if (m_loc < m_lim) {
                const float xm = x_sc_lds[m_loc];
                const float xg = x_gsum[static_cast<uint64_t>(m_loc) * n_groups + g];
                f_lo[i] += ws_lo * (xm * static_cast<float>(c_lo[i]) + wo_lo * xg);
                f_hi[i] += ws_hi * (xm * static_cast<float>(c_hi[i]) + wo_hi * xg);
            }
        }
    }

    __shared__ float s_red[8][8][32];
    const uint32_t row_col = local_t32 * 32u + lane;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t m_base = half * 8u;
        if (m_base < m_lim) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t m_loc = static_cast<uint32_t>(hix2_wmma_row(static_cast<int>(lane), i));
                const uint32_t m_sub = m_loc - m_base;
                if (m_loc >= m_base && m_loc < m_base + 8u && m_loc < m_lim) {
                    s_red[m_sub][wave][n_lo_32] = f_lo[i];
                    s_red[m_sub][wave][n_hi_32] = f_hi[i];
                }
            }
            hix2_kir::kir_lds_barrier();
            const uint32_t m_out = m_base + wave;
            if (m_out < m_lim) {
                const float tot =
                    (s_red[wave][0][lane] + s_red[wave][1][lane] + s_red[wave][2][lane] + s_red[wave][3][lane] +
                     s_red[wave][4][lane] + s_red[wave][5][lane] + s_red[wave][6][lane] + s_red[wave][7][lane]) * out_mult;
                fq4_store_elem(out_va, static_cast<uint64_t>(m_out) * row_stride + row_col, out_f32, tot);
            }
            if (half == 0u && m_lim > 8u) hix2_kir::kir_lds_barrier();
        }
    }
}
#else
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_run(const Hix2Fq4GemmA8Args&) {}
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_k32_core(
    uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, bool,
    uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, float) {}
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_k32_run(const Hix2Fq4GemmA8Args&) {}
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_128x128_k32_run(const Hix2Fq4GemmA8Args&) {}
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_wmma_m16_k32_core(
    uint64_t, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t,
    uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, float) {}
#endif

// ---------------------------------------------------------------------------
// 4. Prefill / Batched-Verify GEMM (BM=64 tokens x BN=64 rows, block=256)
//    UseWmma=true uses RDNA3 v_wmma_i32_16x16x16_iu8 (#if HIX2_RDNA3)
//    UseWmma=false uses Wave32 v_dot4_i32_i8 (gfx1030 + gfx1100 WMMA-OFF)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void fq4_nowmma_lds_barrier() {
    if constexpr (kTargetArch.l3_infinity_cache_mb == 0) {
        __syncthreads(); // RDNA1 LLVM SIInsertWaitcnts needs workgroup acquire to avoid K-loop vscnt inflation (24->82, +16.9%).
    } else {
        hix2_kir::kir_lds_barrier();
    }
}

template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_nowmma_run(const Hix2Fq4GemmA8Args& args) {
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    if (m0 >= args.m_tokens || args.k_cols == 0u || (args.k_cols % HIX2_FQ4_GROUP_SIZE) != 0u) return;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t count = (rem < 64u) ? rem : 64u;
    const uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    if (rt * 64u >= args.n_rows) return;

    __shared__ __attribute__((aligned(16))) uint32_t x_lds[64][20];
    __shared__ float x_sc_lds[64];
    __shared__ float x_gsum_lds[64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < 64u) {
        x_sc_lds[tid] = (tid < count) ? reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[m0 + tid] : 0.0f;
    }
    fq4_nowmma_lds_barrier();

    const uint32_t n_groups = args.k_cols >> 8;
    const uint32_t k_words = args.k_cols >> 2;
    const uint32_t k_pk_bytes = args.k_cols >> 1;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;

    G_CPTR(uint32_t) xi_base = reinterpret_cast<G_CPTR(uint32_t)>(args.x_i8_va);
    G_CPTR(uint8_t) pk_base = reinterpret_cast<G_CPTR(uint8_t)>(args.packed_va);
    G_CPTR(uint16_t) w_sc_base = reinterpret_cast<G_CPTR(uint16_t)>(args.scale_va);
    G_CPTR(uint16_t) w_off_base = reinterpret_cast<G_CPTR(uint16_t)>(args.offset_va);
    G_CPTR(float) x_gsum_ptr = reinterpret_cast<G_CPTR(float)>(args.x_gsum_va);

    const uint32_t wm = wave >> 1;
    const uint32_t wn = wave & 1u;
    const uint32_t m_wave_off = wm * 16u;
    const uint32_t w_row = rt * 64u + wn * 32u + lane;
    const bool w_row_valid = (w_row < args.n_rows);

    float f_acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (uint32_t g = 0u; g < n_groups; ++g) {
        if (tid < 64u) {
            x_gsum_lds[tid] = (tid < count)
                ? x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups + g]
                : 0.0f;
        }
        int32_t acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

        const uint32_t kt_group_base = g * 16u;
        #pragma unroll 1
        for (uint32_t kt_chunk = 0u; kt_chunk < 16u; kt_chunk += 4u) {
            #pragma unroll
            for (int rep = 0; rep < 4; ++rep) {
                const uint32_t idx = tid + static_cast<uint32_t>(rep) * 256u;
                const uint32_t tm = idx >> 4;
                const uint32_t kw = idx & 15u;
                if (tm < count) {
                    x_lds[tm][kw] = xi_base[static_cast<uint64_t>(m0 + tm) * k_words +
                                            static_cast<uint64_t>(kt_group_base + kt_chunk) * 4u + kw];
                } else {
                    x_lds[tm][kw] = 0u;
                }
            }
            fq4_nowmma_lds_barrier();

            #pragma unroll 1
            for (uint32_t kt_loc = 0u; kt_loc < 4u; ++kt_loc) {
                uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
                if (w_row_valid) {
                    const uint64_t byte_off =
                        static_cast<uint64_t>(w_row) * k_pk_bytes +
                        static_cast<uint64_t>(kt_group_base + kt_chunk + kt_loc) * 8u;
                    const uint2 pk2 = fq4_read_u64<UseSlc>(reinterpret_cast<G_CPTR(uint2)>(pk_base + byte_off));
                    fq4_unpack8_s8(pk2.x, q0, q1);
                    fq4_unpack8_s8(pk2.y, q2, q3);
                }
                #pragma unroll
                for (int tm = 0; tm < 16; ++tm) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(&x_lds[m_wave_off + tm][kt_loc * 4u]);
                    int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), acc[tm]);
                    d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                    d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                    acc[tm] = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            fq4_nowmma_lds_barrier();
        }

        if (w_row_valid) {
            const float ws = hix2_h_bits2f(w_sc_base[static_cast<uint64_t>(w_row) * n_groups + g]);
            const float wo = hix2_h_bits2f(w_off_base[static_cast<uint64_t>(w_row) * n_groups + g]);
            #pragma unroll
            for (int tm = 0; tm < 16; ++tm) {
                const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
                const float xm = x_sc_lds[m_loc];
                const float xg = x_gsum_lds[m_loc];
                f_acc[tm] += ws * (xm * static_cast<float>(acc[tm]) + wo * xg);
            }
        }
        fq4_nowmma_lds_barrier();
    }

    if (w_row_valid) {
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
            if (m_loc < count) {
                const uint64_t out_off = static_cast<uint64_t>(m0 + m_loc) * row_stride + w_row;
                fq4_store_elem(args.out_va, out_off, args.out_f32, f_acc[tm] * args.out_mult);
            }
        }
    }
}

template <bool UseWmma>
__device__ __forceinline__ void fq4_gemm_a8_impl(const Hix2Fq4GemmA8Args& args) {
    if constexpr (kTargetArch.has_wmma_i8 && UseWmma) {
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_wmma_run<true>(args);
        } else {
            fq4_gemm_a8_wmma_run<false>(args);
        }
        return;
    }
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        fq4_gemm_a8_nowmma_run<true>(args);
    } else {
        fq4_gemm_a8_nowmma_run<false>(args);
    }
}

// ---------------------------------------------------------------------------
// 5. Coalesced ktile32 GEMM (Wave32 nowmma 64x64x64 + RDNA3 WMMA 64x128x64)
//    ktile32 layout (n_rows % 32 == 0, k_cols % 256 == 0):
//      packed: uint4[n_rows/32][k_cols/256][8][32]
//      scale/offset: uint16_t[n_rows/32][k_cols/256][32]
// ---------------------------------------------------------------------------
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_nowmma_k32_core(
    uint64_t pk_va,
    uint64_t sc_va,
    uint64_t off_va,
    uint64_t out_va,
    uint32_t local_t32,
    uint32_t row_stride,
    bool t32_valid,
    uint32_t m0,
    uint32_t count,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_gsum_va,
    uint32_t k_cols,
    uint32_t out_f32,
    float out_mult) {
    __shared__ __attribute__((aligned(16))) uint32_t x_lds[2][64][16];
    __shared__ float x_sc_lds[64];
    __shared__ float x_gsum_lds[2][64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (tid < 64u) {
        x_sc_lds[tid] = (tid < count) ? reinterpret_cast<G_CPTR(float)>(x_sc_va)[m0 + tid] : 0.0f;
    }

    const uint32_t n_groups = k_cols >> 8;
    const uint32_t k_u4 = k_cols >> 4;

    G_CPTR(uint4) xi_u4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(uint4) pk_u4 = reinterpret_cast<G_CPTR(uint4)>(pk_va);
    G_CPTR(uint16_t) w_sc_base = reinterpret_cast<G_CPTR(uint16_t)>(sc_va);
    G_CPTR(uint16_t) w_off_base = reinterpret_cast<G_CPTR(uint16_t)>(off_va);
    G_CPTR(float) x_gsum_ptr = reinterpret_cast<G_CPTR(float)>(x_gsum_va);

    const uint32_t wm = wave >> 1;
    const uint32_t m_wave_off = wm * 16u;
    const uint32_t w_row = local_t32 * 32u + lane;

    const uint32_t a_row = tid >> 2;
    const uint32_t a_k4 = tid & 3u;
    const bool a_valid = (a_row < count);
    const uint32_t sa_off = (a_k4 ^ (a_row & 3u)) << 2;

    auto load_x_k64 = [&](uint32_t step_idx) __attribute__((always_inline)) {
        if (!a_valid) return make_uint4(0u, 0u, 0u, 0u);
        return xi_u4[static_cast<uint64_t>(m0 + a_row) * k_u4 + static_cast<uint64_t>(step_idx) * 4u + a_k4];
    };

    const uint32_t total_steps = n_groups * 4u;
    uint4 a_pref = load_x_k64(0u);
    *reinterpret_cast<uint4*>(&x_lds[0][a_row][sa_off]) = a_pref;
    if (tid < 64u) {
        x_gsum_lds[0][tid] = (tid < count) ? x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups] : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    float f_acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    int32_t acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    const uint64_t t32_pk_base = static_cast<uint64_t>(local_t32) * n_groups * 256u;
    const uint64_t t32_meta_base = static_cast<uint64_t>(local_t32) * n_groups * 32u;

    for (uint32_t step = 0u; step < total_steps; ++step) {
        const uint32_t g = step >> 2;
        const uint32_t sub = step & 3u;
        const uint32_t cur = step & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (step + 1u < total_steps);

        if (has_next) {
            a_pref = load_x_k64(step + 1u);
        }
        float next_gsum = 0.0f;
        if (has_next && sub == 3u && tid < 64u && tid < count) {
            next_gsum = x_gsum_ptr[static_cast<uint64_t>(m0 + tid) * n_groups + (g + 1u)];
        }

        #pragma unroll 1
        for (uint32_t kt2_sub = 0u; kt2_sub < 2u; ++kt2_sub) {
            uint4 pk4 = make_uint4(0u, 0u, 0u, 0u);
            if (t32_valid) {
                const uint64_t g_pk_off = t32_pk_base + (static_cast<uint64_t>(g) * 8u + sub * 2u + kt2_sub) * 32u + lane;
                pk4 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_off);
            }
            const uint32_t words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            #pragma unroll 1
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t q0, q1, q2, q3;
                fq4_unpack8_s8(words[s * 2u], q0, q1);
                fq4_unpack8_s8(words[s * 2u + 1u], q2, q3);
                const uint32_t x_k = kt2_sub * 2u + s;
                #pragma unroll
                for (int tm = 0; tm < 16; ++tm) {
                    const uint32_t mr = m_wave_off + static_cast<uint32_t>(tm);
                    const uint32_t x_off = (x_k ^ (mr & 3u)) << 2;
                    const uint4 xv = *reinterpret_cast<const uint4*>(&x_lds[cur][mr][x_off]);
                    int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), acc[tm]);
                    d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                    d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                    acc[tm] = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }

        if (sub == 3u) {
            if (t32_valid) {
                const uint64_t m_off = t32_meta_base + static_cast<uint64_t>(g) * 32u + lane;
                const float ws = hix2_h_bits2f(w_sc_base[m_off]);
                const float wo = hix2_h_bits2f(w_off_base[m_off]);
                const uint32_t gbuf = g & 1u;
                #pragma unroll
                for (int tm = 0; tm < 16; ++tm) {
                    const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
                    f_acc[tm] += ws * (x_sc_lds[m_loc] * static_cast<float>(acc[tm]) + wo * x_gsum_lds[gbuf][m_loc]);
                    acc[tm] = 0;
                }
            }
        }

        if (has_next) {
            *reinterpret_cast<uint4*>(&x_lds[nxt][a_row][sa_off]) = a_pref;
            if (sub == 3u && tid < 64u) {
                x_gsum_lds[(g + 1u) & 1u][tid] = next_gsum;
            }
            hix2_kir::kir_lds_barrier();
        }
    }

    if (t32_valid) {
        #pragma unroll
        for (int tm = 0; tm < 16; ++tm) {
            const uint32_t m_loc = m_wave_off + static_cast<uint32_t>(tm);
            if (m_loc < count) {
                const uint64_t out_off = static_cast<uint64_t>(m0 + m_loc) * row_stride + w_row;
                fq4_store_elem(out_va, out_off, out_f32, f_acc[tm] * out_mult);
            }
        }
    }
}

template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_nowmma_k32_run(const Hix2Fq4GemmA8Args& args) {
    if (args.m_tokens == 0u || args.k_cols == 0u || (args.k_cols % HIX2_FQ4_GROUP_SIZE) != 0u || (args.n_rows & 31u) != 0u) return;
    uint32_t bm = static_cast<uint32_t>(blockIdx.x);
    uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    const uint32_t ntm = (args.m_tokens + 63u) >> 6;
    const uint32_t ntn = (args.n_rows + 63u) >> 6;
    if (bm >= ntm || rt >= ntn) return;
    kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, rt, ntm, ntn);
    const uint32_t m0 = bm * 64u;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t count = (rem < 64u) ? rem : 64u;
    const uint32_t wn = (static_cast<uint32_t>(threadIdx.x) >> 5) & 1u;
    const uint32_t t32 = rt * 2u + wn;
    const uint32_t nt32 = args.n_rows >> 5;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;
    fq4_gemm_a8_nowmma_k32_core<UseSlc>(
        args.packed_va, args.scale_va, args.offset_va, args.out_va,
        t32, row_stride, t32 < nt32, m0, count,
        args.x_i8_va, args.x_sc_va, args.x_gsum_va,
        args.k_cols, args.out_f32, args.out_mult);
}

__device__ __forceinline__ void fq4_gemm_a8_wmma_128x128_k32_impl(const Hix2Fq4GemmA8Args& args) {
    if constexpr (kTargetArch.has_wmma_i8) {
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_wmma_128x128_k32_run<true>(args);
        } else {
            fq4_gemm_a8_wmma_128x128_k32_run<false>(args);
        }
    } else {
        fq4_gemm_a8_nowmma_k32_run<false>(args);
    }
}

template <bool UseWmma>
__device__ __forceinline__ void fq4_gemm_a8_k32_impl(const Hix2Fq4GemmA8Args& args) {
    if constexpr (kTargetArch.has_wmma_i8) {
        if constexpr (UseWmma) {
            if (hix2_readfirst_u32(args.use_slc) != 0u) {
                fq4_gemm_a8_wmma_k32_run<true>(args);
            } else {
                fq4_gemm_a8_wmma_k32_run<false>(args);
            }
            return;
        }
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_nowmma_k32_run<true>(args);
        } else {
            fq4_gemm_a8_nowmma_k32_run<false>(args);
        }
    } else {
        (void)UseWmma;
        fq4_gemm_a8_nowmma_k32_run<false>(args);
    }
}

// ---------------------------------------------------------------------------
// 6. Specialized M <= 16 (DFlash-2 Verify & Draft) ktile32 Kernels
//    Grid: (nt32, 1, 1), Block: (256, 1, 1) — 8 waves split K groups across 1 t32 block
// ---------------------------------------------------------------------------
template <bool UseSlc>
__device__ __forceinline__ void fq4_gemm_a8_nowmma_m16_k32_core(
    uint64_t packed_va,
    uint64_t scale_va,
    uint64_t offset_va,
    uint64_t out_va,
    uint32_t local_t32,
    uint32_t row_stride,
    uint64_t x_i8_va,
    uint64_t x_sc_va,
    uint64_t x_gsum_va,
    uint32_t m_cnt,
    uint32_t k_cols,
    uint32_t out_f32,
    float out_mult) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lim = hix2_readfirst_u32(m_cnt);

    const uint32_t n_groups = k_cols >> 8;
    const uint32_t k_u4 = k_cols >> 4;
    G_CPTR(uint4) pk_u4 = reinterpret_cast<G_CPTR(uint4)>(packed_va) + static_cast<uint64_t>(local_t32) * n_groups * 256u;
    G_CPTR(uint16_t) w_sc = reinterpret_cast<G_CPTR(uint16_t)>(scale_va) + static_cast<uint64_t>(local_t32) * n_groups * 32u;
    G_CPTR(uint16_t) w_off = reinterpret_cast<G_CPTR(uint16_t)>(offset_va) + static_cast<uint64_t>(local_t32) * n_groups * 32u;
    G_CPTR(uint4) x_u4 = reinterpret_cast<G_CPTR(uint4)>(x_i8_va);
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(x_sc_va);
    G_CPTR(float) x_gsum = reinterpret_cast<G_CPTR(float)>(x_gsum_va);

    __shared__ float x_sc_lds[16];
    if (tid < 16u) {
        x_sc_lds[tid] = (tid < m_lim) ? x_sc[tid] : 0.0f;
    }
    hix2_kir::kir_lds_barrier();

    float f_acc[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        int32_t acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const uint64_t g_pk_off = static_cast<uint64_t>(g) * 256u + lane;
        const uint64_t g_x_off = static_cast<uint64_t>(g) * 16u;

        #pragma unroll 1
        for (uint32_t kt2 = 0u; kt2 < 8u; ++kt2) {
            const uint4 pk4 = fq4_read_u128<UseSlc>(pk_u4 + g_pk_off + kt2 * 32u);
            const uint32_t pkw[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            #pragma unroll 1
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t q0, q1, q2, q3;
                fq4_unpack8_s8(pkw[s * 2u + 0u], q0, q1);
                fq4_unpack8_s8(pkw[s * 2u + 1u], q2, q3);
                #pragma unroll
                for (uint32_t m = 0u; m < 16u; ++m) {
                    if (m < m_lim) {
                        const uint64_t xm_off = static_cast<uint64_t>(m) * k_u4 + g_x_off + kt2 * 2u + s;
                        const uint4 xv = x_u4[xm_off];
                        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), acc[m]);
                        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                        d = sdot4_i8(static_cast<int32_t>(q2), static_cast<int32_t>(xv.z), d);
                        acc[m] = sdot4_i8(static_cast<int32_t>(q3), static_cast<int32_t>(xv.w), d);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }

        const uint64_t m_off = static_cast<uint64_t>(g) * 32u + lane;
        const float ws = hix2_h_bits2f(w_sc[m_off]);
        const float wo = hix2_h_bits2f(w_off[m_off]);
        #pragma unroll
        for (uint32_t m = 0u; m < 16u; ++m) {
            if (m < m_lim) {
                const float xg = x_gsum[static_cast<uint64_t>(m) * n_groups + g];
                f_acc[m] += ws * (x_sc_lds[m] * static_cast<float>(acc[m]) + wo * xg);
            }
        }
    }

    __shared__ float s_red[8][8][32];
    const uint32_t row_col = local_t32 * 32u + lane;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t m_base = half * 8u;
        if (m_base < m_lim) {
            #pragma unroll
            for (uint32_t m_sub = 0u; m_sub < 8u; ++m_sub) {
                const uint32_t m = m_base + m_sub;
                if (m < m_lim) {
                    s_red[m_sub][wave][lane] = f_acc[m];
                }
            }
            hix2_kir::kir_lds_barrier();
            const uint32_t m_out = m_base + wave;
            if (m_out < m_lim) {
                const float tot =
                    (s_red[wave][0][lane] + s_red[wave][1][lane] + s_red[wave][2][lane] + s_red[wave][3][lane] +
                     s_red[wave][4][lane] + s_red[wave][5][lane] + s_red[wave][6][lane] + s_red[wave][7][lane]) * out_mult;
                fq4_store_elem(out_va, static_cast<uint64_t>(m_out) * row_stride + row_col, out_f32, tot);
            }
            if (half == 0u && m_lim > 8u) hix2_kir::kir_lds_barrier();
        }
    }
}

template <bool UseWmma>
__device__ __forceinline__ void fq4_gemm_a8_m16_k32_impl(const Hix2Fq4GemmA8Args& args) {
    const uint32_t m_cnt = args.m_tokens;
    const uint32_t t32 = static_cast<uint32_t>(blockIdx.x);
    if (m_cnt == 0u || m_cnt > 16u || args.k_cols == 0u || (args.k_cols & 255u) != 0u ||
        (args.n_rows & 31u) != 0u || t32 >= (args.n_rows >> 5)) return;
    const uint32_t row_stride = (args.out_stride != 0u) ? args.out_stride : args.n_rows;
    if constexpr (kTargetArch.has_wmma_i8) {
        if constexpr (UseWmma) {
            if (hix2_readfirst_u32(args.use_slc) != 0u) {
                fq4_gemm_a8_wmma_m16_k32_core<true>(
                    args.packed_va, args.scale_va, args.offset_va, args.out_va,
                    t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                    m_cnt, args.k_cols, args.out_f32, args.out_mult);
            } else {
                fq4_gemm_a8_wmma_m16_k32_core<false>(
                    args.packed_va, args.scale_va, args.offset_va, args.out_va,
                    t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                    m_cnt, args.k_cols, args.out_f32, args.out_mult);
            }
            return;
        }
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_nowmma_m16_k32_core<true>(
                args.packed_va, args.scale_va, args.offset_va, args.out_va,
                t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                m_cnt, args.k_cols, args.out_f32, args.out_mult);
        } else {
            fq4_gemm_a8_nowmma_m16_k32_core<false>(
                args.packed_va, args.scale_va, args.offset_va, args.out_va,
                t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                m_cnt, args.k_cols, args.out_f32, args.out_mult);
        }
    } else {
        (void)UseWmma;
        fq4_gemm_a8_nowmma_m16_k32_core<false>(
            args.packed_va, args.scale_va, args.offset_va, args.out_va,
            t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
            m_cnt, args.k_cols, args.out_f32, args.out_mult);
    }
}

template <bool UseWmma>
__device__ __forceinline__ void fq4_gemm_a8_m16_multi4_k32_impl(const Hix2Fq4Multi4Args& args) {
    const uint32_t m_cnt = args.m_tokens;
    const uint32_t t32_g = static_cast<uint32_t>(blockIdx.x);
    if (m_cnt == 0u || m_cnt > 16u || args.k_cols == 0u || (args.k_cols & 255u) != 0u || t32_g >= args.t32_end[3]) return;
    uint32_t mi = 0u, local_t32 = 0u, row_stride = 0u;
    fq4_resolve_multi4_t32(args, t32_g, mi, local_t32, row_stride);
    if constexpr (kTargetArch.has_wmma_i8) {
        if constexpr (UseWmma) {
            if (hix2_readfirst_u32(args.use_slc) != 0u) {
                fq4_gemm_a8_wmma_m16_k32_core<true>(
                    args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                    local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                    m_cnt, args.k_cols, args.out_f32, args.out_mult);
            } else {
                fq4_gemm_a8_wmma_m16_k32_core<false>(
                    args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                    local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                    m_cnt, args.k_cols, args.out_f32, args.out_mult);
            }
            return;
        }
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_nowmma_m16_k32_core<true>(
                args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                m_cnt, args.k_cols, args.out_f32, args.out_mult);
        } else {
            fq4_gemm_a8_nowmma_m16_k32_core<false>(
                args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                m_cnt, args.k_cols, args.out_f32, args.out_mult);
        }
    } else {
        (void)UseWmma;
        fq4_gemm_a8_nowmma_m16_k32_core<false>(
            args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
            local_t32, row_stride, args.x_i8_va, args.x_sc_va, args.x_gsum_va,
            m_cnt, args.k_cols, args.out_f32, args.out_mult);
    }
}

template <bool UseWmma>
__device__ __forceinline__ void fq4_gemm_a8_multi4_k32_impl(const Hix2Fq4Multi4Args& args) {
    const int M = static_cast<int>(args.m_tokens);
    const int K = static_cast<int>(args.k_cols);
    const uint32_t total_t32 = args.t32_end[3];
    if (M <= 0 || K <= 0 || (K & 255) != 0 || total_t32 == 0u) return;

    const uint32_t wave = static_cast<uint32_t>(threadIdx.x) >> 5;
    if constexpr (kTargetArch.has_wmma_i8 && UseWmma) {
        const uint32_t tiles_m = (args.m_tokens + 63u) >> 6;
        const uint32_t tiles_n = (total_t32 + 3u) >> 2;
        const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
        if (bid >= tiles_m * tiles_n) return;

        uint32_t bm = bid / tiles_n;
        uint32_t bn = bid - bm * tiles_n;
        kir_rasterize_2d_serpentine<kTargetArch.default_rast_m(8, 4)>(bm, bn, tiles_m, tiles_n);
        const uint32_t m0 = bm * 64u;
        const uint32_t rem = args.m_tokens - m0;
        const uint32_t count = (rem < 64u) ? rem : 64u;
        const uint32_t t32_g = bn * 4u + (wave & 3u);
        uint32_t mi = 0u, local_t32 = 0u, row_stride = 0u;
        const bool t32_valid = (t32_g < total_t32);
        if (t32_valid) {
            fq4_resolve_multi4_t32(args, t32_g, mi, local_t32, row_stride);
        }
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_wmma_k32_core<true>(
                args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                local_t32, row_stride, t32_valid, m0, count,
                args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                args.k_cols, args.out_f32, args.out_mult);
        } else {
            fq4_gemm_a8_wmma_k32_core<false>(
                args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
                local_t32, row_stride, t32_valid, m0, count,
                args.x_i8_va, args.x_sc_va, args.x_gsum_va,
                args.k_cols, args.out_f32, args.out_mult);
        }
        return;
    }
    (void)UseWmma;
    const uint32_t m0 = static_cast<uint32_t>(blockIdx.x) * 64u;
    if (m0 >= args.m_tokens) return;
    const uint32_t rem = args.m_tokens - m0;
    const uint32_t count = (rem < 64u) ? rem : 64u;
    const uint32_t rt = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t32_g = rt * 2u + (wave & 1u);
    uint32_t mi = 0u, local_t32 = 0u, row_stride = 0u;
    const bool t32_valid = (t32_g < total_t32);
    if (t32_valid) {
        fq4_resolve_multi4_t32(args, t32_g, mi, local_t32, row_stride);
    }
    fq4_gemm_a8_nowmma_k32_core<false>(
        args.packed_va[mi], args.scale_va[mi], args.offset_va[mi], args.out_va[mi],
        local_t32, row_stride, t32_valid, m0, count,
        args.x_i8_va, args.x_sc_va, args.x_gsum_va,
        args.k_cols, args.out_f32, args.out_mult);
}

} // namespace hix2_kir
