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
    __syncthreads();
    if (lane == 0u) lds_red[wave] = v;
    __syncthreads();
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

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) +
                             static_cast<uint64_t>(t) * x_stride;
    G_PTR(uint8_t) out_i8 = reinterpret_cast<G_PTR(uint8_t)>(args.out_i8_va) +
                            static_cast<uint64_t>(t) * args.k_cols;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(args.out_sc_va);
    G_PTR(float) out_gsum = reinterpret_cast<G_PTR(float)>(args.out_gsum_va) +
                            static_cast<uint64_t>(t) * n_groups;

    float max_abs = 0.0f;
    for (uint32_t k = tid; k < args.k_cols; k += 256u) {
        const float v = fabsf(hix2_h_bits2f(x_row[k]));
        max_abs = fmaxf(max_abs, v);
    }
    const float row_max = fq4_block_max_256_f32(max_abs, s_red);
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    const uint32_t sub = (lane & 7u) * 4u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t k = g * HIX2_FQ4_GROUP_SIZE + tid;
        const float xv = hix2_h_bits2f(x_row[k]);
        const float gsum = hix2_block_sum_256_f32(xv, s_red);
        if (tid == 0u) {
            out_gsum[g] = gsum;
        }
        int32_t qi = static_cast<int32_t>(rintf(xv * inv_sc));
        if (qi < -127) qi = -127;
        else if (qi > 127) qi = 127;
        const uint32_t qbyte = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        const uint32_t pk4 =
            (__shfl(qbyte, static_cast<int>(sub + 0u), 32) & 0xFFu) |
            ((__shfl(qbyte, static_cast<int>(sub + 1u), 32) & 0xFFu) << 8) |
            ((__shfl(qbyte, static_cast<int>(sub + 2u), 32) & 0xFFu) << 16) |
            ((__shfl(qbyte, static_cast<int>(sub + 3u), 32) & 0xFFu) << 24);
        if (lane < 8u) {
            reinterpret_cast<G_PTR(uint32_t)>(out_i8 + g * HIX2_FQ4_GROUP_SIZE + wave * 32u)[lane] = pk4;
        }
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
        __syncthreads();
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

// ---------------------------------------------------------------------------
// 4. Prefill / Batched-Verify GEMM (BM=64 tokens x BN=64 rows, block=256)
//    UseWmma=true uses RDNA3 v_wmma_i32_16x16x16_iu8 (#if HIX2_RDNA3)
//    UseWmma=false uses Wave32 v_dot4_i32_i8 (gfx1030 + gfx1100 WMMA-OFF)
// ---------------------------------------------------------------------------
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
    __syncthreads();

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
            __syncthreads();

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
            __syncthreads();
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
        __syncthreads();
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
    __syncthreads();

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
            __syncthreads();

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
            __syncthreads();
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
        __syncthreads();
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
#endif

template <bool UseWmma>
__device__ __forceinline__ void fq4_gemm_a8_impl(const Hix2Fq4GemmA8Args& args) {
#if defined(HIX2_RDNA3)
    if constexpr (UseWmma) {
        if (hix2_readfirst_u32(args.use_slc) != 0u) {
            fq4_gemm_a8_wmma_run<true>(args);
        } else {
            fq4_gemm_a8_wmma_run<false>(args);
        }
        return;
    }
#else
    (void)UseWmma;
#endif
    if (hix2_readfirst_u32(args.use_slc) != 0u) {
        fq4_gemm_a8_nowmma_run<true>(args);
    } else {
        fq4_gemm_a8_nowmma_run<false>(args);
    }
}

} // namespace hix2_kir
