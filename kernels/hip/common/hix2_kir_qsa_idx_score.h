#pragma once
// HIX2-KIR QSA Indexer Decode Scorer & Fast Radix Top-K Selection (D=128).
//
// Model-agnostic Wave32 helpers shared by qwen4_qsa.hip (and future QSA models):
//   - kir_qsa_idx_score_decode_d128: half-wave uint4 (16B/lane, 16 rows/CTA)
//     grid-stride scorer; M==1 stays pure-register (zero LDS/barriers), while
//     2<=M<=8 stages q_idx in 8 KiB LDS and tiles 2 k_comp rows per q LDS load
//     with hoisted causal bounds so k_comp is read ONCE across all M verify
//     tokens instead of M times.
//   - kir_qsa_idx_topk_select_d128: 11-bit MSB radix select with direct LDS
//     histogram atomics (no ballot/readfirst serialization loop on diverse
//     scores) and single-barrier atomic scatter in Fast Paths A & B.

#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"

namespace hix2_kir {

__device__ __forceinline__ float kir_half_wave_sum_f32(float v) {
#if defined(HIX2_RDNA)
    float t;
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(t));
    return v;
#else
    v += hix2_shfl_xor_f32<8>(v);
    v += hix2_shfl_xor_f32<4>(v);
    v += hix2_shfl_xor_f32<2>(v);
    v += hix2_shfl_xor_f32<1>(v);
    return v;
#endif
}

__device__ __forceinline__ float kir_dot4_h2_u4(uint4 qv, uint4 kv) {
    float d = kir_dot2_f16(qv.x, kv.x, 0.0f);
    d = kir_dot2_f16(qv.y, kv.y, d);
    d = kir_dot2_f16(qv.z, kv.z, d);
    return kir_dot2_f16(qv.w, kv.w, d);
}

__device__ __forceinline__ uint16_t kir_nonneg_f32_to_u16(float v) {
    const float c = (v > 0.0f) ? ((v > 65504.0f) ? 65504.0f : v) : 0.0f;
    return hix2_f2h_bits(c);
}

__device__ __forceinline__ uint32_t kir_qsa_u16_scratch_stride(
    uint32_t seq_len_total,
    uint32_t R) {
    return ((seq_len_total / R) + 7u) & ~7u;
}

__device__ __forceinline__ void kir_qsa_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void kir_qsa_sort_u32_asc_256(
    G_PTR(uint32_t) sel_blocks,
    uint32_t count,
    uint32_t tid,
    uint32_t* s_buf,
    uint32_t buf_cap) {
    if (count <= 1u || count > buf_cap) return;
    __threadfence_block();
    kir_qsa_lds_barrier();
    uint32_t n_pad = 1u;
    while (n_pad < count && n_pad < buf_cap) n_pad <<= 1;
#if defined(HIX2_RDNA) || (defined(HIX2_WAVE_SIZE) && HIX2_WAVE_SIZE == 32)
    // Wave32 register/shuffle bitonic sort for n_pad == 512 using s_buf[0..1023]
    // as a ping-pong buffer: cuts 46 LDS barriers down to 7.
    if (n_pad == 512u && buf_cap >= 1024u) {
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5;
        const uint32_t i0 = wave * 64u + lane;
        const uint32_t i1 = i0 + 32u;
        uint32_t v0 = (i0 < count) ? sel_blocks[i0] : 0xFFFFFFFFu;
        uint32_t v1 = (i1 < count) ? sel_blocks[i1] : 0xFFFFFFFFu;

        auto cas_pair = [](uint32_t& a, uint32_t& b, bool asc) __attribute__((always_inline)) {
            if ((a > b) == asc) {
                const uint32_t t = a;
                a = b;
                b = t;
            }
        };
        auto cas_shfl = [lane](uint32_t& v, uint32_t j, bool asc) __attribute__((always_inline)) {
            const uint32_t o = static_cast<uint32_t>(__shfl_xor(static_cast<int>(v), static_cast<int>(j), HIX2_WAVE_SIZE));
            const bool take_max = (((lane & j) != 0u) == asc);
            v = take_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
        };
        auto wave_tail = [&](bool asc) __attribute__((always_inline)) {
            cas_pair(v0, v1, asc);
            #pragma unroll
            for (uint32_t j = 16u; j > 0u; j >>= 1) {
                cas_shfl(v0, j, asc);
                cas_shfl(v1, j, asc);
            }
        };
        auto lds_step = [&](const uint32_t* src, uint32_t* dst, uint32_t j, bool asc) __attribute__((always_inline)) {
            const uint32_t o0 = src[i0 ^ j];
            const uint32_t o1 = src[i1 ^ j];
            const uint32_t a0 = src[i0];
            const uint32_t a1 = src[i1];
            const bool take_max = (((i0 & j) != 0u) == asc);
            dst[i0] = take_max ? ((a0 > o0) ? a0 : o0) : ((a0 < o0) ? a0 : o0);
            dst[i1] = take_max ? ((a1 > o1) ? a1 : o1) : ((a1 < o1) ? a1 : o1);
        };
        auto lds_load_merge64 = [&](const uint32_t* src, bool asc) __attribute__((always_inline)) {
            const uint32_t a0 = src[i0];
            const uint32_t a1 = src[i1];
            const uint32_t o0 = src[i0 ^ 64u];
            const uint32_t o1 = src[i1 ^ 64u];
            const bool take_max = (((i0 & 64u) != 0u) == asc);
            v0 = take_max ? ((a0 > o0) ? a0 : o0) : ((a0 < o0) ? a0 : o0);
            v1 = take_max ? ((a1 > o1) ? a1 : o1) : ((a1 < o1) ? a1 : o1);
        };

        // k = 2..32: purely intra-wave.
        #pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1) {
            const bool asc0 = ((i0 & k) == 0u);
            const bool asc1 = ((i1 & k) == 0u);
            #pragma unroll
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                cas_shfl(v0, j, asc0);
                cas_shfl(v1, j, asc1);
            }
        }
        // k = 64: purely intra-wave (pairs v0/v1 across +/-32).
        wave_tail((i0 & 64u) == 0u);

        uint32_t* b0 = s_buf;
        uint32_t* b1 = s_buf + 512u;

        // k = 128
        {
            const bool asc = ((i0 & 128u) == 0u);
            b0[i0] = v0;
            b0[i1] = v1;
            kir_qsa_lds_barrier();
            lds_load_merge64(b0, asc);
            wave_tail(asc);
        }
        // k = 256
        {
            const bool asc = ((i0 & 256u) == 0u);
            b1[i0] = v0;
            b1[i1] = v1;
            kir_qsa_lds_barrier();
            lds_step(b1, b0, 128u, asc);
            kir_qsa_lds_barrier();
            lds_load_merge64(b0, asc);
            wave_tail(asc);
        }
        // k = 512 (final ascending sort)
        {
            b1[i0] = v0;
            b1[i1] = v1;
            kir_qsa_lds_barrier();
            lds_step(b1, b0, 256u, true);
            kir_qsa_lds_barrier();
            lds_step(b0, b1, 128u, true);
            kir_qsa_lds_barrier();
            lds_load_merge64(b1, true);
            wave_tail(true);
        }

        if (i0 < count) sel_blocks[i0] = v0;
        if (i1 < count) sel_blocks[i1] = v1;
        return;
    }
#endif
    for (uint32_t i = tid; i < n_pad; i += 256u) {
        s_buf[i] = (i < count) ? sel_blocks[i] : 0xFFFFFFFFu;
    }
    kir_qsa_lds_barrier();
    const uint32_t half_n = n_pad >> 1;
    for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t lo_mask = j - 1u;
            for (uint32_t p = tid; p < half_n; p += 256u) {
                const uint32_t i = ((p & ~lo_mask) << 1) | (p & lo_mask);
                const uint32_t ixj = i | j;
                const uint32_t a = s_buf[i];
                const uint32_t b = s_buf[ixj];
                const bool asc = ((i & k) == 0u);
                if ((a > b) == asc) {
                    s_buf[i] = b;
                    s_buf[ixj] = a;
                }
            }
            kir_qsa_lds_barrier();
        }
    }
    for (uint32_t i = tid; i < count; i += 256u) {
        sel_blocks[i] = s_buf[i];
    }
}

template <typename ArgsT, uint32_t BidirBit, bool UseSlc = false>
__device__ __forceinline__ void kir_qsa_idx_score_decode_d128(ArgsT args) {
    const uint32_t m_tokens = args.m_tokens;
    if (m_tokens == 0u || args.idx_head_dim != 128u || args.compress_ratio == 0u ||
        args.idx_n_heads == 0u || args.idx_n_heads > 8u) return;

    const bool bidir = (args.max_sel_blocks & BidirBit) != 0u;
    const uint32_t max_sel = args.max_sel_blocks & ~BidirBit;
    const uint32_t R = args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / R;
    const uint32_t p_max = (bidir && args.seq_len_total > 0u)
        ? (args.seq_len_total - 1u)
        : (args.pos_start + m_tokens - 1u);
    const uint32_t n_vis_max_q = (p_max + 1u) / R;
    const uint32_t n_vis_max = (n_vis_max_q < n_vis_tot) ? n_vis_max_q : n_vis_tot;
    if (n_vis_max <= max_sel) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t h_lane = tid & 15u;
    const uint32_t h_id = tid >> 4;  // 0..15 rows per 256-thread CTA
    const uint32_t stride_b = static_cast<uint32_t>(gridDim.x) * 16u;
    const uint32_t scratch_stride = kir_qsa_u16_scratch_stride(args.seq_len_total, R);
    const float idx_sc = args.idx_scale;

    G_CPTR(uint4) __restrict__ q_u4 = reinterpret_cast<G_CPTR(uint4)>(args.q_idx_va);
    G_CPTR(uint4) __restrict__ k_u4 = reinterpret_cast<G_CPTR(uint4)>(args.k_comp_va);
    G_PTR(uint16_t) __restrict__ scores_base = reinterpret_cast<G_PTR(uint16_t)>(args.scores_scratch_va);

    // Pure-register fast path for M=1, H=4 (zero LDS, zero barriers).
    if (m_tokens == 1u && args.idx_n_heads == 4u) {
        const uint4 q0 = q_u4[0u * 16u + h_lane];
        const uint4 q1 = q_u4[1u * 16u + h_lane];
        const uint4 q2 = q_u4[2u * 16u + h_lane];
        const uint4 q3 = q_u4[3u * 16u + h_lane];
        uint32_t b = static_cast<uint32_t>(blockIdx.x) * 16u + h_id;
        for (; b + stride_b < n_vis_max; b += stride_b * 2u) {
            const uint4 ka = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            const uint4 kb = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b + stride_b) * 16u + h_lane);
            float da0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, ka));
            float da1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, ka));
            float da2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, ka));
            float da3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, ka));
            float db0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kb));
            float db1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kb));
            float db2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kb));
            float db3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kb));
            if (h_lane == 0u) {
                const float sa = ((da0 > 0.0f) ? da0 : 0.0f) + ((da1 > 0.0f) ? da1 : 0.0f) +
                                 ((da2 > 0.0f) ? da2 : 0.0f) + ((da3 > 0.0f) ? da3 : 0.0f);
                const float sb = ((db0 > 0.0f) ? db0 : 0.0f) + ((db1 > 0.0f) ? db1 : 0.0f) +
                                 ((db2 > 0.0f) ? db2 : 0.0f) + ((db3 > 0.0f) ? db3 : 0.0f);
                scores_base[b] = kir_nonneg_f32_to_u16(sa * idx_sc);
                scores_base[b + stride_b] = kir_nonneg_f32_to_u16(sb * idx_sc);
            }
        }
        for (; b < n_vis_max; b += stride_b) {
            const uint4 kv = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            float d0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kv));
            float d1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kv));
            float d2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kv));
            float d3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kv));
            if (h_lane == 0u) {
                const float s = ((d0 > 0.0f) ? d0 : 0.0f) + ((d1 > 0.0f) ? d1 : 0.0f) +
                                ((d2 > 0.0f) ? d2 : 0.0f) + ((d3 > 0.0f) ? d3 : 0.0f);
                scores_base[b] = kir_nonneg_f32_to_u16(s * idx_sc);
            }
        }
        return;
    }

    // Shared-k_comp fast path for 2<=M<=8, H=4 (MTP verify):
    // stages q_idx in 8 KiB LDS, reads 2 k_comp rows per q LDS load (2x less
    // LDS traffic, 2x dot2 ILP), and hoists causal bounds out of the t loop.
    if (m_tokens <= 8u && args.idx_n_heads == 4u) {
        __shared__ uint4 s_q[8][4][16];
        const uint32_t total_q4 = m_tokens * 64u;
        uint4* s_q_flat = &s_q[0][0][0];
        for (uint32_t i = tid; i < total_q4; i += 256u) {
            s_q_flat[i] = q_u4[i];
        }
        kir_qsa_lds_barrier();

        const uint32_t p_first = (bidir && args.seq_len_total > 0u)
            ? (args.seq_len_total - 1u)
            : args.pos_start;
        const uint32_t n_vis_first_q = (p_first + 1u) / R;
        const uint32_t n_vis_first = (n_vis_first_q < n_vis_tot) ? n_vis_first_q : n_vis_tot;

        uint32_t b = static_cast<uint32_t>(blockIdx.x) * 16u + h_id;
        for (; b + stride_b < n_vis_first; b += stride_b * 2u) {
            const uint4 ka = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            const uint4 kb = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b + stride_b) * 16u + h_lane);
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                const uint4 q0 = s_q[t][0][h_lane];
                const uint4 q1 = s_q[t][1][h_lane];
                const uint4 q2 = s_q[t][2][h_lane];
                const uint4 q3 = s_q[t][3][h_lane];
                float da0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, ka));
                float da1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, ka));
                float da2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, ka));
                float da3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, ka));
                float db0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kb));
                float db1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kb));
                float db2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kb));
                float db3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kb));
                if (h_lane == 0u) {
                    const float sa = ((da0 > 0.0f) ? da0 : 0.0f) + ((da1 > 0.0f) ? da1 : 0.0f) +
                                     ((da2 > 0.0f) ? da2 : 0.0f) + ((da3 > 0.0f) ? da3 : 0.0f);
                    const float sb = ((db0 > 0.0f) ? db0 : 0.0f) + ((db1 > 0.0f) ? db1 : 0.0f) +
                                     ((db2 > 0.0f) ? db2 : 0.0f) + ((db3 > 0.0f) ? db3 : 0.0f);
                    G_PTR(uint16_t) row = scores_base + static_cast<uint64_t>(t) * scratch_stride;
                    row[b] = kir_nonneg_f32_to_u16(sa * idx_sc);
                    row[b + stride_b] = kir_nonneg_f32_to_u16(sb * idx_sc);
                }
            }
        }
        for (; b < n_vis_max; b += stride_b) {
            const uint4 kv = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
            for (uint32_t t = 0u; t < m_tokens; ++t) {
                const uint4 q0 = s_q[t][0][h_lane];
                const uint4 q1 = s_q[t][1][h_lane];
                const uint4 q2 = s_q[t][2][h_lane];
                const uint4 q3 = s_q[t][3][h_lane];
                float d0 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q0, kv));
                float d1 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q1, kv));
                float d2 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q2, kv));
                float d3 = kir_half_wave_sum_f32(kir_dot4_h2_u4(q3, kv));
                if (h_lane == 0u) {
                    const uint32_t pt = bidir ? (args.seq_len_total - 1u) : (args.pos_start + t);
                    const uint32_t nvt_q = (pt + 1u) / R;
                    const uint32_t nvt = (nvt_q < n_vis_tot) ? nvt_q : n_vis_tot;
                    if (b < nvt) {
                        const float s = ((d0 > 0.0f) ? d0 : 0.0f) + ((d1 > 0.0f) ? d1 : 0.0f) +
                                        ((d2 > 0.0f) ? d2 : 0.0f) + ((d3 > 0.0f) ? d3 : 0.0f);
                        scores_base[static_cast<uint64_t>(t) * scratch_stride + b] =
                            kir_nonneg_f32_to_u16(s * idx_sc);
                    }
                }
            }
        }
        return;
    }

    // Generic fallback for any idx_n_heads != 4 or m_tokens > 8.
    for (uint32_t b = static_cast<uint32_t>(blockIdx.x) * 16u + h_id;
         b < n_vis_max;
         b += stride_b) {
        const uint4 kv = load_uint4<UseSlc>(k_u4 + static_cast<uint64_t>(b) * 16u + h_lane);
        for (uint32_t t = 0u; t < m_tokens; ++t) {
            const uint32_t pt = bidir ? (args.seq_len_total - 1u) : (args.pos_start + t);
            const uint32_t nvt_q = (pt + 1u) / R;
            const uint32_t nvt = (nvt_q < n_vis_tot) ? nvt_q : n_vis_tot;
            G_CPTR(uint4) qt = q_u4 + static_cast<uint64_t>(t) * args.idx_n_heads * 16u;
            float sum_relu = 0.0f;
            for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
                const uint4 qh = qt[static_cast<uint64_t>(h) * 16u + h_lane];
                float d = kir_half_wave_sum_f32(kir_dot4_h2_u4(qh, kv));
                if (d > 0.0f) sum_relu += d;
            }
            if (h_lane == 0u && b < nvt) {
                scores_base[static_cast<uint64_t>(t) * scratch_stride + b] =
                    kir_nonneg_f32_to_u16(sum_relu * idx_sc);
            }
        }
    }
}

__device__ __forceinline__ void kir_qsa_topk_exc_scan_pair_256(
    uint32_t v0,
    uint32_t v1,
    uint32_t tid,
    uint32_t (&s_wave_scratch)[2][8],
    uint32_t& exc0,
    uint32_t& exc1,
    uint32_t* tot0_out,
    uint32_t* tot1_out) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    uint32_t w0 = v0;
    uint32_t w1 = v1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t u0 = static_cast<uint32_t>(__shfl_up(static_cast<int>(w0), off, HIX2_WAVE_SIZE));
        const uint32_t u1 = static_cast<uint32_t>(__shfl_up(static_cast<int>(w1), off, HIX2_WAVE_SIZE));
        if (lane >= static_cast<uint32_t>(off)) {
            w0 += u0;
            w1 += u1;
        }
    }
    if (lane == 31u) {
        s_wave_scratch[0][wave] = w0;
        s_wave_scratch[1][wave] = w1;
    }
    kir_qsa_lds_barrier();
    uint32_t base0 = 0u, tot0 = 0u;
    uint32_t base1 = 0u, tot1 = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wt0 = s_wave_scratch[0][w];
        const uint32_t wt1 = s_wave_scratch[1][w];
        if (w < wave) {
            base0 += wt0;
            base1 += wt1;
        }
        tot0 += wt0;
        tot1 += wt1;
    }
    kir_qsa_lds_barrier();
    if (tot0_out != nullptr) *tot0_out = tot0;
    if (tot1_out != nullptr) *tot1_out = tot1;
    exc0 = base0 + w0 - v0;
    exc1 = base1 + w1 - v1;
}

// Fast 11-bit MSB uint16 radix top-k selector (256 threads) with direct LDS
// histogram atomics, single-barrier atomic scatter, and strictly O(cand0_tot)
// deterministic lowest-block-index tie-breaking via 4-bit MSB radix threshold.
template <typename ArgsT, uint32_t BidirBit>
__device__ __forceinline__ void kir_qsa_idx_topk_select_d128(ArgsT args) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= args.m_tokens || args.idx_head_dim != 128u || args.compress_ratio == 0u ||
        args.idx_n_heads == 0u || args.idx_n_heads > 8u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const bool bidir = (args.max_sel_blocks & BidirBit) != 0u;
    const uint32_t max_sel = args.max_sel_blocks & ~BidirBit;
    const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
    const uint32_t n_vis_q = (p + 1u) / args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t n_vis = (n_vis_q < n_vis_tot) ? n_vis_q : n_vis_tot;

    G_PTR(uint32_t) sel_blocks = reinterpret_cast<G_PTR(uint32_t)>(args.sel_blocks_va) + static_cast<uint64_t>(t) * max_sel;
    G_PTR(uint32_t) sel_counts = reinterpret_cast<G_PTR(uint32_t)>(args.sel_counts_va);

    if (max_sel == 0u) {
        if (tid == 0u) sel_counts[t] = 0u;
        return;
    }
    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[t] = n_vis;
        return;
    }

    constexpr uint32_t kCandCap = 2048u;
    __shared__ union {
        uint32_t s_hist_p1[2][2048];
        struct {
            uint32_t s_hist_lds[2][16];
            uint32_t s_cand_idx[kCandCap];
            uint32_t s_cand_key[kCandCap];
        } lds;
    } s_u;
    __shared__ uint32_t s_wave_scan2[2][8];
    __shared__ uint32_t s_bkt0;
    __shared__ uint32_t s_gt0_tot;
    __shared__ uint32_t s_cand0_tot;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_prefix_ok;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_gt_c_cnt;
    __shared__ uint32_t s_eq_c_cnt;

    const uint32_t w_half = tid >> 7;
    const uint32_t scratch_stride = kir_qsa_u16_scratch_stride(args.seq_len_total, args.compress_ratio);
    G_CPTR(uint16_t) scores_u16 = reinterpret_cast<G_CPTR(uint16_t)>(args.scores_scratch_va) +
                                  static_cast<uint64_t>(t) * scratch_stride;
    const uint32_t align_u16 = static_cast<uint32_t>((reinterpret_cast<uint64_t>(scores_u16) >> 1) & 7ull);
    const uint32_t head_raw = (8u - align_u16) & 7u;
    const uint32_t lead = (head_raw < n_vis) ? head_raw : n_vis;
    const uint32_t n_vec8 = (n_vis - lead) >> 3;
    const uint32_t tail0 = lead + (n_vec8 << 3);
    const uint32_t n_vec_full2 = n_vec8 & ~511u;
    const uint32_t n_vec_round = (n_vec8 + 255u) & ~255u;
    G_CPTR(uint4) scores_v4 = reinterpret_cast<G_CPTR(uint4)>(scores_u16 + lead);

    auto hist_p1_word = [&](uint32_t word, uint32_t* h) __attribute__((always_inline)) {
        // ReLU indexer outputs are heavily zero-sparse: skip bucket 0 atomics entirely
        // and derive bucket 0's count from n_vis - tot_nz after the scan.
        if (word == 0u) return;
        const uint32_t h0 = (word >> 4) & 2047u;
        const uint32_t h1 = word >> 20;
        if (h0 != 0u) atomicAdd(&h[h0], 1u);
        if (h1 != 0u) atomicAdd(&h[h1], 1u);
    };
    auto hist_p1_full = [&](uint4 v) __attribute__((always_inline)) {
        uint32_t* h = s_u.s_hist_p1[w_half];
        hist_p1_word(v.x, h);
        hist_p1_word(v.y, h);
        hist_p1_word(v.z, h);
        hist_p1_word(v.w, h);
    };

    for (uint32_t b = tid; b < 4096u; b += 256u) s_u.s_hist_p1[b >> 11][b & 2047u] = 0u;
    if (tid == 0u) {
        s_gt_cnt = 0u;
        s_cand_cnt = 0u;
        s_gt_c_cnt = 0u;
        s_eq_c_cnt = 0u;
    }
    kir_qsa_lds_barrier();

    if (tid < lead) {
        const uint32_t b = static_cast<uint32_t>(scores_u16[tid]) >> 4;
        if (b != 0u) atomicAdd(&s_u.s_hist_p1[w_half][b], 1u);
    }
    for (uint32_t vi = tid; vi < n_vec_full2; vi += 512u) {
        const uint4 v0 = scores_v4[vi];
        const uint4 v1 = scores_v4[vi + 256u];
        hist_p1_full(v0);
        hist_p1_full(v1);
    }
    for (uint32_t vi = n_vec_full2 + tid; vi < n_vec_round; vi += 256u) {
        if (vi < n_vec8) hist_p1_full(scores_v4[vi]);
    }
    if (tail0 + tid < n_vis) {
        const uint32_t b = static_cast<uint32_t>(scores_u16[tail0 + tid]) >> 4;
        if (b != 0u) atomicAdd(&s_u.s_hist_p1[w_half][b], 1u);
    }
    kir_qsa_lds_barrier();

    uint32_t grp_sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t b = 2047u - (tid * 8u + k);
        const uint32_t c = s_u.s_hist_p1[0][b] + s_u.s_hist_p1[1][b];
        s_u.s_hist_p1[0][b] = c;
        grp_sum += c;
    }
    uint32_t tot_nz = 0u;
    const uint32_t grp_exc = hix2_block256_exc_scan_u32(grp_sum, tid, s_wave_scan2[0], &tot_nz);
    if (grp_exc < max_sel && grp_exc + grp_sum >= max_sel) {
        uint32_t cur = grp_exc;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = 2047u - (tid * 8u + k);
            const uint32_t c = s_u.s_hist_p1[0][b];
            if (cur < max_sel && cur + c >= max_sel) {
                s_bkt0 = b;
                s_gt0_tot = cur;
                s_cand0_tot = c;
                break;
            }
            cur += c;
        }
    } else if (tid == 255u && grp_exc + grp_sum < max_sel) {
        s_bkt0 = 0u;
        s_gt0_tot = tot_nz;
        s_cand0_tot = n_vis - tot_nz;
    }
    kir_qsa_lds_barrier();

    const uint32_t bkt0 = s_bkt0;
    const uint32_t gt0_tot = s_gt0_tot;
    const uint32_t cand0_tot = s_cand0_tot;
    const uint32_t rem_k = max_sel - gt0_tot;

    if (cand0_tot == rem_k && max_sel <= kCandCap) {
        const uint32_t thr_lo = bkt0 << 4;
        auto emit_word_a = [&](uint32_t word, uint32_t bi_base) __attribute__((always_inline)) {
            if (bkt0 != 0u && word == 0u) return;
            if ((word & 0xFFF0u) >= thr_lo) sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = bi_base;
            if ((word >> 20) >= bkt0) sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = bi_base + 1u;
        };
        if (tid < lead && (static_cast<uint32_t>(scores_u16[tid]) >> 4) >= bkt0) {
            sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = tid;
        }
        for (uint32_t vi = tid; vi < n_vec8; vi += 256u) {
            const uint4 v = scores_v4[vi];
            const uint32_t bi = lead + (vi << 3);
            emit_word_a(v.x, bi + 0u);
            emit_word_a(v.y, bi + 2u);
            emit_word_a(v.z, bi + 4u);
            emit_word_a(v.w, bi + 6u);
        }
        if (tail0 + tid < n_vis && (static_cast<uint32_t>(scores_u16[tail0 + tid]) >> 4) >= bkt0) {
            sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = tail0 + tid;
        }
        kir_qsa_sort_u32_asc_256(sel_blocks, max_sel, tid, s_u.lds.s_cand_idx, kCandCap);
        if (tid == 0u) sel_counts[t] = max_sel;
        return;
    }

    if (cand0_tot <= kCandCap && max_sel <= kCandCap) {
        const uint32_t thr_lo = bkt0 << 4;
        auto gather_word_b = [&](uint32_t word, uint32_t bi_base) __attribute__((always_inline)) {
            if (bkt0 != 0u && word == 0u) return;
            const uint32_t lo_hi = word & 0xFFF0u;
            if (lo_hi > thr_lo) {
                sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = bi_base;
            } else if (lo_hi == thr_lo) {
                const uint32_t cp = atomicAdd(&s_cand_cnt, 1u);
                s_u.lds.s_cand_idx[cp] = bi_base;
                s_u.lds.s_cand_key[cp] = word & 15u;
            }
            const uint32_t k1 = word >> 16;
            const uint32_t h1 = k1 >> 4;
            if (h1 > bkt0) {
                sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = bi_base + 1u;
            } else if (h1 == bkt0) {
                const uint32_t cp = atomicAdd(&s_cand_cnt, 1u);
                s_u.lds.s_cand_idx[cp] = bi_base + 1u;
                s_u.lds.s_cand_key[cp] = k1 & 15u;
            }
        };
        if (tid < lead) {
            const uint32_t kv = static_cast<uint32_t>(scores_u16[tid]);
            const uint32_t hi = kv >> 4;
            if (hi > bkt0) sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = tid;
            else if (hi == bkt0) {
                const uint32_t cp = atomicAdd(&s_cand_cnt, 1u);
                s_u.lds.s_cand_idx[cp] = tid;
                s_u.lds.s_cand_key[cp] = kv & 15u;
            }
        }
        for (uint32_t vi = tid; vi < n_vec8; vi += 256u) {
            const uint4 v = scores_v4[vi];
            const uint32_t bi = lead + (vi << 3);
            gather_word_b(v.x, bi + 0u);
            gather_word_b(v.y, bi + 2u);
            gather_word_b(v.z, bi + 4u);
            gather_word_b(v.w, bi + 6u);
        }
        if (tail0 + tid < n_vis) {
            const uint32_t idx = tail0 + tid;
            const uint32_t kv = static_cast<uint32_t>(scores_u16[idx]);
            const uint32_t hi = kv >> 4;
            if (hi > bkt0) sel_blocks[atomicAdd(&s_gt_cnt, 1u)] = idx;
            else if (hi == bkt0) {
                const uint32_t cp = atomicAdd(&s_cand_cnt, 1u);
                s_u.lds.s_cand_idx[cp] = idx;
                s_u.lds.s_cand_key[cp] = kv & 15u;
            }
        }
        kir_qsa_lds_barrier();

        if (tid < 16u) {
            s_u.lds.s_hist_lds[0][tid] = 0u;
            s_u.lds.s_hist_lds[1][tid] = 0u;
        }
        kir_qsa_lds_barrier();

        for (uint32_t j = tid; j < cand0_tot; j += 256u) {
            atomicAdd(&s_u.lds.s_hist_lds[w_half][s_u.lds.s_cand_key[j] & 15u], 1u);
        }
        kir_qsa_lds_barrier();

        if (tid == 0u) {
            uint32_t cur = 0u, thr4 = 0u, need = 0u;
            for (int b = 15; b >= 0; --b) {
                const uint32_t c = s_u.lds.s_hist_lds[0][b] + s_u.lds.s_hist_lds[1][b];
                if (cur < rem_k && cur + c >= rem_k) {
                    thr4 = static_cast<uint32_t>(b);
                    need = rem_k - cur;
                    break;
                }
                cur += c;
            }
            s_thresh = thr4;
            s_prefix_ok = need;
        }
        kir_qsa_lds_barrier();

        const uint32_t low_thresh = s_thresh;
        const uint32_t need_eq = s_prefix_ok;
        const uint32_t eq_tot = s_u.lds.s_hist_lds[0][low_thresh] + s_u.lds.s_hist_lds[1][low_thresh];
        const uint32_t eq_base = max_sel - need_eq;
        if (eq_tot == need_eq) {
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                const uint32_t ck = s_u.lds.s_cand_key[j] & 15u;
                const uint32_t my_idx = s_u.lds.s_cand_idx[j];
                if (ck > low_thresh) {
                    sel_blocks[gt0_tot + atomicAdd(&s_gt_c_cnt, 1u)] = my_idx;
                } else if (ck == low_thresh) {
                    sel_blocks[eq_base + atomicAdd(&s_eq_c_cnt, 1u)] = my_idx;
                }
            }
        } else {
            // Emit strictly higher candidates first, then find the exact need_eq-th
            // smallest block index among tied entries in O(cand0_tot) via 4-bit MSB radix.
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                if ((s_u.lds.s_cand_key[j] & 15u) > low_thresh) {
                    sel_blocks[gt0_tot + atomicAdd(&s_gt_c_cnt, 1u)] = s_u.lds.s_cand_idx[j];
                }
            }
            kir_qsa_lds_barrier();
            uint32_t prefix = 0u;
            uint32_t rem = need_eq;
            for (int shift = 28; shift >= 0; shift -= 4) {
                if (tid < 16u) {
                    s_u.lds.s_hist_lds[0][tid] = 0u;
                    s_u.lds.s_hist_lds[1][tid] = 0u;
                }
                kir_qsa_lds_barrier();
                for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                    if ((s_u.lds.s_cand_key[j] & 15u) == low_thresh) {
                        const uint32_t idx = s_u.lds.s_cand_idx[j];
                        if (shift == 28 || (idx >> (shift + 4)) == prefix) {
                            atomicAdd(&s_u.lds.s_hist_lds[w_half][(idx >> shift) & 15u], 1u);
                        }
                    }
                }
                kir_qsa_lds_barrier();
                if (tid == 0u) {
                    uint32_t cur = 0u, pick = 0u;
                    for (uint32_t b = 0u; b < 16u; ++b) {
                        const uint32_t c = s_u.lds.s_hist_lds[0][b] + s_u.lds.s_hist_lds[1][b];
                        if (cur + c >= rem) {
                            pick = b;
                            rem -= cur;
                            break;
                        }
                        cur += c;
                    }
                    s_thresh = pick;
                }
                kir_qsa_lds_barrier();
                prefix = (prefix << 4) | s_thresh;
            }
            const uint32_t idx_thresh = prefix;
            for (uint32_t j = tid; j < cand0_tot; j += 256u) {
                if ((s_u.lds.s_cand_key[j] & 15u) == low_thresh) {
                    const uint32_t my_idx = s_u.lds.s_cand_idx[j];
                    if (my_idx <= idx_thresh) {
                        sel_blocks[eq_base + atomicAdd(&s_eq_c_cnt, 1u)] = my_idx;
                    }
                }
            }
        }
        kir_qsa_sort_u32_asc_256(sel_blocks, max_sel, tid, s_u.lds.s_cand_idx, kCandCap);
        if (tid == 0u) sel_counts[t] = max_sel;
        return;
    }

    // Fallback (> 2048 candidates in bkt0): exact 16-bucket low-4-bit pass + scan compact.
    for (uint32_t b = tid; b < 32u; b += 256u) s_u.s_hist_p1[b >> 4][b & 15u] = 0u;
    kir_qsa_lds_barrier();

    auto hist_p2 = [&](uint32_t k) __attribute__((always_inline)) {
        if ((k >> 4) == bkt0) atomicAdd(&s_u.s_hist_p1[w_half][k & 15u], 1u);
    };
    if (tid < lead) hist_p2(static_cast<uint32_t>(scores_u16[tid]));
    for (uint32_t vi = tid; vi < n_vec8; vi += 256u) {
        const uint4 v = scores_v4[vi];
        hist_p2(v.x & 0xFFFFu); hist_p2(v.x >> 16);
        hist_p2(v.y & 0xFFFFu); hist_p2(v.y >> 16);
        hist_p2(v.z & 0xFFFFu); hist_p2(v.z >> 16);
        hist_p2(v.w & 0xFFFFu); hist_p2(v.w >> 16);
    }
    if (tail0 + tid < n_vis) hist_p2(static_cast<uint32_t>(scores_u16[tail0 + tid]));
    kir_qsa_lds_barrier();

    if (tid == 0u) {
        uint32_t cur = 0u, b4 = 0u, need = 0u;
        for (int b = 15; b >= 0; --b) {
            const uint32_t c = s_u.s_hist_p1[0][b] + s_u.s_hist_p1[1][b];
            if (cur < rem_k && cur + c >= rem_k) {
                b4 = static_cast<uint32_t>(b);
                need = rem_k - cur;
                break;
            }
            cur += c;
        }
        s_thresh = (bkt0 << 4) | b4;
        s_prefix_ok = need;
    }
    kir_qsa_lds_barrier();

    const uint32_t thresh = s_thresh;
    const uint32_t need_eq = s_prefix_ok;
    uint32_t local_gt = 0u, local_eq = 0u;
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[i]);
        if (k > thresh) ++local_gt;
        else if (k == thresh) ++local_eq;
    }
    uint32_t total_gt = 0u, total_eq = 0u, gt_pos = 0u, eq_pos = 0u;
    kir_qsa_topk_exc_scan_pair_256(local_gt, local_eq, tid, s_wave_scan2, gt_pos, eq_pos, &total_gt, &total_eq);
    const uint32_t eq_limit = total_gt + need_eq;
    eq_pos += total_gt;
    if (tid == 0u) {
        sel_counts[t] = (total_gt + total_eq < max_sel) ? (total_gt + total_eq) : max_sel;
    }
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = static_cast<uint32_t>(scores_u16[i]);
        if (k > thresh) {
            if (gt_pos < max_sel) sel_blocks[gt_pos++] = i;
        } else if (k == thresh) {
            if (eq_pos < eq_limit) sel_blocks[eq_pos++] = i;
        }
    }
}

} // namespace hix2_kir
