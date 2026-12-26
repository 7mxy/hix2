// HIX2-KIR: DeepSeek-V4.1 MoE Router (sqrtsoftplus + noaux_tc), Clamped SwiGLU, Accum, and BF16/F16 Dense GEMV
#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_kir_sched.h"
#include "hix2_p2p_common.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

__device__ __forceinline__ float ds41_exp_f32(float x) {
    return (x < -88.0f) ? 0.0f : hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float ds41_sigmoid_f32(float x) {
    return 1.0f / (1.0f + ds41_exp_f32(-x));
}

__device__ __forceinline__ float ds41_silu_f32(float x) {
    return x * ds41_sigmoid_f32(x);
}

__device__ __forceinline__ float ds41_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -12.0f) return ds41_exp_f32(x);
    return logf(1.0f + ds41_exp_f32(x));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router(Hix2Ds41RouterArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.hidden;
    G_CPTR(uint16_t) gw = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_w_va);
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.gate_bias_va);

    __shared__ float s_score[512];
    __shared__ float s_choice[512];
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    for (uint32_t e = wave; e < a.n_experts; e += 8u) {
        G_CPTR(uint16_t) wr = gw + static_cast<uint64_t>(e) * a.hidden;
        float dot = 0.0f;
        for (uint32_t k = lane; k < a.hidden; k += 32u) {
            const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
            dot = fmaf(hix2_h_bits2f(x[k]), wv, dot);
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            const float sc = (a.scoring_sqrtsoftplus != 0u)
                ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
                : ds41_sigmoid_f32(dot);
            s_score[e] = sc;
            const float bv = (bias != nullptr) ? bias[e] : 0.0f;
            s_choice[e] = sc + bv;
        }
    }
    __syncthreads();

    G_PTR(int32_t) out_eids = reinterpret_cast<G_PTR(int32_t)>(a.out_eids_va) + static_cast<uint64_t>(m) * a.top_k;
    G_PTR(float) out_w = reinterpret_cast<G_PTR(float)>(a.out_weights_va) + static_cast<uint64_t>(m) * a.top_k;

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        float bv = -__builtin_huge_valf();
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < a.n_experts; e += 256u) {
            const float cv = s_choice[e];
            if (cv > bv || (cv == bv && e < bi)) {
                bv = cv;
                bi = e;
            }
        }
        hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
        const uint32_t best = s_idx[0];
        if (tid == 0u) {
            const float w = s_score[best];
            out_eids[slot] = static_cast<int32_t>(best);
            out_w[slot] = w;
            sel_sum += w;
            s_choice[best] = -__builtin_huge_valf();
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router_p1(Hix2Ds41RouterSplitArgs a) {
    const uint32_t m = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e = blockIdx.x * 8u + wave;
    if (m >= a.m_tokens || e >= a.n_experts) return;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.hidden;
    G_CPTR(uint16_t) wr = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_w_va) + static_cast<uint64_t>(e) * a.hidden;

    float dot = 0.0f;
    const uint32_t k_vec = a.hidden & ~7u;
    for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
        const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(x + k);
        const uint4 w4 = *reinterpret_cast<G_CPTR(uint4)>(wr + k);
        const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
        const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (a.w_is_bf16 != 0u) {
                float x0, x1;
                hix2_unpack_h2_word(xp[j], x0, x1);
                dot = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), dot);
                dot = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), dot);
            } else {
                dot = hix2_dot2_u32(xp[j], wp[j], dot);
            }
        }
    }
    for (uint32_t k = k_vec + lane; k < a.hidden; k += 32u) {
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
        dot = fmaf(hix2_h_bits2f(x[k]), wv, dot);
    }
    dot = hix2_wave_sum_f32(dot);
    if (lane == 0u) {
        const float sc = (a.scoring_sqrtsoftplus != 0u)
            ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
            : ds41_sigmoid_f32(dot);
        G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.gate_bias_va);
        const float bv = (bias != nullptr) ? bias[e] : 0.0f;
        const uint64_t idx = static_cast<uint64_t>(m) * a.n_experts + e;
        reinterpret_cast<G_PTR(float)>(a.scores_va)[idx] = sc;
        reinterpret_cast<G_PTR(float)>(a.choices_va)[idx] = sc + bv;
    }
}

// Register-resident parallel top-k over n_experts <= 512:
// keeps both elements per thread in VGPRs (eliminates s_choice[512] = 2 KiB LDS) and
// double-buffers wave results so each top-k slot costs 1 barrier instead of 2.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router_p2(Hix2Ds41RouterSplitArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(float) sc_row = reinterpret_cast<G_CPTR(float)>(a.scores_va) + static_cast<uint64_t>(m) * a.n_experts;
    G_CPTR(float) ch_row = reinterpret_cast<G_CPTR(float)>(a.choices_va) + static_cast<uint64_t>(m) * a.n_experts;
    G_PTR(int32_t) out_eids = reinterpret_cast<G_PTR(int32_t)>(a.out_eids_va) + static_cast<uint64_t>(m) * a.top_k;
    G_PTR(float) out_w = reinterpret_cast<G_PTR(float)>(a.out_weights_va) + static_cast<uint64_t>(m) * a.top_k;

    __shared__ float s_val[2][8];
    __shared__ uint32_t s_idx[2][8];

    float c0 = (tid < a.n_experts) ? ch_row[tid] : -__builtin_huge_valf();
    float c1 = (tid + 256u < a.n_experts) ? ch_row[tid + 256u] : -__builtin_huge_valf();

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        const uint32_t buf = slot & 1u;
        float bv = c0;
        uint32_t bi = (tid < a.n_experts) ? tid : 0xFFFFFFFFu;
        if (c1 > bv) {
            bv = c1;
            bi = tid + 256u;
        }
        hix2_argmax_step<16>(bv, bi);
        hix2_argmax_step<8>(bv, bi);
        hix2_argmax_step<4>(bv, bi);
        hix2_argmax_step<2>(bv, bi);
        hix2_argmax_step<1>(bv, bi);
        if (lane == 0u) {
            s_val[buf][wave] = bv;
            s_idx[buf][wave] = bi;
        }
        __syncthreads();

        float wv = (lane < 8u) ? s_val[buf][lane] : -__builtin_huge_valf();
        uint32_t wi = (lane < 8u) ? s_idx[buf][lane] : 0xFFFFFFFFu;
        hix2_argmax_step<4>(wv, wi);
        hix2_argmax_step<2>(wv, wi);
        hix2_argmax_step<1>(wv, wi);
        const uint32_t best = static_cast<uint32_t>(__shfl(static_cast<int>(wi), 0, HIX2_WAVE_SIZE));

        if (tid == best) c0 = -__builtin_huge_valf();
        if (tid + 256u == best) c1 = -__builtin_huge_valf();

        if (tid == 0u) {
            const float w = sc_row[best];
            out_eids[slot] = static_cast<int32_t>(best);
            out_w[slot] = w;
            sel_sum += w;
        }
    }
    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

// Tiled 32x64x32 router GEMM for M >= 32 (BF16 exact FP32 FMA or FP16 native v_dot2_f32_f16).
// Consumes existing Hix2Ds41RouterSplitArgs; grid = (ceil(n_experts/64), ceil(m_tokens/32), 1), block = 256.
// Writes scores_va and choices_va directly for hix2_ds41_router_p2.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router_gemm_bf16(Hix2Ds41RouterSplitArgs a) {
    const uint32_t n_tiles_n = (a.n_experts + 63u) >> 6;
    const uint32_t n_tiles_m = (a.m_tokens + 31u) >> 5;
    const uint32_t bid = static_cast<uint32_t>(blockIdx.y) * n_tiles_n + static_cast<uint32_t>(blockIdx.x);
    if (bid >= n_tiles_m * n_tiles_n) return;

    constexpr uint32_t kGroupM = static_cast<uint32_t>(hix2_kir::kTargetArch.default_rast_m(8, 4));
    const uint32_t group_blocks = kGroupM * n_tiles_n;
    const uint32_t group_id = bid / group_blocks;
    const uint32_t id_in_group = bid - group_id * group_blocks;
    const uint32_t first_bm = group_id * kGroupM;
    const uint32_t gm = (n_tiles_m - first_bm < kGroupM) ? (n_tiles_m - first_bm) : kGroupM;
    const uint32_t bm = first_bm + (id_in_group % gm);
    const uint32_t col_in_gm = id_in_group / gm;
    const uint32_t bn = ((bm & 1u) == 0u) ? col_in_gm : (n_tiles_n - 1u - col_in_gm);
    const uint32_t m_base = bm * 32u;
    const uint32_t n_base = bn * 64u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 2; // 0..1 (16 M-rows/wave)
    const uint32_t wn = wave & 3u; // 0..3 (16 N-cols/wave)
    const uint32_t lm = lane & 3u; // 4 M-rows/thread
    const uint32_t ln = lane >> 2; // 8 lanes * 2 cols = 16 N-cols/wave

    __shared__ uint32_t sX[32][17]; // 32 rows x 16 pairs (32 uint16_t), padded for bank-conflict freedom
    __shared__ uint32_t sW[64][17]; // 64 cols x 16 pairs (32 uint16_t)

    G_CPTR(uint16_t) x_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va);
    G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_w_va);
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.gate_bias_va);

    const bool vec_ok = ((a.hidden & 7u) == 0u) && (((a.x_va | a.gate_w_va) & 15ull) == 0ull);
    const uint32_t x_row_l = tid >> 2;
    const uint32_t x_k4 = tid & 3u;
    const uint32_t x_row_g = m_base + x_row_l;
    const uint32_t w_row_l = tid >> 2;
    const uint32_t w_k4 = tid & 3u;
    const uint32_t w_row_g = n_base + w_row_l;

    float acc[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < a.hidden; k0 += 32u) {
        if (vec_ok) {
            if (tid < 128u) {
                const uint32_t kx = k0 + x_k4 * 8u;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (x_row_g < a.m_tokens && kx < a.hidden) {
                    xv = *reinterpret_cast<G_CPTR(uint4)>(x_ptr + static_cast<uint64_t>(x_row_g) * a.hidden + kx);
                }
                sX[x_row_l][x_k4 * 4u + 0u] = xv.x;
                sX[x_row_l][x_k4 * 4u + 1u] = xv.y;
                sX[x_row_l][x_k4 * 4u + 2u] = xv.z;
                sX[x_row_l][x_k4 * 4u + 3u] = xv.w;
            }
            {
                const uint32_t kw = k0 + w_k4 * 8u;
                uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                if (w_row_g < a.n_experts && kw < a.hidden) {
                    wv = *reinterpret_cast<G_CPTR(uint4)>(w_ptr + static_cast<uint64_t>(w_row_g) * a.hidden + kw);
                }
                sW[w_row_l][w_k4 * 4u + 0u] = wv.x;
                sW[w_row_l][w_k4 * 4u + 1u] = wv.y;
                sW[w_row_l][w_k4 * 4u + 2u] = wv.z;
                sW[w_row_l][w_k4 * 4u + 3u] = wv.w;
            }
        } else {
            if (tid < 128u) {
                const uint32_t kx = k0 + x_k4 * 8u;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t c = kx + p * 2u;
                    const uint32_t lo = (x_row_g < a.m_tokens && c < a.hidden) ? x_ptr[static_cast<uint64_t>(x_row_g) * a.hidden + c] : 0u;
                    const uint32_t hi = (x_row_g < a.m_tokens && c + 1u < a.hidden) ? x_ptr[static_cast<uint64_t>(x_row_g) * a.hidden + c + 1u] : 0u;
                    sX[x_row_l][x_k4 * 4u + p] = lo | (hi << 16);
                }
            }
            {
                const uint32_t kw = k0 + w_k4 * 8u;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t c = kw + p * 2u;
                    const uint32_t lo = (w_row_g < a.n_experts && c < a.hidden) ? w_ptr[static_cast<uint64_t>(w_row_g) * a.hidden + c] : 0u;
                    const uint32_t hi = (w_row_g < a.n_experts && c + 1u < a.hidden) ? w_ptr[static_cast<uint64_t>(w_row_g) * a.hidden + c + 1u] : 0u;
                    sW[w_row_l][w_k4 * 4u + p] = lo | (hi << 16);
                }
            }
        }
        __syncthreads();

        const uint32_t m_l0 = wm * 16u + lm * 4u;
        const uint32_t n_l0 = wn * 16u + ln * 2u;
        if (a.w_is_bf16 != 0u) {
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < 16u; ++kk) {
                const uint32_t wp0 = sW[n_l0 + 0u][kk];
                const uint32_t wp1 = sW[n_l0 + 1u][kk];
                const float w00 = hix2_bf16_bits2f(static_cast<uint16_t>(wp0 & 0xFFFFu));
                const float w01 = hix2_bf16_bits2f(static_cast<uint16_t>(wp0 >> 16));
                const float w10 = hix2_bf16_bits2f(static_cast<uint16_t>(wp1 & 0xFFFFu));
                const float w11 = hix2_bf16_bits2f(static_cast<uint16_t>(wp1 >> 16));
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float x0, x1;
                    hix2_unpack_h2_word(sX[m_l0 + static_cast<uint32_t>(r)][kk], x0, x1);
                    acc[r][0] = fmaf(x1, w01, fmaf(x0, w00, acc[r][0]));
                    acc[r][1] = fmaf(x1, w11, fmaf(x0, w10, acc[r][1]));
                }
            }
        } else {
            #pragma unroll 4
            for (uint32_t kk = 0u; kk < 16u; ++kk) {
                const uint32_t wp0 = sW[n_l0 + 0u][kk];
                const uint32_t wp1 = sW[n_l0 + 1u][kk];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t xp = sX[m_l0 + static_cast<uint32_t>(r)][kk];
                    acc[r][0] = hix2_dot2_u32(xp, wp0, acc[r][0]);
                    acc[r][1] = hix2_dot2_u32(xp, wp1, acc[r][1]);
                }
            }
        }
        __syncthreads();
    }

    float b_c[2];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        const uint32_t col = n_base + wn * 16u + ln * 2u + static_cast<uint32_t>(c);
        b_c[c] = (bias != nullptr && col < a.n_experts) ? bias[col] : 0.0f;
    }
    G_PTR(float) scores = reinterpret_cast<G_PTR(float)>(a.scores_va);
    G_PTR(float) choices = reinterpret_cast<G_PTR(float)>(a.choices_va);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t row = m_base + wm * 16u + lm * 4u + static_cast<uint32_t>(r);
        if (row < a.m_tokens) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t col = n_base + wn * 16u + ln * 2u + static_cast<uint32_t>(c);
                if (col < a.n_experts) {
                    const float dot = acc[r][c];
                    const float sc = (a.scoring_sqrtsoftplus != 0u)
                        ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
                        : ds41_sigmoid_f32(dot);
                    const uint64_t idx = static_cast<uint64_t>(row) * a.n_experts + col;
                    scores[idx] = sc;
                    choices[idx] = sc + b_c[c];
                }
            }
        }
    }
}

// Hix2Ds41RouterGemmI8Args is defined in abi/deepseek41/hix2_deepseek41_abi.h.

// Double-buffered 64x128x64 sdot4 int8 router GEMM for M >= 32 (24 KiB LDS, 1 barrier/kt64).
// Cuts X and W HBM tile reloads ~2x each vs 32x64 (3x32 = 96 CTAs at m=2048, n_experts=384).
// Grid = (ceil(n_experts/128), ceil(m_tokens/64), 1), block = 256.
// Writes scores_va and choices_va directly for hix2_ds41_router_p2.
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void hix2_ds41_router_gemm_i8(Hix2Ds41RouterGemmI8Args a) {
    const uint32_t n_tiles_n = (a.n_experts + 127u) >> 7;
    const uint32_t n_tiles_m = (a.m_tokens + 63u) >> 6;
    const uint32_t n_k64 = (a.hidden + 63u) >> 6;
    if (n_tiles_n == 0u || n_tiles_m == 0u || n_k64 == 0u) return;
    const uint32_t bid = static_cast<uint32_t>(blockIdx.y) * n_tiles_n + static_cast<uint32_t>(blockIdx.x);
    if (bid >= n_tiles_m * n_tiles_n) return;

    constexpr uint32_t kGroupM = static_cast<uint32_t>(hix2_kir::kTargetArch.default_rast_m(8, 4));
    const uint32_t group_blocks = kGroupM * n_tiles_n;
    const uint32_t group_id = bid / group_blocks;
    const uint32_t id_in_group = bid - group_id * group_blocks;
    const uint32_t first_bm = group_id * kGroupM;
    const uint32_t gm = (n_tiles_m - first_bm < kGroupM) ? (n_tiles_m - first_bm) : kGroupM;
    const uint32_t bm = first_bm + (id_in_group % gm);
    const uint32_t col_in_gm = id_in_group / gm;
    const uint32_t bn = ((bm & 1u) == 0u) ? col_in_gm : (n_tiles_n - 1u - col_in_gm);
    const uint32_t m_base = bm * 64u;
    const uint32_t n_base = bn * 128u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = wave >> 2;
    const uint32_t wn = wave & 3u;
    const uint32_t lm = lane & 7u;
    const uint32_t ln = lane >> 3;

    // 24 KiB double-buffered LDS (2 WGs/CU = 8w/SIMD on gfx1030 64 KiB LDS/CU).
    __shared__ uint32_t sX[2][16][64];
    __shared__ uint32_t sW[2][16][128];

    G_CPTR(int8_t) x_ptr = reinterpret_cast<G_CPTR(int8_t)>(a.x_i8_va);
    G_CPTR(int8_t) w_ptr = reinterpret_cast<G_CPTR(int8_t)>(a.gate_i8_va);

    const bool vec_ok = ((a.hidden & 15u) == 0u) && (((a.x_i8_va | a.gate_i8_va) & 15ull) == 0ull);
    const uint32_t row_l = tid >> 2;   // 0..63
    const uint32_t k4_l = tid & 3u;    // 0..3
    const uint32_t x_row_g = m_base + row_l;
    const uint32_t w_row_g0 = n_base + row_l;
    const uint32_t w_row_g1 = w_row_g0 + 64u;
    const uint32_t swz_l = (((row_l >> 2) ^ (k4_l << 1)) << 2) | (row_l & 3u);
    const uint32_t kw0 = k4_l * 4u;

    auto load_row_k16 = [&](G_CPTR(int8_t) base, uint32_t row_g, uint32_t n_rows, uint32_t k_off) __attribute__((always_inline)) -> uint4 {
        if (row_g >= n_rows || k_off >= a.hidden) return make_uint4(0u, 0u, 0u, 0u);
        if (vec_ok) {
            return *reinterpret_cast<G_CPTR(uint4)>(base + static_cast<uint64_t>(row_g) * a.hidden + k_off);
        }
        uint32_t pack[4] = {0u, 0u, 0u, 0u};
        const uint64_t r_off = static_cast<uint64_t>(row_g) * a.hidden;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t v = 0u;
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t c = k_off + p * 4u + b;
                if (c < a.hidden) {
                    v |= static_cast<uint32_t>(static_cast<uint8_t>(base[r_off + c])) << (b * 8u);
                }
            }
            pack[p] = v;
        }
        return make_uint4(pack[0], pack[1], pack[2], pack[3]);
    };

    auto prefetch_k64 = [&](uint32_t kt64, uint4& xv, uint4& wv0, uint4& wv1) __attribute__((always_inline)) {
        const uint32_t k_off = kt64 * 64u + k4_l * 16u;
        xv = load_row_k16(x_ptr, x_row_g, a.m_tokens, k_off);
        wv0 = load_row_k16(w_ptr, w_row_g0, a.n_experts, k_off);
        wv1 = load_row_k16(w_ptr, w_row_g1, a.n_experts, k_off);
    };

    auto store_lds = [&](int buf, const uint4& xv, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        sX[buf][kw0 + 0u][swz_l] = xv.x;
        sX[buf][kw0 + 1u][swz_l] = xv.y;
        sX[buf][kw0 + 2u][swz_l] = xv.z;
        sX[buf][kw0 + 3u][swz_l] = xv.w;
        sW[buf][kw0 + 0u][swz_l] = wv0.x;
        sW[buf][kw0 + 1u][swz_l] = wv0.y;
        sW[buf][kw0 + 2u][swz_l] = wv0.z;
        sW[buf][kw0 + 3u][swz_l] = wv0.w;
        sW[buf][kw0 + 0u][swz_l + 64u] = wv1.x;
        sW[buf][kw0 + 1u][swz_l + 64u] = wv1.y;
        sW[buf][kw0 + 2u][swz_l + 64u] = wv1.z;
        sW[buf][kw0 + 3u][swz_l + 64u] = wv1.w;
    };

    int32_t acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0;
    }

    auto sdot_half = [&](const uint4& av_q, const uint4& wr_q, int col_off) __attribute__((always_inline)) {
        const int32_t av[4] = {
            static_cast<int32_t>(av_q.x), static_cast<int32_t>(av_q.y),
            static_cast<int32_t>(av_q.z), static_cast<int32_t>(av_q.w),
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[r][col_off + 0] = sdot4_i8(static_cast<int32_t>(wr_q.x), av[r], acc[r][col_off + 0]);
            acc[r][col_off + 1] = sdot4_i8(static_cast<int32_t>(wr_q.y), av[r], acc[r][col_off + 1]);
            acc[r][col_off + 2] = sdot4_i8(static_cast<int32_t>(wr_q.z), av[r], acc[r][col_off + 2]);
            acc[r][col_off + 3] = sdot4_i8(static_cast<int32_t>(wr_q.w), av[r], acc[r][col_off + 3]);
        }
    };

    const uint32_t m_lds = wm * 32u + lm * 4u;
    const uint32_t n_lds0 = wn * 32u + ln * 8u;

    uint4 x_pref, w_pref0, w_pref1;
    prefetch_k64(0u, x_pref, w_pref0, w_pref1);
    int cur_buf = 1;

    for (uint32_t kt64 = 0u; kt64 <= n_k64; ++kt64) {
        const bool has_next = (kt64 < n_k64);
        if (kt64 > 0u) {
            if (has_next) {
                prefetch_k64(kt64, x_pref, w_pref0, w_pref1);
            }
            hix2_kir::KirSetPrioScope<1> prio_sdot;
            #pragma unroll 1
            for (uint32_t k4 = 0u; k4 < 4u; ++k4) {
                const uint32_t kk_base = k4 << 2;
                const uint32_t swz_xor = k4 << 3;
                const uint32_t m_swz = m_lds ^ swz_xor;
                const uint32_t n_swz0 = n_lds0 ^ swz_xor;
                #pragma unroll 2
                for (uint32_t kc = 0u; kc < 4u; ++kc) {
                    const uint32_t kk = kk_base + kc;
                    const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sX[cur_buf][kk][m_swz]);
                    {
                        const uint4 wr0 = *reinterpret_cast<const uint4*>(&sW[cur_buf][kk][n_swz0]);
                        hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kDsRead, 2, 1>();
                        sdot_half(ar_cur, wr0, 0);
                        hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kValu, 16, 1>();
                    }
                    {
                        const uint4 wr1 = *reinterpret_cast<const uint4*>(&sW[cur_buf][kk][n_swz0 + 4u]);
                        hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kDsRead, 1, 1>();
                        sdot_half(ar_cur, wr1, 4);
                        hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kValu, 16, 1>();
                    }
                }
            }
        }
        if (has_next) {
            const int nxt_buf = cur_buf ^ 1;
            store_lds(nxt_buf, x_pref, w_pref0, w_pref1);
            __syncthreads();
            cur_buf = nxt_buf;
        }
    }

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(a.x_sc_va);
    G_CPTR(float) w_sc = reinterpret_cast<G_CPTR(float)>(a.gate_sc_va);
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.gate_bias_va);
    float ws_c[8];
    float b_c[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint32_t col = n_base + wn * 32u + ln * 8u + static_cast<uint32_t>(c);
        ws_c[c] = (w_sc != nullptr && col < a.n_experts) ? w_sc[col] : 1.0f;
        b_c[c] = (bias != nullptr && col < a.n_experts) ? bias[col] : 0.0f;
    }

    G_PTR(float) scores = reinterpret_cast<G_PTR(float)>(a.scores_va);
    G_PTR(float) choices = reinterpret_cast<G_PTR(float)>(a.choices_va);
    const uint32_t col_base = n_base + wn * 32u + ln * 8u;
    const bool vec_out = ((a.n_experts & 7u) == 0u) && (((a.scores_va | a.choices_va) & 15ull) == 0ull) &&
        (col_base + 7u < a.n_experts);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t row = m_base + wm * 32u + lm * 4u + static_cast<uint32_t>(r);
        if (row < a.m_tokens) {
            const float xs = (x_sc != nullptr) ? x_sc[row] : 1.0f;
            if (vec_out) {
                float sc_v[8];
                float ch_v[8];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float dot = static_cast<float>(acc[r][c]) * (xs * ws_c[c]);
                    const float sc = (a.scoring_sqrtsoftplus != 0u)
                        ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
                        : ds41_sigmoid_f32(dot);
                    sc_v[c] = sc;
                    ch_v[c] = sc + b_c[c];
                }
                const uint64_t row_off = static_cast<uint64_t>(row) * a.n_experts + col_base;
                *reinterpret_cast<G_PTR(float4)>(scores + row_off + 0u) =
                    make_float4(sc_v[0], sc_v[1], sc_v[2], sc_v[3]);
                *reinterpret_cast<G_PTR(float4)>(scores + row_off + 4u) =
                    make_float4(sc_v[4], sc_v[5], sc_v[6], sc_v[7]);
                *reinterpret_cast<G_PTR(float4)>(choices + row_off + 0u) =
                    make_float4(ch_v[0], ch_v[1], ch_v[2], ch_v[3]);
                *reinterpret_cast<G_PTR(float4)>(choices + row_off + 4u) =
                    make_float4(ch_v[4], ch_v[5], ch_v[6], ch_v[7]);
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint32_t col = col_base + static_cast<uint32_t>(c);
                    if (col < a.n_experts) {
                        const float dot = static_cast<float>(acc[r][c]) * (xs * ws_c[c]);
                        const float sc = (a.scoring_sqrtsoftplus != 0u)
                            ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
                            : ds41_sigmoid_f32(dot);
                        const uint64_t idx = static_cast<uint64_t>(row) * a.n_experts + col;
                        scores[idx] = sc;
                        choices[idx] = sc + b_c[c];
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_clamped_swiglu(Hix2Ds41ClampedSwigluArgs a) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = a.n_rows * a.inter_dim;
    if (idx >= total) return;
    const uint32_t r = idx / a.inter_dim;
    const uint32_t c = idx % a.inter_dim;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : a.inter_dim;
    const uint32_t out_st = (a.out_stride > 0u) ? a.out_stride : a.inter_dim;

    float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(r) * in_st + c]);
    float u = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.up_va)[static_cast<uint64_t>(r) * in_st + c]);
    if (a.limit > 0.0f) {
        g = fminf(g, a.limit);
        u = fminf(fmaxf(u, -a.limit), a.limit);
    }
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(r) * out_st + c] = hix2_f2h_bits(ds41_silu_f32(g) * u);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_moe_accum(Hix2Ds41MoeAccumArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(a.routed_va);
    G_CPTR(float) weights = reinterpret_cast<G_CPTR(float)>(a.weights_va) + static_cast<uint64_t>(m) * a.top_k;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float w = weights[s];
        if (w != 0.0f) {
            const float v = hix2_h_bits2f(routed[static_cast<uint64_t>(m * a.top_k + s) * a.hidden + d]);
            acc = fmaf(w, v, acc);
        }
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        acc += hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.shared_va)[static_cast<uint64_t>(m) * a.hidden + d]);
    }
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d] = hix2_f2h_bits(acc);
}

__device__ __forceinline__ float ds41_bf16_gemv_step_u4(
    uint64_t x_va,
    uint32_t m_row,
    uint32_t k_cols,
    uint32_t k_off,
    const uint32_t (&wp)[4],
    bool w_is_bf16,
    float acc
) {
    const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(m_row) * k_cols + k_off);
    const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (w_is_bf16) {
            float x0, x1;
            hix2_unpack_h2_word(xp[j], x0, x1);
            acc = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), acc);
            acc = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), acc);
        } else {
            acc = hix2_dot2_u32(xp[j], wp[j], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ void ds41_bf16_gemv_store(
    uint64_t out_va,
    uint32_t m_row,
    uint32_t n_rows,
    uint32_t n,
    uint32_t lane,
    bool out_f32,
    float acc
) {
    const float r = hix2_wave_sum_f32(acc);
    if (lane == 0u) {
        const uint64_t o = static_cast<uint64_t>(m_row) * n_rows + n;
        if (out_f32) reinterpret_cast<G_PTR(float)>(out_va)[o] = r;
        else reinterpret_cast<G_PTR(uint16_t)>(out_va)[o] = hix2_f2h_bits(r);
    }
}

// Grid: (ceil(n_rows/4), m_tokens, 1) when pad0==0, or (ceil(n_rows/4), 1, 1) batched over m=0..m_tokens when pad0!=0.
// Block: (128, 1, 1) -> 4 Wave32 waves, 1 row per wave.
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_dense_bf16_gemv(Hix2Ds41Bf16GemvArgs a) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    if (n >= a.n_rows || a.m_tokens == 0u) return;

    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_cols;
    const uint32_t k_vec = a.k_cols & ~7u;
    const bool w_bf16 = (a.w_is_bf16 != 0u);
    const bool out_f32 = (a.out_f32 != 0u);

    if (a.pad0 == 0u) {
        const uint32_t m = blockIdx.y;
        if (m >= a.m_tokens) return;
        float acc = 0.0f;
        for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w + k), 1u);
            const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
            acc = ds41_bf16_gemv_step_u4(a.x_va, m, a.k_cols, k, wp, w_bf16, acc);
        }
        G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_cols;
        for (uint32_t k = k_vec + lane; k < a.k_cols; k += 32u) {
            const float wv = w_bf16 ? hix2_bf16_bits2f(w[k]) : hix2_h_bits2f(w[k]);
            acc = fmaf(hix2_h_bits2f(x[k]), wv, acc);
        }
        ds41_bf16_gemv_store(a.out_va, m, a.n_rows, n, lane, out_f32, acc);
        return;
    }

    if (blockIdx.y != 0u) return;
    for (uint32_t m0 = 0u; m0 < a.m_tokens; m0 += 8u) {
        const uint32_t m_cnt = (a.m_tokens - m0 < 8u) ? (a.m_tokens - m0) : 8u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w + k), 1u);
            const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
            if (0u < m_cnt) acc0 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 0u, a.k_cols, k, wp, w_bf16, acc0);
            if (1u < m_cnt) acc1 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 1u, a.k_cols, k, wp, w_bf16, acc1);
            if (2u < m_cnt) acc2 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 2u, a.k_cols, k, wp, w_bf16, acc2);
            if (3u < m_cnt) acc3 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 3u, a.k_cols, k, wp, w_bf16, acc3);
            if (4u < m_cnt) acc4 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 4u, a.k_cols, k, wp, w_bf16, acc4);
            if (5u < m_cnt) acc5 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 5u, a.k_cols, k, wp, w_bf16, acc5);
            if (6u < m_cnt) acc6 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 6u, a.k_cols, k, wp, w_bf16, acc6);
            if (7u < m_cnt) acc7 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 7u, a.k_cols, k, wp, w_bf16, acc7);
        }
        for (uint32_t k = k_vec + lane; k < a.k_cols; k += 32u) {
            const float wv = w_bf16 ? hix2_bf16_bits2f(w[k]) : hix2_h_bits2f(w[k]);
            G_CPTR(uint16_t) xb = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m0) * a.k_cols + k;
            if (0u < m_cnt) acc0 = fmaf(hix2_h_bits2f(xb[0u * a.k_cols]), wv, acc0);
            if (1u < m_cnt) acc1 = fmaf(hix2_h_bits2f(xb[1u * a.k_cols]), wv, acc1);
            if (2u < m_cnt) acc2 = fmaf(hix2_h_bits2f(xb[2u * a.k_cols]), wv, acc2);
            if (3u < m_cnt) acc3 = fmaf(hix2_h_bits2f(xb[3u * a.k_cols]), wv, acc3);
            if (4u < m_cnt) acc4 = fmaf(hix2_h_bits2f(xb[4u * a.k_cols]), wv, acc4);
            if (5u < m_cnt) acc5 = fmaf(hix2_h_bits2f(xb[5u * a.k_cols]), wv, acc5);
            if (6u < m_cnt) acc6 = fmaf(hix2_h_bits2f(xb[6u * a.k_cols]), wv, acc6);
            if (7u < m_cnt) acc7 = fmaf(hix2_h_bits2f(xb[7u * a.k_cols]), wv, acc7);
        }
        if (0u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 0u, a.n_rows, n, lane, out_f32, acc0);
        if (1u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 1u, a.n_rows, n, lane, out_f32, acc1);
        if (2u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 2u, a.n_rows, n, lane, out_f32, acc2);
        if (3u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 3u, a.n_rows, n, lane, out_f32, acc3);
        if (4u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 4u, a.n_rows, n, lane, out_f32, acc4);
        if (5u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 5u, a.n_rows, n, lane, out_f32, acc5);
        if (6u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 6u, a.n_rows, n, lane, out_f32, acc6);
        if (7u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 7u, a.n_rows, n, lane, out_f32, acc7);
    }
}

__device__ __forceinline__ bool ds41_argmax_core(
    uint64_t logits_va, uint32_t m, uint32_t m_tokens, uint32_t vocab, uint32_t tid,
    float& out_val, uint32_t& out_idx) {
    if (m >= m_tokens) return false;
    G_CPTR(float) logits = reinterpret_cast<G_CPTR(float)>(logits_va) + static_cast<uint64_t>(m) * vocab;

    float bv = -__builtin_huge_valf();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t v = tid; v < vocab; v += 256u) {
        const float lv = logits[v];
        if (lv > bv || (lv == bv && v < bi)) {
            bv = lv;
            bi = v;
        }
    }
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    out_val = s_val[0];
    out_idx = s_idx[0];
    return (tid == 0u);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_argmax_f32(Hix2Ds41ArgmaxArgs a) {
    float bv = 0.0f;
    uint32_t bi = 0u;
    if (ds41_argmax_core(a.logits_va, blockIdx.x, a.m_tokens, a.vocab, threadIdx.x, bv, bi)) {
        reinterpret_cast<G_PTR(uint32_t)>(a.out_ids_va)[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_argmax_pair_f32(Hix2Ds41ArgmaxPairArgs a) {
    float bv = 0.0f;
    uint32_t bi = 0u;
    if (ds41_argmax_core(a.logits_va, blockIdx.x, a.m_tokens, a.vocab, threadIdx.x, bv, bi)) {
        reinterpret_cast<G_PTR(float)>(a.out_vals_va)[blockIdx.x] = bv;
        reinterpret_cast<G_PTR(uint32_t)>(a.out_ids_va)[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_moe_bucket(Hix2Ds41MoeBucketArgs a) {
    const uint32_t tid = threadIdx.x;
    if (a.n_experts > 512u) return;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_start[512];
    __shared__ uint32_t s_pos[512];

    G_CPTR(int32_t) eids = reinterpret_cast<G_CPTR(int32_t)>(a.eids_va);
    G_PTR(uint32_t) act_eids = reinterpret_cast<G_PTR(uint32_t)>(a.active_eids_va);
    G_PTR(uint32_t) act_offs = reinterpret_cast<G_PTR(uint32_t)>(a.active_offs_va);
    G_PTR(uint32_t) sorted_pairs = reinterpret_cast<G_PTR(uint32_t)>(a.sorted_pairs_va);

    for (uint32_t e = tid; e < a.n_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_pos[e] = 0u;
        act_offs[e * 2u + 0u] = 0u;
        act_offs[e * 2u + 1u] = 0u;
    }
    __syncthreads();

    for (uint32_t p = tid; p < a.pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        atomicAdd(&s_cnt[eid], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t n_act = 0u;
        for (uint32_t e = 0u; e < a.n_experts; ++e) {
            const uint32_t cnt = s_cnt[e];
            if (cnt > 0u) {
                act_eids[n_act] = e;
                act_offs[n_act * 2u + 0u] = off;
                act_offs[n_act * 2u + 1u] = cnt;
                s_start[e] = off;
                off += cnt;
                n_act += 1u;
            }
        }
    }
    __syncthreads();

    for (uint32_t p = tid; p < a.pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        const uint32_t slot = atomicAdd(&s_pos[eid], 1u);
        sorted_pairs[s_start[eid] + slot] = p;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_ep_filter_routes(Hix2Ds41EpFilterArgs a) {
    const uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p >= a.pairs) return;
    const int32_t raw_id = reinterpret_cast<G_CPTR(int32_t)>(a.in_eids_va)[p];
    G_PTR(uint32_t) out_eids = reinterpret_cast<G_PTR(uint32_t)>(a.out_eids_va);
    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(a.out_weights_va);
    if (raw_id < 0 || a.n_experts == 0u || a.ep_world == 0u) {
        out_eids[p] = HIX2_MOE_SKIP_EID;
        out_wts[p] = 0.0f;
        return;
    }
    const uint32_t geid = static_cast<uint32_t>(raw_id) % a.n_experts;
    if ((geid % a.ep_world) == a.ep_rank) {
        out_eids[p] = geid / a.ep_world;
        out_wts[p] = reinterpret_cast<G_CPTR(float)>(a.in_weights_va)[p];
    } else {
        out_eids[p] = HIX2_MOE_SKIP_EID;
        out_wts[p] = 0.0f;
    }
}

__device__ __forceinline__ float ds41_reduce_tok_am_256(
    float local_am,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    __syncthreads();
    local_am = hix2_wave_max_f32(local_am);
    if (lane == 0u) s_red[wave] = local_am;
    __syncthreads();
    float tok_am = 0.0f;
    #pragma unroll
    for (int wg = 0; wg < 8; ++wg) tok_am = fmaxf(tok_am, s_red[wg]);
    return tok_am;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_rmsnorm_fwht_i8(Hix2Ds41RmsNormFwhtArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hidden = a.hidden;
    const bool do_pre_mix = (a.in_is_f32 == 2u);
    const uint32_t in_stride = do_pre_mix ? (hidden * 4u) : ((a.in_stride > 0u) ? a.in_stride : hidden);
    const uint32_t tiles = hidden >> 7;

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    float pm_g[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    if (do_pre_mix && a.has_prev != 0u && a.prev_gates_va != 0ull) {
        const float4 pg = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u);
        pm_g[0] = pg.x; pm_g[1] = pg.y; pm_g[2] = pg.z; pm_g[3] = pg.w;
    }
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) o16 = (a.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(a.out_f16_va) + static_cast<uint64_t>(m) * hidden)
        : nullptr;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(m) * hidden;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_red[8];

    auto load_x_w = [&](uint32_t col0, float (&xv)[4], float (&wv)[4]) __attribute__((always_inline)) {
        if (do_pre_mix) {
            if (a.has_prev != 0u && a.prev_gates_va != 0ull) {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(0u) * hidden + col0);
                const float4 r1 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(1u) * hidden + col0);
                const float4 r2 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(2u) * hidden + col0);
                const float4 r3 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(3u) * hidden + col0);
                xv[0] = fmaf(pm_g[3], r3.x, fmaf(pm_g[2], r2.x, fmaf(pm_g[1], r1.x, pm_g[0] * r0.x)));
                xv[1] = fmaf(pm_g[3], r3.y, fmaf(pm_g[2], r2.y, fmaf(pm_g[1], r1.y, pm_g[0] * r0.y)));
                xv[2] = fmaf(pm_g[3], r3.z, fmaf(pm_g[2], r2.z, fmaf(pm_g[1], r1.z, pm_g[0] * r0.z)));
                xv[3] = fmaf(pm_g[3], r3.w, fmaf(pm_g[2], r2.w, fmaf(pm_g[1], r1.w, pm_g[0] * r0.w)));
            } else {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
                xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
            }
        } else if (a.in_is_f32 != 0u) {
            const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
            xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
        } else {
            const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(x16 + col0);
            hix2_unpack_h2_word(xp.x, xv[0], xv[1]);
            hix2_unpack_h2_word(xp.y, xv[2], xv[3]);
        }
        const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
        if (a.w_is_bf16 != 0u) {
            wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
            wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
            wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
            hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
        }
    };

    if (tiles <= 40u) {
        float4 rx[5];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float xv[4], wv[4];
                load_x_w(col0, xv, wv);
                sq = fmaf(xv[0], xv[0], sq);
                sq = fmaf(xv[1], xv[1], sq);
                sq = fmaf(xv[2], xv[2], sq);
                sq = fmaf(xv[3], xv[3], sq);
                rx[slot] = make_float4(xv[0], xv[1], xv[2], xv[3]);
            }
        }
        const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + a.eps);

        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
                float wv[4];
                if (a.w_is_bf16 != 0u) {
                    wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
                    wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
                    wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
                    wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
                } else {
                    hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
                    hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
                }
                const uint16_t h0 = hix2_f2h_bits(rx[slot].x * rms_inv * wv[0]);
                const uint16_t h1 = hix2_f2h_bits(rx[slot].y * rms_inv * wv[1]);
                const uint16_t h2 = hix2_f2h_bits(rx[slot].z * rms_inv * wv[2]);
                const uint16_t h3 = hix2_f2h_bits(rx[slot].w * rms_inv * wv[3]);
                if (o16 != nullptr) {
                    *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                }
                float f[4] = {
                    hix2_h_bits2f(h0) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
                    hix2_h_bits2f(h1) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
                    hix2_h_bits2f(h2) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
                    hix2_h_bits2f(h3) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
                };
                if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);

        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x_w(col0, xv, wv);
        sq = fmaf(xv[0], xv[0], sq);
        sq = fmaf(xv[1], xv[1], sq);
        sq = fmaf(xv[2], xv[2], sq);
        sq = fmaf(xv[3], xv[3], sq);
    }
    const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + a.eps);

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x_w(col0, xv, wv);
        const uint16_t h0 = hix2_f2h_bits(xv[0] * rms_inv * wv[0]);
        const uint16_t h1 = hix2_f2h_bits(xv[1] * rms_inv * wv[1]);
        const uint16_t h2 = hix2_f2h_bits(xv[2] * rms_inv * wv[2]);
        const uint16_t h3 = hix2_f2h_bits(xv[3] * rms_inv * wv[3]);
        if (o16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        }
        float f[4] = {
            hix2_h_bits2f(h0) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
            hix2_h_bits2f(h1) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
            hix2_h_bits2f(h2) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
            hix2_h_bits2f(h3) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
        };
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x_w(col0, xv, wv);
        float f[4] = {
            hix2_round_f16_f(xv[0] * rms_inv * wv[0]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
            hix2_round_f16_f(xv[1] * rms_inv * wv[1]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
            hix2_round_f16_f(xv[2] * rms_inv * wv[2]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
            hix2_round_f16_f(xv[3] * rms_inv * wv[3]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
        };
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_clamped_swiglu_fwht_i8(Hix2Ds41ClampedSwigluFwhtArgs a) {
    const uint32_t r = blockIdx.x;
    if (r >= a.n_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t inter_dim = a.inter_dim;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : inter_dim;
    const uint32_t tiles = inter_dim >> 7;

    G_CPTR(uint16_t) g_row = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + static_cast<uint64_t>(r) * in_st;
    G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(a.up_va) + static_cast<uint64_t>(r) * in_st;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(r) * inter_dim;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_red[8];

    auto eval_tile = [&](uint32_t col0, float (&f)[4]) __attribute__((always_inline)) {
        const uint2 gp = *reinterpret_cast<G_CPTR(uint2)>(g_row + col0);
        const uint2 up = *reinterpret_cast<G_CPTR(uint2)>(u_row + col0);
        float gv[4], uv[4];
        hix2_unpack_h2_word(gp.x, gv[0], gv[1]);
        hix2_unpack_h2_word(gp.y, gv[2], gv[3]);
        hix2_unpack_h2_word(up.x, uv[0], uv[1]);
        hix2_unpack_h2_word(up.y, uv[2], uv[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g = gv[i];
            float u = uv[i];
            if (a.limit > 0.0f) {
                g = fminf(g, a.limit);
                u = fminf(fmaxf(u, -a.limit), a.limit);
            }
            const float prod = hix2_round_f16_f(ds41_silu_f32(g) * u);
            f[i] = prod * hix2_rademacher_sign(a.seed, a.col_off + col0 + static_cast<uint32_t>(i));
        }
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
    };

    if (tiles <= 32u) {
        float4 rx[4];
        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float f[4];
                eval_tile(col0, f);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        eval_tile(col0, f);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        eval_tile(col0, f);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

// Strided FWHT-128 + per-row INT8 quantization (eliminates wo_a input strided_copy_2d).
// Grid: (n_rows, n_groups, 1), Block: (256, 1, 1). Requires (k_cols & 127) == 0, rot_in <= 128.
// Setting grid.y > 1 batches wo_a groups contiguously into out_i8_va/out_sc_va (zero ABI change).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fwht_quant_i8_strided(Hix2Ds41FwhtQuantStridedArgs a) {
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (r >= a.n_rows || (a.k_cols & 127u) != 0u || a.rot_in > 128u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = a.k_cols;
    const uint32_t in_st = (a.src_stride > 0u) ? a.src_stride : k_cols;
    const uint32_t tiles = k_cols >> 7;

    G_CPTR(uint16_t) x_row = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) +
        static_cast<uint64_t>(g) * k_cols + static_cast<uint64_t>(r) * in_st;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) +
        (static_cast<uint64_t>(g) * a.n_rows + static_cast<uint64_t>(r)) * k_cols;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va) +
        static_cast<uint64_t>(g) * a.n_rows;
    __shared__ float s_red[8];

    auto eval_tile = [&](uint32_t col0, float (&f)[4]) __attribute__((always_inline)) {
        const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(x_row + col0);
        float xv[4];
        hix2_unpack_h2_word(xp.x, xv[0], xv[1]);
        hix2_unpack_h2_word(xp.y, xv[2], xv[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] = xv[i] * hix2_rademacher_sign(a.seed, a.col_off + col0 + static_cast<uint32_t>(i));
        }
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
    };

    if (tiles <= 32u) {
        float4 rx[4];
        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float f[4];
                eval_tile(col0, f);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        eval_tile(col0, f);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        eval_tile(col0, f);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

// Per-row symmetric INT8 activation quantizer (unrotated) for hix2_ds41_router_gemm_i8.
// Reuses Hix2Ds41RmsNormFwhtArgs (x_va=f16/f32 input, out_i8_va=int8[m,hidden], out_sc_va=float[m]).
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router_quant_x_i8(Hix2Ds41RmsNormFwhtArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hidden = a.hidden;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : hidden;
    const uint32_t n_vec = hidden >> 2;

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_st;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_st;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(m) * hidden;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_red[8];
    float local_am = 0.0f;
    for (uint32_t v = tid; v < n_vec; v += 256u) {
        const uint32_t c0 = v * 4u;
        float f0, f1, f2, f3;
        if (a.in_is_f32 != 0u) {
            const float4 r = *reinterpret_cast<G_CPTR(float4)>(x32 + c0);
            f0 = r.x; f1 = r.y; f2 = r.z; f3 = r.w;
        } else {
            const uint2 p = *reinterpret_cast<G_CPTR(uint2)>(x16 + c0);
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
        }
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
    }
    for (uint32_t c = (n_vec << 2) + tid; c < hidden; c += 256u) {
        const float f = (a.in_is_f32 != 0u) ? x32[c] : hix2_h_bits2f(x16[c]);
        local_am = fmaxf(local_am, fabsf(f));
    }
    const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);

    for (uint32_t v = tid; v < n_vec; v += 256u) {
        const uint32_t c0 = v * 4u;
        float f0, f1, f2, f3;
        if (a.in_is_f32 != 0u) {
            const float4 r = *reinterpret_cast<G_CPTR(float4)>(x32 + c0);
            f0 = r.x; f1 = r.y; f2 = r.z; f3 = r.w;
        } else {
            const uint2 p = *reinterpret_cast<G_CPTR(uint2)>(x16 + c0);
            hix2_unpack_h2_word(p.x, f0, f1);
            hix2_unpack_h2_word(p.y, f2, f3);
        }
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + c0) = hix2_pack_i8x4_from_f(f0, f1, f2, f3, inv);
    }
    for (uint32_t c = (n_vec << 2) + tid; c < hidden; c += 256u) {
        const float f = (a.in_is_f32 != 0u) ? x32[c] : hix2_h_bits2f(x16[c]);
        int32_t qv = static_cast<int32_t>(__builtin_rintf(f * inv));
        qv = (qv < -127) ? -127 : ((qv > 127) ? 127 : qv);
        out_i8[c] = static_cast<int8_t>(qv);
    }
}

// Vectorized uint4 (8x f16 per thread, 2048 elements/CTA) MoE output accumulator.
// Reduces grid count by 8x vs scalar moe_accum, broadcasts weights[0..top_k-1] via LDS,
// and uniformly skips zero-weight EP slots.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_moe_accum_vec8(Hix2Ds41MoeAccumArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t d0 = (blockIdx.y * 256u + tid) * 8u;
    if (m >= a.m_tokens || a.top_k > 16u || (a.hidden & 7u) != 0u) return;

    const bool vec_ok = ((a.routed_va | a.shared_va | a.out_va) & 15ull) == 0ull;
    if (!vec_ok) {
        G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(a.routed_va);
        G_CPTR(float) weights = reinterpret_cast<G_CPTR(float)>(a.weights_va) + static_cast<uint64_t>(m) * a.top_k;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t d = d0 + i;
            if (d >= a.hidden) break;
            float acc = 0.0f;
            for (uint32_t s = 0u; s < a.top_k; ++s) {
                const float w = weights[s];
                if (w != 0.0f) {
                    acc = fmaf(w, hix2_h_bits2f(routed[static_cast<uint64_t>(m * a.top_k + s) * a.hidden + d]), acc);
                }
            }
            if (a.has_shared != 0u && a.shared_va != 0ull) {
                acc += hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.shared_va)[static_cast<uint64_t>(m) * a.hidden + d]);
            }
            reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d] = hix2_f2h_bits(acc);
        }
        return;
    }

    __shared__ float s_w[16];
    G_CPTR(float) weights = reinterpret_cast<G_CPTR(float)>(a.weights_va) + static_cast<uint64_t>(m) * a.top_k;
    if (tid < a.top_k) s_w[tid] = weights[tid];
    __syncthreads();

    if (d0 >= a.hidden) return;
    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(a.routed_va);
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float w = s_w[s];
        if (w == 0.0f) continue;
        const uint4 v4 = *reinterpret_cast<G_CPTR(uint4)>(routed + static_cast<uint64_t>(m * a.top_k + s) * a.hidden + d0);
        float f0, f1, f2, f3, f4, f5, f6, f7;
        hix2_unpack_h2_word(v4.x, f0, f1);
        hix2_unpack_h2_word(v4.y, f2, f3);
        hix2_unpack_h2_word(v4.z, f4, f5);
        hix2_unpack_h2_word(v4.w, f6, f7);
        acc[0] = fmaf(w, f0, acc[0]);
        acc[1] = fmaf(w, f1, acc[1]);
        acc[2] = fmaf(w, f2, acc[2]);
        acc[3] = fmaf(w, f3, acc[3]);
        acc[4] = fmaf(w, f4, acc[4]);
        acc[5] = fmaf(w, f5, acc[5]);
        acc[6] = fmaf(w, f6, acc[6]);
        acc[7] = fmaf(w, f7, acc[7]);
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        const uint4 sh4 = *reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(a.shared_va) + static_cast<uint64_t>(m) * a.hidden + d0);
        float s0, s1, s2, s3, s4, s5, s6, s7;
        hix2_unpack_h2_word(sh4.x, s0, s1);
        hix2_unpack_h2_word(sh4.y, s2, s3);
        hix2_unpack_h2_word(sh4.z, s4, s5);
        hix2_unpack_h2_word(sh4.w, s6, s7);
        acc[0] += s0; acc[1] += s1; acc[2] += s2; acc[3] += s3;
        acc[4] += s4; acc[5] += s5; acc[6] += s6; acc[7] += s7;
    }
    const uint4 out4 = make_uint4(
        static_cast<uint32_t>(hix2_f2h_bits(acc[0])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[1])) << 16),
        static_cast<uint32_t>(hix2_f2h_bits(acc[2])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[3])) << 16),
        static_cast<uint32_t>(hix2_f2h_bits(acc[4])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[5])) << 16),
        static_cast<uint32_t>(hix2_f2h_bits(acc[6])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[7])) << 16));
    *reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden + d0) = out4;
}

// Fused MoE output accumulation -> hierarchical mode=3 P2P Level-1 staging.
// Writes each 8-element FP16 output vector straight into the owning intra-island peer's
// p1 stage slot (skipping delta_va write+read and the redundant Level-1 scatter loop).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_moe_accum_vec8_p2p_stage(Hix2Ds41MoeAccumP2pArgs a) {
    using p2p_v4u32 = uint32_t __attribute__((ext_vector_type(4)));
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t d0 = (blockIdx.y * 256u + tid) * 8u;
    if (m >= a.m_tokens || a.top_k > 16u || (a.hidden & 7u) != 0u || a.p2p_state_va == 0ull) return;
    if (((a.routed_va | a.shared_va) & 15ull) != 0ull) return;

    __shared__ float s_w[16];
    __shared__ uint64_t s_max_bytes;
    __shared__ uint32_t s_p1;
    __shared__ uint32_t s_rank;
    __shared__ uint32_t s_world;
    __shared__ uint32_t s_group_base;
    __shared__ uint32_t s_chunk_elems;
    __shared__ uint32_t s_abort;

    G_CPTR(float) weights = reinterpret_cast<G_CPTR(float)>(a.weights_va) + static_cast<uint64_t>(m) * a.top_k;
    if (tid < a.top_k) s_w[tid] = weights[tid];
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(a.p2p_state_va);
    if (tid == 0u) {
        const uint32_t rank = ps->rank;
        const uint32_t world = ps->world;
        const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, rank, a.topo_pad);
        const uint32_t n_elems = a.m_tokens * a.hidden;
        const uint32_t n_vec_ceil = (n_elems + 7u) >> 3;
        const uint32_t chunk_vecs = (topo.group_size >= 2u) ? ((n_vec_ceil + topo.group_size - 1u) / topo.group_size) : 0u;
        const uint32_t seq_base = __hip_atomic_load(
            reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t timeout = (ps->timeout_va != 0ull)
            ? __hip_atomic_load(reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
            : 0u;
        s_max_bytes = ps->max_bytes;
        s_p1 = (seq_base + 1u) & 1u;
        s_rank = rank;
        s_world = world;
        s_group_base = topo.group_base;
        s_chunk_elems = chunk_vecs << 3;
        s_abort = (timeout != 0u || chunk_vecs == 0u || topo.group_size < 2u || topo.n_islands < 2u) ? 1u : 0u;
    }
    __syncthreads();

    if (s_abort != 0u || d0 >= a.hidden) return;
    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(a.routed_va);
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float w = s_w[s];
        if (w == 0.0f) continue;
        const uint4 v4 = *reinterpret_cast<G_CPTR(uint4)>(routed + static_cast<uint64_t>(m * a.top_k + s) * a.hidden + d0);
        float f0, f1, f2, f3, f4, f5, f6, f7;
        hix2_unpack_h2_word(v4.x, f0, f1);
        hix2_unpack_h2_word(v4.y, f2, f3);
        hix2_unpack_h2_word(v4.z, f4, f5);
        hix2_unpack_h2_word(v4.w, f6, f7);
        acc[0] = fmaf(w, f0, acc[0]);
        acc[1] = fmaf(w, f1, acc[1]);
        acc[2] = fmaf(w, f2, acc[2]);
        acc[3] = fmaf(w, f3, acc[3]);
        acc[4] = fmaf(w, f4, acc[4]);
        acc[5] = fmaf(w, f5, acc[5]);
        acc[6] = fmaf(w, f6, acc[6]);
        acc[7] = fmaf(w, f7, acc[7]);
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        const uint4 sh4 = *reinterpret_cast<G_CPTR(uint4)>(
            reinterpret_cast<G_CPTR(uint16_t)>(a.shared_va) + static_cast<uint64_t>(m) * a.hidden + d0);
        float s0, s1, s2, s3, s4, s5, s6, s7;
        hix2_unpack_h2_word(sh4.x, s0, s1);
        hix2_unpack_h2_word(sh4.y, s2, s3);
        hix2_unpack_h2_word(sh4.z, s4, s5);
        hix2_unpack_h2_word(sh4.w, s6, s7);
        acc[0] += s0; acc[1] += s1; acc[2] += s2; acc[3] += s3;
        acc[4] += s4; acc[5] += s5; acc[6] += s6; acc[7] += s7;
    }
    const p2p_v4u32 rv{
        static_cast<uint32_t>(hix2_f2h_bits(acc[0])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[1])) << 16),
        static_cast<uint32_t>(hix2_f2h_bits(acc[2])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[3])) << 16),
        static_cast<uint32_t>(hix2_f2h_bits(acc[4])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[5])) << 16),
        static_cast<uint32_t>(hix2_f2h_bits(acc[6])) | (static_cast<uint32_t>(hix2_f2h_bits(acc[7])) << 16),
    };
    const uint32_t idx = m * a.hidden + d0;
    const uint32_t local_j = idx / s_chunk_elems;
    const uint32_t local_off = idx - local_j * s_chunk_elems;
    const uint32_t peer = s_group_base + local_j;
    G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                           (static_cast<uint64_t>(s_p1) * s_world + s_rank) * s_max_bytes;
    G_PTR(p2p_v4u32) dst4 = reinterpret_cast<G_PTR(p2p_v4u32)>(dst_b) + (local_off >> 3);
    if (peer == s_rank) {
        *reinterpret_cast<G_PTR(uint4)>(dst4) = make_uint4(rv[0], rv[1], rv[2], rv[3]);
    } else {
        __builtin_nontemporal_store(rv, dst4);
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
}

// Single-pass fused mHC pre_mix + RMSNorm + FWHT-128 quantizer + optional unrotated router INT8 quantizer.
// Eliminates norm_out_va f16 HBM round-trip and separate hix2_ds41_router_quant_x_i8 launch in FFN blocks.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_rmsnorm_fwht_router_i8(Hix2Ds41RmsNormFwhtRouterArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hidden = a.hidden;
    const bool do_pre_mix = (a.in_is_f32 == 2u);
    const uint32_t in_stride = do_pre_mix ? (hidden * 4u) : ((a.in_stride > 0u) ? a.in_stride : hidden);
    const uint32_t tiles = hidden >> 7;

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    float pm_g[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    if (do_pre_mix && a.has_prev != 0u && a.prev_gates_va != 0ull) {
        const float4 pg = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u);
        pm_g[0] = pg.x; pm_g[1] = pg.y; pm_g[2] = pg.z; pm_g[3] = pg.w;
    }
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) o16 = (a.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(a.out_f16_va) + static_cast<uint64_t>(m) * hidden)
        : nullptr;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(m) * hidden;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);
    G_PTR(int8_t) r_i8 = (a.out_router_i8_va != 0ull)
        ? (reinterpret_cast<G_PTR(int8_t)>(a.out_router_i8_va) + static_cast<uint64_t>(m) * hidden)
        : nullptr;
    G_PTR(float) r_sc = (a.out_router_sc_va != 0ull) ? reinterpret_cast<G_PTR(float)>(a.out_router_sc_va) : nullptr;

    __shared__ float s_red[2][9];

    auto load_x = [&](uint32_t col0, float (&xv)[4]) __attribute__((always_inline)) {
        if (do_pre_mix) {
            if (a.has_prev != 0u && a.prev_gates_va != 0ull) {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(0u) * hidden + col0);
                const float4 r1 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(1u) * hidden + col0);
                const float4 r2 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(2u) * hidden + col0);
                const float4 r3 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(3u) * hidden + col0);
                xv[0] = fmaf(pm_g[3], r3.x, fmaf(pm_g[2], r2.x, fmaf(pm_g[1], r1.x, pm_g[0] * r0.x)));
                xv[1] = fmaf(pm_g[3], r3.y, fmaf(pm_g[2], r2.y, fmaf(pm_g[1], r1.y, pm_g[0] * r0.y)));
                xv[2] = fmaf(pm_g[3], r3.z, fmaf(pm_g[2], r2.z, fmaf(pm_g[1], r1.z, pm_g[0] * r0.z)));
                xv[3] = fmaf(pm_g[3], r3.w, fmaf(pm_g[2], r2.w, fmaf(pm_g[1], r1.w, pm_g[0] * r0.w)));
            } else {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
                xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
            }
        } else if (a.in_is_f32 != 0u) {
            const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
            xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
        } else {
            const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(x16 + col0);
            hix2_unpack_h2_word(xp.x, xv[0], xv[1]);
            hix2_unpack_h2_word(xp.y, xv[2], xv[3]);
        }
    };

    auto load_w = [&](uint32_t col0, float (&wv)[4]) __attribute__((always_inline)) {
        const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
        if (a.w_is_bf16 != 0u) {
            wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
            wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
            wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
            hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
        }
    };

    if (tiles <= 40u) {
        float4 rx[5];
        uint2 h_pk[5];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float xv[4];
                load_x(col0, xv);
                sq = fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], fmaf(xv[3], xv[3], sq))));
                rx[slot] = make_float4(xv[0], xv[1], xv[2], xv[3]);
            }
        }
        const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red[0]) / static_cast<float>(hidden) + a.eps);

        float local_am_rot = 0.0f;
        float local_am_unr = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float wv[4];
                load_w(col0, wv);
                const uint16_t h0 = hix2_f2h_bits(rx[slot].x * rms_inv * wv[0]);
                const uint16_t h1 = hix2_f2h_bits(rx[slot].y * rms_inv * wv[1]);
                const uint16_t h2 = hix2_f2h_bits(rx[slot].z * rms_inv * wv[2]);
                const uint16_t h3 = hix2_f2h_bits(rx[slot].w * rms_inv * wv[3]);
                const uint2 pk = make_uint2(
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                if (o16 != nullptr) *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = pk;
                h_pk[slot] = pk;
                const float u0 = hix2_h_bits2f(h0);
                const float u1 = hix2_h_bits2f(h1);
                const float u2 = hix2_h_bits2f(h2);
                const float u3 = hix2_h_bits2f(h3);
                if (r_i8 != nullptr) {
                    local_am_unr = fmaxf(local_am_unr, fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
                }
                float f[4] = {
                    u0 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
                    u1 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
                    u2 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
                    u3 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
                };
                if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am_rot = fmaxf(local_am_rot, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float wm_rot = hix2_wave_max_f32(local_am_rot);
        const float wm_unr = hix2_wave_max_f32(local_am_unr);
        __syncthreads();
        if (lane == 0u) {
            s_red[0][wave] = wm_rot;
            s_red[1][wave] = wm_unr;
        }
        __syncthreads();
        float tok_am_rot = 0.0f;
        float tok_am_unr = 0.0f;
        #pragma unroll
        for (int wg = 0; wg < 8; ++wg) {
            tok_am_rot = fmaxf(tok_am_rot, s_red[0][wg]);
            tok_am_unr = fmaxf(tok_am_unr, s_red[1][wg]);
        }
        const float inv_rot = (tok_am_rot > 0.0f) ? (127.0f / tok_am_rot) : 0.0f;
        const float inv_unr = (tok_am_unr > 0.0f) ? (127.0f / tok_am_unr) : 0.0f;
        if (tid == 0u) {
            out_sc[m] = tok_am_rot * (1.0f / 127.0f);
            if (r_sc != nullptr) r_sc[m] = tok_am_unr * (1.0f / 127.0f);
        }

        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv_rot);
                if (r_i8 != nullptr) {
                    float u0, u1, u2, u3;
                    hix2_unpack_h2_word(h_pk[slot].x, u0, u1);
                    hix2_unpack_h2_word(h_pk[slot].y, u2, u3);
                    *reinterpret_cast<G_PTR(uint32_t)>(r_i8 + col0) = hix2_pack_i8x4_from_f(u0, u1, u2, u3, inv_unr);
                }
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4];
        load_x(col0, xv);
        sq = fmaf(xv[0], xv[0], fmaf(xv[1], xv[1], fmaf(xv[2], xv[2], fmaf(xv[3], xv[3], sq))));
    }
    const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red[0]) / static_cast<float>(hidden) + a.eps);

    float local_am_rot = 0.0f;
    float local_am_unr = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x(col0, xv);
        load_w(col0, wv);
        const uint16_t h0 = hix2_f2h_bits(xv[0] * rms_inv * wv[0]);
        const uint16_t h1 = hix2_f2h_bits(xv[1] * rms_inv * wv[1]);
        const uint16_t h2 = hix2_f2h_bits(xv[2] * rms_inv * wv[2]);
        const uint16_t h3 = hix2_f2h_bits(xv[3] * rms_inv * wv[3]);
        if (o16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        }
        const float u0 = hix2_h_bits2f(h0);
        const float u1 = hix2_h_bits2f(h1);
        const float u2 = hix2_h_bits2f(h2);
        const float u3 = hix2_h_bits2f(h3);
        if (r_i8 != nullptr) {
            local_am_unr = fmaxf(local_am_unr, fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
        }
        float f[4] = {
            u0 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
            u1 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
            u2 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
            u3 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
        };
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        local_am_rot = fmaxf(local_am_rot, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float wm_rot = hix2_wave_max_f32(local_am_rot);
    const float wm_unr = hix2_wave_max_f32(local_am_unr);
    __syncthreads();
    if (lane == 0u) {
        s_red[0][wave] = wm_rot;
        s_red[1][wave] = wm_unr;
    }
    __syncthreads();
    float tok_am_rot = 0.0f;
    float tok_am_unr = 0.0f;
    #pragma unroll
    for (int wg = 0; wg < 8; ++wg) {
        tok_am_rot = fmaxf(tok_am_rot, s_red[0][wg]);
        tok_am_unr = fmaxf(tok_am_unr, s_red[1][wg]);
    }
    const float inv_rot = (tok_am_rot > 0.0f) ? (127.0f / tok_am_rot) : 0.0f;
    const float inv_unr = (tok_am_unr > 0.0f) ? (127.0f / tok_am_unr) : 0.0f;
    if (tid == 0u) {
        out_sc[m] = tok_am_rot * (1.0f / 127.0f);
        if (r_sc != nullptr) r_sc[m] = tok_am_unr * (1.0f / 127.0f);
    }
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x(col0, xv);
        load_w(col0, wv);
        const float u0 = hix2_round_f16_f(xv[0] * rms_inv * wv[0]);
        const float u1 = hix2_round_f16_f(xv[1] * rms_inv * wv[1]);
        const float u2 = hix2_round_f16_f(xv[2] * rms_inv * wv[2]);
        const float u3 = hix2_round_f16_f(xv[3] * rms_inv * wv[3]);
        if (r_i8 != nullptr) {
            *reinterpret_cast<G_PTR(uint32_t)>(r_i8 + col0) = hix2_pack_i8x4_from_f(u0, u1, u2, u3, inv_unr);
        }
        float f[4] = {
            u0 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
            u1 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
            u2 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
            u3 * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
        };
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv_rot);
    }
}

__device__ __forceinline__ void ds41_swiglu_fwht_eval_tile(
    G_CPTR(uint16_t) g_row,
    G_CPTR(uint16_t) u_row,
    uint32_t col0,
    uint32_t rot_in,
    uint32_t col_off,
    uint32_t seed,
    float limit,
    uint32_t lane,
    float (&f)[4]) {
    const uint2 gp = *reinterpret_cast<G_CPTR(uint2)>(g_row + col0);
    const uint2 up = *reinterpret_cast<G_CPTR(uint2)>(u_row + col0);
    float gv[4], uv[4];
    hix2_unpack_h2_word(gp.x, gv[0], gv[1]);
    hix2_unpack_h2_word(gp.y, gv[2], gv[3]);
    hix2_unpack_h2_word(up.x, uv[0], uv[1]);
    hix2_unpack_h2_word(up.y, uv[2], uv[3]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g = gv[i];
        float u = uv[i];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        const float prod = hix2_round_f16_f(ds41_silu_f32(g) * u);
        f[i] = prod * hix2_rademacher_sign(seed, col_off + col0 + static_cast<uint32_t>(i));
    }
    if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
}

// Zero-LDS Wave32-per-row clamped SwiGLU + FWHT-128 + INT8 quant for inter_dim <= 512 (e.g. TP=8 shared FFN 256/384).
// Eliminates 62.5%-75% idle waves, both CTA barriers, and cuts CTA count 8x.
// Grid: (ceil(n_rows / 8), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_clamped_swiglu_fwht_i8_w32(Hix2Ds41ClampedSwigluFwhtArgs a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = blockIdx.x * 8u + wave;
    const uint32_t inter_dim = a.inter_dim;
    const uint32_t tiles = inter_dim >> 7;
    if (r >= a.n_rows || tiles == 0u || tiles > 4u || (inter_dim & 127u) != 0u) return;

    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : inter_dim;
    G_CPTR(uint16_t) g_row = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + static_cast<uint64_t>(r) * in_st;
    G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(a.up_va) + static_cast<uint64_t>(r) * in_st;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(r) * inter_dim;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    float4 rx[4];
    float local_am = 0.0f;
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        if (t < tiles) {
            const uint32_t col0 = t * 128u + lane * 4u;
            float f[4];
            ds41_swiglu_fwht_eval_tile(g_row, u_row, col0, a.rot_in, a.col_off, a.seed, a.limit, lane, f);
            rx[t] = make_float4(f[0], f[1], f[2], f[3]);
            local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        }
    }
    const float tok_am = hix2_wave_max_f32(local_am);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (lane == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        if (t < tiles) {
            const uint32_t col0 = t * 128u + lane * 4u;
            const float4 rv = rx[t];
            *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
        }
    }
}

__device__ __forceinline__ void ds41_swiglu_fwht_row_128(
    uint32_t r,
    uint32_t inter_dim,
    uint32_t in_st,
    uint32_t out_st,
    uint32_t rot_in,
    uint32_t col_off,
    uint32_t seed,
    float limit,
    uint32_t tiles,
    uint32_t wave,
    uint32_t lane,
    uint32_t tid,
    uint64_t gate_va,
    uint64_t up_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    float* s_red) {
    G_CPTR(uint16_t) g_row = reinterpret_cast<G_CPTR(uint16_t)>(gate_va) + static_cast<uint64_t>(r) * in_st;
    G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(up_va) + static_cast<uint64_t>(r) * in_st;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(r) * out_st;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(out_sc_va);

    auto reduce_128 = [&](float lam) __attribute__((always_inline)) -> float {
        __syncthreads();
        lam = hix2_wave_max_f32(lam);
        if (lane == 0u) s_red[wave] = lam;
        __syncthreads();
        return fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    };

    if (tiles <= 20u) {
        float4 rx[5];
        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 4u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float f[4];
                ds41_swiglu_fwht_eval_tile(g_row, u_row, col0, rot_in, col_off, seed, limit, lane, f);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float tok_am = reduce_128(local_am);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 4u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 4u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        ds41_swiglu_fwht_eval_tile(g_row, u_row, col0, rot_in, col_off, seed, limit, lane, f);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = reduce_128(local_am);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 4u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        ds41_swiglu_fwht_eval_tile(g_row, u_row, col0, rot_in, col_off, seed, limit, lane, f);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

// 4-wave (128-thread) EP-sparse / dense clamped SwiGLU + FWHT-128 + INT8 quantizer.
// When cta_info_va != 0, iterates ONLY active sorted EP pairs via cta_info_va[0..num_ctas_va[0]],
// eliminating ~87.5% wasted HBM traffic and FWHT work under EP=8.
// Grid: (max_ctas, 8, 1) when sparse, or (n_rows, 1, 1) when dense (cta_info_va == 0); Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_clamped_swiglu_fwht_i8_cta(Hix2Ds41ClampedSwigluFwhtCtaArgs a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t inter_dim = a.inter_dim;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : inter_dim;
    const uint32_t tiles = inter_dim >> 7;
    if (tiles == 0u || (inter_dim & 127u) != 0u) return;

    __shared__ float s_red[4];

    if (a.cta_info_va != 0ull && a.sorted_ids_va != 0ull && a.num_ctas_va != 0ull) {
        const uint32_t c = blockIdx.x;
        const uint32_t n_ctas = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(a.num_ctas_va));
        if (c >= n_ctas) return;
        const Hix2MoeCtaInfo info = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(a.cta_info_va)[c];
        if (info.count <= 0) return;
        uint32_t row_inter = inter_dim;
        uint32_t row_col_off = a.col_off;
        uint32_t row_tiles = tiles;
        uint32_t out_st = inter_dim;
        if (a.w2_descs_va != 0ull && a.expert_mod > 0u && info.eid >= 0) {
            G_CPTR(Hix2Hi2V6Desc) d2 = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(a.w2_descs_va) +
                                       (static_cast<uint32_t>(info.eid) % a.expert_mod);
            row_inter = hix2_readfirst_u32(d2->k_cols);
            row_col_off = hix2_readfirst_u32(d2->col_off);
            row_tiles = row_inter >> 7;
            if (row_tiles == 0u || (row_inter & 127u) != 0u) return;
            // Write at stride in_st (max_inter) so variable-inter rows never overlap.
            out_st = in_st;
        }
        G_CPTR(int32_t) sorted = reinterpret_cast<G_CPTR(int32_t)>(a.sorted_ids_va);
        const uint32_t cnt = static_cast<uint32_t>(info.count);
        for (uint32_t ri = blockIdx.y; ri < cnt; ri += gridDim.y) {
            const int32_t pid_i = sorted[info.start + static_cast<int32_t>(ri)];
            if (pid_i < 0) continue;
            const uint32_t r = static_cast<uint32_t>(pid_i);
            if (r >= a.n_rows) continue;
            ds41_swiglu_fwht_row_128(
                r, row_inter, in_st, out_st, a.rot_in, row_col_off, a.seed, a.limit, row_tiles,
                wave, lane, tid, a.gate_va, a.up_va, a.out_i8_va, a.out_sc_va, s_red);
        }
        return;
    }

    const uint32_t r = blockIdx.x;
    if (r >= a.n_rows) return;
    ds41_swiglu_fwht_row_128(
        r, inter_dim, in_st, inter_dim, a.rot_in, a.col_off, a.seed, a.limit, tiles,
        wave, lane, tid, a.gate_va, a.up_va, a.out_i8_va, a.out_sc_va, s_red);
}

/* ---- Decode stage of cold GTT experts into a VRAM scratch ring (HIX2_DS41_DECODE_STAGE) ---- */
/* Descriptors are copied as 13 aligned 64-bit words, not as a struct value: a 104-byte struct
 * temporary is kept in private memory (scratch) by the gfx1011 backend. */
static_assert(sizeof(Hix2Hi2V6Desc) == 13u * sizeof(uint64_t), "Hix2Hi2V6Desc word copy");
static_assert(offsetof(Hix2Hi2V6Desc, blk_scale_va) == 11u * sizeof(uint64_t), "Hix2Hi2V6Desc blk_scale_va word");
__device__ __forceinline__ void ds41_stage_rebase_desc(G_PTR(Hix2Hi2V6Desc) dst, G_CPTR(Hix2Hi2V6Desc) src, int64_t delta) {
    G_PTR(uint64_t) d = reinterpret_cast<G_PTR(uint64_t)>(dst);
    G_CPTR(uint64_t) s = reinterpret_cast<G_CPTR(uint64_t)>(src);
#pragma unroll
    for (uint32_t w = 0; w < 13u; ++w) {
        const uint64_t v = s[w];
        /* Words 0..3 = codes/tile_off/tile_cid/row_scale VAs, word 11 = blk_scale_va; 0 stays 0. */
        const bool is_va = w < 4u || w == 11u;
        d[w] = (is_va && v != 0ull) ? static_cast<uint64_t>(static_cast<int64_t>(v) + delta) : v;
    }
}

__device__ __forceinline__ void ds41_stage_copy_desc(G_PTR(uint8_t) dst, G_CPTR(uint8_t) src) {
    G_PTR(uint64_t) d = reinterpret_cast<G_PTR(uint64_t)>(dst);
    G_CPTR(uint64_t) s = reinterpret_cast<G_CPTR(uint64_t)>(src);
#pragma unroll
    for (uint32_t w = 0; w < 13u; ++w) d[w] = s[w];
}

/* Small-m grouping can list one expert in several groups (one group holds at most max_cnt
 * tokens). Stage and cache logic must act once per expert: only the first group counts. */
__device__ __forceinline__ bool ds41_first_group_of_eid(G_CPTR(Hix2MoeUniqueGroup) groups, uint32_t u, uint32_t eid) {
    for (uint32_t j = 0; j < u; ++j) {
        if (groups[j].eid == eid) return false;
    }
    return true;
}


extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_decode_stage_setup(Hix2Ds41DecodeStageArgs a) {
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_cold;
    __shared__ uint32_t s_over;
    G_PTR(uint32_t) list = reinterpret_cast<G_PTR(uint32_t)>(a.list_va);
    G_PTR(uint8_t) live = reinterpret_cast<G_PTR(uint8_t)>(a.descs_va);
    G_CPTR(uint8_t) bak = reinterpret_cast<G_CPTR(uint8_t)>(a.backup_va);
    G_CPTR(Hix2Ds41StageCold) cold = reinterpret_cast<G_CPTR(Hix2Ds41StageCold)>(a.cold_va);
    G_CPTR(Hix2MoeUniqueGroup) groups = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(a.groups_va);
    const uint32_t tid = threadIdx.x;
    const uint32_t prev_n = list[0];
    if (tid == 0) { s_count = 0u; s_cold = 0u; s_over = 0u; }
    /* Phase 1: restore last step's staged descriptors. */
    for (uint32_t i = tid; i < prev_n && i < a.n_scratch; i += blockDim.x) {
        const uint32_t eid = list[4u + i];
        if (eid >= a.n_experts) continue;
        for (uint32_t t = 0; t < 3u; ++t) {
            const uint64_t off = static_cast<uint64_t>(t) * a.one_tbl + static_cast<uint64_t>(eid) * sizeof(Hix2Hi2V6Desc);
            ds41_stage_copy_desc(live + off, bak + off);
        }
    }
    __threadfence();
    __syncthreads();
    /* Phase 2: stage this step's routed cold experts. */
    /* groups_va == 0: restore-only (used before large-m MoE paths that do not stage). */
    const uint32_t nu = a.groups_va ? *reinterpret_cast<G_CPTR(uint32_t)>(a.num_uniq_va) : 0u;
    for (uint32_t u = tid; u < nu; u += blockDim.x) {
        const uint32_t eid = groups[u].eid;
        if (eid >= a.n_experts) continue;
        if (!ds41_first_group_of_eid(groups, u, eid)) continue;
        const Hix2Ds41StageCold c = cold[eid];
        if (c.va == 0u) continue;
        atomicAdd(&s_cold, 1u);
        if (c.len > a.slot_stride) { atomicAdd(&s_over, 1u); continue; }
        const uint32_t k = atomicAdd(&s_count, 1u);
        if (k >= a.n_scratch) { atomicAdd(&s_over, 1u); continue; }
        list[4u + k] = eid;
        const uint64_t dst = a.scratch_va + static_cast<uint64_t>(k) * a.slot_stride;
        const int64_t delta = static_cast<int64_t>(dst) - static_cast<int64_t>(c.va);
        for (uint32_t t = 0; t < 3u; ++t) {
            const uint64_t off = static_cast<uint64_t>(t) * a.one_tbl + static_cast<uint64_t>(eid) * sizeof(Hix2Hi2V6Desc);
            ds41_stage_rebase_desc(reinterpret_cast<G_PTR(Hix2Hi2V6Desc)>(live + off), reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(bak + off), delta);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        list[0] = s_count < a.n_scratch ? s_count : a.n_scratch;
        list[1] += nu;
        list[2] += s_cold;
        list[3] += s_over;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_decode_stage_copy(Hix2Ds41DecodeStageArgs a) {
    G_CPTR(uint32_t) list = reinterpret_cast<G_CPTR(uint32_t)>(a.list_va);
    const uint32_t k = blockIdx.x;
    if (k >= list[0]) return;
    const uint32_t eid = list[4u + k];
    const Hix2Ds41StageCold c = reinterpret_cast<G_CPTR(Hix2Ds41StageCold)>(a.cold_va)[eid];
    G_CPTR(uint4) src = reinterpret_cast<G_CPTR(uint4)>(c.va);
    G_PTR(uint4) dst = reinterpret_cast<G_PTR(uint4)>(a.scratch_va + static_cast<uint64_t>(k) * a.slot_stride);
    const uint32_t n16 = (c.len + 15u) >> 4;
    const uint32_t stride = gridDim.y * blockDim.x;
    for (uint32_t i = blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += stride) {
        dst[i] = src[i];
    }
}

/* ---- Persistent decode expert cache (HIX2_DS41_EXPERT_CACHE) ----
 * Like hix2_ds41_decode_stage_setup, but routed cold experts are installed into this layer's
 * cache slots and stay there (descriptors keep pointing at the cache) until evicted by a
 * least-recently-used choice among slots not used in this step. Only overflow goes to the
 * scratch ring (restored next step). Same bytes, same GEMM kernels: only addresses differ. */
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_ecache_setup(Hix2Ds41ExpertCacheArgs a) {
    __shared__ uint32_t s_miss[256];
    __shared__ uint32_t s_nmiss;
    __shared__ uint32_t s_cold;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_clock;
    G_PTR(uint32_t) list = reinterpret_cast<G_PTR(uint32_t)>(a.list_va);
    G_PTR(uint8_t) live = reinterpret_cast<G_PTR(uint8_t)>(a.descs_va);
    G_CPTR(uint8_t) bak = reinterpret_cast<G_CPTR(uint8_t)>(a.backup_va);
    G_CPTR(Hix2Ds41StageCold) cold = reinterpret_cast<G_CPTR(Hix2Ds41StageCold)>(a.cold_va);
    G_CPTR(Hix2MoeUniqueGroup) groups = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(a.groups_va);
    G_PTR(uint32_t) cst = reinterpret_cast<G_PTR(uint32_t)>(a.cstate_va);
    G_PTR(uint32_t) tag = cst + 8u;
    G_PTR(uint32_t) last = cst + 8u + a.n_cache;
    G_PTR(uint32_t) cpy = reinterpret_cast<G_PTR(uint32_t)>(a.copy_va);
    const uint32_t tid = threadIdx.x;
    const uint32_t prev_n = list[0];
    if (tid == 0) { s_nmiss = 0u; s_cold = 0u; s_hits = 0u; s_clock = cst[0] + 1u; }
    /* Phase 1: restore last step's scratch-staged (overflow) descriptors. Cached ones stay. */
    for (uint32_t i = tid; i < prev_n && i < a.n_scratch; i += blockDim.x) {
        const uint32_t eid = list[4u + i];
        if (eid >= a.n_experts) continue;
        for (uint32_t t = 0; t < 3u; ++t) {
            const uint64_t off = static_cast<uint64_t>(t) * a.one_tbl + static_cast<uint64_t>(eid) * sizeof(Hix2Hi2V6Desc);
            ds41_stage_copy_desc(live + off, bak + off);
        }
    }
    __threadfence();
    __syncthreads();
    const uint32_t clock = s_clock;
    const uint32_t nu = a.groups_va ? *reinterpret_cast<G_CPTR(uint32_t)>(a.num_uniq_va) : 0u;
    /* Phase 2a: hits refresh their slot; misses are collected. */
    for (uint32_t u = tid; u < nu; u += blockDim.x) {
        const uint32_t eid = groups[u].eid;
        if (eid >= a.n_experts) continue;
        if (!ds41_first_group_of_eid(groups, u, eid)) continue;
        if (cold[eid].va == 0u) continue;
        atomicAdd(&s_cold, 1u);
        uint32_t hit = 0xffffffffu;
        for (uint32_t j = 0; j < a.n_cache; ++j) {
            if (tag[j] == eid) { hit = j; break; }
        }
        if (hit != 0xffffffffu) {
            last[hit] = clock;
            atomicAdd(&s_hits, 1u);
        } else {
            const uint32_t k = atomicAdd(&s_nmiss, 1u);
            if (k < 256u) s_miss[k] = eid;
        }
    }
    __threadfence();
    __syncthreads();
    /* Phase 2b: one thread installs misses (deterministic order is not needed for exactness:
     * every expert's bytes are identical in any slot). */
    if (tid == 0) {
        const uint32_t nm = s_nmiss < 256u ? s_nmiss : 256u;
        uint32_t over = s_nmiss - nm;
        uint32_t ncopy = 0u, nscr = 0u, inst = 0u, evict = 0u;
        for (uint32_t i = 0; i < nm; ++i) {
            const uint32_t eid = s_miss[i];
            const Hix2Ds41StageCold c = cold[eid];
            if (c.len > a.slot_stride) { ++over; continue; }
            uint32_t best = 0xffffffffu, best_last = 0xffffffffu;
            for (uint32_t j = 0; j < a.n_cache; ++j) {
                const uint32_t lj = last[j];
                if (lj != clock && lj < best_last) { best = j; best_last = lj; }
            }
            uint64_t dst;
            if (best != 0xffffffffu) {
                const uint32_t old = tag[best];
                if (old < a.n_experts) {
                    for (uint32_t t = 0; t < 3u; ++t) {
                        const uint64_t off = static_cast<uint64_t>(t) * a.one_tbl + static_cast<uint64_t>(old) * sizeof(Hix2Hi2V6Desc);
                        ds41_stage_copy_desc(live + off, bak + off);
                    }
                    ++evict;
                }
                tag[best] = eid;
                last[best] = clock;
                dst = a.cache_va + static_cast<uint64_t>(best) * a.slot_stride;
                ++inst;
            } else if (nscr < a.n_scratch) {
                list[4u + nscr] = eid;
                dst = a.scratch_va + static_cast<uint64_t>(nscr) * a.slot_stride;
                ++nscr;
            } else {
                ++over;
                continue;
            }
            const int64_t delta = static_cast<int64_t>(dst) - static_cast<int64_t>(c.va);
            for (uint32_t t = 0; t < 3u; ++t) {
                const uint64_t off = static_cast<uint64_t>(t) * a.one_tbl + static_cast<uint64_t>(eid) * sizeof(Hix2Hi2V6Desc);
                ds41_stage_rebase_desc(reinterpret_cast<G_PTR(Hix2Hi2V6Desc)>(live + off), reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(bak + off), delta);
            }
            cpy[1u + 3u * ncopy] = eid;
            cpy[2u + 3u * ncopy] = static_cast<uint32_t>(dst & 0xffffffffull);
            cpy[3u + 3u * ncopy] = static_cast<uint32_t>(dst >> 32);
            ++ncopy;
        }
        cpy[0] = ncopy;
        list[0] = nscr;
        list[1] += nu;
        list[2] += s_cold;
        list[3] += over;
        cst[0] = clock;
        cst[1] += s_hits;
        cst[2] += inst;
        cst[3] += evict;
        __threadfence();
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_ecache_copy(Hix2Ds41ExpertCacheArgs a) {
    G_CPTR(uint32_t) cpy = reinterpret_cast<G_CPTR(uint32_t)>(a.copy_va);
    const uint32_t k = blockIdx.x;
    if (k >= cpy[0]) return;
    const uint32_t eid = cpy[1u + 3u * k];
    const uint64_t dst_va = static_cast<uint64_t>(cpy[2u + 3u * k]) | (static_cast<uint64_t>(cpy[3u + 3u * k]) << 32);
    const Hix2Ds41StageCold c = reinterpret_cast<G_CPTR(Hix2Ds41StageCold)>(a.cold_va)[eid];
    G_CPTR(uint4) src = reinterpret_cast<G_CPTR(uint4)>(c.va);
    G_PTR(uint4) dst = reinterpret_cast<G_PTR(uint4)>(dst_va);
    const uint32_t n16 = (c.len + 15u) >> 4;
    const uint32_t stride = gridDim.y * blockDim.x;
    for (uint32_t i = blockIdx.y * blockDim.x + threadIdx.x; i < n16; i += stride) {
        dst[i] = src[i];
    }
}
