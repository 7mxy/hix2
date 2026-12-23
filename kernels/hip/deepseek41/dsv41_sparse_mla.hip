// HIX2-KIR: DeepSeek-V4.1 Sparse MLA (YaRN tail RoPE, SWA Window, 2:1 Compressor, Indexer Top-K, Sparse Attention)
#include "hix2_abi.h"
#include "hix2_common.h"

__device__ __forceinline__ float ds41_exp_f32(float x) {
    return (x < -88.0f) ? 0.0f : hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float ds41_wave_min_f32(float v) {
    v = fminf(v, hix2_shfl_xor_f32<16>(v));
    v = fminf(v, hix2_shfl_xor_f32<8>(v));
    v = fminf(v, hix2_shfl_xor_f32<4>(v));
    v = fminf(v, hix2_shfl_xor_f32<2>(v));
    v = fminf(v, hix2_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float ds41_rope_freq(
    uint32_t i,
    float theta,
    uint32_t orig_max_pos,
    float factor,
    float beta_fast,
    float beta_slow,
    bool compressed) {
    const float exponent = static_cast<float>(2u * i) / 64.0f;
    float freq = powf(theta, -exponent);
    if (compressed && orig_max_pos > 0u) {
        constexpr float kPi = 3.14159265358979323846f;
        const float ltheta = logf(theta);
        const float lorig = logf(static_cast<float>(orig_max_pos) / (beta_fast * 2.0f * kPi));
        const float hiorig = logf(static_cast<float>(orig_max_pos) / (beta_slow * 2.0f * kPi));
        const float low = fmaxf(floorf(64.0f * lorig / (2.0f * ltheta)), 0.0f);
        const float high = fminf(ceilf(64.0f * hiorig / (2.0f * ltheta)), 63.0f);
        const float ramp = fminf(fmaxf((static_cast<float>(i) - low) / fmaxf(high - low, 1.0e-3f), 0.0f), 1.0f);
        const float smooth = 1.0f - ramp;
        freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
    }
    return freq;
}

extern "C" __global__ __launch_bounds__(32)
void hix2_ds41_rope_partial(Hix2Ds41RopeArgs a) {
    const uint32_t head = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (head >= a.n_heads || m >= a.m_tokens || i >= (a.rope_dim >> 1)) return;

    const uint32_t pos = a.start_pos + m * a.pos_stride;
    const float freq = ds41_rope_freq(
        i, a.theta, a.orig_max_pos, a.factor, a.beta_fast, a.beta_slow, a.compressed != 0u);
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f;
    float c = 0.0f;
    sincosf(angle, &s, &c);
    if (a.inverse != 0u) s = -s;

    G_PTR(uint16_t) row = reinterpret_cast<G_PTR(uint16_t)>(a.x_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    const uint32_t at = a.head_dim - a.rope_dim + 2u * i;
    const float x0 = hix2_h_bits2f(row[at]);
    const float x1 = hix2_h_bits2f(row[at + 1u]);
    row[at] = hix2_f2h_bits(x0 * c - x1 * s);
    row[at + 1u] = hix2_f2h_bits(x0 * s + x1 * c);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_window_store(Hix2Ds41KvWindowStoreArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    if (a.m_tokens > a.window_cap && m < (a.m_tokens - a.window_cap)) return;
    const uint32_t slot = (a.start_pos + m) % a.window_cap;
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_va) + static_cast<uint64_t>(m) * a.hidden;
    G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.window_va) + static_cast<uint64_t>(slot) * a.hidden;
    dst[d] = src[d];
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_compress_pool(Hix2Ds41CompressPoolArgs a) {
    const uint32_t p = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (p >= a.n_pairs || d >= a.hidden) return;
    const uint64_t idx0 = (static_cast<uint64_t>(p) * 2u + 0u) * a.hidden + d;
    const uint64_t idx1 = (static_cast<uint64_t>(p) * 2u + 1u) * a.hidden + d;
    G_CPTR(uint16_t) kv = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_pairs_va);
    G_CPTR(uint16_t) gt = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_pairs_va);
    const float g0 = hix2_h_bits2f(gt[idx0]);
    const float g1 = hix2_h_bits2f(gt[idx1]);
    const float hi = fmaxf(g0, g1);
    const float p0 = ds41_exp_f32(g0 - hi);
    const float p1 = ds41_exp_f32(g1 - hi);
    const float inv_d = 1.0f / (p0 + p1);
    const float v = (hix2_h_bits2f(kv[idx0]) * p0 + hix2_h_bits2f(kv[idx1]) * p1) * inv_d;
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(p) * a.hidden + d] = hix2_f2h_bits(v);
}

extern "C" __global__ __launch_bounds__(32)
void hix2_ds41_indexer_score(Hix2Ds41IndexerScoreArgs a) {
    const uint32_t row = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (m >= a.m_tokens || row >= a.max_kv_stride) return;

    const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.kv_len;
    if (row >= causal_len) {
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] = -__builtin_huge_valf();
        }
        return;
    }
    if (a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
        if (reinterpret_cast<G_CPTR(uint8_t)>(a.cand_mask_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] == 0u) {
            if (lane == 0u) {
                reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] = -__builtin_huge_valf();
            }
            return;
        }
    }

    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.k_idx_va) + static_cast<uint64_t>(row) * a.head_dim;
    const uint32_t c0 = lane * 4u;
    uint2 k_pk = make_uint2(0u, 0u);
    if (c0 + 3u < a.head_dim) {
        k_pk = *reinterpret_cast<G_CPTR(uint2)>(k_ptr + c0);
    }

    G_CPTR(uint16_t) q_tok = reinterpret_cast<G_CPTR(uint16_t)>(a.q_idx_va) +
        static_cast<uint64_t>(m) * a.n_heads * a.head_dim;
    G_CPTR(uint16_t) w_tok = reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va) +
        static_cast<uint64_t>(m) * a.n_heads;

    float score = 0.0f;
    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        G_CPTR(uint16_t) q_hd = q_tok + static_cast<uint64_t>(h) * a.head_dim;
        float dot = 0.0f;
        if (c0 + 3u < a.head_dim) {
            const uint2 q_pk = *reinterpret_cast<G_CPTR(uint2)>(q_hd + c0);
            dot = hix2_dot2_u32(k_pk.x, q_pk.x, dot);
            dot = hix2_dot2_u32(k_pk.y, q_pk.y, dot);
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            const float w = hix2_h_bits2f(w_tok[h]) * a.weight_scale;
            score += fmaxf(dot, 0.0f) * w;
        }
    }
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] = score;
    }
}

template <bool UseTg>
__device__ __forceinline__ float ds41_indexer_score_b8_eval(
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t lane,
    uint32_t c0,
    float weight_scale,
    uint2 k_pk,
    G_CPTR(uint16_t) q_tok,
    G_CPTR(uint16_t) w_tok,
    const uint2* s_q_flat,
    const float* s_w) {
    float score = 0.0f;
    for (uint32_t h = 0u; h < n_heads; ++h) {
        float dot = 0.0f;
        if (c0 + 3u < head_dim) {
            uint2 q_pk;
            if constexpr (UseTg) {
                q_pk = s_q_flat[h * 32u + lane];
            } else {
                q_pk = *reinterpret_cast<G_CPTR(uint2)>(q_tok + static_cast<uint64_t>(h) * head_dim + c0);
            }
            dot = hix2_dot2_u32(k_pk.x, q_pk.x, dot);
            dot = hix2_dot2_u32(k_pk.y, q_pk.y, dot);
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            float w;
            if constexpr (UseTg) {
                w = s_w[h];
            } else {
                w = hix2_h_bits2f(w_tok[h]) * weight_scale;
            }
            score += fmaxf(dot, 0.0f) * w;
        }
    }
    return score;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_score_b8(Hix2Ds41IndexerScoreArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= a.m_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;

    __shared__ uint2 s_q[32][32];
    __shared__ float s_w[32];
    G_CPTR(uint16_t) q_tok = reinterpret_cast<G_CPTR(uint16_t)>(a.q_idx_va) +
        static_cast<uint64_t>(m) * a.n_heads * a.head_dim;
    G_CPTR(uint16_t) w_tok = reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va) +
        static_cast<uint64_t>(m) * a.n_heads;

    if (tid < a.n_heads && tid < 32u) {
        s_w[tid] = hix2_h_bits2f(w_tok[tid]) * a.weight_scale;
    }
    const uint32_t q_u2_stride = a.head_dim >> 2;
    const uint32_t q_u2_tot = a.n_heads * q_u2_stride;
    const bool use_tg = (q_u2_stride == 32u && a.n_heads <= 32u);
    if (use_tg) {
        for (uint32_t qi = tid; qi < q_u2_tot; qi += 256u) {
            const uint32_t h = qi >> 5;
            const uint32_t l = qi & 31u;
            s_q[h][l] = *reinterpret_cast<G_CPTR(uint2)>(q_tok + static_cast<uint64_t>(h) * a.head_dim + l * 4u);
        }
    }
    __syncthreads();

    if (row >= a.max_kv_stride) return;
    const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.kv_len;
    if (row >= causal_len) {
        if (lane == 0u) {
            reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] = -__builtin_huge_valf();
        }
        return;
    }
    if (a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
        if (reinterpret_cast<G_CPTR(uint8_t)>(a.cand_mask_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] == 0u) {
            if (lane == 0u) {
                reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] = -__builtin_huge_valf();
            }
            return;
        }
    }

    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.k_idx_va) + static_cast<uint64_t>(row) * a.head_dim;
    const uint32_t c0 = lane * 4u;
    uint2 k_pk = make_uint2(0u, 0u);
    if (c0 + 3u < a.head_dim) {
        k_pk = *reinterpret_cast<G_CPTR(uint2)>(k_ptr + c0);
    }

    const float score = use_tg
        ? ds41_indexer_score_b8_eval<true>(a.n_heads, a.head_dim, lane, c0, a.weight_scale, k_pk, q_tok, w_tok, &s_q[0][0], &s_w[0])
        : ds41_indexer_score_b8_eval<false>(a.n_heads, a.head_dim, lane, c0, a.weight_scale, k_pk, q_tok, w_tok, nullptr, nullptr);
    if (lane == 0u) {
        reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + row] = score;
    }
}

// Prefill batched Wave32 Indexer Score: 32 tokens x 8 KV rows per 256-thread WG (32x less k_idx traffic, ~16 KB LDS, 0 spills).
// Grid: (ceil(max_kv_stride / 8), ceil(m_tokens / 32), 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_score_bm32(Hix2Ds41IndexerScoreArgs a) {
    const uint32_t m0 = blockIdx.y * 32u;
    if (m0 >= a.m_tokens) return;
    const uint32_t m_rem = a.m_tokens - m0;
    const uint32_t m_count = (m_rem < 32u) ? m_rem : 32u;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;

    __shared__ uint32_t s_any;
    if (tid == 0u) s_any = 0u;
    __syncthreads();

    bool valid = false;
    if (row < a.max_kv_stride && lane < m_count) {
        const uint32_t abs_m = m0 + lane;
        const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + abs_m + 1u) / a.ratio) : a.kv_len;
        valid = (row < causal_len);
        if (valid && a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
            valid = (reinterpret_cast<G_CPTR(uint8_t)>(a.cand_mask_va)[static_cast<uint64_t>(abs_m) * a.max_kv_stride + row] != 0u);
        }
        if (!valid) {
            reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(abs_m) * a.max_kv_stride + row] = -__builtin_huge_valf();
        }
    }
    const uint32_t wave_m_mask = hix2_readfirst_u32(__ballot(valid ? 1 : 0));
    if (lane == 0u && wave_m_mask != 0u) {
        atomicOr(&s_any, 1u);
    }
    __syncthreads();
    if (s_any == 0u) return;

    const uint32_t c0 = lane * 4u;
    uint2 k_pk = make_uint2(0u, 0u);
    if (wave_m_mask != 0u && c0 + 3u < a.head_dim) {
        G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.k_idx_va) + static_cast<uint64_t>(row) * a.head_dim;
        k_pk = *reinterpret_cast<G_CPTR(uint2)>(k_ptr + c0);
    }

    __shared__ uint2 s_q[2][32][32];
    __shared__ float s_w[2][32];

    float acc_lane = 0.0f;
    for (uint32_t h0 = 0u; h0 < a.n_heads; h0 += 2u) {
        const uint32_t hc = ((a.n_heads - h0) < 2u) ? (a.n_heads - h0) : 2u;
        const uint32_t tot_pairs = m_count * hc;
        for (uint32_t pi = wave; pi < tot_pairs; pi += 8u) {
            const uint32_t mt = (hc == 2u) ? (pi >> 1) : pi;
            const uint32_t h_in = (hc == 2u) ? (pi & 1u) : 0u;
            uint2 v = make_uint2(0u, 0u);
            if (c0 + 3u < a.head_dim) {
                G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.q_idx_va) +
                    (static_cast<uint64_t>(m0 + mt) * a.n_heads + (h0 + h_in)) * a.head_dim;
                v = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + c0);
            }
            s_q[h_in][mt][lane] = v;
        }
        if (wave < hc && lane < m_count) {
            G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va) +
                static_cast<uint64_t>(m0 + lane) * a.n_heads + (h0 + wave);
            s_w[wave][lane] = hix2_h_bits2f(*w_ptr) * a.weight_scale;
        }
        __syncthreads();

        if (wave_m_mask != 0u) {
            for (uint32_t h_in = 0u; h_in < hc; ++h_in) {
                const float w_my = (lane < m_count) ? s_w[h_in][lane] : 0.0f;
                for (uint32_t mt = 0u; mt < m_count; mt += 4u) {
                    const uint32_t sub = (wave_m_mask >> mt) & 0xFu;
                    if (sub == 0u) continue;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    if (c0 + 3u < a.head_dim) {
                        if ((sub & 1u) != 0u) {
                            const uint2 q0 = s_q[h_in][mt + 0u][lane];
                            d0 = hix2_dot2_u32(k_pk.x, q0.x, d0);
                            d0 = hix2_dot2_u32(k_pk.y, q0.y, d0);
                        }
                        if ((sub & 2u) != 0u) {
                            const uint2 q1 = s_q[h_in][mt + 1u][lane];
                            d1 = hix2_dot2_u32(k_pk.x, q1.x, d1);
                            d1 = hix2_dot2_u32(k_pk.y, q1.y, d1);
                        }
                        if ((sub & 4u) != 0u) {
                            const uint2 q2 = s_q[h_in][mt + 2u][lane];
                            d2 = hix2_dot2_u32(k_pk.x, q2.x, d2);
                            d2 = hix2_dot2_u32(k_pk.y, q2.y, d2);
                        }
                        if ((sub & 8u) != 0u) {
                            const uint2 q3 = s_q[h_in][mt + 3u][lane];
                            d3 = hix2_dot2_u32(k_pk.x, q3.x, d3);
                            d3 = hix2_dot2_u32(k_pk.y, q3.y, d3);
                        }
                    }
                    hix2_wave_sum4_f32(d0, d1, d2, d3);
                    if ((lane & ~3u) == mt) {
                        const uint32_t j = lane & 3u;
                        if (((sub >> j) & 1u) != 0u) {
                            const float sel_d = (j == 0u) ? d0 : ((j == 1u) ? d1 : ((j == 2u) ? d2 : d3));
                            acc_lane += fmaxf(sel_d, 0.0f) * w_my;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < a.max_kv_stride && lane < m_count && ((wave_m_mask >> lane) & 1u) != 0u) {
        reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m0 + lane) * a.max_kv_stride + row] = acc_lane;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_topk(Hix2Ds41IndexerTopkArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    G_CPTR(float) sc = reinterpret_cast<G_CPTR(float)>(a.scores_va) + static_cast<uint64_t>(m) * a.score_stride;
    G_PTR(int32_t) out_idx = reinterpret_cast<G_PTR(int32_t)>(a.out_indices_va) + static_cast<uint64_t>(m) * a.topk;

    const uint32_t count = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.fixed_kv_len;
    const uint32_t k_sel = (count < a.topk) ? count : a.topk;

    __shared__ float s_red[8];
    __shared__ uint32_t s_cnt[8];
    __shared__ uint32_t s_lo_u;
    __shared__ uint32_t s_hi_u;
    __shared__ uint32_t s_emit;

    const auto f32_to_ordered_u32 = [](float v) -> uint32_t {
        if (v == 0.0f) v = 0.0f;
        const uint32_t u = __float_as_uint(v);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    const auto ordered_u32_to_f32 = [](uint32_t o) -> float {
        const uint32_t u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
        return __uint_as_float(u);
    };

    if (a.candidate_blocks > 0u && a.out_cand_va != 0ull && count > 0u) {
        G_PTR(uint8_t) cand = reinterpret_cast<G_PTR(uint8_t)>(a.out_cand_va) + static_cast<uint64_t>(m) * a.score_stride;
        const uint32_t nblocks = (count + a.block_size - 1u) / a.block_size;
        for (uint32_t i = tid; i < count; i += 256u) cand[i] = 0u;
        __syncthreads();
        const uint32_t target_b = (nblocks < a.candidate_blocks) ? nblocks : a.candidate_blocks;
        if (nblocks <= target_b) {
            for (uint32_t i = tid; i < count; i += 256u) cand[i] = 1u;
        } else {
            const uint32_t last_b = nblocks - 1u;
            const uint32_t last_r0 = last_b * a.block_size;
            for (uint32_t r = last_r0 + tid; r < count; r += 256u) cand[r] = 1u;
            const uint32_t rem_target = (target_b > 0u) ? (target_b - 1u) : 0u;

            float b_lo = __builtin_huge_valf();
            float b_hi = -__builtin_huge_valf();
            for (uint32_t b = tid; b < last_b; b += 256u) {
                float mx = -__builtin_huge_valf();
                const uint32_t r1 = ((b + 1u) * a.block_size < count) ? ((b + 1u) * a.block_size) : count;
                for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmaxf(mx, sc[r]);
                if (isfinite(mx)) {
                    b_lo = fminf(b_lo, mx);
                    b_hi = fmaxf(b_hi, mx);
                }
            }
            b_lo = ds41_wave_min_f32(b_lo);
            b_hi = hix2_wave_max_f32(b_hi);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = b_lo;
            __syncthreads();
            if (tid == 0u) {
                float mn = __builtin_huge_valf();
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) mn = fminf(mn, s_red[w]);
                s_lo_u = f32_to_ordered_u32(mn);
            }
            __syncthreads();
            if ((tid & 31u) == 0u) s_red[tid >> 5] = b_hi;
            __syncthreads();
            if (tid == 0u) {
                float mx = -__builtin_huge_valf();
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) mx = fmaxf(mx, s_red[w]);
                s_hi_u = f32_to_ordered_u32(mx);
            }
            __syncthreads();

            for (int it = 0; it < 32; ++it) {
                const uint32_t lo_u = s_lo_u;
                const uint32_t hi_u = s_hi_u;
                if (lo_u >= hi_u) break;
                const uint32_t mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1);
                const float mid = ordered_u32_to_f32(mid_u);
                uint32_t cnt = 0u;
                for (uint32_t b = tid; b < last_b; b += 256u) {
                    float mx = -__builtin_huge_valf();
                    const uint32_t r1 = ((b + 1u) * a.block_size < count) ? ((b + 1u) * a.block_size) : count;
                    for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmaxf(mx, sc[r]);
                    if (mx >= mid) ++cnt;
                }
                cnt = static_cast<uint32_t>(hix2_wave_sum_f32(static_cast<float>(cnt)));
                if ((tid & 31u) == 0u) s_cnt[tid >> 5] = cnt;
                __syncthreads();
                if (tid == 0u) {
                    uint32_t tot = 0u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
                    if (tot >= rem_target) s_lo_u = mid_u; else s_hi_u = mid_u - 1u;
                }
                __syncthreads();
            }
            if (tid == 0u) s_emit = 0u;
            __syncthreads();
            const float thresh = ordered_u32_to_f32(s_lo_u);
            for (uint32_t b = tid; b < last_b; b += 256u) {
                float mx = -__builtin_huge_valf();
                const uint32_t r1 = ((b + 1u) * a.block_size < count) ? ((b + 1u) * a.block_size) : count;
                for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmaxf(mx, sc[r]);
                if (mx > thresh) {
                    const uint32_t old = atomicAdd(&s_emit, 1u);
                    if (old < rem_target) {
                        for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                    }
                }
            }
            __syncthreads();
            if (tid == 0u && s_emit < rem_target) {
                for (uint32_t b = 0u; b < last_b && s_emit < rem_target; ++b) {
                    float mx = -__builtin_huge_valf();
                    const uint32_t r1 = ((b + 1u) * a.block_size < count) ? ((b + 1u) * a.block_size) : count;
                    for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmaxf(mx, sc[r]);
                    if (mx == thresh) {
                        for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                        ++s_emit;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t i = tid; i < a.topk; i += 256u) {
        out_idx[i] = (i < k_sel) ? static_cast<int32_t>(i) : -1;
    }
    if (k_sel == 0u || count <= a.topk) return;

    float v_lo = __builtin_huge_valf();
    float v_hi = -__builtin_huge_valf();
    for (uint32_t r = tid; r < count; r += 256u) {
        const float v = sc[r];
        if (isfinite(v)) {
            v_lo = fminf(v_lo, v);
            v_hi = fmaxf(v_hi, v);
        }
    }
    v_lo = ds41_wave_min_f32(v_lo);
    v_hi = hix2_wave_max_f32(v_hi);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v_lo;
    __syncthreads();
    if (tid == 0u) {
        float mn = __builtin_huge_valf();
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) mn = fminf(mn, s_red[w]);
        s_lo_u = f32_to_ordered_u32(mn);
    }
    __syncthreads();
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v_hi;
    __syncthreads();
    if (tid == 0u) {
        float mx = -__builtin_huge_valf();
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) mx = fmaxf(mx, s_red[w]);
        s_hi_u = f32_to_ordered_u32(mx);
    }
    __syncthreads();

    for (int it = 0; it < 32; ++it) {
        const uint32_t lo_u = s_lo_u;
        const uint32_t hi_u = s_hi_u;
        if (lo_u >= hi_u) break;
        const uint32_t mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1);
        const float mid = ordered_u32_to_f32(mid_u);
        uint32_t cnt = 0u;
        for (uint32_t r = tid; r < count; r += 256u) {
            if (sc[r] >= mid) ++cnt;
        }
        cnt = static_cast<uint32_t>(hix2_wave_sum_f32(static_cast<float>(cnt)));
        if ((tid & 31u) == 0u) s_cnt[tid >> 5] = cnt;
        __syncthreads();
        if (tid == 0u) {
            uint32_t tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
            if (tot >= k_sel) s_lo_u = mid_u; else s_hi_u = mid_u - 1u;
        }
        __syncthreads();
    }

    if (tid == 0u) s_emit = 0u;
    __syncthreads();
    const float thresh = ordered_u32_to_f32(s_lo_u);
    for (uint32_t r = tid; r < count; r += 256u) {
        if (sc[r] > thresh) {
            const uint32_t slot = atomicAdd(&s_emit, 1u);
            if (slot < k_sel) out_idx[slot] = static_cast<int32_t>(r);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t r = 0u; r < count && s_emit < k_sel; ++r) {
            if (sc[r] >= thresh && sc[r] <= thresh) {
                out_idx[s_emit++] = static_cast<int32_t>(r);
            }
        }
        for (uint32_t r = 0u; r < count && s_emit < k_sel; ++r) {
            if (!isfinite(sc[r])) out_idx[s_emit++] = static_cast<int32_t>(r);
        }
        for (uint32_t gap = k_sel >> 1; gap > 0u; gap >>= 1) {
            for (uint32_t i = gap; i < k_sel; ++i) {
                const int32_t key = out_idx[i];
                uint32_t j = i;
                while (j >= gap && out_idx[j - gap] > key) {
                    out_idx[j] = out_idx[j - gap];
                    j -= gap;
                }
                out_idx[j] = key;
            }
        }
    }
}

// 4-wave Wave32 Sparse MLA Attention: packed uint2 + V_DOT2 dot product keeps VGPRs low (~56 VGPRs, 0 spills).
// Grid: (n_heads, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_sparse_mla(Hix2Ds41SparseMlaArgs a) {
    const uint32_t head = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (head >= a.n_heads || m >= a.m_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    uint2 qp[4];
    float acc[16];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f;
        acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f;
        acc[b * 4 + 3] = 0.0f;
        qp[b] = make_uint2(0u, 0u);
        if (d + 3u < a.head_dim) {
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
    G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
    G_CPTR(uint16_t) main_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.main_kv_va);
    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    for (uint32_t k_idx = wave; k_idx < total_keys; k_idx += 4u) {
        G_CPTR(uint16_t) key_row = nullptr;
        if (k_idx < swa_count) {
            const uint32_t kpos = swa_first + k_idx;
            if (a.prefill_kv_len > 0u && kpos >= a.start_pos) {
                key_row = rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * a.head_dim;
            } else {
                key_row = win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * a.head_dim;
            }
        } else {
            const int32_t crow = sel_ptr[k_idx - swa_count];
            if (crow >= 0 && main_ptr != nullptr) {
                key_row = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * a.head_dim;
            }
        }
        if (key_row == nullptr) continue;

        uint2 kp[4];
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
            kp[b] = make_uint2(0u, 0u);
            if (d + 3u < a.head_dim) {
                kp[b] = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
            }
            dot = hix2_dot2_u32(qp[b].x, kp[b].x, dot);
            dot = hix2_dot2_u32(qp[b].y, kp[b].y, dot);
        }
        const float score = hix2_wave_sum_f32(dot) * a.scale;
        const float next_high = fmaxf(high, score);
        const float corr = ds41_exp_f32(high - next_high);
        const float p = ds41_exp_f32(score - next_high);
        denom = denom * corr + p;
        high = next_high;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float k0, k1, k2, k3;
            hix2_unpack_h2_word(kp[b].x, k0, k1);
            hix2_unpack_h2_word(kp[b].y, k2, k3);
            acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0] * corr);
            acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1] * corr);
            acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2] * corr);
            acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3] * corr);
        }
    }

    __shared__ float s_high[4];
    __shared__ float s_denom[4];
    __shared__ float s_acc[4][512];
    if (lane == 0u) {
        s_high[wave] = high;
        s_denom[wave] = denom;
    }
    __syncthreads();

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(fmaxf(s_high[0], s_high[1]), fmaxf(fmaxf(s_high[2], s_high[3]), sink_val));
    const float corr_w = (denom > 0.0f) ? ds41_exp_f32(high - max_high) : 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        if (d + 3u < a.head_dim) {
            s_acc[wave][d + 0u] = acc[b * 4 + 0] * corr_w;
            s_acc[wave][d + 1u] = acc[b * 4 + 1] * corr_w;
            s_acc[wave][d + 2u] = acc[b * 4 + 2] * corr_w;
            s_acc[wave][d + 3u] = acc[b * 4 + 3] * corr_w;
        }
    }
    __syncthreads();

    float tot_denom = ds41_exp_f32(sink_val - max_high);
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_denom[w] > 0.0f) tot_denom += s_denom[w] * ds41_exp_f32(s_high[w] - max_high);
    }
    const float inv_denom = 1.0f / tot_denom;
    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    const uint32_t d0 = tid * 4u;
    if (d0 + 3u < a.head_dim) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float sum_v = (s_acc[0][d0 + j] + s_acc[1][d0 + j]) + (s_acc[2][d0 + j] + s_acc[3][d0 + j]);
            out_row[d0 + j] = hix2_f2h_bits(sum_v * inv_denom);
        }
    }
}

// 8-head MQA Wave32 Sparse MLA Attention: 8 waves cooperatively stage 8 keys in 8 KB LDS (8x fewer KV HBM reads, 0 spills).
// Grid: (ceil(n_heads / 8), m_tokens, 1), Block: (256, 1, 1), requires head_dim <= 512.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_mqa8(Hix2Ds41SparseMlaArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= a.m_tokens) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t head = blockIdx.x * 8u + wave;

    uint2 qp[4];
    float acc[16];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f;
        acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f;
        acc[b * 4 + 3] = 0.0f;
        qp[b] = make_uint2(0u, 0u);
        if (head < a.n_heads && d + 3u < a.head_dim) {
            G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
                (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
    G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
    G_CPTR(uint16_t) main_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.main_kv_va);
    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    __shared__ uint2 s_k[8][128];
    __shared__ uint8_t s_valid[8];

    for (uint32_t k_base = 0u; k_base < total_keys; k_base += 8u) {
        const uint32_t k_idx = k_base + wave;
        G_CPTR(uint16_t) key_row = nullptr;
        if (k_idx < total_keys) {
            if (k_idx < swa_count) {
                const uint32_t kpos = swa_first + k_idx;
                if (a.prefill_kv_len > 0u && kpos >= a.start_pos) {
                    key_row = rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * a.head_dim;
                } else {
                    key_row = win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * a.head_dim;
                }
            } else {
                const int32_t crow = sel_ptr[k_idx - swa_count];
                if (crow >= 0 && main_ptr != nullptr) {
                    key_row = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * a.head_dim;
                }
            }
        }
        if (lane == 0u) {
            s_valid[wave] = (key_row != nullptr) ? 1u : 0u;
        }
        if (key_row != nullptr) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                uint2 kv_load = make_uint2(0u, 0u);
                if (d + 3u < a.head_dim) {
                    kv_load = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
                }
                s_k[wave][static_cast<uint32_t>(b) * 32u + lane] = kv_load;
            }
        }
        __syncthreads();

        if (head < a.n_heads) {
            const uint32_t rem = total_keys - k_base;
            const uint32_t n_kt = (rem < 8u) ? rem : 8u;
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                if (s_valid[kt] == 0u) continue;
                float dot = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint2 kv = s_k[kt][static_cast<uint32_t>(b) * 32u + lane];
                    dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                }
                const float score = hix2_wave_sum_f32(dot) * a.scale;
                const float next_high = fmaxf(high, score);
                const float corr = ds41_exp_f32(high - next_high);
                const float p = ds41_exp_f32(score - next_high);
                denom = denom * corr + p;
                high = next_high;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint2 kv = s_k[kt][static_cast<uint32_t>(b) * 32u + lane];
                    float k0, k1, k2, k3;
                    hix2_unpack_h2_word(kv.x, k0, k1);
                    hix2_unpack_h2_word(kv.y, k2, k3);
                    acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0] * corr);
                    acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1] * corr);
                    acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2] * corr);
                    acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3] * corr);
                }
            }
        }
        __syncthreads();
    }

    if (head < a.n_heads) {
        const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
        const float max_high = fmaxf(high, sink_val);
        const float corr_w = (denom > 0.0f) ? ds41_exp_f32(high - max_high) : 0.0f;
        const float tot_denom = ds41_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
        const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

        G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
            (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
            if (d + 3u < a.head_dim) {
                uint2 out_u2;
                out_u2.x = static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 0] * scale_out)) |
                           (static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 1] * scale_out)) << 16);
                out_u2.y = static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 2] * scale_out)) |
                           (static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 3] * scale_out)) << 16);
                *reinterpret_cast<G_PTR(uint2)>(out_row + d) = out_u2;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_copy_rows(Hix2Ds41CopyRowsArgs a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.n_elems) return;
    reinterpret_cast<G_PTR(uint16_t)>(a.dst_va)[i] = reinterpret_cast<G_CPTR(uint16_t)>(a.src_va)[i];
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_strided_copy_2d(Hix2Ds41StridedCopy2dArgs a) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = a.m_tokens * a.width;
    if (idx >= total) return;
    const uint32_t m = idx / a.width;
    const uint32_t c = idx % a.width;
    reinterpret_cast<G_PTR(uint16_t)>(a.dst_va)[static_cast<uint64_t>(m) * a.dst_stride + c] =
        reinterpret_cast<G_CPTR(uint16_t)>(a.src_va)[static_cast<uint64_t>(m) * a.src_stride + c];
}
