// HIX2-KIR: DeepSeek-V4.1 Sparse MLA (YaRN tail RoPE, SWA Window, 2:1 Compressor, Indexer Top-K, Sparse Attention)
#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"

namespace {
constexpr uint32_t kDs41WaveSize = static_cast<uint32_t>(hix2_kir::kTargetArch.wave_size);
constexpr uint32_t kDs41Block256 = 256u;
constexpr uint32_t kDs41Waves256 = kDs41Block256 / kDs41WaveSize;

// Top-K radix histogram & warp-bitonic sort budget: 1/4 of CU LDS (>= 4 WGs/CU on RDNA).
constexpr uint32_t kDs41TopkLdsBudget = static_cast<uint32_t>(hix2_kir::kTargetArch.lds_per_cu_bytes) / 4u;
constexpr uint32_t kDs41TopkRadixBits = 12u;
constexpr uint32_t kDs41TopkHistBins = 1u << kDs41TopkRadixBits;
static_assert(kDs41TopkHistBins * sizeof(uint32_t) <= kDs41TopkLdsBudget, "radix hist exceeds LDS budget");
static_assert((kDs41TopkHistBins % kDs41Block256) == 0u, "radix hist must divide blockDim");
constexpr uint32_t kDs41TopkShift1 = 32u - kDs41TopkRadixBits;
constexpr uint32_t kDs41TopkShift2 = 32u - 2u * kDs41TopkRadixBits;
constexpr uint32_t kDs41TopkBinMask = kDs41TopkHistBins - 1u;
constexpr uint32_t kDs41TopkPerThread = kDs41TopkHistBins / kDs41Block256;
constexpr uint32_t kDs41TopkLsbBins = 1u << kDs41TopkShift2;
constexpr uint32_t kDs41TopkLsbMask = kDs41TopkLsbBins - 1u;
constexpr uint32_t kDs41TopkLsbPerThread = kDs41TopkLsbBins / kDs41Block256;
constexpr uint32_t kDs41TopkLdsSortCap = kDs41TopkLdsBudget / sizeof(int32_t);

// Indexer BM64xBN128 INT8 sdot4 tile geometry (budgeted to <= 1/2 CU LDS for >= 2 WGs/CU).
constexpr uint32_t kDs41IdxBM = 64u;
constexpr uint32_t kDs41IdxBN = 128u;
constexpr uint32_t kDs41IdxK = 128u;
constexpr uint32_t kDs41IdxK4 = kDs41IdxK / 4u;
constexpr uint32_t kDs41IdxK16 = kDs41IdxK / 16u;
constexpr uint32_t kDs41IdxWarpM = 2u;
constexpr uint32_t kDs41IdxWarpN = 4u;
constexpr uint32_t kDs41IdxRegM = 4u;
constexpr uint32_t kDs41IdxRegN = 8u;
static_assert(kDs41IdxWarpM * kDs41IdxWarpN == kDs41Waves256, "indexer warp grid");
static_assert(kDs41IdxK * (kDs41IdxBN + kDs41IdxBM) <= static_cast<uint32_t>(hix2_kir::kTargetArch.lds_per_cu_bytes) / 2u, "indexer matrix LDS");

// Sparse MLA MQA wave-tiled limits (bounded by ABI head_dim <= 512).
constexpr uint32_t kDs41MlaMaxHeadDim = 512u;
constexpr uint32_t kDs41MlaWordsPerLaneBlock = kDs41WaveSize * 4u;
constexpr uint32_t kDs41MlaBlocks = kDs41MlaMaxHeadDim / kDs41MlaWordsPerLaneBlock;
constexpr uint32_t kDs41MlaI8GroupSize = 32u;
constexpr uint32_t kDs41MlaI8MaxGroups = kDs41MlaMaxHeadDim / kDs41MlaI8GroupSize;
constexpr uint32_t kDs41MlaMaxSplitKLds = 128u;
} // namespace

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

// Monotonic uint32 ordinal for finite floats; non-finite (-inf, +inf, NaN) map to 0.
__device__ __forceinline__ uint32_t ds41_score_ord(float v) {
    if (!isfinite(v)) return 0u;
    if (v == 0.0f) return 0x80000000u;
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ float ds41_block_max(
    G_CPTR(float) sc,
    uint32_t b,
    uint32_t block_size,
    uint32_t count) {
    const uint32_t r0 = b * block_size;
    if (block_size == 8u && r0 + 8u <= count && ((reinterpret_cast<uint64_t>(sc) & 15ull) == 0ull)) {
        const float4 v0 = *reinterpret_cast<G_CPTR(float4)>(sc + r0);
        const float4 v1 = *reinterpret_cast<G_CPTR(float4)>(sc + r0 + 4u);
        const float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        const float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        return fmaxf(m0, m1);
    }
    float mx = -__builtin_huge_valf();
    const uint32_t r1 = (r0 + block_size < count) ? (r0 + block_size) : count;
    for (uint32_t r = r0; r < r1; ++r) mx = fmaxf(mx, sc[r]);
    return mx;
}

__device__ __forceinline__ uint32_t ds41_wave_sum_u32(uint32_t v) {
    v += hix2_shfl_xor_u32<16>(v);
    v += hix2_shfl_xor_u32<8>(v);
    v += hix2_shfl_xor_u32<4>(v);
    v += hix2_shfl_xor_u32<2>(v);
    v += hix2_shfl_xor_u32<1>(v);
    return v;
}

__device__ __forceinline__ uint32_t ds41_wave_inc_scan_u32(uint32_t v, uint32_t lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = static_cast<uint32_t>(__shfl_up(static_cast<int>(v), off, HIX2_WAVE_SIZE));
        if (lane >= static_cast<uint32_t>(off)) v += up;
    }
    return v;
}

template <uint32_t PER>
__device__ __forceinline__ void ds41_pick_radix_bucket_desc(
    uint32_t* s_hist,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    uint32_t* s_cnt,
    uint32_t& s_wh,
    uint32_t& s_rem_w,
    uint32_t& s_win,
    uint32_t& s_krem,
    uint32_t& s_early) {
    uint32_t my_sum = 0u;
    const uint32_t base_t = tid * PER;
    #pragma unroll
    for (uint32_t j = 0u; j < PER; ++j) {
        my_sum += s_hist[base_t + j];
    }
    const uint32_t wsum = ds41_wave_sum_u32(my_sum);
    if (lane == 0u) s_cnt[wave] = wsum;
    __syncthreads();
    if (tid == 0u) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
        if (tot < s_krem) {
            s_early = 1u;
            s_win = 0u;
        } else {
            s_early = 0u;
            uint32_t acc = 0u;
            for (int w = 7; w >= 0; --w) {
                const uint32_t c = s_cnt[w];
                if (acc + c >= s_krem) {
                    s_wh = static_cast<uint32_t>(w);
                    s_rem_w = s_krem - acc;
                    break;
                }
                acc += c;
            }
        }
    }
    __syncthreads();
    if (s_early == 0u && wave == s_wh) {
        const uint32_t rev_sum = static_cast<uint32_t>(__shfl(static_cast<int>(my_sum), static_cast<int>(31u - lane), HIX2_WAVE_SIZE));
        const uint32_t rev_inc = ds41_wave_inc_scan_u32(rev_sum, lane);
        const uint32_t rev_prev = rev_inc - rev_sum;
        if (rev_prev < s_rem_w && rev_inc >= s_rem_w) {
            const uint32_t real_lane = 31u - lane;
            const uint32_t base_b = (s_wh * 32u + real_lane) * PER;
            uint32_t l_acc = rev_prev;
            for (int j = static_cast<int>(PER) - 1; j >= 0; --j) {
                const uint32_t c = s_hist[base_b + static_cast<uint32_t>(j)];
                if (l_acc + c >= s_rem_w) {
                    s_win = base_b + static_cast<uint32_t>(j);
                    s_krem = s_rem_w - l_acc;
                    break;
                }
                l_acc += c;
            }
        }
    }
    __syncthreads();
}

template <uint32_t PER>
__device__ __forceinline__ void ds41_pick_bucket_asc(
    uint32_t* s_hist,
    uint32_t need,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    uint32_t* s_cnt,
    uint32_t& s_wh,
    uint32_t& s_rem_w,
    uint32_t& s_win,
    uint32_t& s_krem) {
    constexpr uint32_t NB = 256u * PER;
    uint32_t my_sum = 0u;
    const uint32_t base_t = tid * PER;
    #pragma unroll
    for (uint32_t j = 0u; j < PER; ++j) {
        my_sum += s_hist[base_t + j];
    }
    const uint32_t wsum = ds41_wave_sum_u32(my_sum);
    if (lane == 0u) s_cnt[wave] = wsum;
    __syncthreads();
    if (tid == 0u) {
        s_win = NB;
        s_wh = 8u;
        s_krem = 0u;
        uint32_t acc = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t c = s_cnt[w];
            if (acc + c >= need) {
                s_wh = w;
                s_rem_w = need - acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
    if (wave == s_wh) {
        const uint32_t inc = ds41_wave_inc_scan_u32(my_sum, lane);
        const uint32_t prev = inc - my_sum;
        if (prev < s_rem_w && inc >= s_rem_w) {
            uint32_t l_acc = prev;
            for (uint32_t j = 0u; j < PER; ++j) {
                const uint32_t c = s_hist[base_t + j];
                if (l_acc + c >= s_rem_w) {
                    s_win = base_t + j;
                    s_krem = s_rem_w - l_acc;
                    break;
                }
                l_acc += c;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t ds41_block_prefix_rank(
    bool match,
    uint32_t emitted_w,
    uint32_t wave,
    uint32_t lane,
    uint32_t* s_cnt,
    uint32_t& tot_blk) {
    const uint32_t eq = match ? 1u : 0u;
    const uint32_t winc = ds41_wave_inc_scan_u32(eq, lane);
    if (lane == 31u) s_cnt[wave] = winc;
    __syncthreads();
    uint32_t woff = 0u;
    uint32_t sum_all = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wave) woff += s_cnt[w];
        sum_all += s_cnt[w];
    }
    tot_blk = sum_all;
    return emitted_w + woff + (winc - eq);
}

template <int J>
__device__ __forceinline__ int32_t ds41_bitonic_warp_step(int32_t v, bool dir_asc, uint32_t lane) {
    const int32_t o = hix2_shfl_xor_i32<J>(v);
    const bool take_min = (dir_asc == ((lane & static_cast<uint32_t>(J)) == 0u));
    return take_min ? ((v < o) ? v : o) : ((v > o) ? v : o);
}

// Fast LDS + intra-wave shuffle bitonic ascending sort for n2 power-of-2 in [32, 4096].
__device__ __forceinline__ void ds41_warp_bitonic_sort_asc(
    int32_t* s_sort,
    uint32_t n2,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane) {
    // Sort each 32-element run completely in registers (zero barriers inside k=2..32).
    for (uint32_t base = wave * 32u; base < n2; base += 256u) {
        int32_t v = s_sort[base + lane];
        const uint32_t g = base + lane;
        v = ds41_bitonic_warp_step<1>(v, (g & 2u) == 0u, lane);
        v = ds41_bitonic_warp_step<2>(v, (g & 4u) == 0u, lane);
        v = ds41_bitonic_warp_step<1>(v, (g & 4u) == 0u, lane);
        v = ds41_bitonic_warp_step<4>(v, (g & 8u) == 0u, lane);
        v = ds41_bitonic_warp_step<2>(v, (g & 8u) == 0u, lane);
        v = ds41_bitonic_warp_step<1>(v, (g & 8u) == 0u, lane);
        v = ds41_bitonic_warp_step<8>(v, (g & 16u) == 0u, lane);
        v = ds41_bitonic_warp_step<4>(v, (g & 16u) == 0u, lane);
        v = ds41_bitonic_warp_step<2>(v, (g & 16u) == 0u, lane);
        v = ds41_bitonic_warp_step<1>(v, (g & 16u) == 0u, lane);
        v = ds41_bitonic_warp_step<16>(v, (g & 32u) == 0u, lane);
        v = ds41_bitonic_warp_step<8>(v, (g & 32u) == 0u, lane);
        v = ds41_bitonic_warp_step<4>(v, (g & 32u) == 0u, lane);
        v = ds41_bitonic_warp_step<2>(v, (g & 32u) == 0u, lane);
        v = ds41_bitonic_warp_step<1>(v, (g & 32u) == 0u, lane);
        s_sort[base + lane] = v;
    }
    __syncthreads();

    const uint32_t half = n2 >> 1;
    for (uint32_t k = 64u; k <= n2; k <<= 1) {
        for (uint32_t j = k >> 1; j >= 32u; j >>= 1) {
            const uint32_t jm1 = j - 1u;
            for (uint32_t idx = tid; idx < half; idx += 256u) {
                const uint32_t i = ((idx & ~jm1) << 1) | (idx & jm1);
                const uint32_t ixj = i | j;
                const int32_t vi = s_sort[i];
                const int32_t vj = s_sort[ixj];
                const bool asc = ((i & k) == 0u);
                if (asc ? (vi > vj) : (vi < vj)) {
                    s_sort[i] = vj;
                    s_sort[ixj] = vi;
                }
            }
            __syncthreads();
        }
        // Finish j = 16..1 in registers via Wave32 ds_swizzle (zero barriers).
        for (uint32_t base = wave * 32u; base < n2; base += 256u) {
            int32_t v = s_sort[base + lane];
            const bool dir_asc = ((base & k) == 0u);
            v = ds41_bitonic_warp_step<16>(v, dir_asc, lane);
            v = ds41_bitonic_warp_step<8>(v, dir_asc, lane);
            v = ds41_bitonic_warp_step<4>(v, dir_asc, lane);
            v = ds41_bitonic_warp_step<2>(v, dir_asc, lane);
            v = ds41_bitonic_warp_step<1>(v, dir_asc, lane);
            s_sort[base + lane] = v;
        }
        __syncthreads();
    }
}

struct Ds41TopkShared {
    union {
        uint32_t hist[kDs41TopkHistBins];
        int32_t sort_buf[kDs41TopkLdsSortCap];
    } u;
    uint32_t cnt[kDs41Waves256];
    uint32_t wh;
    uint32_t rem_w;
    uint32_t win;
    uint32_t krem;
    uint32_t early;
    uint32_t emit;
    uint32_t cand_emit;
};

// 2-pass 12+12 MSB radix histogram (plus conditional 8-bit LSB pass on exact top-24-bit ties),
// parallel ascending-index tie-break, and warp-bitonic LDS sort (k <= kDs41TopkLdsSortCap).
// Zero serial scans; supports optional compact candidate index list input and output.
template <bool UseCandList>
__device__ __forceinline__ void ds41_indexer_topk_radix_impl(
    Ds41TopkShared& smem,
    G_CPTR(float) sc,
    G_PTR(int32_t) out_idx,
    G_PTR(uint8_t) cand,
    G_CPTR(int32_t) in_cand_idx,
    uint32_t in_cand_n,
    G_PTR(int32_t) out_cand_idx,
    G_PTR(uint32_t) out_cand_cnt,
    uint32_t out_cand_cap,
    uint32_t count,
    uint32_t topk,
    uint32_t candidate_blocks,
    uint32_t block_size_in,
    uint32_t cand_mode,
    uint32_t tid) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kDs41WaveSize - 1u);
    const uint32_t bs = (block_size_in > 0u) ? block_size_in : 1u;

    auto& s_u = smem.u;
    auto& s_cnt = smem.cnt;
    auto& s_wh = smem.wh;
    auto& s_rem_w = smem.rem_w;
    auto& s_win = smem.win;
    auto& s_krem = smem.krem;
    auto& s_early = smem.early;
    auto& s_emit = smem.emit;
    auto& s_cand_emit = smem.cand_emit;

    // 1. Optional candidate block mask / compact candidate index list generation (dense mode).
    if constexpr (!UseCandList) {
        if (candidate_blocks > 0u && (cand != nullptr || out_cand_idx != nullptr)) {
            if (count == 0u) {
                if (tid == 0u && out_cand_cnt != nullptr) *out_cand_cnt = 0u;
            } else {
                const uint32_t nblocks = (count + bs - 1u) / bs;
                const uint32_t target_b = (nblocks < candidate_blocks) ? nblocks : candidate_blocks;
                if (nblocks <= target_b) {
                    if (cand != nullptr) {
                        for (uint32_t i = tid; i < count; i += kDs41Block256) cand[i] = 1u;
                    }
                    if (out_cand_idx != nullptr) {
                        const uint32_t emit_n = (count < out_cand_cap) ? count : out_cand_cap;
                        for (uint32_t i = tid; i < emit_n; i += kDs41Block256) out_cand_idx[i] = static_cast<int32_t>(i);
                        if (tid == 0u && out_cand_cnt != nullptr) *out_cand_cnt = emit_n;
                    }
                } else {
                    if (cand != nullptr) {
                        for (uint32_t i = tid; i < count; i += kDs41Block256) cand[i] = 0u;
                        __threadfence_block();
                    }
                    if (tid == 0u) s_cand_emit = 0u;
                    __syncthreads();

                    const uint32_t last_b = nblocks - 1u;
                    const uint32_t last_r0 = last_b * bs;
                    if (cand != nullptr) {
                        for (uint32_t r = last_r0 + tid; r < count; r += kDs41Block256) cand[r] = 1u;
                    }
                    if (out_cand_idx != nullptr) {
                        const uint32_t tail_len = count - last_r0;
                        uint32_t base_slot = 0u;
                        if (tid == 0u) {
                            base_slot = atomicAdd(&s_cand_emit, tail_len);
                            s_wh = base_slot;
                        }
                        __syncthreads();
                        base_slot = s_wh;
                        for (uint32_t j = tid; j < tail_len; j += kDs41Block256) {
                            if (base_slot + j < out_cand_cap) {
                                out_cand_idx[base_slot + j] = static_cast<int32_t>(last_r0 + j);
                            }
                        }
                        __syncthreads();
                    }

                    const uint32_t rem_target = (target_b > 0u) ? (target_b - 1u) : 0u;
                    if (rem_target > 0u) {
                        if (tid == 0u) { s_krem = rem_target; s_early = 0u; }
                        for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
                        __syncthreads();
                        for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                            const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                            if (key != 0u) atomicAdd(&s_u.hist[key >> kDs41TopkShift1], 1u);
                        }
                        __syncthreads();
                        ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                        const uint32_t b1 = s_win;

                        uint32_t thresh_ord = 0u;
                        if (s_early == 0u) {
                            const uint32_t b1_rem = s_krem;
                            const uint32_t b1_cnt = s_u.hist[b1];
                            __syncthreads();
                            if (b1_cnt == b1_rem) {
                                thresh_ord = (b1 << kDs41TopkShift1);
                            } else {
                                for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
                                __syncthreads();
                                for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                                    const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                    if ((key >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(key >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                                }
                                __syncthreads();
                                ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                                const uint32_t b2 = s_win;
                                const uint32_t b2_cnt = s_u.hist[b2];
                                const uint32_t b2_rem = s_krem;
                                __syncthreads();
                                if (s_early != 0u) {
                                    thresh_ord = 0u;
                                } else if (b2_cnt == b2_rem || b2_cnt <= 1u) {
                                    thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2);
                                } else {
                                    const uint32_t p2 = (b1 << kDs41TopkRadixBits) | b2;
                                    s_u.hist[tid] = 0u;
                                    __syncthreads();
                                    for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                                        const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                        if ((key >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[key & kDs41TopkLsbMask], 1u);
                                    }
                                    __syncthreads();
                                    ds41_pick_radix_bucket_desc<kDs41TopkLsbPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                                    thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2) | s_win;
                                }
                            }
                        }

                        if (tid == 0u) s_emit = 0u;
                        __syncthreads();
                        auto emit_block = [&](uint32_t b) {
                            const uint32_t r0 = b * bs;
                            const uint32_t r1 = (r0 + bs < count) ? (r0 + bs) : count;
                            if (cand != nullptr) {
                                for (uint32_t r = r0; r < r1; ++r) cand[r] = 1u;
                            }
                            if (out_cand_idx != nullptr) {
                                const uint32_t blen = r1 - r0;
                                const uint32_t base_slot = atomicAdd(&s_cand_emit, blen);
                                for (uint32_t j = 0u; j < blen; ++j) {
                                    if (base_slot + j < out_cand_cap) {
                                        out_cand_idx[base_slot + j] = static_cast<int32_t>(r0 + j);
                                    }
                                }
                            }
                        };

                        for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                            const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                            if (key > thresh_ord) {
                                const uint32_t old = atomicAdd(&s_emit, 1u);
                                if (old < rem_target) emit_block(b);
                            }
                        }
                        __syncthreads();

                        const uint32_t emit_b = s_emit;
                        if (emit_b < rem_target) {
                            const uint32_t need_b = rem_target - emit_b;
                            const uint32_t raw_bb = (last_b + kDs41TopkHistBins - 1u) >> kDs41TopkRadixBits;
                            const uint32_t blk_B = (raw_bb > 0u) ? raw_bb : 1u;
                            for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
                            __syncthreads();
                            for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                                const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                if (key == thresh_ord) atomicAdd(&s_u.hist[b / blk_B], 1u);
                            }
                            __syncthreads();
                            ds41_pick_bucket_asc<kDs41TopkPerThread>(s_u.hist, need_b, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
                            const uint32_t win_b = s_win;
                            const uint32_t rem_win = s_krem;
                            const uint32_t pre_b_end = (win_b < kDs41TopkHistBins) ? ((win_b * blk_B < last_b) ? (win_b * blk_B) : last_b) : last_b;
                            for (uint32_t b = tid; b < pre_b_end; b += kDs41Block256) {
                                const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                if (key == thresh_ord) emit_block(b);
                            }
                            if (win_b < kDs41TopkHistBins) {
                                const uint32_t w0 = win_b * blk_B;
                                const uint32_t w1 = (w0 + blk_B < last_b) ? (w0 + blk_B) : last_b;
                                uint32_t emitted_w = 0u;
                                for (uint32_t base = w0; base < w1; base += kDs41Block256) {
                                    const uint32_t b = base + tid;
                                    const bool match = (b < w1) && (ds41_score_ord(ds41_block_max(sc, b, bs, count)) == thresh_ord);
                                    uint32_t tot_blk = 0u;
                                    const uint32_t rank = ds41_block_prefix_rank(match, emitted_w, wave, lane, s_cnt, tot_blk);
                                    if (match && rank < rem_win) emit_block(b);
                                    emitted_w += tot_blk;
                                    __syncthreads();
                                    if (emitted_w >= rem_win) break;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (tid == 0u && out_cand_cnt != nullptr) {
                        *out_cand_cnt = (s_cand_emit < out_cand_cap) ? s_cand_emit : out_cand_cap;
                    }
                }
            }
        }
    }

    // 2. Top-K selection over either dense [0..count-1] or compact candidate index list [0..in_cand_n-1].
    const uint32_t eff_n = UseCandList ? in_cand_n : count;
    const uint32_t k_sel = (eff_n < topk) ? eff_n : topk;

    if (k_sel == 0u || (!UseCandList && eff_n <= topk)) {
        for (uint32_t i = tid; i < topk; i += 256u) {
            out_idx[i] = (i < k_sel) ? static_cast<int32_t>(i) : -1;
        }
        return;
    }

    auto read_cand_entry = [&](uint32_t j, int32_t& out_row, uint32_t& out_key) -> bool {
        if constexpr (UseCandList) {
            const int32_t r = in_cand_idx[j];
            if (r < 0 || static_cast<uint32_t>(r) >= count) {
                out_row = -1;
                out_key = 0u;
                return false;
            }
            out_row = r;
            const float v = (cand_mode == 2u) ? sc[j] : sc[static_cast<uint32_t>(r)];
            out_key = ds41_score_ord(v);
            return true;
        } else {
            out_row = static_cast<int32_t>(j);
            out_key = ds41_score_ord(sc[j]);
            return true;
        }
    };

    const bool sc_aligned4 = (!UseCandList) && ((reinterpret_cast<uint64_t>(sc) & 15ull) == 0ull);
    const uint32_t n4 = eff_n >> 2;
    G_CPTR(float4) sc4 = reinterpret_cast<G_CPTR(float4)>(sc);

    // Compact candidate mode where eff_n <= topk: filter valid rows and sort ascending directly.
    if constexpr (UseCandList) {
        if (eff_n <= topk) {
            if (tid == 0u) s_emit = 0u;
            __syncthreads();
            for (uint32_t j = tid; j < eff_n; j += 256u) {
                const int32_t r = in_cand_idx[j];
                if (r >= 0 && static_cast<uint32_t>(r) < count) {
                    const uint32_t slot = atomicAdd(&s_emit, 1u);
                    if (slot < topk) out_idx[slot] = r;
                }
            }
            __syncthreads();
            const uint32_t emitted = (s_emit < topk) ? s_emit : topk;
            if (emitted <= 4096u) {
                uint32_t n2 = 32u;
                while (n2 < emitted) n2 <<= 1u;
                for (uint32_t i = tid; i < n2; i += 256u) {
                    s_u.sort_buf[i] = (i < emitted) ? out_idx[i] : 0x7FFFFFFF;
                }
                __syncthreads();
                ds41_warp_bitonic_sort_asc(s_u.sort_buf, n2, tid, wave, lane);
                for (uint32_t i = tid; i < topk; i += 256u) {
                    out_idx[i] = (i < emitted) ? s_u.sort_buf[i] : -1;
                }
            } else {
                for (uint32_t i = emitted + tid; i < topk; i += 256u) out_idx[i] = -1;
                __syncthreads();
                if (tid == 0u) {
                    for (uint32_t gap = emitted >> 1; gap > 0u; gap >>= 1) {
                        for (uint32_t i = gap; i < emitted; ++i) {
                            const int32_t key = out_idx[i];
                            uint32_t jj = i;
                            while (jj >= gap && out_idx[jj - gap] > key) {
                                out_idx[jj] = out_idx[jj - gap];
                                jj -= gap;
                            }
                            out_idx[jj] = key;
                        }
                    }
                }
            }
            return;
        }
    }

    // Pass 1: MSB radix bits -> kDs41TopkHistBins buckets (1/4 CU LDS).
    if (tid == 0u) { s_krem = k_sel; s_early = 0u; }
    for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
    __syncthreads();
    if (sc_aligned4) {
        for (uint32_t i4 = tid; i4 < n4; i4 += kDs41Block256) {
            const float4 v = sc4[i4];
            const uint32_t k0 = ds41_score_ord(v.x); if (k0 != 0u) atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
            const uint32_t k1 = ds41_score_ord(v.y); if (k1 != 0u) atomicAdd(&s_u.hist[k1 >> kDs41TopkShift1], 1u);
            const uint32_t k2 = ds41_score_ord(v.z); if (k2 != 0u) atomicAdd(&s_u.hist[k2 >> kDs41TopkShift1], 1u);
            const uint32_t k3 = ds41_score_ord(v.w); if (k3 != 0u) atomicAdd(&s_u.hist[k3 >> kDs41TopkShift1], 1u);
        }
        for (uint32_t r = (n4 << 2) + tid; r < eff_n; r += kDs41Block256) {
            const uint32_t k0 = ds41_score_ord(sc[r]);
            if (k0 != 0u) atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
        }
    } else {
        for (uint32_t j = tid; j < eff_n; j += kDs41Block256) {
            int32_t row = 0;
            uint32_t k0 = 0u;
            if (read_cand_entry(j, row, k0) && k0 != 0u) atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
        }
    }
    __syncthreads();
    ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
    const uint32_t b1 = s_win;

    // Pass 2: Next MSB radix bits (early-stops if b1 count == rem_k).
    uint32_t thresh_ord = 0u;
    if (s_early == 0u) {
        const uint32_t b1_cnt = s_u.hist[b1];
        const uint32_t b1_rem = s_krem;
        __syncthreads();
        if (b1_cnt == b1_rem) {
            thresh_ord = (b1 << kDs41TopkShift1);
        } else {
            for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
            __syncthreads();
            if (sc_aligned4) {
                for (uint32_t i4 = tid; i4 < n4; i4 += kDs41Block256) {
                    const float4 v = sc4[i4];
                    const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k0 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                    const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k1 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                    const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k2 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                    const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k3 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                }
                for (uint32_t r = (n4 << 2) + tid; r < eff_n; r += kDs41Block256) {
                    const uint32_t k0 = ds41_score_ord(sc[r]);
                    if ((k0 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k0 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                }
            } else {
                for (uint32_t j = tid; j < eff_n; j += kDs41Block256) {
                    int32_t row = 0;
                    uint32_t k0 = 0u;
                    if (read_cand_entry(j, row, k0) && (k0 >> kDs41TopkShift1) == b1) {
                        atomicAdd(&s_u.hist[(k0 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                    }
                }
            }
            __syncthreads();
            ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
            const uint32_t b2 = s_win;
            const uint32_t b2_cnt = s_u.hist[b2];
            const uint32_t b2_rem = s_krem;
            __syncthreads();

            if (s_early != 0u) {
                thresh_ord = 0u;
            } else if (b2_cnt == b2_rem || b2_cnt <= 1u) {
                thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2);
            } else {
                // Conditional Pass 3: LSB bits only when bucket b2 still splits rem_k.
                const uint32_t p2 = (b1 << kDs41TopkRadixBits) | b2;
                s_u.hist[tid] = 0u;
                __syncthreads();
                if (sc_aligned4) {
                    for (uint32_t i4 = tid; i4 < n4; i4 += kDs41Block256) {
                        const float4 v = sc4[i4];
                        const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k0 & kDs41TopkLsbMask], 1u);
                        const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k1 & kDs41TopkLsbMask], 1u);
                        const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k2 & kDs41TopkLsbMask], 1u);
                        const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k3 & kDs41TopkLsbMask], 1u);
                    }
                    for (uint32_t r = (n4 << 2) + tid; r < eff_n; r += kDs41Block256) {
                        const uint32_t k0 = ds41_score_ord(sc[r]);
                        if ((k0 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k0 & kDs41TopkLsbMask], 1u);
                    }
                } else {
                    for (uint32_t j = tid; j < eff_n; j += kDs41Block256) {
                        int32_t row = 0;
                        uint32_t k0 = 0u;
                        if (read_cand_entry(j, row, k0) && (k0 >> kDs41TopkShift2) == p2) {
                            atomicAdd(&s_u.hist[k0 & kDs41TopkLsbMask], 1u);
                        }
                    }
                }
                __syncthreads();
                ds41_pick_radix_bucket_desc<kDs41TopkLsbPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2) | s_win;
            }
        }
    }

    // 3. Parallel emit of all strictly-greater entries into out_idx.
    if (tid == 0u) s_emit = 0u;
    __syncthreads();
    auto emit_row = [&](int32_t r_val) {
        const uint32_t slot = atomicAdd(&s_emit, 1u);
        if (slot < k_sel) out_idx[slot] = r_val;
    };
    if (sc_aligned4) {
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sc4[i4];
            const int32_t base_r = static_cast<int32_t>(i4 << 2);
            if (ds41_score_ord(v.x) > thresh_ord) emit_row(base_r + 0);
            if (ds41_score_ord(v.y) > thresh_ord) emit_row(base_r + 1);
            if (ds41_score_ord(v.z) > thresh_ord) emit_row(base_r + 2);
            if (ds41_score_ord(v.w) > thresh_ord) emit_row(base_r + 3);
        }
        for (uint32_t r = (n4 << 2) + tid; r < eff_n; r += 256u) {
            if (ds41_score_ord(sc[r]) > thresh_ord) emit_row(static_cast<int32_t>(r));
        }
    } else {
        for (uint32_t j = tid; j < eff_n; j += 256u) {
            int32_t row = 0;
            uint32_t k0 = 0u;
            if (read_cand_entry(j, row, k0) && k0 > thresh_ord) emit_row(row);
        }
    }
    __syncthreads();

    // 4. Parallel deterministic ascending-index tie-break for elements == thresh_ord.
    const uint32_t emit_gt = s_emit;
    if (emit_gt < k_sel) {
        const uint32_t need = k_sel - emit_gt;
        const uint32_t raw_rb = (eff_n + kDs41TopkHistBins - 1u) >> kDs41TopkRadixBits;
        const uint32_t row_B = (raw_rb > 4u) ? ((raw_rb + 3u) & ~3u) : 4u;
        for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
        __syncthreads();
        if (sc_aligned4) {
            const uint32_t b_shift_div = row_B >> 2;
            for (uint32_t i4 = tid; i4 < n4; i4 += kDs41Block256) {
                const float4 v = sc4[i4];
                const uint32_t eq = static_cast<uint32_t>(ds41_score_ord(v.x) == thresh_ord)
                                  + static_cast<uint32_t>(ds41_score_ord(v.y) == thresh_ord)
                                  + static_cast<uint32_t>(ds41_score_ord(v.z) == thresh_ord)
                                  + static_cast<uint32_t>(ds41_score_ord(v.w) == thresh_ord);
                if (eq != 0u) atomicAdd(&s_u.hist[i4 / b_shift_div], eq);
            }
            for (uint32_t r = (n4 << 2) + tid; r < eff_n; r += kDs41Block256) {
                if (ds41_score_ord(sc[r]) == thresh_ord) atomicAdd(&s_u.hist[r / row_B], 1u);
            }
        } else {
            for (uint32_t j = tid; j < eff_n; j += kDs41Block256) {
                int32_t row = 0;
                uint32_t k0 = 0u;
                if (read_cand_entry(j, row, k0) && k0 == thresh_ord) {
                    atomicAdd(&s_u.hist[j / row_B], 1u);
                }
            }
        }
        __syncthreads();
        ds41_pick_bucket_asc<kDs41TopkPerThread>(s_u.hist, need, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
        const uint32_t win_b = s_win;
        const uint32_t rem_win = s_krem;
        const uint32_t pre_end = (win_b < kDs41TopkHistBins) ? ((win_b * row_B < eff_n) ? (win_b * row_B) : eff_n) : eff_n;
        if (sc_aligned4) {
            const uint32_t pre_n4 = ((pre_end >> 2) < n4) ? (pre_end >> 2) : n4;
            for (uint32_t i4 = tid; i4 < pre_n4; i4 += kDs41Block256) {
                const float4 v = sc4[i4];
                const int32_t base_r = static_cast<int32_t>(i4 << 2);
                if (ds41_score_ord(v.x) == thresh_ord) emit_row(base_r + 0);
                if (ds41_score_ord(v.y) == thresh_ord) emit_row(base_r + 1);
                if (ds41_score_ord(v.z) == thresh_ord) emit_row(base_r + 2);
                if (ds41_score_ord(v.w) == thresh_ord) emit_row(base_r + 3);
            }
            for (uint32_t r = (pre_n4 << 2) + tid; r < pre_end; r += kDs41Block256) {
                if (ds41_score_ord(sc[r]) == thresh_ord) emit_row(static_cast<int32_t>(r));
            }
        } else {
            for (uint32_t j = tid; j < pre_end; j += kDs41Block256) {
                int32_t row = 0;
                uint32_t k0 = 0u;
                if (read_cand_entry(j, row, k0) && k0 == thresh_ord) emit_row(row);
            }
        }
        if (win_b < kDs41TopkHistBins) {
            const uint32_t w0 = win_b * row_B;
            const uint32_t w1 = (w0 + row_B < eff_n) ? (w0 + row_B) : eff_n;
            uint32_t emitted_w = 0u;
            for (uint32_t base = w0; base < w1; base += kDs41Block256) {
                const uint32_t j = base + tid;
                int32_t row = 0;
                uint32_t k0 = 0u;
                const bool match = (j < w1) && read_cand_entry(j, row, k0) && (k0 == thresh_ord);
                uint32_t tot_blk = 0u;
                const uint32_t rank = ds41_block_prefix_rank(match, emitted_w, wave, lane, s_cnt, tot_blk);
                if (match && rank < rem_win) emit_row(row);
                emitted_w += tot_blk;
                __syncthreads();
                if (emitted_w >= rem_win) break;
            }
        }
        __syncthreads();
    }

    // 5. Warp-bitonic LDS sort ascending for emitted <= kDs41TopkLdsSortCap.
    const uint32_t emitted = (s_emit < k_sel) ? s_emit : k_sel;
    if (emitted <= kDs41TopkLdsSortCap) {
        uint32_t n2 = kDs41WaveSize;
        while (n2 < emitted) n2 <<= 1u;
        for (uint32_t i = tid; i < n2; i += kDs41Block256) {
            s_u.sort_buf[i] = (i < emitted) ? out_idx[i] : 0x7FFFFFFF;
        }
        __syncthreads();
        ds41_warp_bitonic_sort_asc(s_u.sort_buf, n2, tid, wave, lane);
        for (uint32_t i = tid; i < topk; i += kDs41Block256) {
            out_idx[i] = (i < emitted) ? s_u.sort_buf[i] : -1;
        }
    } else {
        for (uint32_t i = emitted + tid; i < topk; i += 256u) out_idx[i] = -1;
        __syncthreads();
        if (tid == 0u) {
            for (uint32_t gap = emitted >> 1; gap > 0u; gap >>= 1) {
                for (uint32_t i = gap; i < emitted; ++i) {
                    const int32_t key = out_idx[i];
                    uint32_t jj = i;
                    while (jj >= gap && out_idx[jj - gap] > key) {
                        out_idx[jj] = out_idx[jj - gap];
                        jj -= gap;
                    }
                    out_idx[jj] = key;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_topk(Hix2Ds41IndexerTopkArgs a) {
    __shared__ Ds41TopkShared smem;
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    G_CPTR(float) sc = reinterpret_cast<G_CPTR(float)>(a.scores_va) + static_cast<uint64_t>(m) * a.score_stride;
    G_PTR(int32_t) out_idx = reinterpret_cast<G_PTR(int32_t)>(a.out_indices_va) + static_cast<uint64_t>(m) * a.topk;
    G_PTR(uint8_t) cand = (a.out_cand_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint8_t)>(a.out_cand_va) + static_cast<uint64_t>(m) * a.score_stride)
        : nullptr;
    const uint32_t count = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.fixed_kv_len;
    ds41_indexer_topk_radix_impl<false>(
        smem, sc, out_idx, cand, nullptr, 0u, nullptr, nullptr, 0u,
        count, a.topk, a.candidate_blocks, a.block_size, 0u, threadIdx.x);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_topk_radix(Hix2Ds41IndexerTopkRadixArgs a) {
    __shared__ Ds41TopkShared smem;
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    G_CPTR(float) sc = reinterpret_cast<G_CPTR(float)>(a.scores_va) + static_cast<uint64_t>(m) * a.score_stride;
    G_PTR(int32_t) out_idx = reinterpret_cast<G_PTR(int32_t)>(a.out_indices_va) + static_cast<uint64_t>(m) * a.topk;
    G_PTR(uint8_t) cand = (a.out_cand_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint8_t)>(a.out_cand_va) + static_cast<uint64_t>(m) * a.score_stride)
        : nullptr;
    G_PTR(int32_t) out_cand_idx = (a.out_cand_idx_va != 0ull && a.out_cand_stride > 0u)
        ? (reinterpret_cast<G_PTR(int32_t)>(a.out_cand_idx_va) + static_cast<uint64_t>(m) * a.out_cand_stride)
        : nullptr;
    G_PTR(uint32_t) out_cand_cnt = (a.out_cand_cnt_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint32_t)>(a.out_cand_cnt_va) + m)
        : nullptr;
    const uint32_t count = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.fixed_kv_len;

    if (a.cand_mode != 0u && a.in_cand_idx_va != 0ull) {
        G_CPTR(int32_t) in_cand_idx = reinterpret_cast<G_CPTR(int32_t)>(a.in_cand_idx_va) +
            static_cast<uint64_t>(m) * a.in_cand_stride;
        uint32_t in_n = (a.in_cand_cnt_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint32_t)>(a.in_cand_cnt_va)[m]
            : a.in_cand_len;
        if (a.in_cand_stride > 0u && in_n > a.in_cand_stride) in_n = a.in_cand_stride;
        ds41_indexer_topk_radix_impl<true>(
            smem, sc, out_idx, cand, in_cand_idx, in_n, out_cand_idx, out_cand_cnt, a.out_cand_stride,
            count, a.topk, 0u, a.block_size, a.cand_mode, threadIdx.x);
    } else {
        ds41_indexer_topk_radix_impl<false>(
            smem, sc, out_idx, cand, nullptr, 0u, out_cand_idx, out_cand_cnt, a.out_cand_stride,
            count, a.topk, a.candidate_blocks, a.block_size, 0u, threadIdx.x);
    }
}

// Per-row symmetric INT8 quantizer for Q_idx ([m_tokens*n_heads, head_dim]) and K_idx ([kv_len, head_dim]).
// Grid: (ceil(n_rows / 8), 1, 1), Block: (256, 1, 1) (8 Wave32 rows/WG). Requires head_dim % 4 == 0.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_quant_i8(Hix2Ds41IndexerQuantI8Args a) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + wave;
    if (row >= a.n_rows || (a.head_dim & 3u) != 0u) return;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : a.head_dim;
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va) + static_cast<uint64_t>(row) * src_stride;
    G_PTR(uint32_t) dst = reinterpret_cast<G_PTR(uint32_t)>(a.dst_i8_va) + static_cast<uint64_t>(row) * (a.head_dim >> 2);

    if (a.head_dim == 128u) {
        const uint2 pk = *reinterpret_cast<G_CPTR(uint2)>(src + lane * 4u);
        float v0, v1, v2, v3;
        hix2_unpack_h2_word(pk.x, v0, v1);
        hix2_unpack_h2_word(pk.y, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = hix2_wave_max_f32(amax);
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        dst[lane] = hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
        if (lane == 0u) reinterpret_cast<G_PTR(float)>(a.dst_sc_va)[row] = sc;
        return;
    }

    float amax = 0.0f;
    for (uint32_t d = lane * 4u; d < a.head_dim; d += 128u) {
        const uint2 pk = *reinterpret_cast<G_CPTR(uint2)>(src + d);
        float v0, v1, v2, v3;
        hix2_unpack_h2_word(pk.x, v0, v1);
        hix2_unpack_h2_word(pk.y, v2, v3);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    amax = hix2_wave_max_f32(amax);
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t d = lane * 4u; d < a.head_dim; d += 128u) {
        const uint2 pk = *reinterpret_cast<G_CPTR(uint2)>(src + d);
        float v0, v1, v2, v3;
        hix2_unpack_h2_word(pk.x, v0, v1);
        hix2_unpack_h2_word(pk.y, v2, v3);
        dst[d >> 2] = hix2_pack_i8x4_from_f(v0, v1, v2, v3, inv);
    }
    if (lane == 0u) reinterpret_cast<G_PTR(float)>(a.dst_sc_va)[row] = sc;
}

// 64x128 tiled INT8 sdot4 Indexer Score (Wave32, 2x4 warps, 4x8 register tile, zero ds_swizzle, K_i8 reused across all heads).
// Grid: (ceil(max_kv_stride / 128), ceil(m_tokens / 64), 1), Block: (256, 1, 1). Requires head_dim == 128.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_score_i8_bm64(Hix2Ds41IndexerScoreI8Args a) {
    uint32_t bn = blockIdx.x;
    uint32_t bm = blockIdx.y;
    hix2_kir::kir_rasterize_2d_serpentine<hix2_kir::kTargetArch.default_rast_m(4, 2)>(bm, bn, gridDim.y, gridDim.x);
    const uint32_t row0 = bn * kDs41IdxBN;
    const uint32_t m0 = bm * kDs41IdxBM;
    if (m0 >= a.m_tokens || row0 >= a.max_kv_stride || a.head_dim != kDs41IdxK) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kDs41WaveSize - 1u);
    const uint32_t m_rem = a.m_tokens - m0;
    const uint32_t m_count = (m_rem < kDs41IdxBM) ? m_rem : kDs41IdxBM;
    const uint32_t r_rem = a.max_kv_stride - row0;
    const uint32_t r_count = (r_rem < kDs41IdxBN) ? r_rem : kDs41IdxBN;

    // Causal early-exit for the whole BMxBN tile.
    const uint32_t causal_max = (a.ratio > 0u) ? ((a.start_pos + m0 + m_count) / a.ratio) : a.kv_len;
    const uint32_t eff_causal_max = (causal_max < a.kv_len) ? causal_max : a.kv_len;
    if (row0 >= eff_causal_max) {
        G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_scores_va);
        for (uint32_t idx = tid; idx < m_count * r_count; idx += kDs41Block256) {
            const uint32_t mr = idx / r_count;
            const uint32_t kr = idx % r_count;
            out_sc[static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + (row0 + kr)] = -__builtin_huge_valf();
        }
        return;
    }

    __shared__ uint32_t s_cand[kDs41IdxBM][kDs41IdxBN / 32u];
    __shared__ uint32_t s_any;
    if (tid == 0u) s_any = 0u;
    __syncthreads();

    // Build BMxBN active bitmask (1 thread = 1 row x 32 cols) and early-exit if entire tile is masked/non-causal.
    {
        const uint32_t mr = tid >> 2;
        const uint32_t cg = tid & 3u;
        uint32_t mask = 0u;
        if (mr < m_count) {
            const uint32_t abs_m = m0 + mr;
            const uint32_t c_len_raw = (a.ratio > 0u) ? ((a.start_pos + abs_m + 1u) / a.ratio) : a.kv_len;
            const uint32_t c_len = (c_len_raw < a.kv_len) ? c_len_raw : a.kv_len;
            const uint32_t k_base = row0 + cg * 32u;
            const uint32_t k_lim = (k_base + 32u < row0 + r_count) ? 32u : ((k_base < row0 + r_count) ? (row0 + r_count - k_base) : 0u);
            const uint32_t k_act = (k_base + k_lim <= c_len) ? k_lim : ((k_base < c_len) ? (c_len - k_base) : 0u);
            if (a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
                G_CPTR(uint8_t) cm = reinterpret_cast<G_CPTR(uint8_t)>(a.cand_mask_va) +
                    static_cast<uint64_t>(abs_m) * a.max_kv_stride + k_base;
                for (uint32_t b = 0u; b < k_act; ++b) {
                    if (cm[b] != 0u) mask |= (1u << b);
                }
            } else if (k_act == 32u) {
                mask = 0xFFFFFFFFu;
            } else if (k_act > 0u) {
                mask = (1u << k_act) - 1u;
            }
        }
        s_cand[mr][cg] = mask;
        if (mask != 0u) atomicOr(&s_any, 1u);
    }
    __syncthreads();

    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_scores_va);
    if (s_any == 0u) {
        for (uint32_t idx = tid; idx < m_count * r_count; idx += kDs41Block256) {
            const uint32_t mr = idx / r_count;
            const uint32_t kr = idx % r_count;
            out_sc[static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + (row0 + kr)] = -__builtin_huge_valf();
        }
        return;
    }

    // Matrix tiles in LDS: sK[K4][BN] + sQ[K4][BM] (<= 1/2 CU LDS via static_assert).
    alignas(16) __shared__ uint32_t sK[kDs41IdxK4][kDs41IdxBN];
    alignas(16) __shared__ uint32_t sQ[kDs41IdxK4][kDs41IdxBM];
    alignas(16) __shared__ float s_qw[kDs41IdxBM];
    alignas(16) __shared__ float s_k_sc[kDs41IdxBN];

    auto swz_idx = [](uint32_t kk, uint32_t idx) __attribute__((always_inline)) -> uint32_t {
        return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3u);
    };

    const uint32_t l_row = tid >> 3;  // 0..31
    const uint32_t l_k4 = tid & 7u;   // 0..7 (each uint4 covers 4 consecutive uint32 words)
    const uint32_t ka0 = l_k4 * 4u;

    // Load K_i8[row0..row0+BN-1, 0..K-1] once for all n_heads.
    G_CPTR(uint4) k_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(a.k_i8_va);
    #pragma unroll
    for (uint32_t p = 0u; p < (kDs41IdxBN / 32u); ++p) {
        const uint32_t nr = p * 32u + l_row;
        const uint32_t gr = row0 + nr;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (nr < r_count && gr < a.kv_len) {
            kv = k_i8_u4[static_cast<uint64_t>(gr) * kDs41IdxK16 + l_k4];
        }
        const uint32_t swz_r = (((nr >> 2) ^ (l_k4 << 1)) << 2) | (nr & 3u);
        sK[ka0 + 0u][swz_r] = kv.x;
        sK[ka0 + 1u][swz_r] = kv.y;
        sK[ka0 + 2u][swz_r] = kv.z;
        sK[ka0 + 3u][swz_r] = kv.w;
    }
    if (tid < kDs41IdxBN) {
        const uint32_t gr = row0 + tid;
        float ksc = 0.0f;
        if (tid < r_count && gr < a.kv_len) {
            ksc = reinterpret_cast<G_CPTR(float)>(a.k_sc_va)[gr];
        }
        s_k_sc[tid] = ksc;
    }

    G_CPTR(uint4) q_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(a.q_i8_va);
    G_CPTR(float) q_sc_ptr = reinterpret_cast<G_CPTR(float)>(a.q_sc_va);
    G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va);
    const uint32_t swz_m0 = ((((0u * 32u + l_row) >> 2) ^ (l_k4 << 1)) << 2) | (l_row & 3u);
    const uint32_t swz_m1 = ((((1u * 32u + l_row) >> 2) ^ (l_k4 << 1)) << 2) | (l_row & 3u);
    const uint32_t q_row0_l = l_row;
    const uint32_t q_row1_l = 32u + l_row;

    auto load_q_head = [&](uint32_t h, uint4& q0, uint4& q1, float& qw_out) __attribute__((always_inline)) {
        q0 = make_uint4(0u, 0u, 0u, 0u);
        if (q_row0_l < m_count) {
            q0 = q_i8_u4[(static_cast<uint64_t>(m0 + q_row0_l) * a.n_heads + h) * kDs41IdxK16 + l_k4];
        }
        q1 = make_uint4(0u, 0u, 0u, 0u);
        if (q_row1_l < m_count) {
            q1 = q_i8_u4[(static_cast<uint64_t>(m0 + q_row1_l) * a.n_heads + h) * kDs41IdxK16 + l_k4];
        }
        if (tid < kDs41IdxBM) {
            if (tid < m_count) {
                const uint64_t off = static_cast<uint64_t>(m0 + tid) * a.n_heads + h;
                qw_out = hix2_h_bits2f(w_ptr[off]) * a.weight_scale * q_sc_ptr[off];
            } else {
                qw_out = 0.0f;
            }
        }
    };

    auto store_q_head = [&](const uint4& q0, const uint4& q1, float qw_val) __attribute__((always_inline)) {
        sQ[ka0 + 0u][swz_m0] = q0.x;
        sQ[ka0 + 1u][swz_m0] = q0.y;
        sQ[ka0 + 2u][swz_m0] = q0.z;
        sQ[ka0 + 3u][swz_m0] = q0.w;
        sQ[ka0 + 0u][swz_m1] = q1.x;
        sQ[ka0 + 1u][swz_m1] = q1.y;
        sQ[ka0 + 2u][swz_m1] = q1.z;
        sQ[ka0 + 3u][swz_m1] = q1.w;
        if (tid < kDs41IdxBM) s_qw[tid] = qw_val;
    };

    uint4 q_pref0, q_pref1;
    float qw_pref = 0.0f;
    if (a.n_heads > 0u) {
        load_q_head(0u, q_pref0, q_pref1, qw_pref);
        store_q_head(q_pref0, q_pref1, qw_pref);
    }
    __syncthreads();

    const uint32_t wm = wave >> 2;  // 0..1
    const uint32_t wn = wave & 3u;  // 0..3
    const uint32_t lm = lane & 7u;  // 0..7
    const uint32_t ln = lane >> 3;  // 0..3
    const uint32_t m_lds = wm * 32u + lm * 4u;
    const uint32_t n_lds0 = wn * 32u + ln * 8u;
    const uint32_t n_lds1 = n_lds0 + 4u;

    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        const bool has_next = (h + 1u < a.n_heads);
        if (has_next) {
            load_q_head(h + 1u, q_pref0, q_pref1, qw_pref);
        }

        int32_t tmp[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                tmp[r][c] = 0;
            }
        }

#if defined(HIX2_RDNA3)
        #pragma unroll 2
#else
        #pragma unroll 4
#endif
        for (uint32_t kk = 0u; kk < 32u; ++kk) {
            const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sQ[kk][swz_idx(kk, m_lds)]);
            const int32_t av[4] = {
                static_cast<int32_t>(ar_cur.x), static_cast<int32_t>(ar_cur.y),
                static_cast<int32_t>(ar_cur.z), static_cast<int32_t>(ar_cur.w),
            };
            {
                const uint4 wr = *reinterpret_cast<const uint4*>(&sK[kk][swz_idx(kk, n_lds0)]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][0] = sdot4_i8(static_cast<int32_t>(wr.x), av[r], tmp[r][0]);
                    tmp[r][1] = sdot4_i8(static_cast<int32_t>(wr.y), av[r], tmp[r][1]);
                    tmp[r][2] = sdot4_i8(static_cast<int32_t>(wr.z), av[r], tmp[r][2]);
                    tmp[r][3] = sdot4_i8(static_cast<int32_t>(wr.w), av[r], tmp[r][3]);
                }
            }
            {
                const uint4 wr = *reinterpret_cast<const uint4*>(&sK[kk][swz_idx(kk, n_lds1)]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][4] = sdot4_i8(static_cast<int32_t>(wr.x), av[r], tmp[r][4]);
                    tmp[r][5] = sdot4_i8(static_cast<int32_t>(wr.y), av[r], tmp[r][5]);
                    tmp[r][6] = sdot4_i8(static_cast<int32_t>(wr.z), av[r], tmp[r][6]);
                    tmp[r][7] = sdot4_i8(static_cast<int32_t>(wr.w), av[r], tmp[r][7]);
                }
            }
        }

        const float4 qw4 = *reinterpret_cast<const float4*>(&s_qw[m_lds]);
        const float qw[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int32_t pos = (tmp[r][c] > 0) ? tmp[r][c] : 0;
                acc[r][c] = fmaf(static_cast<float>(pos), qw[r], acc[r][c]);
            }
        }

        if (has_next) {
            __syncthreads();
            store_q_head(q_pref0, q_pref1, qw_pref);
            __syncthreads();
        }
    }

    // Apply per-row k_sc once after the head loop (positive homogeneity of ReLU).
    float ks[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        ks[c] = s_k_sc[n_lds0 + static_cast<uint32_t>(c)];
    }

    const uint32_t cg = n_lds0 >> 5;
    const uint32_t bit_base = n_lds0 & 31u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t mr = m_lds + static_cast<uint32_t>(r);
        if (mr < m_count) {
            const uint32_t active_byte = (s_cand[mr][cg] >> bit_base) & 0xFFu;
            G_PTR(float) dst = out_sc + static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + (row0 + n_lds0);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (n_lds0 + static_cast<uint32_t>(c) < r_count) {
                    dst[c] = (((active_byte >> c) & 1u) != 0u)
                        ? (acc[r][c] * ks[c])
                        : -__builtin_huge_valf();
                }
            }
        }
    }
}

// Per-32 asymmetric INT8 compressed KV quantizer (matches repo-canonical hix2_kv_quant_group32_write).
// Record layout: [int8[head_dim], h2(scale, zero)[head_dim/32]] (576 B/row = 9x64B cachelines @ head_dim=512).
// Grid: (n_rows, ceil(head_dim / 256), 1), Block: (256, 1, 1) (8 Wave32 groups/WG).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_quant_i8_g32(Hix2Ds41KvQuantI8G32Args a) {
    const uint32_t row = blockIdx.x;
    const uint32_t grp = blockIdx.y * 8u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= a.n_rows || grp * 32u >= a.head_dim || (a.head_dim & 31u) != 0u) return;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : a.head_dim;
    const uint32_t rec_bytes = a.head_dim + 4u * (a.head_dim >> 5);
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va) +
        static_cast<uint64_t>(row) * src_stride + grp * 32u + lane;
    G_PTR(uint8_t) dst_rec = reinterpret_cast<G_PTR(uint8_t)>(a.dst_i8_va) +
        static_cast<uint64_t>(row) * rec_bytes;
    hix2_kv_quant_group32_write(hix2_h_bits2f(*src), grp, lane, a.head_dim, dst_rec);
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

// 8-head MQA Wave32 Sparse MLA Attention (FP16 or INT8 per-32 compressed KV gather + optional split-K).
// Phase 1 attends FP16 SWA window/recent keys; Phase 2 attends main_kv_va (FP16 or 576B/row INT8 per-32 sdot4).
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1), requires head_dim <= 512.
template <bool MainKvI8, bool SplitK, bool UseRing = false>
__device__ __forceinline__ void ds41_sparse_mla_mqa8_impl(
    uint64_t q_va,
    uint64_t window_va,
    uint64_t recent_kv_va,
    uint64_t main_kv_va,
    uint64_t selected_va,
    uint64_t sink_va,
    uint64_t out_va,
    uint64_t partial_o_va,
    uint64_t partial_lse_va,
    uint32_t m_tokens,
    uint32_t start_pos,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t window_cap,
    uint32_t ratio,
    uint32_t selected_k,
    uint32_t selected_stride,
    uint32_t prefill_kv_len,
    uint32_t split_k_in,
    float scale,
    uint64_t res_va = 0ull,
    uint32_t n_rows = 0u,
    uint32_t n_slots = 0u) {
    const uint32_t m = blockIdx.y;
    const uint32_t sp = SplitK ? blockIdx.z : 0u;
    const uint32_t split_k = SplitK ? ((split_k_in > 0u) ? split_k_in : 1u) : 1u;
    if (m >= m_tokens || head_dim > 512u || (MainKvI8 && (head_dim & 31u) != 0u)) return;
    if constexpr (SplitK) {
        if (sp >= split_k) return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t head = blockIdx.x * 8u + wave;

    const uint32_t cur_pos = start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < window_cap) ? (cur_pos + 1u) : window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(selected_va) + static_cast<uint64_t>(m) * selected_stride)
        : nullptr;
    const uint32_t sel_avail = (ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / ratio) : 0u;
    const uint32_t sel_count = (sel_avail < selected_k) ? sel_avail : selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    uint32_t k_start = 0u;
    uint32_t k_end = total_keys;
    if constexpr (SplitK) {
        int kt0 = 0;
        int kt1 = 0;
        hix2_kir::kir_split_k_range(static_cast<int>(total_keys), static_cast<int>(split_k), static_cast<int>(sp), kt0, kt1);
        k_start = static_cast<uint32_t>(kt0);
        k_end = static_cast<uint32_t>(kt1);
        if (split_k > 1u && k_start >= k_end) {
            if (lane == 0u && head < n_heads) {
                const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * n_heads + head;
                reinterpret_cast<G_PTR(float2)>(partial_lse_va)[lse_idx] = make_float2(-1.0e30f, 0.0f);
            }
            return;
        }
    }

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
        if (head < n_heads && d + 3u < head_dim) {
            G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(q_va) +
                (static_cast<uint64_t>(m) * n_heads + head) * head_dim;
            qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    __shared__ alignas(16) union {
        uint2 k_f16[8][128];
        struct {
            uint32_t k_i8[8][128];
            uint32_t k_meta[8][16];
        } i8;
    } s_u;
    __shared__ uint8_t s_valid[8];

    // Phase 1: FP16 SWA window / recent KV keys in [swa_lo, swa_hi).
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(window_va);
    G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(recent_kv_va);

    for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += 8u) {
        const uint32_t k_idx = k_base + wave;
        G_CPTR(uint16_t) key_row = nullptr;
        if (k_idx < swa_hi) {
            const uint32_t kpos = swa_first + k_idx;
            if (prefill_kv_len > 0u && kpos >= start_pos) {
                key_row = rec_ptr + static_cast<uint64_t>(kpos - start_pos) * head_dim;
            } else {
                key_row = win_ptr + static_cast<uint64_t>(kpos % window_cap) * head_dim;
            }
        }
        if (lane == 0u) s_valid[wave] = (key_row != nullptr) ? 1u : 0u;
        if (key_row != nullptr) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                uint2 kv_load = make_uint2(0u, 0u);
                if (d + 3u < head_dim) {
                    kv_load = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
                }
                s_u.k_f16[wave][static_cast<uint32_t>(b) * 32u + lane] = kv_load;
            }
        }
        __syncthreads();

        if (head < n_heads) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < 8u) ? rem : 8u;
            for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                if (s_valid[kt] == 0u) continue;
                float dot = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint2 kv = s_u.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                    dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                }
                const float score = hix2_wave_sum_f32(dot) * scale;
                const float next_high = fmaxf(high, score);
                const float corr = ds41_exp_f32(high - next_high);
                const float p = ds41_exp_f32(score - next_high);
                denom = denom * corr + p;
                high = next_high;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint2 kv = s_u.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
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

    // Phase 2: Compressed main_kv_va keys in [sel_lo, sel_hi) (FP16 or INT8 per-32 sdot4).
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;

    if (sel_lo < sel_hi && main_kv_va != 0ull && sel_ptr != nullptr) {
        if constexpr (!MainKvI8) {
            G_CPTR(uint16_t) main_ptr = reinterpret_cast<G_CPTR(uint16_t)>(main_kv_va);
            for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 8u) {
                const uint32_t s_idx = s_base + wave;
                G_CPTR(uint16_t) key_row = nullptr;
                if (s_idx < sel_hi) {
                    const int32_t crow = sel_ptr[s_idx];
                    if constexpr (UseRing) {
                        if (crow >= 0 && static_cast<uint32_t>(crow) < n_rows && res_va != 0ull) {
                            const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(res_va)[crow];
                            if (slot >= 0 && static_cast<uint32_t>(slot) < n_slots) {
                                key_row = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(slot)) * head_dim;
                            }
                        }
                    } else {
                        if (crow >= 0) {
                            key_row = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * head_dim;
                        }
                    }
                }
                if (lane == 0u) s_valid[wave] = (key_row != nullptr) ? 1u : 0u;
                if (key_row != nullptr) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                        uint2 kv_load = make_uint2(0u, 0u);
                        if (d + 3u < head_dim) {
                            kv_load = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
                        }
                        s_u.k_f16[wave][static_cast<uint32_t>(b) * 32u + lane] = kv_load;
                    }
                }
                __syncthreads();

                if (head < n_heads) {
                    const uint32_t rem = sel_hi - s_base;
                    const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                    float tile_scores[8];
                    float tile_high = high;
                    uint32_t valid_mask = 0u;
                    #pragma unroll
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        if (kt >= n_kt || s_valid[kt] == 0u) continue;
                        valid_mask |= (1u << kt);
                        float dot = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint2 kv = s_u.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                            dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                            dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                        }
                        const float score = hix2_wave_sum_f32(dot) * scale;
                        tile_scores[kt] = score;
                        tile_high = fmaxf(tile_high, score);
                    }
                    if (valid_mask != 0u) {
                        if (tile_high > high) {
                            const float tile_corr = ds41_exp_f32(high - tile_high);
                            denom *= tile_corr;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) acc[i] *= tile_corr;
                            high = tile_high;
                        }
                        #pragma unroll
                        for (uint32_t kt = 0u; kt < 8u; ++kt) {
                            if ((valid_mask & (1u << kt)) == 0u) continue;
                            const float p = ds41_exp_f32(tile_scores[kt] - high);
                            denom += p;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint2 kv = s_u.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                                float k0, k1, k2, k3;
                                hix2_unpack_h2_word(kv.x, k0, k1);
                                hix2_unpack_h2_word(kv.y, k2, k3);
                                acc[b * 4 + 0] = fmaf(p, k0, acc[b * 4 + 0]);
                                acc[b * 4 + 1] = fmaf(p, k1, acc[b * 4 + 1]);
                                acc[b * 4 + 2] = fmaf(p, k2, acc[b * 4 + 2]);
                                acc[b * 4 + 3] = fmaf(p, k3, acc[b * 4 + 3]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Quantize Q per-32 groups on the fly (8 lanes per group, 4 elements/lane).
            // Since k_sc and k_zp are uniform across each 8-lane group, precomputing each lane's
            // own q_lane_sum eliminates all 12 inner group shuffles during Q@K.
            int32_t q_i8[4] = { 0, 0, 0, 0 };
            float q_sc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float q_lane_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float zp_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (head < n_heads) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qp[b].x, q0, q1);
                    hix2_unpack_h2_word(qp[b].y, q2, q3);
                    float fsum_unused = 0.0f;
                    const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fsum_unused));
                    q_sc[b] = amax * (1.0f / 127.0f);
                    q_lane_sum[b] = (q0 + q1) + (q2 + q3);
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    q_i8[b] = static_cast<int32_t>(hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv));
                }
            }

            const uint32_t rec_bytes = head_dim + 4u * (head_dim >> 5);
            const uint32_t n_u4 = head_dim >> 4;
            const uint32_t n_grp = head_dim >> 5;
            G_CPTR(uint8_t) main_i8_ptr = reinterpret_cast<G_CPTR(uint8_t)>(main_kv_va);

            for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 8u) {
                const uint32_t s_idx = s_base + wave;
                G_CPTR(uint8_t) key_rec = nullptr;
                if (s_idx < sel_hi) {
                    const int32_t crow = sel_ptr[s_idx];
                    if constexpr (UseRing) {
                        if (crow >= 0 && static_cast<uint32_t>(crow) < n_rows && res_va != 0ull) {
                            const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(res_va)[crow];
                            if (slot >= 0 && static_cast<uint32_t>(slot) < n_slots) {
                                key_rec = main_i8_ptr + static_cast<uint64_t>(static_cast<uint32_t>(slot)) * rec_bytes;
                            }
                        }
                    } else {
                        if (crow >= 0) {
                            key_rec = main_i8_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * rec_bytes;
                        }
                    }
                }
                if (lane == 0u) s_valid[wave] = (key_rec != nullptr) ? 1u : 0u;
                if (key_rec != nullptr) {
                    if ((head_dim & 127u) == 0u) {
                        if (lane < n_u4) {
                            const uint4 kv4 = reinterpret_cast<G_CPTR(uint4)>(key_rec)[lane];
                            *reinterpret_cast<uint4*>(&s_u.i8.k_i8[wave][lane * 4u]) = kv4;
                        }
                    } else {
                        const uint32_t n_u32 = head_dim >> 2;
                        for (uint32_t wi = lane; wi < n_u32; wi += kDs41WaveSize) {
                            s_u.i8.k_i8[wave][wi] = reinterpret_cast<G_CPTR(uint32_t)>(key_rec)[wi];
                        }
                    }
                    if (lane < n_grp) {
                        s_u.i8.k_meta[wave][lane] = reinterpret_cast<G_CPTR(uint32_t)>(key_rec + head_dim)[lane];
                    }
                }
                __syncthreads();

                if (head < n_heads) {
                    const uint32_t rem = sel_hi - s_base;
                    const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                    const uint32_t g_in_b = lane >> 3;
                    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 4u) {
                        const uint32_t sub_rem = n_kt - kt_base;
                        const uint32_t n_sub = (sub_rem < 4u) ? sub_rem : 4u;
                        float tile_scores[4];
                        float tile_high = high;
                        uint32_t valid_mask = 0u;
                        #pragma unroll
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const uint32_t kt = kt_base + s;
                            if (s >= n_sub || s_valid[kt] == 0u) continue;
                            valid_mask |= (1u << s);
                            float d_acc = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                                if (d + 3u < head_dim) {
                                    const uint32_t kw = s_u.i8.k_i8[kt][static_cast<uint32_t>(b) * 32u + lane];
                                    const uint32_t km = s_u.i8.k_meta[kt][static_cast<uint32_t>(b) * 4u + g_in_b];
                                    float k_sc = 0.0f, k_zp = 0.0f;
                                    hix2_unpack_h2_word(km, k_sc, k_zp);
                                    const int32_t gd = sdot4_i8(q_i8[b], static_cast<int32_t>(kw), 0);
                                    d_acc = fmaf(k_zp, q_lane_sum[b], fmaf(q_sc[b] * k_sc, static_cast<float>(gd), d_acc));
                                }
                            }
                            const float score_v = hix2_wave_sum_f32(d_acc) * scale;
                            const float score = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, score_v)));
                            tile_scores[s] = score;
                            tile_high = fmaxf(tile_high, score);
                        }
                        if (valid_mask != 0u) {
                            if (tile_high > high) {
                                const float tile_corr = ds41_exp_f32(high - tile_high);
                                denom *= tile_corr;
                                #pragma unroll
                                for (int i = 0; i < 16; ++i) acc[i] *= tile_corr;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) zp_acc[b] *= tile_corr;
                                high = tile_high;
                            }
                            #pragma unroll
                            for (uint32_t s = 0u; s < 4u; ++s) {
                                if ((valid_mask & (1u << s)) == 0u) continue;
                                const uint32_t kt = kt_base + s;
                                const float p = ds41_exp_f32(tile_scores[s] - high);
                                denom += p;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                                    if (d + 3u < head_dim) {
                                        const uint32_t kw = s_u.i8.k_i8[kt][static_cast<uint32_t>(b) * 32u + lane];
                                        const uint32_t km = s_u.i8.k_meta[kt][static_cast<uint32_t>(b) * 4u + g_in_b];
                                        float k_sc = 0.0f, k_zp = 0.0f;
                                        hix2_unpack_h2_word(km, k_sc, k_zp);
                                        const float p_sc = p * k_sc;
                                        zp_acc[b] = fmaf(p, k_zp, zp_acc[b]);
                                        const float v0 = static_cast<float>(static_cast<int8_t>(kw & 0xFFu));
                                        const float v1 = static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu));
                                        const float v2 = static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu));
                                        const float v3 = static_cast<float>(static_cast<int8_t>((kw >> 24) & 0xFFu));
                                        acc[b * 4 + 0] = fmaf(p_sc, v0, acc[b * 4 + 0]);
                                        acc[b * 4 + 1] = fmaf(p_sc, v1, acc[b * 4 + 1]);
                                        acc[b * 4 + 2] = fmaf(p_sc, v2, acc[b * 4 + 2]);
                                        acc[b * 4 + 3] = fmaf(p_sc, v3, acc[b * 4 + 3]);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
            if (head < n_heads) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                    if (d + 3u < head_dim) {
                        const float zb = zp_acc[b];
                        acc[b * 4 + 0] += zb;
                        acc[b * 4 + 1] += zb;
                        acc[b * 4 + 2] += zb;
                        acc[b * 4 + 3] += zb;
                    }
                }
            }
        }
    }

    if (head >= n_heads) return;

    if constexpr (SplitK) {
        if (split_k > 1u) {
            const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * n_heads + head;
            reinterpret_cast<G_PTR(float2)>(partial_lse_va)[lse_idx] = (denom > 0.0f)
                ? make_float2(high, denom)
                : make_float2(-1.0e30f, 0.0f);
            if (denom > 0.0f) {
                G_PTR(float) po_row = reinterpret_cast<G_PTR(float)>(partial_o_va) +
                    lse_idx * static_cast<uint64_t>(head_dim);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                    if (d + 3u < head_dim) {
                        *reinterpret_cast<G_PTR(float4)>(po_row + d) = make_float4(
                            acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
                    }
                }
            }
            return;
        }
    }

    const float sink_val = reinterpret_cast<G_CPTR(float)>(sink_va)[head];
    const float max_high = fmaxf(high, sink_val);
    const float corr_w = (denom > 0.0f) ? ds41_exp_f32(high - max_high) : 0.0f;
    const float tot_denom = ds41_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(out_va) +
        (static_cast<uint64_t>(m) * n_heads + head) * head_dim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
        if (d + 3u < head_dim) {
            uint2 out_u2;
            out_u2.x = static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 0] * scale_out)) |
                       (static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 1] * scale_out)) << 16);
            out_u2.y = static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 2] * scale_out)) |
                       (static_cast<uint32_t>(hix2_f2h_bits(acc[b * 4 + 3] * scale_out)) << 16);
            *reinterpret_cast<G_PTR(uint2)>(out_row + d) = out_u2;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_mqa8(Hix2Ds41SparseMlaArgs a) {
    ds41_sparse_mla_mqa8_impl<false, false>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        0ull, 0ull,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, 1u, a.scale);
}

// Split-K 8-head MQA Sparse MLA (FP16 main_kv_va). Set grid.z = split_k (16/32/72 for TP=8 n_heads_loc=8).
// Note: if pad0 has HIX2_DS41_MLA_FLAG_MAIN_KV_I8 set, prefer hix2_ds41_sparse_mla_mqa8_splitk_i8.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_mqa8_splitk(Hix2Ds41SparseMlaMqaArgs a) {
    ds41_sparse_mla_mqa8_impl<false, true>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        a.partial_o_va, a.partial_lse_va,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, a.split_k, a.scale);
}

// Split-K 8-head MQA Sparse MLA with INT8 per-32 compressed main_kv_va gather (576 B/row @ head_dim=512).
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
#if defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
void hix2_ds41_sparse_mla_mqa8_splitk_i8(Hix2Ds41SparseMlaMqaArgs a) {
    ds41_sparse_mla_mqa8_impl<true, true>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        a.partial_o_va, a.partial_lse_va,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, a.split_k, a.scale);
}

// Ring-indirect Split-K 8-head MQA Sparse MLA (FP16 VRAM ring via res_va[crow]).
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_mqa8_splitk_ring(Hix2Ds41SparseMlaMqaRingArgs a) {
    ds41_sparse_mla_mqa8_impl<false, true, true>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        a.partial_o_va, a.partial_lse_va,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, a.split_k, a.scale,
        a.res_va, a.n_rows, a.n_slots);
}

// Ring-indirect Split-K 8-head MQA Sparse MLA (INT8 per-32 VRAM ring via res_va[crow]).
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
#if defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
void hix2_ds41_sparse_mla_mqa8_splitk_i8_ring(Hix2Ds41SparseMlaMqaRingArgs a) {
    ds41_sparse_mla_mqa8_impl<true, true, true>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        a.partial_o_va, a.partial_lse_va,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, a.split_k, a.scale,
        a.res_va, a.n_rows, a.n_slots);
}

// Split-K online-softmax combine across split_k chunks + attention sink (matches Metal ABI & layout).
// Grid: (n_heads, m_tokens, 1), Block: (256, 1, 1). Supports any head_dim <= 512 (even), split_k <= 128 cached in LDS.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_splitk_reduce(Hix2Ds41SparseMlaMqaArgs a) {
    const uint32_t head = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;
    if (head >= a.n_heads || m >= a.m_tokens || a.head_dim > 512u || (a.head_dim & 1u) != 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    G_CPTR(float2) lse_ptr = reinterpret_cast<G_CPTR(float2)>(a.partial_lse_va) +
        static_cast<uint64_t>(m) * split_k * a.n_heads + head;

    __shared__ float s_w[kDs41MlaMaxSplitKLds];
    __shared__ float s_red[kDs41Waves256];
    __shared__ float s_max_h;
    __shared__ float s_inv_d;

    if (split_k <= kDs41MlaMaxSplitKLds) {
        float l_max = sink_val;
        if (tid < split_k) {
            const float2 lse = lse_ptr[static_cast<uint64_t>(tid) * a.n_heads];
            if (lse.y > 0.0f) l_max = fmaxf(l_max, lse.x);
        }
        l_max = hix2_wave_max_f32(l_max);
        if (lane == 0u) s_red[wave] = l_max;
        __syncthreads();
        if (tid == 0u) {
            float mx = sink_val;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) mx = fmaxf(mx, s_red[w]);
            s_max_h = mx;
        }
        __syncthreads();
        const float max_h = s_max_h;
        float w_sum = 0.0f;
        if (tid < split_k) {
            const float2 lse = lse_ptr[static_cast<uint64_t>(tid) * a.n_heads];
            if (lse.y > 0.0f) {
                const float wt = ds41_exp_f32(lse.x - max_h);
                s_w[tid] = wt;
                w_sum = lse.y * wt;
            } else {
                s_w[tid] = 0.0f;
            }
        }
        w_sum = hix2_wave_sum_f32(w_sum);
        if (lane == 0u) s_red[wave] = w_sum;
        __syncthreads();
        if (tid == 0u) {
            float tot_d = ds41_exp_f32(sink_val - max_h);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot_d += s_red[w];
            s_inv_d = 1.0f / tot_d;
        }
        __syncthreads();

        const uint32_t d0 = tid * 2u;
        if (d0 + 1u < a.head_dim) {
            G_CPTR(float) po_base = reinterpret_cast<G_CPTR(float)>(a.partial_o_va) +
                (static_cast<uint64_t>(m) * split_k * a.n_heads + head) * a.head_dim;
            const uint64_t sp_stride = static_cast<uint64_t>(a.n_heads) * a.head_dim;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            for (uint32_t s = 0u; s < split_k; ++s) {
                const float wt = s_w[s];
                if (wt > 0.0f) {
                    const float2 pv = *reinterpret_cast<G_CPTR(float2)>(po_base + static_cast<uint64_t>(s) * sp_stride + d0);
                    acc0 = fmaf(pv.x, wt, acc0);
                    acc1 = fmaf(pv.y, wt, acc1);
                }
            }
            const float inv_d = s_inv_d;
            G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
                (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
            out_row[d0 + 0u] = hix2_f2h_bits(acc0 * inv_d);
            out_row[d0 + 1u] = hix2_f2h_bits(acc1 * inv_d);
        }
    } else {
        const uint32_t d0 = tid * 2u;
        if (d0 + 1u >= a.head_dim) return;
        float max_h = sink_val;
        for (uint32_t s = 0u; s < split_k; ++s) {
            const float2 lse = lse_ptr[static_cast<uint64_t>(s) * a.n_heads];
            if (lse.y > 0.0f) max_h = fmaxf(max_h, lse.x);
        }
        float tot_d = ds41_exp_f32(sink_val - max_h);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        G_CPTR(float) po_base = reinterpret_cast<G_CPTR(float)>(a.partial_o_va) +
            (static_cast<uint64_t>(m) * split_k * a.n_heads + head) * a.head_dim;
        const uint64_t sp_stride = static_cast<uint64_t>(a.n_heads) * a.head_dim;
        for (uint32_t s = 0u; s < split_k; ++s) {
            const float2 lse = lse_ptr[static_cast<uint64_t>(s) * a.n_heads];
            if (lse.y > 0.0f) {
                const float wt = ds41_exp_f32(lse.x - max_h);
                tot_d += lse.y * wt;
                const float2 pv = *reinterpret_cast<G_CPTR(float2)>(po_base + static_cast<uint64_t>(s) * sp_stride + d0);
                acc0 = fmaf(pv.x, wt, acc0);
                acc1 = fmaf(pv.y, wt, acc1);
            }
        }
        const float inv_d = 1.0f / tot_d;
        G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
            (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
        out_row[d0 + 0u] = hix2_f2h_bits(acc0 * inv_d);
        out_row[d0 + 1u] = hix2_f2h_bits(acc1 * inv_d);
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
