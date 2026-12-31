// HIX2-KIR: DeepSeek-V4.1 Sparse MLA (YaRN tail RoPE, SWA Window, 2:1 Compressor, Indexer Top-K, Sparse Attention)
#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_dsv41_comm.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_sched.h"
#include "hix2_kir_ds41_indexer_narrow.h"

namespace {

// Workgroup LDS-only barrier without global/L0 cache invalidation (__syncthreads emits
// buffer_gl0_inv + s_waitcnt_vscnt on RDNA1/2, flushing CU L0 cache on every pure-LDS tile).
__device__ __forceinline__ void ds41_mla_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}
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

// Dense indexer BM32xBN64 H_TILE=4 tile geometry (25,604 B LDS <= 1/2 CU LDS -> 2 WGs/CU on gfx1030).
constexpr uint32_t kDs41IdxFastBM = 32u;
constexpr uint32_t kDs41IdxFastBN = 64u;
constexpr uint32_t kDs41IdxFastHTile = 4u;
constexpr uint32_t kDs41IdxFastWarpM = 2u;
constexpr uint32_t kDs41IdxFastWarpN = 4u;
constexpr uint32_t kDs41TopkCoarseBlocks = 256u;
static_assert(kDs41IdxFastBM == HIX2_DS41_IDX_FAST_BM && kDs41IdxFastBN == HIX2_DS41_IDX_FAST_BN &&
              kDs41IdxFastHTile == HIX2_DS41_IDX_FAST_HTILE, "indexer fast tile ABI mismatch");
static_assert(kDs41TopkCoarseBlocks == HIX2_DS41_TOPK_COARSE_BLOCKS, "topk coarse block ABI mismatch");
static_assert(kDs41IdxFastWarpM * kDs41IdxFastWarpN == kDs41Waves256, "indexer fast warp grid");
static_assert((kDs41IdxK4 * kDs41IdxFastBN + kDs41IdxFastHTile * kDs41IdxK4 * kDs41IdxFastBM) * sizeof(uint32_t)
              + (kDs41IdxFastHTile * kDs41IdxFastBM + kDs41IdxFastBN) * sizeof(float)
              + kDs41IdxFastBM * (kDs41IdxFastBN / 32u) * sizeof(uint32_t) + sizeof(uint32_t)
              <= static_cast<uint32_t>(hix2_kir::kTargetArch.lds_per_cu_bytes) / 2u,
              "indexer BM32xBN64 H4 LDS exceeds 1/2 CU budget");

// Sparse MLA MQA wave-tiled limits (bounded by ABI head_dim <= 512).
constexpr uint32_t kDs41MlaMaxHeadDim = 512u;
constexpr uint32_t kDs41MlaWordsPerLaneBlock = kDs41WaveSize * 4u;
constexpr uint32_t kDs41MlaBlocks = kDs41MlaMaxHeadDim / kDs41MlaWordsPerLaneBlock;
constexpr uint32_t kDs41MlaI8GroupSize = 32u;
constexpr uint32_t kDs41MlaI8MaxGroups = kDs41MlaMaxHeadDim / kDs41MlaI8GroupSize;
constexpr uint32_t kDs41MlaMaxSplitKLds = 128u;
// Double-buffered MLA shared-memory storage specialized by KV precision:
// INT8 g32 allocates 12,304 B (~12 KiB -> still 4 WGs/CU = 16w/SIMD on RDNA2/3), avoiding FP16 union inflation.
// Pre-unpacking h2(scale, zero) once into LDS (k_sc_zp for QK, k_sc_zp_u8 = k_zp - 128*k_sc for ubyte PV)
// removes repeated per-head/per-pass hix2_unpack_h2_word conversions without adding persistent VGPRs.
template <bool MainKvI8>
struct Ds41MlaSmem;

template <>
struct Ds41MlaSmem<false> {
    alignas(16) uint2 k_f16[2][8][128];
    uint8_t valid[2][8];
};

template <>
struct Ds41MlaSmem<true> {
    alignas(16) union {
        uint2 k_f16[8][128];
        struct {
            uint32_t k_i8[2][8][128];
            float2 k_sc_zp[2][8][16];
            float2 k_sc_zp_u8[2][8][16];
        } i8;
    } u;
    uint8_t valid[2][8];
};
static_assert(sizeof(Ds41MlaSmem<true>) <= 14u * 1024u, "INT8 MLA double-buffered LDS exceeds 14 KiB");
static_assert(sizeof(Ds41MlaSmem<false>) <= 18u * 1024u, "FP16 MLA double-buffered LDS exceeds 18 KiB");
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
    ds41_mla_lds_barrier();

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
    ds41_mla_lds_barrier();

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
    ds41_mla_lds_barrier();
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
        ds41_mla_lds_barrier();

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
        ds41_mla_lds_barrier();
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

__device__ __forceinline__ uint32_t ds41_wave_max_u32(uint32_t v) {
    uint32_t o;
    o = hix2_shfl_xor_u32<16>(v); v = (o > v) ? o : v;
    o = hix2_shfl_xor_u32<8>(v);  v = (o > v) ? o : v;
    o = hix2_shfl_xor_u32<4>(v);  v = (o > v) ? o : v;
    o = hix2_shfl_xor_u32<2>(v);  v = (o > v) ? o : v;
    o = hix2_shfl_xor_u32<1>(v);  v = (o > v) ? o : v;
    return v;
}

__device__ __forceinline__ uint32_t ds41_wave_min_u32(uint32_t v) {
    uint32_t o;
    o = hix2_shfl_xor_u32<16>(v); v = (o < v) ? o : v;
    o = hix2_shfl_xor_u32<8>(v);  v = (o < v) ? o : v;
    o = hix2_shfl_xor_u32<4>(v);  v = (o < v) ? o : v;
    o = hix2_shfl_xor_u32<2>(v);  v = (o < v) ? o : v;
    o = hix2_shfl_xor_u32<1>(v);  v = (o < v) ? o : v;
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();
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
    ds41_mla_lds_barrier();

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
            ds41_mla_lds_barrier();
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
        ds41_mla_lds_barrier();
    }
}

struct Ds41TopkShared {
    union {
        uint32_t hist[kDs41TopkHistBins];
        int32_t sort_buf[kDs41TopkLdsSortCap];
    } u;
    uint16_t bmax_hi[kDs41TopkCoarseBlocks];
    uint16_t bmin_hi[kDs41TopkCoarseBlocks];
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
                        ds41_mla_lds_barrier();
                        base_slot = s_wh;
                        for (uint32_t j = tid; j < tail_len; j += kDs41Block256) {
                            if (base_slot + j < out_cand_cap) {
                                out_cand_idx[base_slot + j] = static_cast<int32_t>(last_r0 + j);
                            }
                        }
                        ds41_mla_lds_barrier();
                    }

                    const uint32_t rem_target = (target_b > 0u) ? (target_b - 1u) : 0u;
                    if (rem_target > 0u) {
                        if (tid == 0u) { s_krem = rem_target; s_early = 0u; }
                        for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
                        ds41_mla_lds_barrier();
                        for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                            const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                            if (key != 0u) atomicAdd(&s_u.hist[key >> kDs41TopkShift1], 1u);
                        }
                        ds41_mla_lds_barrier();
                        ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                        const uint32_t b1 = s_win;

                        uint32_t thresh_ord = 0u;
                        if (s_early == 0u) {
                            const uint32_t b1_rem = s_krem;
                            const uint32_t b1_cnt = s_u.hist[b1];
                            ds41_mla_lds_barrier();
                            if (b1_cnt == b1_rem) {
                                thresh_ord = (b1 << kDs41TopkShift1);
                            } else {
                                for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
                                ds41_mla_lds_barrier();
                                for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                                    const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                    if ((key >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(key >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                                }
                                ds41_mla_lds_barrier();
                                ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                                const uint32_t b2 = s_win;
                                const uint32_t b2_cnt = s_u.hist[b2];
                                const uint32_t b2_rem = s_krem;
                                ds41_mla_lds_barrier();
                                if (s_early != 0u) {
                                    thresh_ord = 0u;
                                } else if (b2_cnt == b2_rem || b2_cnt <= 1u) {
                                    thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2);
                                } else {
                                    const uint32_t p2 = (b1 << kDs41TopkRadixBits) | b2;
                                    s_u.hist[tid] = 0u;
                                    ds41_mla_lds_barrier();
                                    for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                                        const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                        if ((key >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[key & kDs41TopkLsbMask], 1u);
                                    }
                                    ds41_mla_lds_barrier();
                                    ds41_pick_radix_bucket_desc<kDs41TopkLsbPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                                    thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2) | s_win;
                                }
                            }
                        }

                        if (tid == 0u) s_emit = 0u;
                        ds41_mla_lds_barrier();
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
                        ds41_mla_lds_barrier();

                        const uint32_t emit_b = s_emit;
                        if (emit_b < rem_target) {
                            const uint32_t need_b = rem_target - emit_b;
                            const uint32_t raw_bb = (last_b + kDs41TopkHistBins - 1u) >> kDs41TopkRadixBits;
                            const uint32_t blk_B = (raw_bb > 0u) ? raw_bb : 1u;
                            for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
                            ds41_mla_lds_barrier();
                            for (uint32_t b = tid; b < last_b; b += kDs41Block256) {
                                const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, bs, count));
                                if (key == thresh_ord) atomicAdd(&s_u.hist[b / blk_B], 1u);
                            }
                            ds41_mla_lds_barrier();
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
                                    ds41_mla_lds_barrier();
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
            ds41_mla_lds_barrier();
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
                ds41_mla_lds_barrier();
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

    // Pass 1: MSB radix bits -> kDs41TopkHistBins buckets + zero-atomic Wave32 coarse block-max/min (top-16 bits).
    // 1 coarse block spans block_v4 float4s (e.g. 128 floats = 32 float4s = 1 Wave32 at 32K),
    // keeping reads 100% coalesced while letting Passes 2/3/4/5 skip ~90-99% of HBM traffic.
    const bool use_coarse = (eff_n >= 1024u);
    const uint32_t eff_n4 = (eff_n + 3u) >> 2;
    const uint32_t block_v4_raw = use_coarse ? ((eff_n4 + kDs41TopkCoarseBlocks - 1u) / kDs41TopkCoarseBlocks) : 0u;
    const uint32_t block_v4 = (block_v4_raw > 0u) ? block_v4_raw : 1u;
    const uint32_t n_coarse = use_coarse ? ((n4 + block_v4 - 1u) / block_v4) : 0u;
    const uint32_t block_rows = block_v4 << 2;
    const uint32_t n_coarse_gen = use_coarse ? ((eff_n + block_rows - 1u) / block_rows) : 0u;

    auto block_overlaps_range = [&](uint32_t b, uint32_t lo_hi, uint32_t hi_hi) __attribute__((always_inline)) -> bool {
        return !(static_cast<uint32_t>(smem.bmax_hi[b]) < lo_hi || static_cast<uint32_t>(smem.bmin_hi[b]) > hi_hi);
    };

    if (tid == 0u) { s_krem = k_sel; s_early = 0u; }
    for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
    ds41_mla_lds_barrier();
    if (sc_aligned4) {
        if (use_coarse) {
            for (uint32_t b = wave; b < n_coarse; b += kDs41Waves256) {
                const uint32_t v0 = b * block_v4;
                const uint32_t v1 = (v0 + block_v4 < n4) ? (v0 + block_v4) : n4;
                uint32_t bmx = 0u;
                uint32_t bmn = 0xFFFFFFFFu;
                for (uint32_t i4 = v0 + lane; i4 < v1; i4 += kDs41WaveSize) {
                    const float4 v = sc4[i4];
                    const uint32_t k0 = ds41_score_ord(v.x); if (k0 != 0u) atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
                    const uint32_t k1 = ds41_score_ord(v.y); if (k1 != 0u) atomicAdd(&s_u.hist[k1 >> kDs41TopkShift1], 1u);
                    const uint32_t k2 = ds41_score_ord(v.z); if (k2 != 0u) atomicAdd(&s_u.hist[k2 >> kDs41TopkShift1], 1u);
                    const uint32_t k3 = ds41_score_ord(v.w); if (k3 != 0u) atomicAdd(&s_u.hist[k3 >> kDs41TopkShift1], 1u);
                    const uint32_t mx01 = (k0 > k1) ? k0 : k1;
                    const uint32_t mx23 = (k2 > k3) ? k2 : k3;
                    const uint32_t mn01 = (k0 < k1) ? k0 : k1;
                    const uint32_t mn23 = (k2 < k3) ? k2 : k3;
                    const uint32_t lmx = (mx01 > mx23) ? mx01 : mx23;
                    const uint32_t lmn = (mn01 < mn23) ? mn01 : mn23;
                    if (lmx > bmx) bmx = lmx;
                    if (lmn < bmn) bmn = lmn;
                }
                if (b + 1u == n_coarse) {
                    for (uint32_t r = (n4 << 2) + lane; r < eff_n; r += kDs41WaveSize) {
                        const uint32_t k0 = ds41_score_ord(sc[r]);
                        if (k0 != 0u) atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
                        if (k0 > bmx) bmx = k0;
                        if (k0 < bmn) bmn = k0;
                    }
                }
                bmx = ds41_wave_max_u32(bmx);
                bmn = ds41_wave_min_u32(bmn);
                if (lane == 0u) {
                    smem.bmax_hi[b] = static_cast<uint16_t>(bmx >> 16);
                    smem.bmin_hi[b] = static_cast<uint16_t>((bmn <= bmx) ? (bmn >> 16) : 0xFFFFu);
                }
            }
        } else {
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
        }
    } else if (use_coarse) {
        for (uint32_t b = wave; b < n_coarse_gen; b += kDs41Waves256) {
            const uint32_t j0 = b * block_rows;
            const uint32_t j1 = (j0 + block_rows < eff_n) ? (j0 + block_rows) : eff_n;
            uint32_t bmx = 0u;
            uint32_t bmn = 0xFFFFFFFFu;
            for (uint32_t j = j0 + lane; j < j1; j += kDs41WaveSize) {
                int32_t row = 0;
                uint32_t k0 = 0u;
                if (read_cand_entry(j, row, k0) && k0 != 0u) {
                    atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
                }
                if (k0 > bmx) bmx = k0;
                if (k0 < bmn) bmn = k0;
            }
            bmx = ds41_wave_max_u32(bmx);
            bmn = ds41_wave_min_u32(bmn);
            if (lane == 0u) {
                smem.bmax_hi[b] = static_cast<uint16_t>(bmx >> 16);
                smem.bmin_hi[b] = static_cast<uint16_t>((bmn <= bmx) ? (bmn >> 16) : 0xFFFFu);
            }
        }
    } else {
        for (uint32_t j = tid; j < eff_n; j += kDs41Block256) {
            int32_t row = 0;
            uint32_t k0 = 0u;
            if (read_cand_entry(j, row, k0) && k0 != 0u) atomicAdd(&s_u.hist[k0 >> kDs41TopkShift1], 1u);
        }
    }
    ds41_mla_lds_barrier();
    ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
    const uint32_t b1 = s_win;

    // Pass 2: Next MSB radix bits (coarse-pruned; early-stops if b1 count == rem_k).
    uint32_t thresh_ord = 0u;
    if (s_early == 0u) {
        const uint32_t b1_cnt = s_u.hist[b1];
        const uint32_t b1_rem = s_krem;
        ds41_mla_lds_barrier();
        if (b1_cnt == b1_rem) {
            thresh_ord = (b1 << kDs41TopkShift1);
        } else {
            const uint32_t b1_lo_hi = (b1 << (kDs41TopkShift1 - 16u));
            const uint32_t b1_hi_hi = b1_lo_hi | ((1u << (kDs41TopkShift1 - 16u)) - 1u);
            for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
            ds41_mla_lds_barrier();
            if (sc_aligned4) {
                if (use_coarse) {
                    for (uint32_t b = wave; b < n_coarse; b += kDs41Waves256) {
                        if (!block_overlaps_range(b, b1_lo_hi, b1_hi_hi)) continue;
                        const uint32_t v0 = b * block_v4;
                        const uint32_t v1 = (v0 + block_v4 < n4) ? (v0 + block_v4) : n4;
                        for (uint32_t i4 = v0 + lane; i4 < v1; i4 += kDs41WaveSize) {
                            const float4 v = sc4[i4];
                            const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k0 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                            const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k1 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                            const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k2 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                            const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k3 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                        }
                        if (b + 1u == n_coarse) {
                            for (uint32_t r = (n4 << 2) + lane; r < eff_n; r += kDs41WaveSize) {
                                const uint32_t k0 = ds41_score_ord(sc[r]);
                                if ((k0 >> kDs41TopkShift1) == b1) atomicAdd(&s_u.hist[(k0 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                            }
                        }
                    }
                } else {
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
                }
            } else if (use_coarse) {
                for (uint32_t b = wave; b < n_coarse_gen; b += kDs41Waves256) {
                    if (!block_overlaps_range(b, b1_lo_hi, b1_hi_hi)) continue;
                    const uint32_t j0 = b * block_rows;
                    const uint32_t j1 = (j0 + block_rows < eff_n) ? (j0 + block_rows) : eff_n;
                    for (uint32_t j = j0 + lane; j < j1; j += kDs41WaveSize) {
                        int32_t row = 0;
                        uint32_t k0 = 0u;
                        if (read_cand_entry(j, row, k0) && (k0 >> kDs41TopkShift1) == b1) {
                            atomicAdd(&s_u.hist[(k0 >> kDs41TopkShift2) & kDs41TopkBinMask], 1u);
                        }
                    }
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
            ds41_mla_lds_barrier();
            ds41_pick_radix_bucket_desc<kDs41TopkPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
            const uint32_t b2 = s_win;
            const uint32_t b2_cnt = s_u.hist[b2];
            const uint32_t b2_rem = s_krem;
            ds41_mla_lds_barrier();

            if (s_early != 0u) {
                thresh_ord = 0u;
            } else if (b2_cnt == b2_rem || b2_cnt <= 1u) {
                thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2);
            } else {
                // Conditional Pass 3: LSB bits (coarse-pruned against top-16 bits of p2).
                const uint32_t p2 = (b1 << kDs41TopkRadixBits) | b2;
                const uint32_t p2_hi = p2 >> (16u - kDs41TopkShift2);
                s_u.hist[tid] = 0u;
                ds41_mla_lds_barrier();
                if (sc_aligned4) {
                    if (use_coarse) {
                        for (uint32_t b = wave; b < n_coarse; b += kDs41Waves256) {
                            if (!block_overlaps_range(b, p2_hi, p2_hi)) continue;
                            const uint32_t v0 = b * block_v4;
                            const uint32_t v1 = (v0 + block_v4 < n4) ? (v0 + block_v4) : n4;
                            for (uint32_t i4 = v0 + lane; i4 < v1; i4 += kDs41WaveSize) {
                                const float4 v = sc4[i4];
                                const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k0 & kDs41TopkLsbMask], 1u);
                                const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k1 & kDs41TopkLsbMask], 1u);
                                const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k2 & kDs41TopkLsbMask], 1u);
                                const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k3 & kDs41TopkLsbMask], 1u);
                            }
                            if (b + 1u == n_coarse) {
                                for (uint32_t r = (n4 << 2) + lane; r < eff_n; r += kDs41WaveSize) {
                                    const uint32_t k0 = ds41_score_ord(sc[r]);
                                    if ((k0 >> kDs41TopkShift2) == p2) atomicAdd(&s_u.hist[k0 & kDs41TopkLsbMask], 1u);
                                }
                            }
                        }
                    } else {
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
                    }
                } else if (use_coarse) {
                    for (uint32_t b = wave; b < n_coarse_gen; b += kDs41Waves256) {
                        if (!block_overlaps_range(b, p2_hi, p2_hi)) continue;
                        const uint32_t j0 = b * block_rows;
                        const uint32_t j1 = (j0 + block_rows < eff_n) ? (j0 + block_rows) : eff_n;
                        for (uint32_t j = j0 + lane; j < j1; j += kDs41WaveSize) {
                            int32_t row = 0;
                            uint32_t k0 = 0u;
                            if (read_cand_entry(j, row, k0) && (k0 >> kDs41TopkShift2) == p2) {
                                atomicAdd(&s_u.hist[k0 & kDs41TopkLsbMask], 1u);
                            }
                        }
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
                ds41_mla_lds_barrier();
                ds41_pick_radix_bucket_desc<kDs41TopkLsbPerThread>(s_u.hist, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                thresh_ord = (b1 << kDs41TopkShift1) | (b2 << kDs41TopkShift2) | s_win;
            }
        }
    }

    // 3. Parallel emit of all strictly-greater entries into out_idx (coarse-pruned + blind-emit for bmin_hi > t_hi).
    const uint32_t t_hi = thresh_ord >> 16;
    if (tid == 0u) s_emit = 0u;
    ds41_mla_lds_barrier();
    auto emit_row = [&](int32_t r_val) {
        const uint32_t slot = atomicAdd(&s_emit, 1u);
        if (slot < k_sel) out_idx[slot] = r_val;
    };
    if (sc_aligned4) {
        if (use_coarse) {
            for (uint32_t b = wave; b < n_coarse; b += kDs41Waves256) {
                const uint32_t bmx_h = static_cast<uint32_t>(smem.bmax_hi[b]);
                if (bmx_h < t_hi) continue;
                const uint32_t v0 = b * block_v4;
                const uint32_t v1 = (v0 + block_v4 < n4) ? (v0 + block_v4) : n4;
                const uint32_t bmn_h = static_cast<uint32_t>(smem.bmin_hi[b]);
                if (bmn_h > t_hi) {
                    const uint32_t r0 = v0 << 2;
                    const uint32_t r1 = (b + 1u == n_coarse) ? eff_n : (v1 << 2);
                    const uint32_t blen = r1 - r0;
                    uint32_t base_slot = 0u;
                    if (lane == 0u) base_slot = atomicAdd(&s_emit, blen);
                    base_slot = hix2_readfirst_u32(base_slot);
                    for (uint32_t j = lane; j < blen; j += kDs41WaveSize) {
                        if (base_slot + j < k_sel) out_idx[base_slot + j] = static_cast<int32_t>(r0 + j);
                    }
                    continue;
                }
                for (uint32_t i4 = v0 + lane; i4 < v1; i4 += kDs41WaveSize) {
                    const float4 v = sc4[i4];
                    const int32_t base_r = static_cast<int32_t>(i4 << 2);
                    if (ds41_score_ord(v.x) > thresh_ord) emit_row(base_r + 0);
                    if (ds41_score_ord(v.y) > thresh_ord) emit_row(base_r + 1);
                    if (ds41_score_ord(v.z) > thresh_ord) emit_row(base_r + 2);
                    if (ds41_score_ord(v.w) > thresh_ord) emit_row(base_r + 3);
                }
                if (b + 1u == n_coarse) {
                    for (uint32_t r = (n4 << 2) + lane; r < eff_n; r += kDs41WaveSize) {
                        if (ds41_score_ord(sc[r]) > thresh_ord) emit_row(static_cast<int32_t>(r));
                    }
                }
            }
        } else {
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
        }
    } else if (use_coarse) {
        for (uint32_t b = wave; b < n_coarse_gen; b += kDs41Waves256) {
            if (static_cast<uint32_t>(smem.bmax_hi[b]) < t_hi) continue;
            const uint32_t j0 = b * block_rows;
            const uint32_t j1 = (j0 + block_rows < eff_n) ? (j0 + block_rows) : eff_n;
            for (uint32_t j = j0 + lane; j < j1; j += kDs41WaveSize) {
                int32_t row = 0;
                uint32_t k0 = 0u;
                if (read_cand_entry(j, row, k0) && k0 > thresh_ord) emit_row(row);
            }
        }
    } else {
        for (uint32_t j = tid; j < eff_n; j += 256u) {
            int32_t row = 0;
            uint32_t k0 = 0u;
            if (read_cand_entry(j, row, k0) && k0 > thresh_ord) emit_row(row);
        }
    }
    __syncthreads();

    // 4. Parallel deterministic ascending-index tie-break for elements == thresh_ord (coarse-pruned).
    const uint32_t emit_gt = s_emit;
    if (emit_gt < k_sel) {
        const uint32_t need = k_sel - emit_gt;
        const uint32_t raw_rb = (eff_n + kDs41TopkHistBins - 1u) >> kDs41TopkRadixBits;
        const uint32_t row_B = (raw_rb > 4u) ? ((raw_rb + 3u) & ~3u) : 4u;
        for (uint32_t i = tid; i < kDs41TopkHistBins; i += kDs41Block256) s_u.hist[i] = 0u;
        ds41_mla_lds_barrier();
        if (sc_aligned4) {
            const uint32_t b_shift_div = row_B >> 2;
            if (use_coarse) {
                for (uint32_t b = wave; b < n_coarse; b += kDs41Waves256) {
                    if (!block_overlaps_range(b, t_hi, t_hi)) continue;
                    const uint32_t v0 = b * block_v4;
                    const uint32_t v1 = (v0 + block_v4 < n4) ? (v0 + block_v4) : n4;
                    for (uint32_t i4 = v0 + lane; i4 < v1; i4 += kDs41WaveSize) {
                        const float4 v = sc4[i4];
                        const uint32_t eq = static_cast<uint32_t>(ds41_score_ord(v.x) == thresh_ord)
                                          + static_cast<uint32_t>(ds41_score_ord(v.y) == thresh_ord)
                                          + static_cast<uint32_t>(ds41_score_ord(v.z) == thresh_ord)
                                          + static_cast<uint32_t>(ds41_score_ord(v.w) == thresh_ord);
                        if (eq != 0u) atomicAdd(&s_u.hist[i4 / b_shift_div], eq);
                    }
                    if (b + 1u == n_coarse) {
                        for (uint32_t r = (n4 << 2) + lane; r < eff_n; r += kDs41WaveSize) {
                            if (ds41_score_ord(sc[r]) == thresh_ord) atomicAdd(&s_u.hist[r / row_B], 1u);
                        }
                    }
                }
            } else {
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
            }
        } else if (use_coarse) {
            for (uint32_t b = wave; b < n_coarse_gen; b += kDs41Waves256) {
                if (!block_overlaps_range(b, t_hi, t_hi)) continue;
                const uint32_t j0 = b * block_rows;
                const uint32_t j1 = (j0 + block_rows < eff_n) ? (j0 + block_rows) : eff_n;
                for (uint32_t j = j0 + lane; j < j1; j += kDs41WaveSize) {
                    int32_t row = 0;
                    uint32_t k0 = 0u;
                    if (read_cand_entry(j, row, k0) && k0 == thresh_ord) {
                        atomicAdd(&s_u.hist[j / row_B], 1u);
                    }
                }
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
        ds41_mla_lds_barrier();
        ds41_pick_bucket_asc<kDs41TopkPerThread>(s_u.hist, need, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
        const uint32_t win_b = s_win;
        const uint32_t rem_win = s_krem;
        const uint32_t pre_end = (win_b < kDs41TopkHistBins) ? ((win_b * row_B < eff_n) ? (win_b * row_B) : eff_n) : eff_n;
        if (sc_aligned4) {
            const uint32_t pre_n4 = ((pre_end >> 2) < n4) ? (pre_end >> 2) : n4;
            if (use_coarse) {
                for (uint32_t b = wave; b < n_coarse; b += kDs41Waves256) {
                    const uint32_t v0 = b * block_v4;
                    if (v0 >= pre_n4) break;
                    if (!block_overlaps_range(b, t_hi, t_hi)) continue;
                    const uint32_t v1 = (v0 + block_v4 < pre_n4) ? (v0 + block_v4) : pre_n4;
                    for (uint32_t i4 = v0 + lane; i4 < v1; i4 += kDs41WaveSize) {
                        const float4 v = sc4[i4];
                        const int32_t base_r = static_cast<int32_t>(i4 << 2);
                        if (ds41_score_ord(v.x) == thresh_ord) emit_row(base_r + 0);
                        if (ds41_score_ord(v.y) == thresh_ord) emit_row(base_r + 1);
                        if (ds41_score_ord(v.z) == thresh_ord) emit_row(base_r + 2);
                        if (ds41_score_ord(v.w) == thresh_ord) emit_row(base_r + 3);
                    }
                }
                if (wave == 0u) {
                    for (uint32_t r = (pre_n4 << 2) + lane; r < pre_end; r += kDs41WaveSize) {
                        if (ds41_score_ord(sc[r]) == thresh_ord) emit_row(static_cast<int32_t>(r));
                    }
                }
            } else {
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
            }
        } else if (use_coarse) {
            for (uint32_t b = wave; b < n_coarse_gen; b += kDs41Waves256) {
                const uint32_t j0 = b * block_rows;
                if (j0 >= pre_end) break;
                if (!block_overlaps_range(b, t_hi, t_hi)) continue;
                const uint32_t j1 = (j0 + block_rows < pre_end) ? (j0 + block_rows) : pre_end;
                for (uint32_t j = j0 + lane; j < j1; j += kDs41WaveSize) {
                    int32_t row = 0;
                    uint32_t k0 = 0u;
                    if (read_cand_entry(j, row, k0) && k0 == thresh_ord) emit_row(row);
                }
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
                ds41_mla_lds_barrier();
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
        ds41_mla_lds_barrier();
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

// Short dense verification. One lane owns a key and reuses it for every
// active query. The integer dot and the order of FP32 head FMAs match BM64.
// Grid (ceil(kv_len/256), 1, 1), block (256, 1, 1). No candidate mask.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_score_i8_narrow(Hix2Ds41IndexerScoreI8Args a) {
    hix2_kir::ds41_indexer_score_i8_narrow(a);
}

// 64x128 tiled INT8 sdot4 Indexer Score (Wave32, 2x4 warps, 4x8 register tile, K_i8 reused across all heads).
// LDS = sK[32][128] (16 KiB) + sQ[32][64] (8 KiB) + s_qw (256 B) + s_k_sc (512 B) + s_any (4 B) = 25,348 B
// (<= 128 KiB / 5 = 26,214 B -> 5 WGs/WGP = 10w/simd on gfx1030 when VGPRs <= 96).
// Grid: (ceil(max_kv_stride / 128), ceil(m_tokens / 64), 1), Block: (256, 1, 1). Requires head_dim == 128.
extern "C" __global__ __launch_bounds__(256)
#if defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(10, 16)))
#endif
void hix2_ds41_indexer_score_i8_bm64(Hix2Ds41IndexerScoreI8Args a) {
    uint32_t bn = blockIdx.x;
    uint32_t bm = blockIdx.y;
    hix2_kir::kir_rasterize_2d_serpentine<hix2_kir::kTargetArch.default_rast_m(4, 2)>(bm, bn, gridDim.y, gridDim.x);
    const uint32_t row0 = bn * kDs41IdxBN;
    const uint32_t m0 = bm * kDs41IdxBM;
    if (m0 >= a.m_tokens || row0 >= a.max_kv_stride || a.head_dim != kDs41IdxK) return;

    const uint32_t tid = threadIdx.x;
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

    const uint32_t causal_min = (a.ratio > 0u) ? ((a.start_pos + m0 + 1u) / a.ratio) : a.kv_len;
    const uint32_t eff_causal_min = (causal_min < a.kv_len) ? causal_min : a.kv_len;
    const bool has_cand_mask = (a.use_cand_mask != 0u && a.cand_mask_va != 0ull);
    const bool all_causal_full = (!has_cand_mask) &&
                                 (m_count == kDs41IdxBM) && (r_count == kDs41IdxBN) &&
                                 (row0 + kDs41IdxBN <= eff_causal_min);

    // No s_cand[64][4] in LDS (saves 1,024 B so total 25,348 B clears 5 WGs/WGP on gfx1030).
    // Dense layers (has_cand_mask == false) skip the s_any scan and its 2 barriers completely.
    __shared__ uint32_t s_any;
    if (has_cand_mask) {
        if (tid == 0u) s_any = 0u;
        ds41_mla_lds_barrier();
        const uint32_t mr = tid >> 2;
        const uint32_t cg = tid & 3u;
        uint32_t any_row = 0u;
        if (mr < m_count) {
            const uint32_t abs_m = m0 + mr;
            const uint32_t c_len_raw = (a.ratio > 0u) ? ((a.start_pos + abs_m + 1u) / a.ratio) : a.kv_len;
            const uint32_t c_len = (c_len_raw < a.kv_len) ? c_len_raw : a.kv_len;
            const uint32_t k_base = row0 + cg * 32u;
            const uint32_t k_lim = (k_base + 32u < row0 + r_count) ? 32u : ((k_base < row0 + r_count) ? (row0 + r_count - k_base) : 0u);
            const uint32_t k_act = (k_base + k_lim <= c_len) ? k_lim : ((k_base < c_len) ? (c_len - k_base) : 0u);
            if (k_act > 0u) {
                G_CPTR(uint8_t) cm = reinterpret_cast<G_CPTR(uint8_t)>(a.cand_mask_va) +
                    static_cast<uint64_t>(abs_m) * a.max_kv_stride + k_base;
                if (k_act == 32u && ((reinterpret_cast<uint64_t>(cm) & 15ull) == 0ull)) {
                    const uint4 lo = *reinterpret_cast<G_CPTR(uint4)>(cm);
                    const uint4 hi = *reinterpret_cast<G_CPTR(uint4)>(cm + 16u);
                    any_row = (lo.x | lo.y | lo.z | lo.w | hi.x | hi.y | hi.z | hi.w);
                } else {
                    for (uint32_t b = 0u; b < k_act; ++b) {
                        any_row |= cm[b];
                    }
                }
            }
        }
        if (any_row != 0u) atomicOr(&s_any, 1u);
        ds41_mla_lds_barrier();
        if (s_any == 0u) {
            G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_scores_va);
            for (uint32_t idx = tid; idx < m_count * r_count; idx += kDs41Block256) {
                const uint32_t mr_o = idx / r_count;
                const uint32_t kr_o = idx % r_count;
                out_sc[static_cast<uint64_t>(m0 + mr_o) * a.max_kv_stride + (row0 + kr_o)] = -__builtin_huge_valf();
            }
            return;
        }
    }

    // Matrix tiles in LDS: sK[K4][BN] (16 KiB) + sQ[K4][BM] (8 KiB).
    alignas(16) __shared__ uint32_t sK[kDs41IdxK4][kDs41IdxBN];
    alignas(16) __shared__ uint32_t sQ[kDs41IdxK4][kDs41IdxBM];
    alignas(16) __shared__ float s_qw[kDs41IdxBM];
    alignas(16) __shared__ float s_k_sc[kDs41IdxBN];

    // Load K_i8[row0..row0+BN-1, 0..K-1] once for all n_heads.
    {
        const uint32_t l_row = tid >> 3;  // 0..31
        const uint32_t l_k4 = tid & 7u;   // 0..7
        const uint32_t ka0 = l_k4 * 4u;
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
    }
    if (tid < kDs41IdxBN) {
        const uint32_t gr = row0 + tid;
        float ksc = 0.0f;
        if (tid < r_count && gr < a.kv_len) {
            ksc = reinterpret_cast<G_CPTR(float)>(a.k_sc_va)[gr];
        }
        s_k_sc[tid] = ksc;
    }

    // Recompute thread-local Q load/store indices & global pointers inside helpers (outside kk loop)
    // so zero Q-staging pointers or lane indices remain live in VGPRs across the 32-step sdot4 loop.
    auto load_q_head = [&](uint32_t h, uint4& q0, uint4& q1, float& qw_out) __attribute__((always_inline)) {
        const uint32_t t = threadIdx.x;
        const uint32_t lr = t >> 3;
        const uint32_t lk = t & 7u;
        G_CPTR(uint4) q_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(a.q_i8_va);
        q0 = make_uint4(0u, 0u, 0u, 0u);
        if (lr < m_count) {
            q0 = q_i8_u4[(static_cast<uint64_t>(m0 + lr) * a.n_heads + h) * kDs41IdxK16 + lk];
        }
        q1 = make_uint4(0u, 0u, 0u, 0u);
        if (32u + lr < m_count) {
            q1 = q_i8_u4[(static_cast<uint64_t>(m0 + 32u + lr) * a.n_heads + h) * kDs41IdxK16 + lk];
        }
        if (t < kDs41IdxBM) {
            if (t < m_count) {
                const uint64_t off = static_cast<uint64_t>(m0 + t) * a.n_heads + h;
                qw_out = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va)[off]) *
                         a.weight_scale * reinterpret_cast<G_CPTR(float)>(a.q_sc_va)[off];
            } else {
                qw_out = 0.0f;
            }
        }
    };

    auto store_q_head = [&](const uint4& q0, const uint4& q1, float qw_val) __attribute__((always_inline)) {
        const uint32_t t = threadIdx.x;
        const uint32_t lr = t >> 3;
        const uint32_t lk = t & 7u;
        const uint32_t ka0 = lk * 4u;
        const uint32_t swz_m0 = (((lr >> 2) ^ (lk << 1)) << 2) | (lr & 3u);
        const uint32_t swz_m1 = swz_m0 ^ 32u;
        sQ[ka0 + 0u][swz_m0] = q0.x;
        sQ[ka0 + 1u][swz_m0] = q0.y;
        sQ[ka0 + 2u][swz_m0] = q0.z;
        sQ[ka0 + 3u][swz_m0] = q0.w;
        sQ[ka0 + 0u][swz_m1] = q1.x;
        sQ[ka0 + 1u][swz_m1] = q1.y;
        sQ[ka0 + 2u][swz_m1] = q1.z;
        sQ[ka0 + 3u][swz_m1] = q1.w;
        if (t < kDs41IdxBM) s_qw[t] = qw_val;
    };

    if (a.n_heads > 0u) {
        uint4 q_init0, q_init1;
        float qw_init = 0.0f;
        load_q_head(0u, q_init0, q_init1, qw_init);
        store_q_head(q_init0, q_init1, qw_init);
    }
    ds41_mla_lds_barrier();

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kDs41WaveSize - 1u);
    const uint32_t wm = wave >> 2;  // 0..1
    const uint32_t wn = wave & 3u;  // 0..3
    const uint32_t lm = lane & 7u;  // 0..7
    const uint32_t ln = lane >> 3;  // 0..3
    const uint32_t m_lds = wm * 32u + lm * 4u;
    const uint32_t n_lds0 = wn * 32u + ln * 8u;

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

        int32_t tmp[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                tmp[r][c] = 0;
            }
        }

        // Factor kk=0..31 into k4=0..7 x kc=0..3 so XOR swizzle is constant per k4 and
        // ds_read_b128 uses immediate byte offsets (sQ: 0/256/512/768, sK: 0/16/512/528/...),
        // keeping live VGPRs <= 96 (5 WGs/WGP = 10w/simd on gfx1030, 0 spills).
        #pragma unroll 1
        for (uint32_t k4 = 0u; k4 < 8u; ++k4) {
            const uint32_t kk_base = k4 << 2;
            const uint32_t swz_xor = k4 << 3;
            const uint32_t m_swz = m_lds ^ swz_xor;
            const uint32_t n_swz0 = n_lds0 ^ swz_xor;
            #pragma unroll 2
            for (uint32_t kc = 0u; kc < 4u; ++kc) {
                const uint32_t kk = kk_base + kc;
                const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sQ[kk][m_swz]);
                const int32_t av[4] = {
                    static_cast<int32_t>(ar_cur.x), static_cast<int32_t>(ar_cur.y),
                    static_cast<int32_t>(ar_cur.z), static_cast<int32_t>(ar_cur.w),
                };
                {
                    const uint4 wr = *reinterpret_cast<const uint4*>(&sK[kk][n_swz0]);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        tmp[r][0] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.x), av[r], tmp[r][0]);
                        tmp[r][1] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.y), av[r], tmp[r][1]);
                        tmp[r][2] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.z), av[r], tmp[r][2]);
                        tmp[r][3] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.w), av[r], tmp[r][3]);
                    }
                }
                {
                    // n_lds0 is a multiple of 8 and swz_xor has bit 2 == 0, so (n_swz0 ^ 4) == (n_swz0 + 4).
                    const uint4 wr = *reinterpret_cast<const uint4*>(&sK[kk][n_swz0 + 4u]);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        tmp[r][4] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.x), av[r], tmp[r][4]);
                        tmp[r][5] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.y), av[r], tmp[r][5]);
                        tmp[r][6] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.z), av[r], tmp[r][6]);
                        tmp[r][7] = hix2_kir::kir_dot4_i8(static_cast<int32_t>(wr.w), av[r], tmp[r][7]);
                    }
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
            // Load next head after tmp is dead so prefetch VGPRs do not overlap the kk GEMM loop.
            uint4 q_pref0, q_pref1;
            float qw_pref = 0.0f;
            load_q_head(h + 1u, q_pref0, q_pref1, qw_pref);
            ds41_mla_lds_barrier();
            store_q_head(q_pref0, q_pref1, qw_pref);
            ds41_mla_lds_barrier();
        }
    }

    // Apply per-row k_sc once after the head loop (positive homogeneity of ReLU).
    const float4 ks0 = *reinterpret_cast<const float4*>(&s_k_sc[n_lds0]);
    const float4 ks1 = *reinterpret_cast<const float4*>(&s_k_sc[n_lds0 + 4u]);
    const float ks[8] = { ks0.x, ks0.y, ks0.z, ks0.w, ks1.x, ks1.y, ks1.z, ks1.w };

    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_scores_va);
    const bool dst_aligned16 = ((a.max_kv_stride & 3u) == 0u) && ((a.out_scores_va & 15ull) == 0ull);
    const uint32_t col_base = row0 + n_lds0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t mr = m_lds + static_cast<uint32_t>(r);
        if (mr < m_count) {
            G_PTR(float) dst = out_sc + static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + col_base;
            if (all_causal_full) {
                if (dst_aligned16) {
                    *reinterpret_cast<G_PTR(float4)>(dst) = make_float4(
                        acc[r][0] * ks[0], acc[r][1] * ks[1], acc[r][2] * ks[2], acc[r][3] * ks[3]);
                    *reinterpret_cast<G_PTR(float4)>(dst + 4) = make_float4(
                        acc[r][4] * ks[4], acc[r][5] * ks[5], acc[r][6] * ks[6], acc[r][7] * ks[7]);
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dst[c] = acc[r][c] * ks[c];
                }
            } else {
                const uint32_t abs_m = m0 + mr;
                const uint32_t c_len_raw = (a.ratio > 0u) ? ((a.start_pos + abs_m + 1u) / a.ratio) : a.kv_len;
                const uint32_t c_len = (c_len_raw < a.kv_len) ? c_len_raw : a.kv_len;
                const uint32_t k_lim = (n_lds0 + 8u <= r_count) ? 8u : ((n_lds0 < r_count) ? (r_count - n_lds0) : 0u);
                const uint32_t k_act = (col_base + k_lim <= c_len) ? k_lim : ((col_base < c_len) ? (c_len - col_base) : 0u);
                if (has_cand_mask) {
                    G_CPTR(uint8_t) cm = reinterpret_cast<G_CPTR(uint8_t)>(a.cand_mask_va) +
                        static_cast<uint64_t>(abs_m) * a.max_kv_stride + col_base;
                    if (k_act == 8u && ((reinterpret_cast<uint64_t>(cm) & 7ull) == 0ull)) {
                        const uint2 m8 = *reinterpret_cast<G_CPTR(uint2)>(cm);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            dst[c] = (((m8.x >> (c * 8)) & 0xFFu) != 0u) ? (acc[r][c] * ks[c]) : -__builtin_huge_valf();
                            dst[c + 4] = (((m8.y >> (c * 8)) & 0xFFu) != 0u) ? (acc[r][c + 4] * ks[c + 4]) : -__builtin_huge_valf();
                        }
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            if (static_cast<uint32_t>(c) < k_lim) {
                                dst[c] = (static_cast<uint32_t>(c) < k_act && cm[c] != 0u)
                                    ? (acc[r][c] * ks[c]) : -__builtin_huge_valf();
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        if (static_cast<uint32_t>(c) < k_lim) {
                            dst[c] = (static_cast<uint32_t>(c) < k_act)
                                ? (acc[r][c] * ks[c]) : -__builtin_huge_valf();
                        }
                    }
                }
            }
        }
    }
}

// BM32xBN64 H_TILE=4 INT8 sdot4 Dense Indexer Score (Wave32, 2x4 warps, 4x2 register tile).
// LDS = sK[32][64] (8 KiB) + sQ[4][32][32] (16 KiB) + meta (1 KiB) = 25,604 B (2 WGs/CU on gfx1030).
// Stages 4 heads per barrier pair -> 16 sync barriers for 32 heads (4x fewer than bm64's 64 barriers).
// Grid: (ceil(max_kv_stride / 64), ceil(m_tokens / 32), 1), Block: (256, 1, 1). Requires head_dim == 128.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_score_i8_bm32_bn64_h4(Hix2Ds41IndexerScoreI8Args a) {
    uint32_t bn = blockIdx.x;
    uint32_t bm = blockIdx.y;
    hix2_kir::kir_rasterize_2d_serpentine<hix2_kir::kTargetArch.default_rast_m(4, 2)>(bm, bn, gridDim.y, gridDim.x);
    const uint32_t row0 = bn * kDs41IdxFastBN;
    const uint32_t m0 = bm * kDs41IdxFastBM;
    if (m0 >= a.m_tokens || row0 >= a.max_kv_stride || a.head_dim != kDs41IdxK) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kDs41WaveSize - 1u);
    const uint32_t m_rem = a.m_tokens - m0;
    const uint32_t m_count = (m_rem < kDs41IdxFastBM) ? m_rem : kDs41IdxFastBM;
    const uint32_t r_rem = a.max_kv_stride - row0;
    const uint32_t r_count = (r_rem < kDs41IdxFastBN) ? r_rem : kDs41IdxFastBN;

    // Causal full-tile early-exit (cuts 50% of total prompt tiles across 0..64K).
    const uint32_t causal_max_raw = (a.ratio > 0u) ? ((a.start_pos + m0 + m_count) / a.ratio) : a.kv_len;
    const uint32_t eff_causal_max = (causal_max_raw < a.kv_len) ? causal_max_raw : a.kv_len;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_scores_va);
    if (row0 >= eff_causal_max) {
        for (uint32_t idx = tid; idx < m_count * r_count; idx += kDs41Block256) {
            const uint32_t mr = idx / r_count;
            const uint32_t kr = idx % r_count;
            out_sc[static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + (row0 + kr)] = -__builtin_huge_valf();
        }
        return;
    }

    const uint32_t causal_min_raw = (a.ratio > 0u) ? ((a.start_pos + m0 + 1u) / a.ratio) : a.kv_len;
    const uint32_t eff_causal_min = (causal_min_raw < a.kv_len) ? causal_min_raw : a.kv_len;
    const bool all_causal_full = (a.use_cand_mask == 0u || a.cand_mask_va == 0ull) &&
                                 (m_count == kDs41IdxFastBM) && (r_count == kDs41IdxFastBN) &&
                                 (row0 + kDs41IdxFastBN <= eff_causal_min);

    alignas(16) __shared__ uint32_t sK[kDs41IdxK4][kDs41IdxFastBN];
    alignas(16) __shared__ uint32_t sQ[kDs41IdxFastHTile][kDs41IdxK4][kDs41IdxFastBM];
    alignas(16) __shared__ float s_qw[kDs41IdxFastHTile][kDs41IdxFastBM];
    alignas(16) __shared__ float s_k_sc[kDs41IdxFastBN];
    __shared__ uint32_t s_cand[kDs41IdxFastBM][kDs41IdxFastBN / 32u];
    __shared__ uint32_t s_any;

    if (!all_causal_full) {
        if (tid == 0u) s_any = 0u;
        ds41_mla_lds_barrier();
        if (tid < 64u) {
            const uint32_t mr = tid >> 1;
            const uint32_t cg = tid & 1u;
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
                    if (k_act == 32u && ((reinterpret_cast<uint64_t>(cm) & 15ull) == 0ull)) {
                        const uint4 lo = *reinterpret_cast<G_CPTR(uint4)>(cm);
                        const uint4 hi = *reinterpret_cast<G_CPTR(uint4)>(cm + 16u);
                        const uint32_t ws[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            const uint32_t vw = ws[w];
                            if ((vw & 0x000000FFu) != 0u) mask |= (1u << (w * 4u + 0u));
                            if ((vw & 0x0000FF00u) != 0u) mask |= (1u << (w * 4u + 1u));
                            if ((vw & 0x00FF0000u) != 0u) mask |= (1u << (w * 4u + 2u));
                            if ((vw & 0xFF000000u) != 0u) mask |= (1u << (w * 4u + 3u));
                        }
                    } else {
                        for (uint32_t b = 0u; b < k_act; ++b) {
                            if (cm[b] != 0u) mask |= (1u << b);
                        }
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
        ds41_mla_lds_barrier();
        if (s_any == 0u) {
            for (uint32_t idx = tid; idx < m_count * r_count; idx += kDs41Block256) {
                const uint32_t mr = idx / r_count;
                const uint32_t kr = idx % r_count;
                out_sc[static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + (row0 + kr)] = -__builtin_huge_valf();
            }
            return;
        }
    }

    // Bank-conflict-free XOR swizzles (proven bijections across all 32 LDS banks):
    // sK[kk][idx]: idx in 0..63, uint2 loads; sQ[h][kk][idx]: idx in 0..31, uint4 loads.
    auto swz_k = [](uint32_t kk, uint32_t idx) __attribute__((always_inline)) -> uint32_t {
        return (((idx >> 1) ^ ((kk >> 2) << 1)) << 1) | (idx & 1u);
    };
    auto swz_q = [](uint32_t kk, uint32_t idx) __attribute__((always_inline)) -> uint32_t {
        return (((idx >> 2) ^ (kk >> 2)) << 2) | (idx & 3u);
    };

    const uint32_t l_row = tid >> 3;  // 0..31
    const uint32_t l_k4 = tid & 7u;   // 0..7
    const uint32_t ka0 = l_k4 * 4u;

    // Load K_i8[row0..row0+63, 0..127] once for all n_heads (kept L3-cached, never DLC-bypassed).
    G_CPTR(uint4) k_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(a.k_i8_va);
    const uint32_t swz_k0 = (((l_row >> 1) ^ (l_k4 << 1)) << 1) | (l_row & 1u);
    const uint32_t swz_k1 = ((((32u + l_row) >> 1) ^ (l_k4 << 1)) << 1) | (l_row & 1u);
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t nr = p * 32u + l_row;
        const uint32_t gr = row0 + nr;
        uint4 kv = make_uint4(0u, 0u, 0u, 0u);
        if (nr < r_count && gr < a.kv_len) {
            kv = k_i8_u4[static_cast<uint64_t>(gr) * kDs41IdxK16 + l_k4];
        }
        const uint32_t sk = (p == 0u) ? swz_k0 : swz_k1;
        sK[ka0 + 0u][sk] = kv.x;
        sK[ka0 + 1u][sk] = kv.y;
        sK[ka0 + 2u][sk] = kv.z;
        sK[ka0 + 3u][sk] = kv.w;
    }
    if (tid < kDs41IdxFastBN) {
        const uint32_t gr = row0 + tid;
        s_k_sc[tid] = (tid < r_count && gr < a.kv_len) ? reinterpret_cast<G_CPTR(float)>(a.k_sc_va)[gr] : 0.0f;
    }

    G_CPTR(uint4) q_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(a.q_i8_va);
    G_CPTR(float) q_sc_ptr = reinterpret_cast<G_CPTR(float)>(a.q_sc_va);
    G_CPTR(uint16_t) w_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va);
    const uint32_t sq = (((l_row >> 2) ^ l_k4) << 2) | (l_row & 3u);
    const uint32_t qw_h = tid >> 5;   // 0..3 when tid < 128
    const uint32_t qw_m = tid & 31u;  // 0..31

    auto load_q_group4 = [&](uint32_t h0, uint4 (&q_buf)[kDs41IdxFastHTile], float& qw_out) __attribute__((always_inline)) {
        const bool row_ok = (l_row < m_count);
        #pragma unroll
        for (uint32_t hi = 0u; hi < kDs41IdxFastHTile; ++hi) {
            const uint32_t h = h0 + hi;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (row_ok && h < a.n_heads) {
                qv = q_i8_u4[(static_cast<uint64_t>(m0 + l_row) * a.n_heads + h) * kDs41IdxK16 + l_k4];
            }
            q_buf[hi] = qv;
        }
        if (tid < kDs41IdxFastHTile * kDs41IdxFastBM) {
            const uint32_t h = h0 + qw_h;
            if (h < a.n_heads && qw_m < m_count) {
                const uint64_t off = static_cast<uint64_t>(m0 + qw_m) * a.n_heads + h;
                qw_out = hix2_h_bits2f(w_ptr[off]) * a.weight_scale * q_sc_ptr[off];
            } else {
                qw_out = 0.0f;
            }
        }
    };

    auto store_q_group4 = [&](const uint4 (&q_buf)[kDs41IdxFastHTile], float qw_val) __attribute__((always_inline)) {
        #pragma unroll
        for (uint32_t hi = 0u; hi < kDs41IdxFastHTile; ++hi) {
            sQ[hi][ka0 + 0u][sq] = q_buf[hi].x;
            sQ[hi][ka0 + 1u][sq] = q_buf[hi].y;
            sQ[hi][ka0 + 2u][sq] = q_buf[hi].z;
            sQ[hi][ka0 + 3u][sq] = q_buf[hi].w;
        }
        if (tid < kDs41IdxFastHTile * kDs41IdxFastBM) s_qw[qw_h][qw_m] = qw_val;
    };

    uint4 q_pref[kDs41IdxFastHTile];
    float qw_pref = 0.0f;
    if (a.n_heads > 0u) {
        load_q_group4(0u, q_pref, qw_pref);
        store_q_group4(q_pref, qw_pref);
    }
    ds41_mla_lds_barrier();

    const uint32_t wm = wave >> 2;   // 0..1 (16 M-rows/wave)
    const uint32_t wn = wave & 3u;   // 0..3 (16 N-cols/wave)
    const uint32_t lm = lane & 3u;   // 0..3 (4 M-rows/thread via uint4)
    const uint32_t ln = lane >> 2;   // 0..7 (2 N-cols/thread via uint2)
    const uint32_t m_lds = wm * 16u + lm * 4u;
    const uint32_t n_lds = wn * 16u + ln * 2u;

    float acc[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    for (uint32_t h0 = 0u; h0 < a.n_heads; h0 += kDs41IdxFastHTile) {
        const uint32_t h_rem = a.n_heads - h0;
        const uint32_t h_cnt = (h_rem < kDs41IdxFastHTile) ? h_rem : kDs41IdxFastHTile;
        const bool has_next = (h0 + kDs41IdxFastHTile < a.n_heads);
        if (has_next) {
            load_q_group4(h0 + kDs41IdxFastHTile, q_pref, qw_pref);
        }

        for (uint32_t hi = 0u; hi < h_cnt; ++hi) {
            int32_t tmp[4][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 }, { 0, 0 } };
            {
                hix2_kir::KirSetPrioScope<1> prio_idx_fast;
                auto idx_kk_step = [&](uint32_t kk) __attribute__((always_inline)) {
                    const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sQ[hi][kk][swz_q(kk, m_lds)]);
                    const uint2 wr = *reinterpret_cast<const uint2*>(&sK[kk][swz_k(kk, n_lds)]);
                    hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kDsRead, 2, 1>();
                    const int32_t wx = static_cast<int32_t>(wr.x);
                    const int32_t wy = static_cast<int32_t>(wr.y);
                    tmp[0][0] = hix2_kir::kir_dot4_i8(wx, static_cast<int32_t>(ar_cur.x), tmp[0][0]);
                    tmp[0][1] = hix2_kir::kir_dot4_i8(wy, static_cast<int32_t>(ar_cur.x), tmp[0][1]);
                    tmp[1][0] = hix2_kir::kir_dot4_i8(wx, static_cast<int32_t>(ar_cur.y), tmp[1][0]);
                    tmp[1][1] = hix2_kir::kir_dot4_i8(wy, static_cast<int32_t>(ar_cur.y), tmp[1][1]);
                    tmp[2][0] = hix2_kir::kir_dot4_i8(wx, static_cast<int32_t>(ar_cur.z), tmp[2][0]);
                    tmp[2][1] = hix2_kir::kir_dot4_i8(wy, static_cast<int32_t>(ar_cur.z), tmp[2][1]);
                    tmp[3][0] = hix2_kir::kir_dot4_i8(wx, static_cast<int32_t>(ar_cur.w), tmp[3][0]);
                    tmp[3][1] = hix2_kir::kir_dot4_i8(wy, static_cast<int32_t>(ar_cur.w), tmp[3][1]);
                    hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kValu, 8, 1>();
                };
                if constexpr (hix2_kir::kTargetArch.has_wmma_f16) {
                    #pragma unroll 2
                    for (uint32_t kk = 0u; kk < 32u; ++kk) idx_kk_step(kk);
                } else {
                    #pragma unroll 4
                    for (uint32_t kk = 0u; kk < 32u; ++kk) idx_kk_step(kk);
                }
            }
            const float4 qw4 = *reinterpret_cast<const float4*>(&s_qw[hi][m_lds]);
            const float qw[4] = { qw4.x, qw4.y, qw4.z, qw4.w };
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int32_t p0 = (tmp[r][0] > 0) ? tmp[r][0] : 0;
                const int32_t p1 = (tmp[r][1] > 0) ? tmp[r][1] : 0;
                acc[r][0] = fmaf(static_cast<float>(p0), qw[r], acc[r][0]);
                acc[r][1] = fmaf(static_cast<float>(p1), qw[r], acc[r][1]);
            }
        }

        if (has_next) {
            ds41_mla_lds_barrier();
            store_q_group4(q_pref, qw_pref);
            ds41_mla_lds_barrier();
        }
    }

    // Apply per-row k_sc once after the head loop (positive homogeneity of ReLU).
    const float ks0 = s_k_sc[n_lds + 0u];
    const float ks1 = s_k_sc[n_lds + 1u];
    const uint32_t cg = n_lds >> 5;
    const uint32_t bit_base = n_lds & 31u;
    const bool dst_aligned8 = ((a.max_kv_stride & 1u) == 0u) && ((a.out_scores_va & 7ull) == 0ull);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t mr = m_lds + static_cast<uint32_t>(r);
        if (mr < m_count) {
            G_PTR(float) dst = out_sc + static_cast<uint64_t>(m0 + mr) * a.max_kv_stride + (row0 + n_lds);
            if (all_causal_full) {
                if (dst_aligned8) {
                    *reinterpret_cast<G_PTR(float2)>(dst) = make_float2(acc[r][0] * ks0, acc[r][1] * ks1);
                } else {
                    dst[0] = acc[r][0] * ks0;
                    dst[1] = acc[r][1] * ks1;
                }
            } else {
                const uint32_t active2 = (s_cand[mr][cg] >> bit_base) & 3u;
                if (n_lds + 0u < r_count) {
                    dst[0] = ((active2 & 1u) != 0u) ? (acc[r][0] * ks0) : -__builtin_huge_valf();
                }
                if (n_lds + 1u < r_count) {
                    dst[1] = ((active2 & 2u) != 0u) ? (acc[r][1] * ks1) : -__builtin_huge_valf();
                }
            }
        }
    }
}

// Compact candidate INT8 sdot4 Indexer Score for L24/28/32/36 (Wave32, 1 token/blockIdx.y, 128 cands/CTA).
// Loads Q_i8[n_heads, 128] once into LDS (4 KiB, 1 barrier total), scores only in_cand_idx[m, 0..in_n-1],
// and writes packed contiguous float[m_tokens, in_cand_stride] scores for topk_radix cand_mode=2.
// Grid: (ceil(in_cand_stride / 128), m_tokens, 1), Block: (256, 1, 1). Requires head_dim == 128, n_heads <= 32.
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_indexer_score_i8_compact(Hix2Ds41IndexerScoreI8CompactArgs a) {
    const uint32_t m = blockIdx.y;
    if (m >= a.m_tokens || a.head_dim != kDs41IdxK || a.n_heads > 32u || a.in_cand_stride == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & (kDs41WaveSize - 1u);

    alignas(16) __shared__ uint32_t sQ[32][kDs41IdxK4];
    alignas(16) __shared__ float s_qw[32];
    __shared__ uint32_t s_in_n;

    if (tid == 0u) {
        uint32_t n = (a.in_cand_cnt_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint32_t)>(a.in_cand_cnt_va)[m]
            : a.in_cand_stride;
        if (n > a.in_cand_stride) n = a.in_cand_stride;
        s_in_n = n;
    }

    const uint32_t qh = tid >> 3;  // 0..31
    const uint32_t ql = tid & 7u;  // 0..7 (uint4 = 4 uint32 words)
    if (qh < a.n_heads) {
        G_CPTR(uint4) q_u4 = reinterpret_cast<G_CPTR(uint4)>(a.q_i8_va);
        const uint4 qv = q_u4[(static_cast<uint64_t>(m) * a.n_heads + qh) * kDs41IdxK16 + ql];
        const uint32_t kw = ql * 4u;
        sQ[qh][kw + 0u] = qv.x;
        sQ[qh][kw + 1u] = qv.y;
        sQ[qh][kw + 2u] = qv.z;
        sQ[qh][kw + 3u] = qv.w;
    }
    if (tid < 32u) {
        if (tid < a.n_heads) {
            const uint64_t off = static_cast<uint64_t>(m) * a.n_heads + tid;
            const uint16_t wb = reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va)[off];
            const float qsc = reinterpret_cast<G_CPTR(float)>(a.q_sc_va)[off];
            s_qw[tid] = hix2_h_bits2f(wb) * a.weight_scale * qsc;
        } else {
            s_qw[tid] = 0.0f;
        }
    }
    ds41_mla_lds_barrier();

    const uint32_t in_n = s_in_n;
    const uint32_t wave_j0 = blockIdx.x * 128u + wave * 16u;
    if (wave_j0 >= in_n) return;

    const uint32_t c_len_raw = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.kv_len;
    const uint32_t c_len = (c_len_raw < a.kv_len) ? c_len_raw : a.kv_len;
    const uint32_t sub = lane >> 3;     // 0..3 candidates in parallel per wave
    const uint32_t lane_k = lane & 7u;  // 0..7 (uint4 = 16 bytes -> 128 bytes/row)

    G_CPTR(int32_t) cand_ptr = reinterpret_cast<G_CPTR(int32_t)>(a.in_cand_idx_va) +
        static_cast<uint64_t>(m) * a.in_cand_stride;
    G_CPTR(uint4) k_i8_u4 = reinterpret_cast<G_CPTR(uint4)>(a.k_i8_va);
    G_CPTR(float) k_sc_ptr = reinterpret_cast<G_CPTR(float)>(a.k_sc_va);
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_scores_va) +
        static_cast<uint64_t>(m) * a.in_cand_stride;

    auto load_cand = [&](uint32_t step_i, bool& in_b_o, bool& valid_o, uint4& kv_o, float& ksc_o) __attribute__((always_inline)) {
        const uint32_t j_i = wave_j0 + step_i * 4u + sub;
        in_b_o = (j_i < in_n);
        const int32_t row_i = in_b_o ? cand_ptr[j_i] : -1;
        valid_o = in_b_o && (row_i >= 0) && (static_cast<uint32_t>(row_i) < c_len);
        if (valid_o) {
            kv_o = k_i8_u4[static_cast<uint64_t>(row_i) * kDs41IdxK16 + lane_k];
        } else {
            kv_o = make_uint4(0u, 0u, 0u, 0u);
        }
        ksc_o = valid_o ? k_sc_ptr[row_i] : 0.0f;
    };

    bool in_b_cur = false;
    bool valid_cur = false;
    uint4 kv_cur = make_uint4(0u, 0u, 0u, 0u);
    float ksc_cur = 0.0f;
    load_cand(0u, in_b_cur, valid_cur, kv_cur, ksc_cur);

    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t step_base = wave_j0 + step * 4u;
        if (step_base >= in_n) break;
        const uint32_t j = step_base + sub;

        // 2-step software-pipelined prefetch: overlap step+1 random HBM gather with step's sdot4 loop.
        const bool has_nxt = (step + 1u < 4u) && (wave_j0 + (step + 1u) * 4u < in_n);
        bool in_b_nxt = false;
        bool valid_nxt = false;
        uint4 kv_nxt = make_uint4(0u, 0u, 0u, 0u);
        float ksc_nxt = 0.0f;
        if (has_nxt) {
            load_cand(step + 1u, in_b_nxt, valid_nxt, kv_nxt, ksc_nxt);
        }

        float acc = 0.0f;
        if (a.n_heads > 0u) {
            const uint32_t kw_off = lane_k * 4u;
            uint4 q_cur = *reinterpret_cast<const uint4*>(&sQ[0][kw_off]);
            hix2_kir::KirSetPrioScope<1> prio_compact;
            for (uint32_t h = 0u; h < a.n_heads; ++h) {
                uint4 q_nxt;
                if (h + 1u < a.n_heads) {
                    q_nxt = *reinterpret_cast<const uint4*>(&sQ[h + 1u][kw_off]);
                    hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kDsRead, 1, 1>();
                }
                int32_t d = hix2_kir::kir_dot4_i8(static_cast<int32_t>(kv_cur.x), static_cast<int32_t>(q_cur.x), 0);
                d = hix2_kir::kir_dot4_i8(static_cast<int32_t>(kv_cur.y), static_cast<int32_t>(q_cur.y), d);
                d = hix2_kir::kir_dot4_i8(static_cast<int32_t>(kv_cur.z), static_cast<int32_t>(q_cur.z), d);
                d = hix2_kir::kir_dot4_i8(static_cast<int32_t>(kv_cur.w), static_cast<int32_t>(q_cur.w), d);
                hix2_kir::kir_sched_group<hix2_kir::kir_sched_mask::kValu, 4, 1>();
                d += hix2_shfl_xor_i32<4>(d);
                d += hix2_shfl_xor_i32<2>(d);
                d += hix2_shfl_xor_i32<1>(d);
                const int32_t pos = (d > 0) ? d : 0;
                acc = fmaf(static_cast<float>(pos), s_qw[h], acc);
                if (h + 1u < a.n_heads) q_cur = q_nxt;
            }
        }
        if (in_b_cur && lane_k == 0u) {
            out_sc[j] = valid_cur ? (acc * ksc_cur) : -__builtin_huge_valf();
        }
        if (has_nxt) {
            in_b_cur = in_b_nxt;
            valid_cur = valid_nxt;
            kv_cur = kv_nxt;
            ksc_cur = ksc_nxt;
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
    ds41_mla_lds_barrier();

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
    ds41_mla_lds_barrier();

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
template <bool MainKvI8, bool SplitK, bool UseRing = false, bool PreMat = false>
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

    __shared__ Ds41MlaSmem<MainKvI8> s_m;

    // Helper lambdas for FP16 KV software-pipelined prefetch (2x uint4 128-bit loads when
    // head_dim == 512 and 16B-aligned, with 4x uint2 fallback otherwise). Keeping loads in VGPRs
    // across the cur_buf compute loop overlaps HBM gather latency with Q.K / softmax / P.V.
    auto prefetch_f16_regs = [&](uint32_t buf, G_CPTR(uint16_t) key_row, bool aligned16, uint4& kv0, uint4& kv1, uint32_t& valid_out) __attribute__((always_inline)) {
        valid_out = (key_row != nullptr) ? 1u : 0u;
        if (lane == 0u) s_m.valid[buf][wave] = static_cast<uint8_t>(valid_out);
        kv0 = make_uint4(0u, 0u, 0u, 0u);
        kv1 = make_uint4(0u, 0u, 0u, 0u);
        if (key_row != nullptr) {
            if (aligned16) {
                G_CPTR(uint4) key_u4 = reinterpret_cast<G_CPTR(uint4)>(key_row);
                kv0 = key_u4[lane];
                kv1 = key_u4[32u + lane];
            } else {
                uint2 t0 = make_uint2(0u, 0u);
                uint2 t1 = make_uint2(0u, 0u);
                uint2 t2 = make_uint2(0u, 0u);
                uint2 t3 = make_uint2(0u, 0u);
                const uint32_t d0 = lane * 4u;
                const uint32_t d1 = 128u + lane * 4u;
                const uint32_t d2 = 256u + lane * 4u;
                const uint32_t d3 = 384u + lane * 4u;
                if (d0 + 3u < head_dim) t0 = *reinterpret_cast<G_CPTR(uint2)>(key_row + d0);
                if (d1 + 3u < head_dim) t1 = *reinterpret_cast<G_CPTR(uint2)>(key_row + d1);
                if (d2 + 3u < head_dim) t2 = *reinterpret_cast<G_CPTR(uint2)>(key_row + d2);
                if (d3 + 3u < head_dim) t3 = *reinterpret_cast<G_CPTR(uint2)>(key_row + d3);
                kv0 = make_uint4(t0.x, t0.y, t1.x, t1.y);
                kv1 = make_uint4(t2.x, t2.y, t3.x, t3.y);
            }
        }
    };
    auto store_f16_regs_to_lds = [&](uint32_t buf, bool aligned16, const uint4& kv0, const uint4& kv1, uint32_t valid_out) __attribute__((always_inline)) {
        if (valid_out == 0u) return;
        if constexpr (MainKvI8) {
            if (aligned16) {
                *reinterpret_cast<uint4*>(&s_m.u.k_f16[wave][lane * 2u]) = kv0;
                *reinterpret_cast<uint4*>(&s_m.u.k_f16[wave][64u + lane * 2u]) = kv1;
            } else {
                s_m.u.k_f16[wave][lane] = make_uint2(kv0.x, kv0.y);
                s_m.u.k_f16[wave][32u + lane] = make_uint2(kv0.z, kv0.w);
                s_m.u.k_f16[wave][64u + lane] = make_uint2(kv1.x, kv1.y);
                s_m.u.k_f16[wave][96u + lane] = make_uint2(kv1.z, kv1.w);
            }
        } else {
            if (aligned16) {
                *reinterpret_cast<uint4*>(&s_m.k_f16[buf][wave][lane * 2u]) = kv0;
                *reinterpret_cast<uint4*>(&s_m.k_f16[buf][wave][64u + lane * 2u]) = kv1;
            } else {
                s_m.k_f16[buf][wave][lane] = make_uint2(kv0.x, kv0.y);
                s_m.k_f16[buf][wave][32u + lane] = make_uint2(kv0.z, kv0.w);
                s_m.k_f16[buf][wave][64u + lane] = make_uint2(kv1.x, kv1.y);
                s_m.k_f16[buf][wave][96u + lane] = make_uint2(kv1.z, kv1.w);
            }
        }
    };

    // Phase 1: FP16 SWA window / recent KV keys in [swa_lo, swa_hi).
    // - !MainKvI8: double-buffered s_m.k_f16[0..1], 2x uint4 VGPR prefetch, 1 barrier & 8-key softmax tile.
    // - MainKvI8:  single-buffered s_m.u.k_f16 (keeps LDS <= 10 KiB for 4 WGs/CU), 4-key sub-tile.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(window_va);
    G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(recent_kv_va);
    const bool swa_aligned16 = (head_dim == 512u) &&
        ((window_va & 15ull) == 0ull) &&
        ((prefill_kv_len == 0u) || ((recent_kv_va & 15ull) == 0ull));
    const uint32_t win_mask = window_cap - 1u;
    const bool win_pow2 = (window_cap > 0u) && ((window_cap & win_mask) == 0u);

    auto resolve_swa_row = [&](uint32_t k_idx, uint32_t wpos) __attribute__((always_inline)) -> G_CPTR(uint16_t) {
        if (k_idx >= swa_hi) return nullptr;
        const uint32_t kpos = swa_first + k_idx;
        if (prefill_kv_len > 0u && kpos >= start_pos) {
            return rec_ptr + static_cast<uint64_t>(kpos - start_pos) * head_dim;
        }
        return win_ptr + static_cast<uint64_t>(wpos) * head_dim;
    };
    auto advance_wpos = [&](uint32_t& wpos) __attribute__((always_inline)) {
        wpos += 8u;
        while (window_cap > 0u && wpos >= window_cap) wpos -= window_cap;
    };

    uint32_t swa_wpos = 0u;
    if (swa_lo < swa_hi && window_cap > 0u) {
        const uint32_t kpos0 = swa_first + swa_lo + wave;
        swa_wpos = win_pow2 ? (kpos0 & win_mask) : (kpos0 % window_cap);
    }

    if constexpr (!MainKvI8) {
        if (swa_lo < swa_hi) {
            uint4 p_kv0, p_kv1;
            uint32_t p_valid = 0u;
            prefetch_f16_regs(0u, resolve_swa_row(swa_lo + wave, swa_wpos), swa_aligned16, p_kv0, p_kv1, p_valid);
            store_f16_regs_to_lds(0u, swa_aligned16, p_kv0, p_kv1, p_valid);
            ds41_mla_lds_barrier();

            uint32_t cur_buf = 0u;
            for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += 8u) {
                const uint32_t nxt_buf = cur_buf ^ 1u;
                const bool has_next = (k_base + 8u < swa_hi);
                if (has_next) {
                    advance_wpos(swa_wpos);
                    prefetch_f16_regs(nxt_buf, resolve_swa_row(k_base + 8u + wave, swa_wpos), swa_aligned16, p_kv0, p_kv1, p_valid);
                }

                if (head < n_heads) {
                    const uint32_t rem = swa_hi - k_base;
                    const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                    constexpr uint32_t kF16Sub = SplitK ? 2u : 1u;
                    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += kF16Sub) {
                        const uint32_t sub_rem = n_kt - kt_base;
                        const uint32_t n_sub = (sub_rem < kF16Sub) ? sub_rem : kF16Sub;
                        float tile_scores[kF16Sub];
                        float tile_high = high;
                        uint32_t valid_mask = 0u;
                        #pragma unroll
                        for (uint32_t s = 0u; s < kF16Sub; ++s) {
                            const uint32_t kt = kt_base + s;
                            if (s >= n_sub || s_m.valid[cur_buf][kt] == 0u) continue;
                            valid_mask |= (1u << s);
                            float dot = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint2 kv = s_m.k_f16[cur_buf][kt][static_cast<uint32_t>(b) * 32u + lane];
                                dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                                dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                            }
                            const float score = hix2_wave_sum_f32(dot) * scale;
                            tile_scores[s] = score;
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
                            for (uint32_t s = 0u; s < kF16Sub; ++s) {
                                if ((valid_mask & (1u << s)) == 0u) continue;
                                const uint32_t kt = kt_base + s;
                                const float p = ds41_exp_f32(tile_scores[s] - high);
                                denom += p;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    const uint2 kv = s_m.k_f16[cur_buf][kt][static_cast<uint32_t>(b) * 32u + lane];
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
                }
                if (has_next) {
                    store_f16_regs_to_lds(nxt_buf, swa_aligned16, p_kv0, p_kv1, p_valid);
                    ds41_mla_lds_barrier();
                }
                cur_buf = nxt_buf;
            }
        }
    } else {
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += 8u) {
            uint4 p_kv0, p_kv1;
            uint32_t p_valid = 0u;
            prefetch_f16_regs(0u, resolve_swa_row(k_base + wave, swa_wpos), swa_aligned16, p_kv0, p_kv1, p_valid);
            store_f16_regs_to_lds(0u, swa_aligned16, p_kv0, p_kv1, p_valid);
            advance_wpos(swa_wpos);
            ds41_mla_lds_barrier();

            if (head < n_heads) {
                const uint32_t rem = swa_hi - k_base;
                const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 4u) {
                    const uint32_t sub_rem = n_kt - kt_base;
                    const uint32_t n_sub = (sub_rem < 4u) ? sub_rem : 4u;
                    float tile_scores[4];
                    float tile_high = high;
                    uint32_t valid_mask = 0u;
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t kt = kt_base + s;
                        if (s >= n_sub || s_m.valid[0][kt] == 0u) continue;
                        valid_mask |= (1u << s);
                        float dot = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint2 kv = s_m.u.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
                            dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                            dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                        }
                        const float score = hix2_wave_sum_f32(dot) * scale;
                        tile_scores[s] = score;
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
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            if ((valid_mask & (1u << s)) == 0u) continue;
                            const uint32_t kt = kt_base + s;
                            const float p = ds41_exp_f32(tile_scores[s] - high);
                            denom += p;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint2 kv = s_m.u.k_f16[kt][static_cast<uint32_t>(b) * 32u + lane];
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
            }
            ds41_mla_lds_barrier();
        }
    }

    // Phase 2: Double-buffered compressed main_kv_va keys in [sel_lo, sel_hi) (1 barrier per 8 keys).
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;

    if (sel_lo < sel_hi && main_kv_va != 0ull && sel_ptr != nullptr) {
        if constexpr (!MainKvI8) {
            if (swa_lo < swa_hi) ds41_mla_lds_barrier();
            G_CPTR(uint16_t) main_ptr = reinterpret_cast<G_CPTR(uint16_t)>(main_kv_va);
            const bool main_aligned16 = (head_dim == 512u) && ((main_kv_va & 15ull) == 0ull);
            auto resolve_f16_row = [&](uint32_t s_idx) __attribute__((always_inline)) -> G_CPTR(uint16_t) {
                if constexpr (PreMat) {
                    return hix2_kir::ds41_resolve_premat_row_f16(main_ptr, sel_ptr, m, selected_k, head_dim, s_idx, sel_hi);
                }
                if (s_idx >= sel_hi) return nullptr;
                const int32_t crow = sel_ptr[s_idx];
                if constexpr (UseRing) {
                    if (crow >= 0 && static_cast<uint32_t>(crow) < n_rows && res_va != 0ull) {
                        const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(res_va)[crow];
                        if (slot >= 0 && static_cast<uint32_t>(slot) < n_slots) {
                            return main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(slot)) * head_dim;
                        }
                    }
                    return nullptr;
                } else {
                    if (crow >= 0) {
                        return main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * head_dim;
                    }
                    return nullptr;
                }
            };

            uint4 p_kv0, p_kv1;
            uint32_t p_valid = 0u;
            prefetch_f16_regs(0u, resolve_f16_row(sel_lo + wave), main_aligned16, p_kv0, p_kv1, p_valid);
            store_f16_regs_to_lds(0u, main_aligned16, p_kv0, p_kv1, p_valid);
            ds41_mla_lds_barrier();

            uint32_t cur_buf = 0u;
            for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 8u) {
                const uint32_t nxt_buf = cur_buf ^ 1u;
                const bool has_next = (s_base + 8u < sel_hi);
                // Issue next-tile global loads into VGPRs BEFORE cur_buf compute so HBM latency
                // overlaps the 8-key dot/softmax/P.V loop; commit to nxt_buf LDS after compute.
                if (has_next) {
                    prefetch_f16_regs(nxt_buf, resolve_f16_row(s_base + 8u + wave), main_aligned16, p_kv0, p_kv1, p_valid);
                }

                if (head < n_heads) {
                    const uint32_t rem = sel_hi - s_base;
                    const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                    constexpr uint32_t kF16Sub = SplitK ? 2u : 1u;
                    for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += kF16Sub) {
                        const uint32_t sub_rem = n_kt - kt_base;
                        const uint32_t n_sub = (sub_rem < kF16Sub) ? sub_rem : kF16Sub;
                        float tile_scores[kF16Sub];
                        float tile_high = high;
                        uint32_t valid_mask = 0u;
                        #pragma unroll
                        for (uint32_t s = 0u; s < kF16Sub; ++s) {
                            const uint32_t kt = kt_base + s;
                            if (s >= n_sub || s_m.valid[cur_buf][kt] == 0u) continue;
                            valid_mask |= (1u << s);
                            float dot = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint2 kv = s_m.k_f16[cur_buf][kt][static_cast<uint32_t>(b) * 32u + lane];
                                dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                                dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                            }
                            const float score = hix2_wave_sum_f32(dot) * scale;
                            tile_scores[s] = score;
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
                            for (uint32_t s = 0u; s < kF16Sub; ++s) {
                                if ((valid_mask & (1u << s)) == 0u) continue;
                                const uint32_t kt = kt_base + s;
                                const float p = ds41_exp_f32(tile_scores[s] - high);
                                denom += p;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    const uint2 kv = s_m.k_f16[cur_buf][kt][static_cast<uint32_t>(b) * 32u + lane];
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
                }
                if (has_next) {
                    store_f16_regs_to_lds(nxt_buf, main_aligned16, p_kv0, p_kv1, p_valid);
                    ds41_mla_lds_barrier();
                }
                cur_buf = nxt_buf;
            }
        } else {
            // Quantize Q per-32 groups on the fly (8 lanes/group, 4 elems/lane) and pre-multiply by `scale`.
            // Keeps `scale` dead during Phase 2 and eliminates per-key score FMULs (<= 64 VGPRs -> 16w/SIMD).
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
                    q_sc[b] = amax * (1.0f / 127.0f) * scale;
                    q_lane_sum[b] = ((q0 + q1) + (q2 + q3)) * scale;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    q_i8[b] = static_cast<int32_t>(hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv));
                }
            }

            const uint32_t rec_bytes = head_dim + 4u * (head_dim >> 5);
            const uint32_t n_u4 = head_dim >> 4;
            const uint32_t n_grp = head_dim >> 5;
            const uint32_t n_u32 = head_dim >> 2;
            const bool aligned_hd128 = ((head_dim & 127u) == 0u) && ((main_kv_va & 15ull) == 0ull);
            G_CPTR(uint8_t) main_i8_ptr = reinterpret_cast<G_CPTR(uint8_t)>(main_kv_va);

            auto resolve_i8_rec = [&](uint32_t s_idx) __attribute__((always_inline)) -> G_CPTR(uint8_t) {
                if constexpr (PreMat) {
                    return hix2_kir::ds41_resolve_premat_row_i8(main_i8_ptr, sel_ptr, m, selected_k, rec_bytes, s_idx, sel_hi);
                }
                if (s_idx >= sel_hi) return nullptr;
                const int32_t crow = sel_ptr[s_idx];
                if constexpr (UseRing) {
                    if (crow >= 0 && static_cast<uint32_t>(crow) < n_rows && res_va != 0ull) {
                        const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(res_va)[crow];
                        if (slot >= 0 && static_cast<uint32_t>(slot) < n_slots) {
                            return main_i8_ptr + static_cast<uint64_t>(static_cast<uint32_t>(slot)) * rec_bytes;
                        }
                    }
                    return nullptr;
                } else {
                    if (crow >= 0) {
                        return main_i8_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * rec_bytes;
                    }
                    return nullptr;
                }
            };
            auto store_i8_meta_to_lds = [&](uint32_t buf, uint32_t w, uint32_t g, uint32_t km) __attribute__((always_inline)) {
                float k_sc = 0.0f, k_zp = 0.0f;
                hix2_unpack_h2_word(km, k_sc, k_zp);
                s_m.u.i8.k_sc_zp[buf][w][g] = make_float2(k_sc, k_zp);
                s_m.u.i8.k_sc_zp_u8[buf][w][g] = make_float2(k_sc, fmaf(-128.0f, k_sc, k_zp));
            };
            // Software-pipelined prefetch: 5 VGPRs (uint4 kv4 + uint32_t km) for aligned_hd128.
            // Non-aligned head_dim falls back to writing disjoint nxt_buf directly.
            auto prefetch_i8_regs = [&](uint32_t buf, uint32_t s_base, uint4& kv4, uint32_t& km, uint32_t& valid_out) __attribute__((always_inline)) {
                G_CPTR(uint8_t) key_rec = resolve_i8_rec(s_base + wave);
                valid_out = (key_rec != nullptr) ? 1u : 0u;
                kv4 = make_uint4(0u, 0u, 0u, 0u);
                km = 0u;
                if (key_rec != nullptr) {
                    if (aligned_hd128) {
                        if (lane < n_u4) {
                            kv4 = reinterpret_cast<G_CPTR(uint4)>(key_rec)[lane];
                        }
                        if (lane < n_grp) {
                            km = reinterpret_cast<G_CPTR(uint32_t)>(key_rec + head_dim)[lane];
                        }
                    } else {
                        for (uint32_t wi = lane; wi < n_u32; wi += kDs41WaveSize) {
                            s_m.u.i8.k_i8[buf][wave][wi] = reinterpret_cast<G_CPTR(uint32_t)>(key_rec)[wi];
                        }
                        if (lane < n_grp) {
                            store_i8_meta_to_lds(buf, wave, lane, reinterpret_cast<G_CPTR(uint32_t)>(key_rec + head_dim)[lane]);
                        }
                    }
                }
            };
            auto store_i8_regs_to_lds = [&](uint32_t buf, const uint4& kv4, uint32_t km, uint32_t valid_out) __attribute__((always_inline)) {
                if (lane == 0u) s_m.valid[buf][wave] = static_cast<uint8_t>(valid_out);
                if (valid_out != 0u && aligned_hd128) {
                    if (lane < n_u4) {
                        *reinterpret_cast<uint4*>(&s_m.u.i8.k_i8[buf][wave][lane * 4u]) = kv4;
                    }
                    if (lane < n_grp) {
                        store_i8_meta_to_lds(buf, wave, lane, km);
                    }
                }
            };

            // Prologue: fill double-buffer slot 0 before entering the 1-barrier/tile loop.
            uint4 p_kv4;
            uint32_t p_km = 0u;
            uint32_t p_valid = 0u;
            prefetch_i8_regs(0u, sel_lo, p_kv4, p_km, p_valid);
            store_i8_regs_to_lds(0u, p_kv4, p_km, p_valid);
            ds41_mla_lds_barrier();

            uint32_t cur_buf = 0u;
            for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 8u) {
                const uint32_t nxt_buf = cur_buf ^ 1u;
                const bool has_next = (s_base + 8u < sel_hi);
                // Overlap HBM gather (uint4 kv4 + uint32_t km = 5 VGPRs) with cur_buf compute;
                // drain into nxt_buf LDS after compute to hold <= 64 VGPRs (16w/simd on gfx1030).
                if (has_next) {
                    prefetch_i8_regs(nxt_buf, s_base + 8u, p_kv4, p_km, p_valid);
                }

                if (head < n_heads) {
                    const uint32_t rem = sel_hi - s_base;
                    const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                    const uint32_t g_in_b = lane >> 3;
                    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                        if (s_m.valid[cur_buf][kt] == 0u) continue;
                        float d_acc = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                            if (d + 3u < head_dim) {
                                const uint32_t kw = s_m.u.i8.k_i8[cur_buf][kt][static_cast<uint32_t>(b) * 32u + lane];
                                const float2 ksz = s_m.u.i8.k_sc_zp[cur_buf][kt][static_cast<uint32_t>(b) * 4u + g_in_b];
                                const int32_t gd = hix2_kir::kir_dot4_i8(q_i8[b], static_cast<int32_t>(kw), 0);
                                d_acc = fmaf(ksz.y, q_lane_sum[b], fmaf(q_sc[b] * ksz.x, static_cast<float>(gd), d_acc));
                            }
                        }
                        const float score = hix2_wave_sum_f32(d_acc);
                        float p;
                        if (score > high) {
                            const float corr = ds41_exp_f32(high - score);
                            denom *= corr;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) acc[i] *= corr;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) zp_acc[b] *= corr;
                            high = score;
                            p = 1.0f;
                        } else {
                            p = ds41_exp_f32(score - high);
                        }
                        denom += p;
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                            if (d + 3u < head_dim) {
                                const uint32_t kw = s_m.u.i8.k_i8[cur_buf][kt][static_cast<uint32_t>(b) * 32u + lane];
                                const float2 ksz = s_m.u.i8.k_sc_zp_u8[cur_buf][kt][static_cast<uint32_t>(b) * 4u + g_in_b];
                                const float p_sc = p * ksz.x;
                                zp_acc[b] = fmaf(p, ksz.y, zp_acc[b]);
                                // Bias-shift signed int8 -> unsigned uint8 (x = (x^0x80) - 128) so AMDGPU lowers
                                // each byte straight to v_cvt_f32_ubyte{0..3} with -128*k_sc folded into k_sc_zp_u8.
                                const uint32_t kwu = kw ^ 0x80808080u;
                                const float v0 = static_cast<float>(kwu & 0xFFu);
                                const float v1 = static_cast<float>((kwu >> 8) & 0xFFu);
                                const float v2 = static_cast<float>((kwu >> 16) & 0xFFu);
                                const float v3 = static_cast<float>(kwu >> 24);
                                acc[b * 4 + 0] = fmaf(p_sc, v0, acc[b * 4 + 0]);
                                acc[b * 4 + 1] = fmaf(p_sc, v1, acc[b * 4 + 1]);
                                acc[b * 4 + 2] = fmaf(p_sc, v2, acc[b * 4 + 2]);
                                acc[b * 4 + 3] = fmaf(p_sc, v3, acc[b * 4 + 3]);
                            }
                        }
                    }
                }
                if (has_next) {
                    store_i8_regs_to_lds(nxt_buf, p_kv4, p_km, p_valid);
                    ds41_mla_lds_barrier();
                }
                cur_buf = nxt_buf;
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
#if defined(__gfx1011__) || defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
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
#if defined(__gfx1011__) || defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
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
#if defined(__gfx1011__) || defined(__gfx1030__)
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
#if defined(__gfx1011__) || defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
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
#if defined(__gfx1011__) || defined(__gfx1030__)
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
        ds41_mla_lds_barrier();
        if (tid == 0u) {
            float mx = sink_val;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) mx = fmaxf(mx, s_red[w]);
            s_max_h = mx;
        }
        ds41_mla_lds_barrier();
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
        ds41_mla_lds_barrier();
        if (tid == 0u) {
            float tot_d = ds41_exp_f32(sink_val - max_h);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) tot_d += s_red[w];
            s_inv_d = 1.0f / tot_d;
        }
        ds41_mla_lds_barrier();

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

// Issue #307: Materialize selected FP16 compressed KV rows once via HIX2-KIR.
// Grid: (selected_k, m_tokens, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_materialize_selected_kv_f16(Hix2Ds41MatKvArgs a) {
    hix2_kir::ds41_materialize_selected_kv_f16(a, blockIdx.x, blockIdx.y, threadIdx.x);
}

// Issue #307: Materialize selected packed INT8 per-32 KV records verbatim via HIX2-KIR,
// preserving exact INT8 query quantization and dot-product semantics in splitk_i8_premat.
// Grid: (selected_k, m_tokens, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_materialize_selected_kv_i8(Hix2Ds41MatKvArgs a) {
    hix2_kir::ds41_materialize_selected_kv_i8_packed(a, blockIdx.x, blockIdx.y, threadIdx.x);
}

// Issue #307: Consumer Split-K 8-head MQA Sparse MLA reading pre-materialized contiguous FP16 selected KV.
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
#if defined(__gfx1011__) || defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
void hix2_ds41_sparse_mla_mqa8_splitk_premat(Hix2Ds41SparseMlaMqaArgs a) {
    ds41_sparse_mla_mqa8_impl<false, true, false, true>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        a.partial_o_va, a.partial_lse_va,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, a.split_k, a.scale);
}

// Issue #307: Consumer Split-K 8-head MQA Sparse MLA reading pre-materialized packed INT8 per-32 selected KV.
// Preserves exact baseline _i8 query quantization, sdot4 math, and zero-point correction (bit-exact).
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
#if defined(__gfx1011__) || defined(__gfx1030__)
__attribute__((amdgpu_waves_per_eu(16, 16)))
#endif
void hix2_ds41_sparse_mla_mqa8_splitk_i8_premat(Hix2Ds41SparseMlaMqaArgs a) {
    ds41_sparse_mla_mqa8_impl<true, true, false, true>(
        a.q_va, a.window_va, a.recent_kv_va, a.main_kv_va, a.selected_va, a.sink_va, a.out_va,
        a.partial_o_va, a.partial_lse_va,
        a.m_tokens, a.start_pos, a.n_heads, a.head_dim, a.window_cap, a.ratio,
        a.selected_k, a.selected_stride, a.prefill_kv_len, a.split_k, a.scale);
}

// Issue #308: Deterministic single-workgroup merge of TP-sharded (score, global_id) top-K pairs via HIX2-KIR.
// Grid: (1, 1, 1), Block: (256, 1, 1). Supports world * k_local <= 2048 (16 KiB LDS).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_idx_topk_merge_pairs(Hix2Ds41IdxTopkMergeArgs a) {
    __shared__ uint32_t s_key[hix2_kir::kDs41IdxMergeMaxPairs];
    __shared__ int32_t s_id[hix2_kir::kDs41IdxMergeMaxPairs];
    hix2_kir::ds41_idx_topk_merge_pairs(a, s_key, s_id, threadIdx.x);
}
