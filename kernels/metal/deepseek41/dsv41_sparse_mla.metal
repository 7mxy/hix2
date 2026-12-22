// HIX2-KIR-METAL: DeepSeek-V4.1 Sparse MLA (YaRN tail RoPE, SWA Window, 2:1 Compressor, Indexer Top-K, Sparse Attention)
#include "../common/hix2_metal_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define HIX2_HAS_NAX_TENSOR_OPS 1
#else
#define HIX2_HAS_NAX_TENSOR_OPS 0
#endif

static inline float ds41_rope_freq(
    uint32_t i,
    float theta,
    uint32_t orig_max_pos,
    float factor,
    float beta_fast,
    float beta_slow,
    bool compressed) {
    const float exponent = float(2u * i) / 64.0f;
    float freq = pow(theta, -exponent);
    if (compressed && orig_max_pos > 0u) {
        const float pi = 3.14159265358979323846f;
        const float ltheta = log(theta);
        const float lorig = log(float(orig_max_pos) / (beta_fast * 2.0f * pi));
        const float hiorig = log(float(orig_max_pos) / (beta_slow * 2.0f * pi));
        const float low = max(floor(64.0f * lorig / (2.0f * ltheta)), 0.0f);
        const float high = min(ceil(64.0f * hiorig / (2.0f * ltheta)), 63.0f);
        const float ramp = clamp((float(i) - low) / max(high - low, 1.0e-3f), 0.0f, 1.0f);
        const float smooth = 1.0f - ramp;
        freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
    }
    return freq;
}

// Rotates last rope_dim (64) elements of every [m, head, head_dim].
// Grid: (n_heads, m_tokens, 1), Block: (32, 1, 1)
kernel void hix2_ds41_rope_partial(
    constant Hix2Ds41RopeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head = gid.x;
    const uint32_t m = gid.y;
    const uint32_t i = lid.x;
    if (head >= a.n_heads || m >= a.m_tokens || i >= (a.rope_dim >> 1)) return;

    const uint32_t pos = a.start_pos + m * a.pos_stride;
    const float freq = ds41_rope_freq(
        i, a.theta, a.orig_max_pos, a.factor, a.beta_fast, a.beta_slow, a.compressed != 0u);
    const float angle = float(pos) * freq;
    const float c = cos(angle);
    const float s = sin(angle) * ((a.inverse != 0u) ? -1.0f : 1.0f);

    device uint16_t* row = reinterpret_cast<device uint16_t*>(a.x_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    const uint32_t at = a.head_dim - a.rope_dim + 2u * i;
    const float x0 = hix2_h_bits2f(row[at]);
    const float x1 = hix2_h_bits2f(row[at + 1u]);
    row[at] = hix2_f2h_bits(x0 * c - x1 * s);
    row[at + 1u] = hix2_f2h_bits(x0 * s + x1 * c);
}

kernel void hix2_ds41_kv_window_store(
    constant Hix2Ds41KvWindowStoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    if (a.m_tokens > a.window_cap && m < (a.m_tokens - a.window_cap)) return;
    const uint32_t slot = (a.start_pos + m) % a.window_cap;
    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.kv_va) + uint64_t(m) * a.hidden;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.window_va) + uint64_t(slot) * a.hidden;
    dst[d] = src[d];
}

// 2:1 softmax pooling: kv_pairs[p, 0/1, d] + gate_pairs[p, 0/1, d] -> out[p, d]
kernel void hix2_ds41_compress_pool(
    constant Hix2Ds41CompressPoolArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t p = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (p >= a.n_pairs || d >= a.hidden) return;
    const uint64_t idx0 = (uint64_t(p) * 2u + 0u) * a.hidden + d;
    const uint64_t idx1 = (uint64_t(p) * 2u + 1u) * a.hidden + d;
    device const uint16_t* kv = reinterpret_cast<device const uint16_t*>(a.kv_pairs_va);
    device const uint16_t* gt = reinterpret_cast<device const uint16_t*>(a.gate_pairs_va);
    const float g0 = hix2_h_bits2f(gt[idx0]);
    const float g1 = hix2_h_bits2f(gt[idx1]);
    const float hi = fmax(g0, g1);
    const float p0 = exp(g0 - hi);
    const float p1 = exp(g1 - hi);
    const float inv_d = 1.0f / (p0 + p1);
    const float v = (hix2_h_bits2f(kv[idx0]) * p0 + hix2_h_bits2f(kv[idx1]) * p1) * inv_d;
    reinterpret_cast<device uint16_t*>(a.out_va)[uint64_t(p) * a.hidden + d] = hix2_f2h_bits(v);
}

// Multi-head indexer scoring: 1 SIMDgroup (32 lanes) per (key_row, token_m).
// Grid: (kv_len_max, m_tokens, 1), Block: (32, 1, 1)
kernel void hix2_ds41_indexer_score(
    constant Hix2Ds41IndexerScoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row = gid.x;
    const uint32_t m = gid.y;
    const uint32_t lane = lid.x;
    if (m >= a.m_tokens) return;

    const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.kv_len;
    if (row >= a.max_kv_stride) return;
    if (row >= causal_len) {
        if (lane == 0u) reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = -INFINITY;
        return;
    }
    if (a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
        if (reinterpret_cast<device const uint8_t*>(a.cand_mask_va)[uint64_t(m) * a.max_kv_stride + row] == 0u) {
            if (lane == 0u) reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = -INFINITY;
            return;
        }
    }

    // Load 4 halfs per lane via uint2 (head_dim == 128 -> 32 * 4 = 128)
    device const uint16_t* k_ptr = reinterpret_cast<device const uint16_t*>(a.k_idx_va) + uint64_t(row) * a.head_dim;
    const uint32_t c0 = lane * 4u;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (c0 + 3u < a.head_dim) {
        const uint2 k_pk = *reinterpret_cast<device const uint2*>(k_ptr + c0);
        hix2_unpack_h2_word(k_pk.x, k0, k1);
        hix2_unpack_h2_word(k_pk.y, k2, k3);
    }

    device const uint16_t* q_tok = reinterpret_cast<device const uint16_t*>(a.q_idx_va) +
        uint64_t(m) * a.n_heads * a.head_dim;
    device const uint16_t* w_tok = reinterpret_cast<device const uint16_t*>(a.weights_va) +
        uint64_t(m) * a.n_heads;

    float score = 0.0f;
    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        device const uint16_t* q_hd = q_tok + uint64_t(h) * a.head_dim;
        float dot = 0.0f;
        if (c0 + 3u < a.head_dim) {
            const uint2 q_pk = *reinterpret_cast<device const uint2*>(q_hd + c0);
            float q0, q1, q2, q3;
            hix2_unpack_h2_word(q_pk.x, q0, q1);
            hix2_unpack_h2_word(q_pk.y, q2, q3);
            dot = fma(k0, q0, fma(k1, q1, fma(k2, q2, k3 * q3)));
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
            const float w = hix2_h_bits2f(w_tok[h]) * a.weight_scale;
            score += fmax(dot, 0.0f) * w;
        }
    }
    if (lane == 0u) {
        reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = score;
    }
}

// Fast exact top-k selection per token using parallel threshold binary search + gather + ascending sort.
// Also populates candidate block mask (`cand_mask_va`) on candidate_source_layer if `candidate_blocks > 0`.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_indexer_topk(
    constant Hix2Ds41IndexerTopkArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    device const float* sc = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.score_stride;
    device int32_t* out_idx = reinterpret_cast<device int32_t*>(a.out_indices_va) + uint64_t(m) * a.topk;

    const uint32_t count = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.fixed_kv_len;
    const uint32_t k_sel = min(count, a.topk);

    // Optional candidate blocks update (block_size = 8, always include last block)
    threadgroup float s_red[8];
    threadgroup uint32_t s_cnt[8];
    threadgroup float s_lo, s_hi;
    threadgroup uint32_t s_emit;

    if (a.candidate_blocks > 0u && a.out_cand_va != 0ull && count > 0u) {
        device uint8_t* cand = reinterpret_cast<device uint8_t*>(a.out_cand_va) + uint64_t(m) * a.score_stride;
        const uint32_t nblocks = (count + a.block_size - 1u) / a.block_size;
        for (uint32_t i = tid; i < count; i += 256u) cand[i] = 0u;
        const uint32_t target_b = min(nblocks, a.candidate_blocks);
        if (nblocks <= target_b) {
            for (uint32_t i = tid; i < count; i += 256u) cand[i] = 1u;
        } else {
            // Always include the last block, and binary-search over finite maxes of blocks [0 .. nblocks - 2].
            const uint32_t last_b = nblocks - 1u;
            const uint32_t last_r0 = last_b * a.block_size;
            for (uint32_t r = last_r0 + tid; r < count; r += 256u) cand[r] = 1u;
            const uint32_t rem_target = (target_b > 0u) ? (target_b - 1u) : 0u;

            float b_lo = INFINITY, b_hi = -INFINITY;
            for (uint32_t b = tid; b < last_b; b += 256u) {
                float mx = -INFINITY;
                const uint32_t r1 = min((b + 1u) * a.block_size, count);
                for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                if (isfinite(mx)) { b_lo = fmin(b_lo, mx); b_hi = fmax(b_hi, mx); }
            }
            b_lo = simd_min(b_lo); b_hi = simd_max(b_hi);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = b_lo;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float mn = INFINITY;
                for (uint32_t w = 0u; w < 8u; ++w) mn = fmin(mn, s_red[w]);
                s_lo = mn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 31u) == 0u) s_red[tid >> 5] = b_hi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float mx = -INFINITY;
                for (uint32_t w = 0u; w < 8u; ++w) mx = fmax(mx, s_red[w]);
                s_hi = mx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int it = 0; it < 30; ++it) {
                const float mid = 0.5f * (s_lo + s_hi);
                uint32_t cnt = 0u;
                for (uint32_t b = tid; b < last_b; b += 256u) {
                    float mx = -INFINITY;
                    const uint32_t r1 = min((b + 1u) * a.block_size, count);
                    for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                    if (mx >= mid) ++cnt;
                }
                cnt = simd_sum(cnt);
                if ((tid & 31u) == 0u) s_cnt[tid >> 5] = cnt;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint32_t tot = 0u;
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
                    if (tot >= rem_target) s_lo = mid; else s_hi = mid;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) s_emit = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float thresh = s_lo;
            for (uint32_t b = tid; b < last_b; b += 256u) {
                float mx = -INFINITY;
                const uint32_t r1 = min((b + 1u) * a.block_size, count);
                for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                if (mx > thresh) {
                    const uint32_t old = atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&s_emit), 1u, memory_order_relaxed);
                    if (old < rem_target) {
                        for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u && s_emit < rem_target) {
                for (uint32_t b = 0u; b < last_b && s_emit < rem_target; ++b) {
                    float mx = -INFINITY;
                    const uint32_t r1 = min((b + 1u) * a.block_size, count);
                    for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                    if (mx == thresh) {
                        for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                        ++s_emit;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint32_t i = tid; i < a.topk; i += 256u) out_idx[i] = (i < k_sel) ? int32_t(i) : -1;
    if (k_sel == 0u || count <= a.topk) return;

    // Select exact k_sel elements from sc[0..count-1] using parallel binary search on score threshold
    float v_lo = INFINITY, v_hi = -INFINITY;
    for (uint32_t r = tid; r < count; r += 256u) {
        const float v = sc[r];
        if (isfinite(v)) { v_lo = fmin(v_lo, v); v_hi = fmax(v_hi, v); }
    }
    v_lo = simd_min(v_lo); v_hi = simd_max(v_hi);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v_lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mn = INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) mn = fmin(mn, s_red[w]);
        s_lo = mn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v_hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) mx = fmax(mx, s_red[w]);
        s_hi = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int it = 0; it < 32; ++it) {
        const float mid = 0.5f * (s_lo + s_hi);
        uint32_t cnt = 0u;
        for (uint32_t r = tid; r < count; r += 256u) {
            if (sc[r] >= mid) ++cnt;
        }
        cnt = simd_sum(cnt);
        if ((tid & 31u) == 0u) s_cnt[tid >> 5] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint32_t tot = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
            if (tot >= k_sel) s_lo = mid; else s_hi = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) s_emit = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float thresh = s_lo;
    for (uint32_t r = tid; r < count; r += 256u) {
        if (sc[r] > thresh) {
            const uint32_t slot = atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&s_emit), 1u, memory_order_relaxed);
            if (slot < k_sel) out_idx[slot] = int32_t(r);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint32_t r = 0u; r < count && s_emit < k_sel; ++r) {
            if (sc[r] >= thresh && sc[r] <= thresh) {
                out_idx[s_emit++] = int32_t(r);
            }
        }
        // Fallback fill if floating tie rounding left slots
        for (uint32_t r = 0u; r < count && s_emit < k_sel; ++r) {
            if (!isfinite(sc[r])) out_idx[s_emit++] = int32_t(r);
        }
        // Insertion/shell sort ascending (k_sel <= 512)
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

// Barrier-free 4-wave Sparse MLA Attention: 4 SIMDgroups split K keys (k_idx += 4)
// with uint2 vectorized loads and a single final cross-wave online-softmax combine.
// Grid: (n_heads, m_tokens, 1), Block: (128, 1, 1)
kernel void hix2_ds41_sparse_mla(
    constant Hix2Ds41SparseMlaArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head = gid.x;
    const uint32_t m = gid.y;
    if (head >= a.n_heads || m >= a.m_tokens) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(a.q_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    float qv[16];
    float acc[16];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f; acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        if (d + 3u < a.head_dim) {
            const uint2 qp = *reinterpret_cast<device const uint2*>(q_ptr + d);
            hix2_unpack_h2_word(qp.x, qv[b * 4 + 0], qv[b * 4 + 1]);
            hix2_unpack_h2_word(qp.y, qv[b * 4 + 2], qv[b * 4 + 3]);
        } else {
            qv[b * 4 + 0] = 0.0f; qv[b * 4 + 1] = 0.0f; qv[b * 4 + 2] = 0.0f; qv[b * 4 + 3] = 0.0f;
        }
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = min(cur_pos + 1u, a.window_cap);
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
    device const uint16_t* rec_ptr = reinterpret_cast<device const uint16_t*>(a.recent_kv_va);
    device const uint16_t* main_ptr = reinterpret_cast<device const uint16_t*>(a.main_kv_va);
    device const int32_t* sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.selected_va) + uint64_t(m) * a.selected_stride) : nullptr;
    const uint32_t sel_count = (a.ratio > 0u && sel_ptr != nullptr)
        ? min((cur_pos + 1u) / a.ratio, a.selected_k) : 0u;
    const uint32_t total_keys = swa_count + sel_count;

    for (uint32_t k_idx = wave; k_idx < total_keys; k_idx += 4u) {
        device const uint16_t* key_row = nullptr;
        if (k_idx < swa_count) {
            const uint32_t kpos = swa_first + k_idx;
            if (a.prefill_kv_len > 0u && kpos >= a.start_pos) {
                key_row = rec_ptr + uint64_t(kpos - a.start_pos) * a.head_dim;
            } else {
                key_row = win_ptr + uint64_t(kpos % a.window_cap) * a.head_dim;
            }
        } else {
            const int32_t crow = sel_ptr[k_idx - swa_count];
            if (crow >= 0 && main_ptr != nullptr) {
                key_row = main_ptr + uint64_t(uint32_t(crow)) * a.head_dim;
            }
        }
        if (key_row == nullptr) continue;

        float kv[16];
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = uint32_t(b) * 128u + lane * 4u;
            if (d + 3u < a.head_dim) {
                const uint2 kp = *reinterpret_cast<device const uint2*>(key_row + d);
                float k0, k1, k2, k3;
                hix2_unpack_h2_word(kp.x, k0, k1);
                hix2_unpack_h2_word(kp.y, k2, k3);
                kv[b * 4 + 0] = k0; kv[b * 4 + 1] = k1; kv[b * 4 + 2] = k2; kv[b * 4 + 3] = k3;
                dot = fma(qv[b * 4 + 0], k0, fma(qv[b * 4 + 1], k1, fma(qv[b * 4 + 2], k2, fma(qv[b * 4 + 3], k3, dot))));
            } else {
                kv[b * 4 + 0] = 0.0f; kv[b * 4 + 1] = 0.0f; kv[b * 4 + 2] = 0.0f; kv[b * 4 + 3] = 0.0f;
            }
        }
        const float score = simd_sum(dot) * a.scale;
        const float next_high = fmax(high, score);
        const float corr = exp(high - next_high);
        const float p = exp(score - next_high);
        denom = denom * corr + p;
        high = next_high;
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = fma(p, kv[j], acc[j] * corr);
    }

    threadgroup float s_high[4];
    threadgroup float s_denom[4];
    threadgroup float s_acc[4][512];
    if (lane == 0u) {
        s_high[wave] = high;
        s_denom[wave] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sink_val = reinterpret_cast<device const float*>(a.sink_va)[head];
    const float max_high = fmax(fmax(s_high[0], s_high[1]), fmax(fmax(s_high[2], s_high[3]), sink_val));
    const float corr_w = (denom > 0.0f) ? exp(high - max_high) : 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        if (d + 3u < a.head_dim) {
            s_acc[wave][d + 0u] = acc[b * 4 + 0] * corr_w;
            s_acc[wave][d + 1u] = acc[b * 4 + 1] * corr_w;
            s_acc[wave][d + 2u] = acc[b * 4 + 2] * corr_w;
            s_acc[wave][d + 3u] = acc[b * 4 + 3] * corr_w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_denom = exp(sink_val - max_high);
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_denom[w] > 0.0f) tot_denom += s_denom[w] * exp(s_high[w] - max_high);
    }
    const float inv_denom = 1.0f / tot_denom;
    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    const uint32_t d0 = tid * 4u;
    if (d0 + 3u < a.head_dim) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const float sum_v = (s_acc[0][d0 + j] + s_acc[1][d0 + j]) + (s_acc[2][d0 + j] + s_acc[3][d0 + j]);
            out_row[d0 + j] = hix2_f2h_bits(sum_v * inv_denom);
        }
    }
}

kernel void hix2_ds41_copy_rows(
    constant Hix2Ds41CopyRowsArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t i = gid.x * 256u + lid.x;
    if (i >= a.n_elems) return;
    reinterpret_cast<device uint16_t*>(a.dst_va)[i] = reinterpret_cast<device const uint16_t*>(a.src_va)[i];
}

// 2D strided slice copy (f16): replaces per-token `copy_rows` loops during grouped `wo_a`.
// Grid: (ceil(m_tokens * width / 256), 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_strided_copy_2d(
    constant Hix2Ds41StridedCopy2dArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t idx = gid.x * 256u + lid.x;
    const uint32_t total = a.m_tokens * a.width;
    if (idx >= total) return;
    const uint32_t m = idx / a.width;
    const uint32_t c = idx % a.width;
    reinterpret_cast<device uint16_t*>(a.dst_va)[uint64_t(m) * a.dst_stride + c] =
        reinterpret_cast<device const uint16_t*>(a.src_va)[uint64_t(m) * a.src_stride + c];
}

// Batched 8-row-per-TG multi-head indexer scoring with shared-memory Q caching.
// Grid: (ceil(kv_len_max / 8), m_tokens, 1), Block: (256, 1, 1) (8 SIMDgroups)
kernel void hix2_ds41_indexer_score_b8(
    constant Hix2Ds41IndexerScoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.y;
    if (m >= a.m_tokens) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t row = gid.x * 8u + wave;

    // Cache Q[m, 0..31, 0..127] (as half4/uint2[32][32] = 8192 B) and scaled weights in TG memory.
    threadgroup uint2 s_q[32][32];
    threadgroup float s_w[32];
    device const uint16_t* q_tok = reinterpret_cast<device const uint16_t*>(a.q_idx_va) +
        uint64_t(m) * a.n_heads * a.head_dim;
    device const uint16_t* w_tok = reinterpret_cast<device const uint16_t*>(a.weights_va) +
        uint64_t(m) * a.n_heads;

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
            s_q[h][l] = *reinterpret_cast<device const uint2*>(q_tok + uint64_t(h) * a.head_dim + l * 4u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= a.max_kv_stride) return;
    const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.kv_len;
    if (row >= causal_len) {
        if (lane == 0u) reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = -INFINITY;
        return;
    }
    if (a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
        if (reinterpret_cast<device const uint8_t*>(a.cand_mask_va)[uint64_t(m) * a.max_kv_stride + row] == 0u) {
            if (lane == 0u) reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = -INFINITY;
            return;
        }
    }

    device const uint16_t* k_ptr = reinterpret_cast<device const uint16_t*>(a.k_idx_va) + uint64_t(row) * a.head_dim;
    const uint32_t c0 = lane * 4u;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (c0 + 3u < a.head_dim) {
        const uint2 k_pk = *reinterpret_cast<device const uint2*>(k_ptr + c0);
        hix2_unpack_h2_word(k_pk.x, k0, k1);
        hix2_unpack_h2_word(k_pk.y, k2, k3);
    }

    float score = 0.0f;
    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        float dot = 0.0f;
        if (c0 + 3u < a.head_dim) {
            const uint2 q_pk = use_tg
                ? s_q[h][lane]
                : *reinterpret_cast<device const uint2*>(q_tok + uint64_t(h) * a.head_dim + c0);
            float q0, q1, q2, q3;
            hix2_unpack_h2_word(q_pk.x, q0, q1);
            hix2_unpack_h2_word(q_pk.y, q2, q3);
            dot = fma(k0, q0, fma(k1, q1, fma(k2, q2, k3 * q3)));
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
            const float w = use_tg ? s_w[h] : (hix2_h_bits2f(w_tok[h]) * a.weight_scale);
            score += fmax(dot, 0.0f) * w;
        }
    }
    if (lane == 0u) {
        reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = score;
    }
}

// Prefill NAX 32x32 tiled multi-head indexer scoring (loads K once across 32 queries x N heads, skips masked-out 32x32 tiles).
// Grid: (ceil(max_kv_stride / 32), ceil(m_tokens / 32), 1), Block: (256, 1, 1)
kernel void hix2_ds41_indexer_score_nax(
    constant Hix2Ds41IndexerScoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row0 = gid.x * 32u;
    const uint32_t m0 = gid.y * 32u;
    const uint32_t tid = lid.x;
    if (m0 >= a.m_tokens || row0 >= a.max_kv_stride || a.head_dim != 128u) return;

    device const uint8_t* cand = reinterpret_cast<device const uint8_t*>(a.cand_mask_va);
    device float* out_sc = reinterpret_cast<device float*>(a.out_scores_va);

    threadgroup uint8_t s_act[32][32];
    threadgroup atomic_uint s_any;
    if (tid == 0u) atomic_store_explicit(&s_any, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool local_any = false;
    for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
        const uint32_t mr = idx >> 5;
        const uint32_t kr = idx & 31u;
        const uint32_t gm = m0 + mr;
        const uint32_t gr = row0 + kr;
        bool act = (gm < a.m_tokens && gr < a.max_kv_stride);
        if (act) {
            const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + gm + 1u) / a.ratio) : a.kv_len;
            if (gr >= causal_len) act = false;
            else if (a.use_cand_mask != 0u && cand != nullptr && cand[uint64_t(gm) * a.max_kv_stride + gr] == 0u) {
                act = false;
            }
        }
        s_act[mr][kr] = act ? 1u : 0u;
        if (act) local_any = true;
    }
    if (simd_any(local_any) && (tid & 31u) == 0u) {
        atomic_store_explicit(&s_any, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&s_any, memory_order_relaxed) == 0u) {
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kr = idx & 31u;
            const uint32_t gm = m0 + mr;
            const uint32_t gr = row0 + kr;
            if (gm < a.m_tokens && gr < a.max_kv_stride) {
                out_sc[uint64_t(gm) * a.max_kv_stride + gr] = -INFINITY;
            }
        }
        return;
    }

    device const uint16_t* k_base = reinterpret_cast<device const uint16_t*>(a.k_idx_va);
    device const uint16_t* q_base = reinterpret_cast<device const uint16_t*>(a.q_idx_va);
    device const uint16_t* w_base = reinterpret_cast<device const uint16_t*>(a.weights_va);

    threadgroup half s_k[32][128];
    threadgroup union {
        half q[32][128];
        float d[32][32];
    } s_qd;
    threadgroup float s_acc[32][32];

    for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
        const uint32_t mr = idx >> 5;
        const uint32_t kr = idx & 31u;
        s_acc[mr][kr] = (s_act[mr][kr] != 0u) ? 0.0f : -INFINITY;
    }

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t ki = pass * 256u + tid;
        const uint32_t kr = ki >> 4;
        const uint32_t kc = (ki & 15u) * 8u;
        const uint32_t gr = row0 + kr;
        uint4 kv = uint4(0u);
        if (gr < a.max_kv_stride) {
            kv = *reinterpret_cast<device const uint4*>(k_base + uint64_t(gr) * 128u + kc);
        }
        *reinterpret_cast<threadgroup uint4*>(&s_k[kr][kc]) = kv;
    }

#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(&s_qd.q[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(&s_k[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(&s_qd.d[0][0], dextents<int32_t, 2>(32, 32));
#endif

    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t qi = pass * 256u + tid;
            const uint32_t mr = qi >> 4;
            const uint32_t kc = (qi & 15u) * 8u;
            const uint32_t gm = m0 + mr;
            uint4 qv = uint4(0u);
            if (gm < a.m_tokens) {
                qv = *reinterpret_cast<device const uint4*>(
                    q_base + (uint64_t(gm) * a.n_heads + h) * 128u + kc);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_qd.q[mr][kc]) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if HIX2_HAS_NAX_TENSOR_OPS
        auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }
        op.run(tQ, tK, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT.store(tD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kr = idx & 31u;
            if (s_act[mr][kr] != 0u) {
                const uint32_t gm = m0 + mr;
                const float w = hix2_h_bits2f(w_base[uint64_t(gm) * a.n_heads + h]) * a.weight_scale;
                s_acc[mr][kr] += fmax(s_qd.d[mr][kr], 0.0f) * w;
            }
        }
#else
        for (uint32_t c_idx = tid; c_idx < 1024u; c_idx += 256u) {
            const uint32_t mr = c_idx >> 5;
            const uint32_t kr = c_idx & 31u;
            if (s_act[mr][kr] != 0u) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    dot = fma(float(s_qd.q[mr][d]), float(s_k[kr][d]), dot);
                }
                const uint32_t gm = m0 + mr;
                const float w = hix2_h_bits2f(w_base[uint64_t(gm) * a.n_heads + h]) * a.weight_scale;
                s_acc[mr][kr] += fmax(dot, 0.0f) * w;
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
        const uint32_t mr = idx >> 5;
        const uint32_t kr = idx & 31u;
        const uint32_t gm = m0 + mr;
        const uint32_t gr = row0 + kr;
        if (gm < a.m_tokens && gr < a.max_kv_stride) {
            out_sc[uint64_t(gm) * a.max_kv_stride + gr] = s_acc[mr][kr];
        }
    }
}
