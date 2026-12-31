// HIX2-KIR-METAL: DeepSeek-V4.1 Sparse MLA (YaRN tail RoPE, SWA Window, 2:1 Compressor, Indexer Top-K, Sparse Attention)
#include "../common/hix2_metal_common.h"
#include "../common/hix2_metal_rkv_gqa.h"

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

static inline uint32_t ds41_score_ord(float v) {
    if (!isfinite(v)) return 0u;
    if (v == 0.0f) return 0x80000000u;
    const uint32_t u = as_type<uint32_t>(v);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

static inline float ds41_block_max(device const float* sc, uint32_t b, uint32_t block_size, uint32_t count) {
    const uint32_t r0 = b * block_size;
    if (block_size == 8u && r0 + 8u <= count && ((reinterpret_cast<uint64_t>(sc) & 15ull) == 0ull)) {
        const float4 v0 = *reinterpret_cast<device const float4*>(sc + r0);
        const float4 v1 = *reinterpret_cast<device const float4*>(sc + r0 + 4u);
        const float m0 = fmax(fmax(v0.x, v0.y), fmax(v0.z, v0.w));
        const float m1 = fmax(fmax(v1.x, v1.y), fmax(v1.z, v1.w));
        return fmax(m0, m1);
    }
    float mx = -INFINITY;
    const uint32_t r1 = min(r0 + block_size, count);
    for (uint32_t r = r0; r < r1; ++r) mx = fmax(mx, sc[r]);
    return mx;
}

static inline void ds41_pick_radix_bucket(
    threadgroup atomic_uint* s_hist,
    uint32_t nb,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    threadgroup uint32_t* s_cnt,
    threadgroup uint32_t& s_wh,
    threadgroup uint32_t& s_rem_w,
    threadgroup uint32_t& s_win,
    threadgroup uint32_t& s_krem,
    threadgroup uint32_t& s_early) {
    const uint32_t per = nb >> 8;
    uint32_t my_sum = 0u;
    const uint32_t base_t = tid * per;
    for (uint32_t j = 0u; j < per; ++j) {
        my_sum += atomic_load_explicit(&s_hist[base_t + j], memory_order_relaxed);
    }
    const uint32_t wsum = simd_sum(my_sum);
    if (lane == 0u) s_cnt[wave] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint32_t tot = 0u;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_early == 0u && wave == s_wh) {
        const uint32_t rev_sum = simd_shuffle(my_sum, static_cast<ushort>(31u - lane));
        const uint32_t rev_inc = simd_prefix_inclusive_sum(rev_sum);
        const uint32_t rev_prev = rev_inc - rev_sum;
        if (rev_prev < s_rem_w && rev_inc >= s_rem_w) {
            const uint32_t real_lane = 31u - lane;
            const uint32_t base_b = (s_wh * 32u + real_lane) * per;
            uint32_t l_acc = rev_prev;
            for (int j = static_cast<int>(per) - 1; j >= 0; --j) {
                const uint32_t c = atomic_load_explicit(&s_hist[base_b + static_cast<uint32_t>(j)], memory_order_relaxed);
                if (l_acc + c >= s_rem_w) {
                    s_win = base_b + static_cast<uint32_t>(j);
                    s_krem = s_rem_w - l_acc;
                    break;
                }
                l_acc += c;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void ds41_pick_asc_bucket(
    threadgroup atomic_uint* s_hist,
    uint32_t need,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    threadgroup uint32_t* s_cnt,
    threadgroup uint32_t& s_wh,
    threadgroup uint32_t& s_rem_w,
    threadgroup uint32_t& s_win,
    threadgroup uint32_t& s_krem) {
    uint32_t my_sum = 0u;
    const uint32_t base_t = tid * 8u;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        my_sum += atomic_load_explicit(&s_hist[base_t + j], memory_order_relaxed);
    }
    const uint32_t wsum = simd_sum(my_sum);
    if (lane == 0u) s_cnt[wave] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        s_win = 2048u;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave == s_wh) {
        const uint32_t inc = simd_prefix_inclusive_sum(my_sum);
        const uint32_t prev = inc - my_sum;
        if (prev < s_rem_w && inc >= s_rem_w) {
            uint32_t l_acc = prev;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t c = atomic_load_explicit(&s_hist[base_t + j], memory_order_relaxed);
                if (l_acc + c >= s_rem_w) {
                    s_win = base_t + j;
                    s_krem = s_rem_w - l_acc;
                    break;
                }
                l_acc += c;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline uint32_t ds41_block_prefix_rank(
    bool match,
    uint32_t emitted_w,
    uint32_t wave,
    uint32_t lane,
    threadgroup uint32_t* s_cnt,
    thread uint32_t& tot_blk) {
    const uint32_t eq = match ? 1u : 0u;
    const uint32_t winc = simd_prefix_inclusive_sum(eq);
    if (lane == 31u) s_cnt[wave] = winc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Fast exact top-k selection per token using 3-pass 11-bit LDS radix threshold + parallel emit + LDS bitonic sort.
// Also populates candidate block mask (`cand_mask_va`) on candidate_source_layer if `candidate_blocks > 0`.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_indexer_topk(
    constant Hix2Ds41IndexerTopkArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    device const float* sc = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.score_stride;
    device int32_t* out_idx = reinterpret_cast<device int32_t*>(a.out_indices_va) + uint64_t(m) * a.topk;

    const uint32_t count = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.fixed_kv_len;
    const uint32_t k_sel = min(count, a.topk);

    threadgroup atomic_uint s_hist[2048];
    threadgroup int32_t s_sort[2048];
    threadgroup uint32_t s_cnt[8];
    threadgroup uint32_t s_wh, s_rem_w, s_win, s_krem, s_early;
    threadgroup atomic_uint s_emit;

    if (a.candidate_blocks > 0u && a.out_cand_va != 0ull && count > 0u) {
        device uint8_t* cand = reinterpret_cast<device uint8_t*>(a.out_cand_va) + uint64_t(m) * a.score_stride;
        const uint32_t nblocks = (count + a.block_size - 1u) / a.block_size;
        const uint32_t target_b = min(nblocks, a.candidate_blocks);
        if (nblocks <= target_b) {
            for (uint32_t i = tid; i < count; i += 256u) cand[i] = 1u;
        } else {
            for (uint32_t i = tid; i < count; i += 256u) cand[i] = 0u;
            threadgroup_barrier(mem_flags::mem_device);
            const uint32_t last_b = nblocks - 1u;
            const uint32_t last_r0 = last_b * a.block_size;
            for (uint32_t r = last_r0 + tid; r < count; r += 256u) cand[r] = 1u;
            const uint32_t rem_target = (target_b > 0u) ? (target_b - 1u) : 0u;

            if (rem_target > 0u) {
                if (tid == 0u) { s_krem = rem_target; s_early = 0u; }
                for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t b = tid; b < last_b; b += 256u) {
                    const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, a.block_size, count));
                    if (key != 0u) atomic_fetch_add_explicit(&s_hist[key >> 21], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                const uint32_t b1 = s_win;

                uint32_t thresh_ord = 0u;
                if (s_early == 0u) {
                    for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint32_t b = tid; b < last_b; b += 256u) {
                        const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, a.block_size, count));
                        if ((key >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(key >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                    const uint32_t b2 = s_win;
                    const uint32_t p2 = (b1 << 11) | b2;

                    for (uint32_t i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint32_t b = tid; b < last_b; b += 256u) {
                        const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, a.block_size, count));
                        if ((key >> 10) == p2) atomic_fetch_add_explicit(&s_hist[key & 0x3FFu], 1u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    ds41_pick_radix_bucket(s_hist, 1024u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
                    thresh_ord = (b1 << 21) | (b2 << 10) | s_win;
                }

                if (tid == 0u) atomic_store_explicit(&s_emit, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t b = tid; b < last_b; b += 256u) {
                    const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, a.block_size, count));
                    if (key > thresh_ord) {
                        const uint32_t old = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
                        if (old < rem_target) {
                            const uint32_t r1 = min((b + 1u) * a.block_size, count);
                            for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t emit_b = atomic_load_explicit(&s_emit, memory_order_relaxed);
                if (emit_b < rem_target) {
                    const uint32_t need_b = rem_target - emit_b;
                    const uint32_t blk_B = max(1u, (last_b + 2047u) >> 11);
                    for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint32_t b = tid; b < last_b; b += 256u) {
                        const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, a.block_size, count));
                        if (key == thresh_ord) atomic_fetch_add_explicit(&s_hist[b / blk_B], 1u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    ds41_pick_asc_bucket(s_hist, need_b, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
                    const uint32_t win_b = s_win;
                    const uint32_t rem_win = s_krem;
                    const uint32_t pre_b_end = (win_b < 2048u) ? min(win_b * blk_B, last_b) : last_b;
                    for (uint32_t b = tid; b < pre_b_end; b += 256u) {
                        const uint32_t key = ds41_score_ord(ds41_block_max(sc, b, a.block_size, count));
                        if (key == thresh_ord) {
                            const uint32_t r1 = min((b + 1u) * a.block_size, count);
                            for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                        }
                    }
                    if (win_b < 2048u) {
                        const uint32_t w0 = win_b * blk_B;
                        const uint32_t w1 = min(w0 + blk_B, last_b);
                        uint32_t emitted_w = 0u;
                        for (uint32_t base = w0; base < w1; base += 256u) {
                            const uint32_t b = base + tid;
                            const bool match = (b < w1) && (ds41_score_ord(ds41_block_max(sc, b, a.block_size, count)) == thresh_ord);
                            uint32_t tot_blk = 0u;
                            const uint32_t rank = ds41_block_prefix_rank(match, emitted_w, wave, lane, s_cnt, tot_blk);
                            if (match && rank < rem_win) {
                                const uint32_t r1 = min((b + 1u) * a.block_size, count);
                                for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                            }
                            emitted_w += tot_blk;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (emitted_w >= rem_win) break;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (k_sel == 0u || count <= a.topk) {
        for (uint32_t i = tid; i < a.topk; i += 256u) out_idx[i] = (i < k_sel) ? int32_t(i) : -1;
        return;
    }

    const bool sc_aligned4 = ((reinterpret_cast<uint64_t>(sc) & 15ull) == 0ull);
    const uint32_t n4 = count >> 2;
    device const float4* sc4 = reinterpret_cast<device const float4*>(sc);

    if (tid == 0u) { s_krem = k_sel; s_early = 0u; }
    for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sc_aligned4) {
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sc4[i4];
            const uint32_t k0 = ds41_score_ord(v.x); if (k0 != 0u) atomic_fetch_add_explicit(&s_hist[k0 >> 21], 1u, memory_order_relaxed);
            const uint32_t k1 = ds41_score_ord(v.y); if (k1 != 0u) atomic_fetch_add_explicit(&s_hist[k1 >> 21], 1u, memory_order_relaxed);
            const uint32_t k2 = ds41_score_ord(v.z); if (k2 != 0u) atomic_fetch_add_explicit(&s_hist[k2 >> 21], 1u, memory_order_relaxed);
            const uint32_t k3 = ds41_score_ord(v.w); if (k3 != 0u) atomic_fetch_add_explicit(&s_hist[k3 >> 21], 1u, memory_order_relaxed);
        }
        for (uint32_t r = (n4 << 2) + tid; r < count; r += 256u) {
            const uint32_t k0 = ds41_score_ord(sc[r]);
            if (k0 != 0u) atomic_fetch_add_explicit(&s_hist[k0 >> 21], 1u, memory_order_relaxed);
        }
    } else {
        for (uint32_t r = tid; r < count; r += 256u) {
            const uint32_t k0 = ds41_score_ord(sc[r]);
            if (k0 != 0u) atomic_fetch_add_explicit(&s_hist[k0 >> 21], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
    const uint32_t b1 = s_win;

    uint32_t thresh_ord = 0u;
    if (s_early == 0u) {
        for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sc_aligned4) {
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k0 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k1 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k2 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k3 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
            }
            for (uint32_t r = (n4 << 2) + tid; r < count; r += 256u) {
                const uint32_t k0 = ds41_score_ord(sc[r]);
                if ((k0 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k0 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
            }
        } else {
            for (uint32_t r = tid; r < count; r += 256u) {
                const uint32_t k0 = ds41_score_ord(sc[r]);
                if ((k0 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k0 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
        const uint32_t b2 = s_win;
        const uint32_t p2 = (b1 << 11) | b2;

        for (uint32_t i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sc_aligned4) {
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
                const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k1 & 0x3FFu], 1u, memory_order_relaxed);
                const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k2 & 0x3FFu], 1u, memory_order_relaxed);
                const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k3 & 0x3FFu], 1u, memory_order_relaxed);
            }
            for (uint32_t r = (n4 << 2) + tid; r < count; r += 256u) {
                const uint32_t k0 = ds41_score_ord(sc[r]);
                if ((k0 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
            }
        } else {
            for (uint32_t r = tid; r < count; r += 256u) {
                const uint32_t k0 = ds41_score_ord(sc[r]);
                if ((k0 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_radix_bucket(s_hist, 1024u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
        thresh_ord = (b1 << 21) | (b2 << 10) | s_win;
    }

    if (tid == 0u) atomic_store_explicit(&s_emit, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool use_lds_sort = (k_sel <= 2048u);
    auto emit_idx = [&](uint32_t r_val) {
        const uint32_t slot = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
        if (slot < k_sel) {
            if (use_lds_sort) s_sort[slot] = int32_t(r_val);
            else out_idx[slot] = int32_t(r_val);
        }
    };
    if (sc_aligned4) {
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sc4[i4];
            const uint32_t base_r = i4 << 2;
            if (ds41_score_ord(v.x) > thresh_ord) emit_idx(base_r + 0u);
            if (ds41_score_ord(v.y) > thresh_ord) emit_idx(base_r + 1u);
            if (ds41_score_ord(v.z) > thresh_ord) emit_idx(base_r + 2u);
            if (ds41_score_ord(v.w) > thresh_ord) emit_idx(base_r + 3u);
        }
        for (uint32_t r = (n4 << 2) + tid; r < count; r += 256u) {
            if (ds41_score_ord(sc[r]) > thresh_ord) emit_idx(r);
        }
    } else {
        for (uint32_t r = tid; r < count; r += 256u) {
            if (ds41_score_ord(sc[r]) > thresh_ord) emit_idx(r);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t emit_gt = atomic_load_explicit(&s_emit, memory_order_relaxed);
    if (emit_gt < k_sel) {
        const uint32_t need = k_sel - emit_gt;
        const uint32_t row_B = max(4u, (((count + 2047u) >> 11) + 3u) & ~3u);
        for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sc_aligned4) {
            const uint32_t b_shift_div = row_B >> 2;
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t eq = uint32_t(ds41_score_ord(v.x) == thresh_ord)
                                  + uint32_t(ds41_score_ord(v.y) == thresh_ord)
                                  + uint32_t(ds41_score_ord(v.z) == thresh_ord)
                                  + uint32_t(ds41_score_ord(v.w) == thresh_ord);
                if (eq != 0u) atomic_fetch_add_explicit(&s_hist[i4 / b_shift_div], eq, memory_order_relaxed);
            }
            for (uint32_t r = (n4 << 2) + tid; r < count; r += 256u) {
                if (ds41_score_ord(sc[r]) == thresh_ord) atomic_fetch_add_explicit(&s_hist[r / row_B], 1u, memory_order_relaxed);
            }
        } else {
            for (uint32_t r = tid; r < count; r += 256u) {
                if (ds41_score_ord(sc[r]) == thresh_ord) atomic_fetch_add_explicit(&s_hist[r / row_B], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_asc_bucket(s_hist, need, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
        const uint32_t win_b = s_win;
        const uint32_t rem_win = s_krem;
        const uint32_t pre_end = (win_b < 2048u) ? min(win_b * row_B, count) : count;
        if (sc_aligned4) {
            const uint32_t pre_n4 = min(pre_end >> 2, n4);
            for (uint32_t i4 = tid; i4 < pre_n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t base_r = i4 << 2;
                if (ds41_score_ord(v.x) == thresh_ord) emit_idx(base_r + 0u);
                if (ds41_score_ord(v.y) == thresh_ord) emit_idx(base_r + 1u);
                if (ds41_score_ord(v.z) == thresh_ord) emit_idx(base_r + 2u);
                if (ds41_score_ord(v.w) == thresh_ord) emit_idx(base_r + 3u);
            }
            for (uint32_t r = (pre_n4 << 2) + tid; r < pre_end; r += 256u) {
                if (ds41_score_ord(sc[r]) == thresh_ord) emit_idx(r);
            }
        } else {
            for (uint32_t r = tid; r < pre_end; r += 256u) {
                if (ds41_score_ord(sc[r]) == thresh_ord) emit_idx(r);
            }
        }
        if (win_b < 2048u) {
            const uint32_t w0 = win_b * row_B;
            const uint32_t w1 = min(w0 + row_B, count);
            uint32_t emitted_w = 0u;
            for (uint32_t base = w0; base < w1; base += 256u) {
                const uint32_t r = base + tid;
                const bool match = (r < w1) && (ds41_score_ord(sc[r]) == thresh_ord);
                uint32_t tot_blk = 0u;
                const uint32_t rank = ds41_block_prefix_rank(match, emitted_w, wave, lane, s_cnt, tot_blk);
                if (match && rank < rem_win) emit_idx(r);
                emitted_w += tot_blk;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (emitted_w >= rem_win) break;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (use_lds_sort) {
        uint32_t n2 = 1u;
        while (n2 < k_sel) n2 <<= 1u;
        for (uint32_t i = k_sel + tid; i < n2; i += 256u) s_sort[i] = 0x7FFFFFFF;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t k = 2u; k <= n2; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint32_t i = tid; i < n2; i += 256u) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const int32_t vi = s_sort[i];
                        const int32_t vj = s_sort[ixj];
                        const bool asc = ((i & k) == 0u);
                        if (asc ? (vi > vj) : (vi < vj)) {
                            s_sort[i] = vj;
                            s_sort[ixj] = vi;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint32_t i = tid; i < a.topk; i += 256u) {
            out_idx[i] = (i < k_sel) ? s_sort[i] : -1;
        }
    } else {
        for (uint32_t i = k_sel + tid; i < a.topk; i += 256u) out_idx[i] = -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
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

#if HIX2_HAS_NAX_TENSOR_OPS
// MQA-fused Metal 4 NAX Sparse MLA Attention: 32 Q heads share every 16-key KV load
// via threadgroup K[16][512], cooperative-tensor register O[32][512], and optional split_k.
// Grid: (ceil(n_heads / 32), m_tokens, split_k), Block: (256, 1, 1)
kernel void hix2_ds41_sparse_mla_mqa_nax(
    constant Hix2Ds41SparseMlaMqaArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head0 = gid.x * 32u;
    const uint32_t m = gid.y;
    const uint32_t sp = gid.z;
    const uint32_t split_k = max(a.split_k, 1u);
    if (head0 >= a.n_heads || m >= a.m_tokens || sp >= split_k || a.head_dim != 512u) return;

    const uint32_t tid = lid.x;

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

    uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    chunk = (chunk + 15u) & ~15u;
    const uint32_t k_start = min(sp * chunk, total_keys);
    const uint32_t k_end = min(k_start + chunk, total_keys);

    if (split_k > 1u && k_start >= k_end) {
        if (tid < 32u && head0 + tid < a.n_heads) {
            const uint64_t lse_idx = (uint64_t(m) * split_k + sp) * a.n_heads + (head0 + tid);
            reinterpret_cast<device float2*>(a.partial_lse_va)[lse_idx] = float2(-1.0e30f, 0.0f);
        }
        return;
    }

    device half* q_base = reinterpret_cast<device half*>(a.q_va) +
        (uint64_t(m) * a.n_heads + head0) * 512ull;

    threadgroup half s_k[16][512];
    threadgroup union {
        float s[32][16];
        float out_f[32][64];
    } s_u;
    threadgroup half s_p[32][16];
    threadgroup float s_high[32];
    threadgroup float s_denom[32];
    threadgroup float s_corr[32];
    threadgroup uint64_t s_kptr[16];
    threadgroup uint8_t s_kvld[16];
    threadgroup uint32_t s_any;

    if (tid < 32u) {
        s_high[tid] = -1.0e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    constexpr auto mm_qk_desc = matmul2d_descriptor(
        32, 16, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_qk_desc, execution_simdgroups<8>> op_qk;

    constexpr auto mm_pv_desc = matmul2d_descriptor(
        32, 64, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_pv_desc, execution_simdgroups<8>> op_pv;

    const uint32_t q_valid_rows = min(32u, a.n_heads - head0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_dev(q_base, dextents<int32_t, 2>(512, int(q_valid_rows)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(&s_k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(&s_u.s[0][0], dextents<int32_t, 2>(16, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(&s_p[0][0], dextents<int32_t, 2>(16, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(&s_k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutF(&s_u.out_f[0][0], dextents<int32_t, 2>(64, 32));

    auto cT_o0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    constexpr uint16_t CAP_O_MAX = 64u;
    const uint16_t cap_o = min(cT_o0.get_capacity(), CAP_O_MAX);
    uint8_t o_row[CAP_O_MAX];
    #pragma unroll
    for (uint16_t i = 0u; i < cap_o; ++i) {
        if (cT_o0.is_valid_element(i)) {
            o_row[i] = static_cast<uint8_t>(cT_o0.get_multidimensional_index(i)[1]);
            cT_o0[i] = 0.0f; cT_o1[i] = 0.0f; cT_o2[i] = 0.0f; cT_o3[i] = 0.0f;
            cT_o4[i] = 0.0f; cT_o5[i] = 0.0f; cT_o6[i] = 0.0f; cT_o7[i] = 0.0f;
        } else {
            o_row[i] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_ld_row = tid >> 6;          // 0..3
    const uint32_t k_ld_col = (tid & 63u) * 8u;    // 0, 8, ..., 504
    const uint32_t sm_r = tid >> 3;                // 0..31
    const uint32_t sm_g = tid & 7u;                // 0..7
    const uint32_t j0 = sm_g * 2u;
    const uint32_t j1 = j0 + 1u;

    for (uint32_t k_base = k_start; k_base < k_end; k_base += 16u) {
        if (tid < 16u) {
            const uint32_t k_idx = k_base + tid;
            device const uint16_t* key_row = nullptr;
            if (k_idx < k_end) {
                if (k_idx < swa_count) {
                    const uint32_t kpos = swa_first + k_idx;
                    if (a.prefill_kv_len > 0u && kpos >= a.start_pos) {
                        key_row = rec_ptr + uint64_t(kpos - a.start_pos) * 512ull;
                    } else {
                        key_row = win_ptr + uint64_t(kpos % a.window_cap) * 512ull;
                    }
                } else {
                    const int32_t crow = sel_ptr[k_idx - swa_count];
                    if (crow >= 0 && main_ptr != nullptr) {
                        key_row = main_ptr + uint64_t(uint32_t(crow)) * 512ull;
                    }
                }
            }
            s_kptr[tid] = reinterpret_cast<uint64_t>(key_row);
            s_kvld[tid] = (key_row != nullptr) ? 1u : 0u;
        }
        if (tid == 0u) s_any = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wave == 0u) {
            const bool v = (lane < 16u) && (s_kvld[lane] != 0u);
            if (simd_any(v) && lane == 0u) s_any = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_any == 0u) continue;

        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t kr = p * 4u + k_ld_row;
            uint4 kv = uint4(0u);
            if (s_kvld[kr] != 0u) {
                kv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint16_t*>(s_kptr[kr]) + k_ld_col);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_k[kr][k_ld_col]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT_s = op_qk.get_destination_cooperative_tensor<decltype(tQ_dev), decltype(tK), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT_s.get_capacity(); ++i) {
            if (cT_s.is_valid_element(i)) cT_s[i] = 0.0f;
        }
        op_qk.run(tQ_dev, tK, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sc0 = (s_kvld[j0] != 0u) ? (s_u.s[sm_r][j0] * a.scale) : -1.0e30f;
        const float sc1 = (s_kvld[j1] != 0u) ? (s_u.s[sm_r][j1] * a.scale) : -1.0e30f;
        float tm = fmax(sc0, sc1);
        tm = fmax(tm, simd_shuffle_xor(tm, 1u));
        tm = fmax(tm, simd_shuffle_xor(tm, 2u));
        tm = fmax(tm, simd_shuffle_xor(tm, 4u));
        const float old_h = s_high[sm_r];
        const float new_h = fmax(old_h, tm);
        const float corr = (s_denom[sm_r] > 0.0f) ? exp(old_h - new_h) : 1.0f;
        const float p0 = (s_kvld[j0] != 0u) ? exp(sc0 - new_h) : 0.0f;
        const float p1 = (s_kvld[j1] != 0u) ? exp(sc1 - new_h) : 0.0f;
        float ps = p0 + p1;
        ps += simd_shuffle_xor(ps, 1u);
        ps += simd_shuffle_xor(ps, 2u);
        ps += simd_shuffle_xor(ps, 4u);
        s_p[sm_r][j0] = half(p0);
        s_p[sm_r][j1] = half(p1);
        if (sm_g == 0u) {
            s_high[sm_r] = new_h;
            s_denom[sm_r] = s_denom[sm_r] * corr + ps;
            s_corr[sm_r] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < cap_o; ++i) {
            const float cr = s_corr[o_row[i]];
            cT_o0[i] *= cr; cT_o1[i] *= cr; cT_o2[i] *= cr; cT_o3[i] *= cr;
            cT_o4[i] *= cr; cT_o5[i] *= cr; cT_o6[i] *= cr; cT_o7[i] *= cr;
        }
        auto tV0 = tV.slice(0, 0); op_pv.run(tP, tV0, cT_o0);
        auto tV1 = tV.slice(64, 0); op_pv.run(tP, tV1, cT_o1);
        auto tV2 = tV.slice(128, 0); op_pv.run(tP, tV2, cT_o2);
        auto tV3 = tV.slice(192, 0); op_pv.run(tP, tV3, cT_o3);
        auto tV4 = tV.slice(256, 0); op_pv.run(tP, tV4, cT_o4);
        auto tV5 = tV.slice(320, 0); op_pv.run(tP, tV5, cT_o5);
        auto tV6 = tV.slice(384, 0); op_pv.run(tP, tV6, cT_o6);
        auto tV7 = tV.slice(448, 0); op_pv.run(tP, tV7, cT_o7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split_k == 1u) {
        device const float* sink_ptr = reinterpret_cast<device const float*>(a.sink_va);
        if (tid < 32u && head0 + tid < a.n_heads) {
            const float sv = sink_ptr[head0 + tid];
            const float mh = fmax(s_high[tid], sv);
            const float td = ((s_denom[tid] > 0.0f) ? s_denom[tid] * exp(s_high[tid] - mh) : 0.0f) + exp(sv - mh);
            s_corr[tid] = (s_denom[tid] > 0.0f) ? (exp(s_high[tid] - mh) / td) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device uint16_t* out_base = reinterpret_cast<device uint16_t*>(a.out_va) +
            (uint64_t(m) * a.n_heads + head0) * 512ull;
        for (uint32_t sl = 0u; sl < 8u; ++sl) {
            if (sl == 0u) cT_o0.store(tOutF);
            else if (sl == 1u) cT_o1.store(tOutF);
            else if (sl == 2u) cT_o2.store(tOutF);
            else if (sl == 3u) cT_o3.store(tOutF);
            else if (sl == 4u) cT_o4.store(tOutF);
            else if (sl == 5u) cT_o5.store(tOutF);
            else if (sl == 6u) cT_o6.store(tOutF);
            else cT_o7.store(tOutF);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t dc = idx & 63u;
                if (head0 + mr < a.n_heads) {
                    out_base[uint64_t(mr) * 512ull + sl * 64u + dc] = hix2_f2h_bits(s_u.out_f[mr][dc] * s_corr[mr]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (tid < 32u && head0 + tid < a.n_heads) {
            const uint64_t lse_idx = (uint64_t(m) * split_k + sp) * a.n_heads + (head0 + tid);
            reinterpret_cast<device float2*>(a.partial_lse_va)[lse_idx] = float2(s_high[tid], s_denom[tid]);
        }
        device float* po_base = reinterpret_cast<device float*>(a.partial_o_va) +
            ((uint64_t(m) * split_k + sp) * a.n_heads + head0) * 512ull;
        for (uint32_t sl = 0u; sl < 8u; ++sl) {
            if (sl == 0u) cT_o0.store(tOutF);
            else if (sl == 1u) cT_o1.store(tOutF);
            else if (sl == 2u) cT_o2.store(tOutF);
            else if (sl == 3u) cT_o3.store(tOutF);
            else if (sl == 4u) cT_o4.store(tOutF);
            else if (sl == 5u) cT_o5.store(tOutF);
            else if (sl == 6u) cT_o6.store(tOutF);
            else cT_o7.store(tOutF);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t dc = idx & 63u;
                if (head0 + mr < a.n_heads) {
                    po_base[uint64_t(mr) * 512ull + sl * 64u + dc] = s_u.out_f[mr][dc];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Prefill MQA-fused NAX sparse MLA covering all <=64 Q heads in 1 threadgroup (halves KV reads).
// Grid: (1, m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_ds41_sparse_mla_mqa_nax_64h(
    constant Hix2Ds41SparseMlaMqaArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.y;
    if (m >= a.m_tokens || a.n_heads > 64u || a.head_dim != 512u || a.split_k > 1u) return;

    const uint32_t tid = lid.x;
    const uint32_t lane = tid & 31u;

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

    device half* q_base = reinterpret_cast<device half*>(a.q_va) + uint64_t(m) * a.n_heads * 512ull;

    threadgroup union {
        struct {
            half k[16][512];
            float s[64][16];
            half p[64][16];
        } loop;
        float out_f[64][64];
    } s_mem;
    threadgroup float s_high[64];
    threadgroup float s_denom[64];
    threadgroup float s_corr[64];
    threadgroup uint64_t s_kptr[16];
    threadgroup uint8_t s_kvld[16];
    threadgroup uint32_t s_any;

    if (tid < 64u) {
        s_high[tid] = -1.0e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    constexpr auto mm_qk_desc = matmul2d_descriptor(
        64, 16, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_qk_desc, execution_simdgroups<8>> op_qk;

    constexpr auto mm_pv_desc = matmul2d_descriptor(
        64, 64, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_pv_desc, execution_simdgroups<8>> op_pv;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_dev(q_base, dextents<int32_t, 2>(512, int(a.n_heads)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(&s_mem.loop.k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(&s_mem.loop.s[0][0], dextents<int32_t, 2>(16, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(&s_mem.loop.p[0][0], dextents<int32_t, 2>(16, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(&s_mem.loop.k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutF(&s_mem.out_f[0][0], dextents<int32_t, 2>(64, 64));

    auto cT_o0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    constexpr uint16_t CAP_O_MAX = 64u;
    const uint16_t cap_o = min(cT_o0.get_capacity(), CAP_O_MAX);
    uint8_t o_row[CAP_O_MAX];
    #pragma unroll
    for (uint16_t i = 0u; i < cap_o; ++i) {
        if (cT_o0.is_valid_element(i)) {
            o_row[i] = static_cast<uint8_t>(cT_o0.get_multidimensional_index(i)[1]);
            cT_o0[i] = 0.0f; cT_o1[i] = 0.0f; cT_o2[i] = 0.0f; cT_o3[i] = 0.0f;
            cT_o4[i] = 0.0f; cT_o5[i] = 0.0f; cT_o6[i] = 0.0f; cT_o7[i] = 0.0f;
        } else {
            o_row[i] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t k_ld_row = tid >> 6;
    const uint32_t k_ld_col = (tid & 63u) * 8u;
    const uint32_t sm_r = tid >> 2;          // 0..63
    const uint32_t sm_g = tid & 3u;          // 0..3
    const uint32_t j_base = sm_g * 4u;

    for (uint32_t k_base = 0u; k_base < total_keys; k_base += 16u) {
        if (tid < 32u) {
            device const uint16_t* key_row = nullptr;
            if (lane < 16u) {
                const uint32_t k_idx = k_base + lane;
                if (k_idx < total_keys) {
                    if (k_idx < swa_count) {
                        const uint32_t kpos = swa_first + k_idx;
                        if (a.prefill_kv_len > 0u && kpos >= a.start_pos) {
                            key_row = rec_ptr + uint64_t(kpos - a.start_pos) * 512ull;
                        } else {
                            key_row = win_ptr + uint64_t(kpos % a.window_cap) * 512ull;
                        }
                    } else {
                        const int32_t crow = sel_ptr[k_idx - swa_count];
                        if (crow >= 0 && main_ptr != nullptr) {
                            key_row = main_ptr + uint64_t(uint32_t(crow)) * 512ull;
                        }
                    }
                }
                s_kptr[lane] = reinterpret_cast<uint64_t>(key_row);
                s_kvld[lane] = (key_row != nullptr) ? 1u : 0u;
            }
            const bool v = (lane < 16u) && (key_row != nullptr);
            if (lane == 0u) s_any = simd_any(v) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_any == 0u) continue;

        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t kr = p * 4u + k_ld_row;
            uint4 kv = uint4(0u);
            if (s_kvld[kr] != 0u) {
                kv = *reinterpret_cast<device const uint4*>(
                    reinterpret_cast<device const uint16_t*>(s_kptr[kr]) + k_ld_col);
            }
            *reinterpret_cast<threadgroup uint4*>(&s_mem.loop.k[kr][k_ld_col]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT_s = op_qk.get_destination_cooperative_tensor<decltype(tQ_dev), decltype(tK), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT_s.get_capacity(); ++i) {
            if (cT_s.is_valid_element(i)) cT_s[i] = 0.0f;
        }
        op_qk.run(tQ_dev, tK, cT_s);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[4];
        float tm = -1.0e30f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t j = j_base + c;
            sc[c] = (s_kvld[j] != 0u) ? (s_mem.loop.s[sm_r][j] * a.scale) : -1.0e30f;
            tm = fmax(tm, sc[c]);
        }
        tm = fmax(tm, simd_shuffle_xor(tm, 1u));
        tm = fmax(tm, simd_shuffle_xor(tm, 2u));
        const float old_h = s_high[sm_r];
        const float new_h = fmax(old_h, tm);
        const float corr = (s_denom[sm_r] > 0.0f) ? exp(old_h - new_h) : 1.0f;
        float ps = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t j = j_base + c;
            const float pv = (s_kvld[j] != 0u) ? exp(sc[c] - new_h) : 0.0f;
            s_mem.loop.p[sm_r][j] = half(pv);
            ps += pv;
        }
        ps += simd_shuffle_xor(ps, 1u);
        ps += simd_shuffle_xor(ps, 2u);
        if (sm_g == 0u) {
            s_high[sm_r] = new_h;
            s_denom[sm_r] = s_denom[sm_r] * corr + ps;
            s_corr[sm_r] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < cap_o; ++i) {
            const float cr = s_corr[o_row[i]];
            cT_o0[i] *= cr; cT_o1[i] *= cr; cT_o2[i] *= cr; cT_o3[i] *= cr;
            cT_o4[i] *= cr; cT_o5[i] *= cr; cT_o6[i] *= cr; cT_o7[i] *= cr;
        }
        auto tV0 = tV.slice(0, 0); op_pv.run(tP, tV0, cT_o0);
        auto tV1 = tV.slice(64, 0); op_pv.run(tP, tV1, cT_o1);
        auto tV2 = tV.slice(128, 0); op_pv.run(tP, tV2, cT_o2);
        auto tV3 = tV.slice(192, 0); op_pv.run(tP, tV3, cT_o3);
        auto tV4 = tV.slice(256, 0); op_pv.run(tP, tV4, cT_o4);
        auto tV5 = tV.slice(320, 0); op_pv.run(tP, tV5, cT_o5);
        auto tV6 = tV.slice(384, 0); op_pv.run(tP, tV6, cT_o6);
        auto tV7 = tV.slice(448, 0); op_pv.run(tP, tV7, cT_o7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* sink_ptr = reinterpret_cast<device const float*>(a.sink_va);
    if (tid < a.n_heads) {
        const float sv = sink_ptr[tid];
        const float mh = fmax(s_high[tid], sv);
        const float td = ((s_denom[tid] > 0.0f) ? s_denom[tid] * exp(s_high[tid] - mh) : 0.0f) + exp(sv - mh);
        s_corr[tid] = (s_denom[tid] > 0.0f) ? (exp(s_high[tid] - mh) / td) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * a.n_heads * 512ull;
    for (uint32_t sl = 0u; sl < 8u; ++sl) {
        if (sl == 0u) cT_o0.store(tOutF);
        else if (sl == 1u) cT_o1.store(tOutF);
        else if (sl == 2u) cT_o2.store(tOutF);
        else if (sl == 3u) cT_o3.store(tOutF);
        else if (sl == 4u) cT_o4.store(tOutF);
        else if (sl == 5u) cT_o5.store(tOutF);
        else if (sl == 6u) cT_o6.store(tOutF);
        else cT_o7.store(tOutF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t dc = idx & 63u;
            if (mr < a.n_heads) {
                out_base[uint64_t(mr) * 512ull + sl * 64u + dc] = hix2_f2h_bits(s_mem.out_f[mr][dc] * s_corr[mr]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// Split-K final online-softmax reduction across split_k chunks + attention sink.
// Grid: (n_heads, m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_ds41_sparse_mla_splitk_reduce(
    constant Hix2Ds41SparseMlaMqaArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head = gid.x;
    const uint32_t m = gid.y;
    const uint32_t split_k = max(a.split_k, 1u);
    if (head >= a.n_heads || m >= a.m_tokens) return;

    const uint32_t tid = lid.x;
    const uint32_t d0 = tid * 2u;
    device const float2* lse_ptr = reinterpret_cast<device const float2*>(a.partial_lse_va) +
        uint64_t(m) * split_k * a.n_heads + head;
    float max_h = reinterpret_cast<device const float*>(a.sink_va)[head];
    for (uint32_t s = 0u; s < split_k; ++s) {
        const float2 lse = lse_ptr[uint64_t(s) * a.n_heads];
        if (lse.y > 0.0f) max_h = fmax(max_h, lse.x);
    }
    float tot_d = exp(reinterpret_cast<device const float*>(a.sink_va)[head] - max_h);
    float acc0 = 0.0f, acc1 = 0.0f;
    const uint64_t hd = (a.head_dim > 0u) ? uint64_t(a.head_dim) : 512ull;
    device const float* po_base = reinterpret_cast<device const float*>(a.partial_o_va) +
        (uint64_t(m) * split_k * a.n_heads + head) * hd;
    const uint64_t sp_stride = uint64_t(a.n_heads) * hd;
    for (uint32_t s = 0u; s < split_k; ++s) {
        const float2 lse = lse_ptr[uint64_t(s) * a.n_heads];
        if (lse.y > 0.0f) {
            const float w = exp(lse.x - max_h);
            tot_d += lse.y * w;
            if (d0 + 1u < hd) {
                acc0 += po_base[uint64_t(s) * sp_stride + d0 + 0u] * w;
                acc1 += po_base[uint64_t(s) * sp_stride + d0 + 1u] * w;
            }
        }
    }
    if (d0 + 1u < hd) {
        const float inv_d = 1.0f / tot_d;
        device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_va) +
            (uint64_t(m) * a.n_heads + head) * hd;
        out_row[d0 + 0u] = hix2_f2h_bits(acc0 * inv_d);
        out_row[d0 + 1u] = hix2_f2h_bits(acc1 * inv_d);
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

// Single-shot NAX decode/verify indexer scoring (m=1..8): 1 matmul2d(32 heads, 32 KV rows, 128) computes all 32 heads at once!
// Grid: (ceil(max_kv_stride / 32), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_ds41_indexer_score_m1_nax(
    constant Hix2Ds41IndexerScoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row0 = gid.x * 32u;
    const uint32_t gm = gid.y;
    const uint32_t tid = lid.x;
    if (gm >= a.m_tokens || row0 >= a.max_kv_stride || a.head_dim != 128u || a.n_heads > 32u) return;

    device const uint8_t* cand = reinterpret_cast<device const uint8_t*>(a.cand_mask_va);
    device float* out_sc = reinterpret_cast<device float*>(a.out_scores_va);

    threadgroup uint8_t s_act[32];
    threadgroup atomic_uint s_any;
    if (tid == 0u) atomic_store_explicit(&s_any, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const uint32_t gr = row0 + tid;
        bool act = (gr < a.max_kv_stride);
        if (act) {
            const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + gm + 1u) / a.ratio) : a.kv_len;
            if (gr >= causal_len) act = false;
            else if (a.use_cand_mask != 0u && cand != nullptr && cand[uint64_t(gm) * a.max_kv_stride + gr] == 0u) {
                act = false;
            }
        }
        s_act[tid] = act ? 1u : 0u;
        if (simd_any(act) && tid == 0u) {
            atomic_store_explicit(&s_any, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&s_any, memory_order_relaxed) == 0u) {
        if (tid < 32u) {
            const uint32_t gr = row0 + tid;
            if (gr < a.max_kv_stride) out_sc[uint64_t(gm) * a.max_kv_stride + gr] = -INFINITY;
        }
        return;
    }

    device const uint16_t* k_base = reinterpret_cast<device const uint16_t*>(a.k_idx_va);
    device const uint16_t* q_tok = reinterpret_cast<device const uint16_t*>(a.q_idx_va) + uint64_t(gm) * a.n_heads * 128u;
    device const uint16_t* w_tok = reinterpret_cast<device const uint16_t*>(a.weights_va) + uint64_t(gm) * a.n_heads;

    threadgroup half s_k[32][128];
    threadgroup union {
        half q[32][128];
        float d[32][32];
    } s_qd;
    threadgroup float s_w[32];

    if (tid < 32u) {
        s_w[tid] = (tid < a.n_heads) ? (hix2_h_bits2f(w_tok[tid]) * a.weight_scale) : 0.0f;
    }
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t idx = pass * 256u + tid;
        const uint32_t r = idx >> 4;
        const uint32_t c = (idx & 15u) * 8u;
        const uint32_t gr = row0 + r;
        uint4 kv = (gr < a.max_kv_stride) ? *reinterpret_cast<device const uint4*>(k_base + uint64_t(gr) * 128u + c) : uint4(0u);
        uint4 qv = (r < a.n_heads) ? *reinterpret_cast<device const uint4*>(q_tok + uint64_t(r) * 128u + c) : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(&s_k[r][c]) = kv;
        *reinterpret_cast<threadgroup uint4*>(&s_qd.q[r][c]) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(
        32, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(&s_qd.q[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(&s_k[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(&s_qd.d[0][0], dextents<int32_t, 2>(32, 32));

    auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(tQ, tK, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT.store(tD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 threads per KV row sum across the 32 heads via 8-wide intra-subgroup shuffle.
    const uint32_t kr = tid >> 3;
    const uint32_t hq = tid & 7u;
    const uint32_t gr = row0 + kr;
    if (gr < a.max_kv_stride) {
        float acc = 0.0f;
        if (s_act[kr] != 0u) {
            for (uint32_t hi = hq; hi < a.n_heads; hi += 8u) {
                acc += fmax(s_qd.d[hi][kr], 0.0f) * s_w[hi];
            }
        }
        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u);
        if (hq == 0u) {
            out_sc[uint64_t(gm) * a.max_kv_stride + gr] = (s_act[kr] != 0u) ? acc : -INFINITY;
        }
    }
#else
    if (tid < 32u) {
        const uint32_t gr = row0 + tid;
        if (gr < a.max_kv_stride) {
            float sc = -INFINITY;
            if (s_act[tid] != 0u) {
                sc = 0.0f;
                for (uint32_t hi = 0u; hi < a.n_heads; ++hi) {
                    float d = 0.0f;
                    for (uint32_t c = 0u; c < 128u; ++c) {
                        d = fma(float(s_qd.q[hi][c]), float(s_k[tid][c]), d);
                    }
                    sc += fmax(d, 0.0f) * s_w[hi];
                }
            }
            out_sc[uint64_t(gm) * a.max_kv_stride + gr] = sc;
        }
    }
#endif
}

// ============================================================================
// Wave 6A: Multi-TG 2-Pass Radix Indexer Top-K + Compact Candidates + INT8 Indexer
// ============================================================================

constant uint32_t DS41_TK_BMAX_CAP = 65536u;
constant uint64_t DS41_TK_WS_BYTES = 1114112ull;

static inline uint32_t ds41_pack_i8x4(float v0, float v1, float v2, float v3, float inv) {
    const int q0 = clamp(int(rint(v0 * inv)), -127, 127);
    const int q1 = clamp(int(rint(v1 * inv)), -127, 127);
    const int q2 = clamp(int(rint(v2 * inv)), -127, 127);
    const int q3 = clamp(int(rint(v3 * inv)), -127, 127);
    return (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q3))) << 24);
}

static inline uint32_t ds41_tk_active_len(uint32_t m, uint32_t ratio, uint32_t start_pos, uint32_t fixed_kv_len, uint32_t score_stride) {
    const uint32_t cl = (ratio > 0u) ? ((start_pos + m + 1u) / ratio) : fixed_kv_len;
    return min(cl, score_stride);
}

static inline void ds41_bitonic_sort_i32_lds(threadgroup int32_t* s_sort, uint32_t count, uint32_t tid) {
    uint32_t n2 = 1u;
    while (n2 < count) n2 <<= 1u;
    for (uint32_t i = count + tid; i < n2; i += 256u) s_sort[i] = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t k = 2u; k <= n2; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t i = tid; i < n2; i += 256u) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const int32_t vi = s_sort[i];
                    const int32_t vj = s_sort[ixj];
                    const bool asc = ((i & k) == 0u);
                    if (asc ? (vi > vj) : (vi < vj)) {
                        s_sort[i] = vj;
                        s_sort[ixj] = vi;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline void ds41_2pass_flat_idx(
    uint32_t k_sel,
    device const uint2* pairs,
    uint32_t total_slots,
    uint32_t count,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    threadgroup atomic_uint* s_hist,
    threadgroup uint32_t* s_cnt,
    threadgroup int32_t* s_sort,
    threadgroup uint32_t& s_wh,
    threadgroup uint32_t& s_rem_w,
    threadgroup uint32_t& s_win,
    threadgroup uint32_t& s_krem,
    threadgroup uint32_t& s_early,
    threadgroup atomic_uint& s_emit) {
    if (tid == 0u) { s_krem = k_sel; s_early = 0u; }
    for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t i = tid; i < total_slots; i += 256u) {
        const uint2 p = pairs[i];
        if (p.y < count && p.x != 0u) atomic_fetch_add_explicit(&s_hist[p.x >> 21], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
    const uint32_t b1 = s_win;

    uint32_t thresh_ord = 0u;
    if (s_early == 0u) {
        for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < total_slots; i += 256u) {
            const uint2 p = pairs[i];
            if (p.y < count && (p.x >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(p.x >> 10) & 0x7FFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
        const uint32_t b2 = s_win;
        const uint32_t p2 = (b1 << 11) | b2;

        for (uint32_t i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < total_slots; i += 256u) {
            const uint2 p = pairs[i];
            if (p.y < count && (p.x >> 10) == p2) atomic_fetch_add_explicit(&s_hist[p.x & 0x3FFu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_radix_bucket(s_hist, 1024u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
        thresh_ord = (b1 << 21) | (b2 << 10) | s_win;
    }

    if (tid == 0u) atomic_store_explicit(&s_emit, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t i = tid; i < total_slots; i += 256u) {
        const uint2 p = pairs[i];
        if (p.y < count && p.x > thresh_ord) {
            const uint32_t slot = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
            if (slot < k_sel) s_sort[slot] = static_cast<int32_t>(p.y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t emit_gt = atomic_load_explicit(&s_emit, memory_order_relaxed);
    if (emit_gt < k_sel) {
        const uint32_t need = k_sel - emit_gt;
        const uint32_t row_B = max((count + 2047u) / 2048u, 1u);
        for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < total_slots; i += 256u) {
            const uint2 p = pairs[i];
            if (p.y < count && p.x == thresh_ord) {
                atomic_fetch_add_explicit(&s_hist[min(p.y / row_B, 2047u)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_asc_bucket(s_hist, need, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
        const uint32_t win_b = s_win;
        const uint32_t rem_win = s_krem;
        for (uint32_t i = tid; i < total_slots; i += 256u) {
            const uint2 p = pairs[i];
            if (p.y < count && p.x == thresh_ord && min(p.y / row_B, 2047u) < win_b) {
                const uint32_t slot = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
                if (slot < k_sel) s_sort[slot] = static_cast<int32_t>(p.y);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (win_b < 2048u && rem_win > 0u) {
            const uint32_t w0 = win_b * row_B;
            const uint32_t w1 = min(w0 + row_B, count);
            const uint32_t sub_B = max((row_B + 2047u) / 2048u, 1u);
            for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t i = tid; i < total_slots; i += 256u) {
                const uint2 p = pairs[i];
                if (p.y >= w0 && p.y < w1 && p.x == thresh_ord) {
                    atomic_fetch_add_explicit(&s_hist[min((p.y - w0) / sub_B, 2047u)], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ds41_pick_asc_bucket(s_hist, rem_win, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
            const uint32_t sb = s_win;
            const uint32_t srem = s_krem;
            for (uint32_t i = tid; i < total_slots; i += 256u) {
                const uint2 p = pairs[i];
                if (p.y >= w0 && p.y < w1 && p.x == thresh_ord && min((p.y - w0) / sub_B, 2047u) < sb) {
                    const uint32_t slot = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
                    if (slot < k_sel) s_sort[slot] = static_cast<int32_t>(p.y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sb < 2048u && srem > 0u) {
                const uint32_t sw0 = w0 + sb * sub_B;
                const uint32_t sw1 = min(sw0 + sub_B, w1);
                if (tid == 0u) {
                    for (uint32_t r = sw0; r < sw1 && atomic_load_explicit(&s_emit, memory_order_relaxed) < k_sel; ++r) {
                        for (uint32_t i = 0u; i < total_slots; ++i) {
                            const uint2 p = pairs[i];
                            if (p.y == r && p.x == thresh_ord) {
                                const uint32_t slot = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
                                if (slot < k_sel) s_sort[slot] = static_cast<int32_t>(r);
                                break;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

static inline void ds41_lds_radix_select_f32_range(
    device const float* sc,
    uint32_t r0,
    uint32_t range_cnt,
    uint32_t k_sel,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    threadgroup atomic_uint* s_hist,
    threadgroup uint32_t* s_cnt,
    threadgroup int32_t* s_sort,
    device uint2* out_pairs,
    threadgroup uint32_t& s_wh,
    threadgroup uint32_t& s_rem_w,
    threadgroup uint32_t& s_win,
    threadgroup uint32_t& s_krem,
    threadgroup uint32_t& s_early,
    threadgroup atomic_uint& s_emit) {
    device const float* base_sc = sc + r0;
    const bool aligned4 = ((reinterpret_cast<uint64_t>(base_sc) & 15ull) == 0ull);
    const uint32_t n4 = range_cnt >> 2;
    device const float4* sc4 = reinterpret_cast<device const float4*>(base_sc);

    if (tid == 0u) { s_krem = k_sel; s_early = 0u; }
    for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (aligned4) {
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sc4[i4];
            const uint32_t k0 = ds41_score_ord(v.x); if (k0 != 0u) atomic_fetch_add_explicit(&s_hist[k0 >> 21], 1u, memory_order_relaxed);
            const uint32_t k1 = ds41_score_ord(v.y); if (k1 != 0u) atomic_fetch_add_explicit(&s_hist[k1 >> 21], 1u, memory_order_relaxed);
            const uint32_t k2 = ds41_score_ord(v.z); if (k2 != 0u) atomic_fetch_add_explicit(&s_hist[k2 >> 21], 1u, memory_order_relaxed);
            const uint32_t k3 = ds41_score_ord(v.w); if (k3 != 0u) atomic_fetch_add_explicit(&s_hist[k3 >> 21], 1u, memory_order_relaxed);
        }
        for (uint32_t r = (n4 << 2) + tid; r < range_cnt; r += 256u) {
            const uint32_t k0 = ds41_score_ord(base_sc[r]);
            if (k0 != 0u) atomic_fetch_add_explicit(&s_hist[k0 >> 21], 1u, memory_order_relaxed);
        }
    } else {
        for (uint32_t r = tid; r < range_cnt; r += 256u) {
            const uint32_t k0 = ds41_score_ord(base_sc[r]);
            if (k0 != 0u) atomic_fetch_add_explicit(&s_hist[k0 >> 21], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
    const uint32_t b1 = s_win;

    uint32_t thresh_ord = 0u;
    if (s_early == 0u) {
        for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned4) {
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k0 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k1 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k2 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
                const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k3 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
            }
            for (uint32_t r = (n4 << 2) + tid; r < range_cnt; r += 256u) {
                const uint32_t k0 = ds41_score_ord(base_sc[r]);
                if ((k0 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k0 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
            }
        } else {
            for (uint32_t r = tid; r < range_cnt; r += 256u) {
                const uint32_t k0 = ds41_score_ord(base_sc[r]);
                if ((k0 >> 21) == b1) atomic_fetch_add_explicit(&s_hist[(k0 >> 10) & 0x7FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_radix_bucket(s_hist, 2048u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
        const uint32_t b2 = s_win;
        const uint32_t p2 = (b1 << 11) | b2;

        for (uint32_t i = tid; i < 1024u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned4) {
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t k0 = ds41_score_ord(v.x); if ((k0 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
                const uint32_t k1 = ds41_score_ord(v.y); if ((k1 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k1 & 0x3FFu], 1u, memory_order_relaxed);
                const uint32_t k2 = ds41_score_ord(v.z); if ((k2 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k2 & 0x3FFu], 1u, memory_order_relaxed);
                const uint32_t k3 = ds41_score_ord(v.w); if ((k3 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k3 & 0x3FFu], 1u, memory_order_relaxed);
            }
            for (uint32_t r = (n4 << 2) + tid; r < range_cnt; r += 256u) {
                const uint32_t k0 = ds41_score_ord(base_sc[r]);
                if ((k0 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
            }
        } else {
            for (uint32_t r = tid; r < range_cnt; r += 256u) {
                const uint32_t k0 = ds41_score_ord(base_sc[r]);
                if ((k0 >> 10) == p2) atomic_fetch_add_explicit(&s_hist[k0 & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_radix_bucket(s_hist, 1024u, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem, s_early);
        thresh_ord = (b1 << 21) | (b2 << 10) | s_win;
    }

    if (tid == 0u) atomic_store_explicit(&s_emit, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto emit_val = [&](uint32_t ord_val, uint32_t local_r) {
        const uint32_t slot = atomic_fetch_add_explicit(&s_emit, 1u, memory_order_relaxed);
        if (slot < k_sel) {
            const uint32_t gr = r0 + local_r;
            if (out_pairs != nullptr) out_pairs[slot] = uint2(ord_val, gr);
            else s_sort[slot] = static_cast<int32_t>(gr);
        }
    };

    if (aligned4) {
        for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
            const float4 v = sc4[i4];
            const uint32_t br = i4 << 2;
            const uint32_t o0 = ds41_score_ord(v.x); if (o0 > thresh_ord) emit_val(o0, br + 0u);
            const uint32_t o1 = ds41_score_ord(v.y); if (o1 > thresh_ord) emit_val(o1, br + 1u);
            const uint32_t o2 = ds41_score_ord(v.z); if (o2 > thresh_ord) emit_val(o2, br + 2u);
            const uint32_t o3 = ds41_score_ord(v.w); if (o3 > thresh_ord) emit_val(o3, br + 3u);
        }
        for (uint32_t r = (n4 << 2) + tid; r < range_cnt; r += 256u) {
            const uint32_t o0 = ds41_score_ord(base_sc[r]);
            if (o0 > thresh_ord) emit_val(o0, r);
        }
    } else {
        for (uint32_t r = tid; r < range_cnt; r += 256u) {
            const uint32_t o0 = ds41_score_ord(base_sc[r]);
            if (o0 > thresh_ord) emit_val(o0, r);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t emit_gt = atomic_load_explicit(&s_emit, memory_order_relaxed);
    if (emit_gt < k_sel) {
        const uint32_t need = k_sel - emit_gt;
        const uint32_t row_B = max(4u, (((range_cnt + 2047u) >> 11) + 3u) & ~3u);
        for (uint32_t i = tid; i < 2048u; i += 256u) atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (aligned4) {
            const uint32_t b_shift_div = row_B >> 2;
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t eq = uint32_t(ds41_score_ord(v.x) == thresh_ord)
                                  + uint32_t(ds41_score_ord(v.y) == thresh_ord)
                                  + uint32_t(ds41_score_ord(v.z) == thresh_ord)
                                  + uint32_t(ds41_score_ord(v.w) == thresh_ord);
                if (eq != 0u) atomic_fetch_add_explicit(&s_hist[i4 / b_shift_div], eq, memory_order_relaxed);
            }
            for (uint32_t r = (n4 << 2) + tid; r < range_cnt; r += 256u) {
                if (ds41_score_ord(base_sc[r]) == thresh_ord) atomic_fetch_add_explicit(&s_hist[r / row_B], 1u, memory_order_relaxed);
            }
        } else {
            for (uint32_t r = tid; r < range_cnt; r += 256u) {
                if (ds41_score_ord(base_sc[r]) == thresh_ord) atomic_fetch_add_explicit(&s_hist[r / row_B], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_pick_asc_bucket(s_hist, need, tid, wave, lane, s_cnt, s_wh, s_rem_w, s_win, s_krem);
        const uint32_t win_b = s_win;
        const uint32_t rem_win = s_krem;
        const uint32_t pre_end = (win_b < 2048u) ? min(win_b * row_B, range_cnt) : range_cnt;
        if (aligned4) {
            const uint32_t pre_n4 = min(pre_end >> 2, n4);
            for (uint32_t i4 = tid; i4 < pre_n4; i4 += 256u) {
                const float4 v = sc4[i4];
                const uint32_t br = i4 << 2;
                if (ds41_score_ord(v.x) == thresh_ord) emit_val(thresh_ord, br + 0u);
                if (ds41_score_ord(v.y) == thresh_ord) emit_val(thresh_ord, br + 1u);
                if (ds41_score_ord(v.z) == thresh_ord) emit_val(thresh_ord, br + 2u);
                if (ds41_score_ord(v.w) == thresh_ord) emit_val(thresh_ord, br + 3u);
            }
            for (uint32_t r = (pre_n4 << 2) + tid; r < pre_end; r += 256u) {
                if (ds41_score_ord(base_sc[r]) == thresh_ord) emit_val(thresh_ord, r);
            }
        } else {
            for (uint32_t r = tid; r < pre_end; r += 256u) {
                if (ds41_score_ord(base_sc[r]) == thresh_ord) emit_val(thresh_ord, r);
            }
        }
        if (win_b < 2048u) {
            const uint32_t w0 = win_b * row_B;
            const uint32_t w1 = min(w0 + row_B, range_cnt);
            uint32_t emitted_w = 0u;
            for (uint32_t base = w0; base < w1; base += 256u) {
                const uint32_t r = base + tid;
                const bool match = (r < w1) && (ds41_score_ord(base_sc[r]) == thresh_ord);
                uint32_t tot_blk = 0u;
                const uint32_t rank = ds41_block_prefix_rank(match, emitted_w, wave, lane, s_cnt, tot_blk);
                if (match && rank < rem_win) emit_val(thresh_ord, r);
                emitted_w += tot_blk;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (emitted_w >= rem_win) break;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass 1 (2-kernel parallel chunk top-K): Grid = (n_tg, m_tokens, 1), Block = (256, 1, 1)
kernel void hix2_ds41_indexer_topk_p1(
    constant Hix2Ds41IndexerTopkMultiArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tg = gid.x;
    const uint32_t m = gid.y;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_tg = min(max(a.n_tg, 1u), 32u);
    if (tg >= n_tg || m >= a.m_tokens) return;

    uint32_t count = ds41_tk_active_len(m, a.ratio, a.start_pos, a.fixed_kv_len, a.score_stride);
    if (a.candidate_blocks == 0u && a.out_cand_len_va != 0ull) {
        count = min(reinterpret_cast<device const uint32_t*>(a.out_cand_len_va)[m], a.score_stride);
    }
    const uint32_t k_sel = min(a.topk, count);
    device const float* sc = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.score_stride;
    device uint8_t* ws = reinterpret_cast<device uint8_t*>(a.scratch_va) + uint64_t(m) * DS41_TK_WS_BYTES;
    device uint2* part_pairs = reinterpret_cast<device uint2*>(ws);
    device uint32_t* meta = reinterpret_cast<device uint32_t*>(ws + 524288ull);
    device float* cand_bmax = reinterpret_cast<device float*>(ws + 524544ull);

    if (tg == 0u && tid == 0u) {
        meta[32] = count;
        meta[33] = k_sel;
        meta[34] = 0u;
        meta[35] = 0u;
    }

    if (a.candidate_blocks > 0u && a.out_cand_va != 0ull) {
        device uint8_t* cand = reinterpret_cast<device uint8_t*>(a.out_cand_va) + uint64_t(m) * a.score_stride;
        const uint32_t c_per = (a.score_stride + n_tg - 1u) / n_tg;
        const uint32_t c0 = tg * c_per;
        const uint32_t c1 = min(c0 + c_per, a.score_stride);
        for (uint32_t r = c0 + tid; r < c1; r += 256u) cand[r] = 0u;
    }

    if (a.candidate_blocks > 0u && a.block_size > 0u) {
        const uint32_t nblocks = (count + a.block_size - 1u) / a.block_size;
        const uint32_t last_b = (nblocks > 0u) ? (nblocks - 1u) : 0u;
        const uint32_t target_b = min(nblocks, min(a.candidate_blocks, 2048u));
        const uint32_t c_sel = (target_b > 0u) ? (target_b - 1u) : 0u;
        if (tg == 0u && tid == 0u) {
            meta[34] = last_b;
            meta[35] = c_sel;
        }
        if (last_b <= DS41_TK_BMAX_CAP && last_b > c_sel && c_sel > 0u) {
            const uint32_t b_per = (last_b + n_tg - 1u) / n_tg;
            const uint32_t b0 = min(tg * b_per, last_b);
            const uint32_t b1 = min(b0 + b_per, last_b);
            for (uint32_t b = b0 + tid; b < b1; b += 256u) {
                cand_bmax[b] = ds41_block_max(sc, b, a.block_size, count);
            }
        }
    }

    if (k_sel == 0u || count <= k_sel) return;

    threadgroup atomic_uint s_hist[2048];
    threadgroup uint32_t s_cnt[8];
    threadgroup int32_t s_dummy[1];
    threadgroup uint32_t s_wh, s_rem_w, s_win, s_krem, s_early;
    threadgroup atomic_uint s_emit;

    const uint32_t s_per = ((count + n_tg - 1u) / n_tg + 3u) & ~3u;
    const uint32_t r0 = min(tg * s_per, count);
    const uint32_t r1 = min(r0 + s_per, count);
    const uint32_t tg_cnt = r1 - r0;
    const uint32_t loc_k = min(tg_cnt, k_sel);
    device uint2* dst = part_pairs + uint64_t(tg) * k_sel;
    if (tg_cnt <= k_sel) {
        for (uint32_t i = tid; i < k_sel; i += 256u) {
            if (i < tg_cnt) {
                const uint32_t gr = r0 + i;
                dst[i] = uint2(ds41_score_ord(sc[gr]), gr);
            } else {
                dst[i] = uint2(0u, 0xFFFFFFFFu);
            }
        }
    } else {
        ds41_lds_radix_select_f32_range(
            sc, r0, tg_cnt, loc_k, tid, wave, lane, s_hist, s_cnt, s_dummy, dst,
            s_wh, s_rem_w, s_win, s_krem, s_early, s_emit);
    }
}

// Finish: Grid = (1, m_tokens, 1), Block = (256, 1, 1)
kernel void hix2_ds41_indexer_topk_fin(
    constant Hix2Ds41IndexerTopkMultiArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.y;
    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (m >= a.m_tokens) return;

    device uint8_t* ws = reinterpret_cast<device uint8_t*>(a.scratch_va) + uint64_t(m) * DS41_TK_WS_BYTES;
    device const uint32_t* meta = reinterpret_cast<device const uint32_t*>(ws + 524288ull);
    device const float* sc = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.score_stride;
    device int32_t* out_idx = reinterpret_cast<device int32_t*>(a.out_indices_va) + uint64_t(m) * a.topk;

    const bool direct_1tg = (a.n_tg == 0u);
    uint32_t count = direct_1tg
        ? ds41_tk_active_len(m, a.ratio, a.start_pos, a.fixed_kv_len, a.score_stride)
        : meta[32];
    if (direct_1tg && a.candidate_blocks == 0u && a.out_cand_len_va != 0ull) {
        count = min(reinterpret_cast<device const uint32_t*>(a.out_cand_len_va)[m], a.score_stride);
    }
    const uint32_t k_sel = min(a.topk, count);

    threadgroup atomic_uint s_hist[2048];
    threadgroup int32_t s_sort[2048];
    threadgroup uint32_t s_cnt[8];
    threadgroup uint32_t s_wh, s_rem_w, s_win, s_krem, s_early;
    threadgroup atomic_uint s_emit;

    device int32_t* in_crows = (a.candidate_blocks == 0u && a.out_cand_rows_va != 0ull)
        ? (reinterpret_cast<device int32_t*>(a.out_cand_rows_va) + uint64_t(m) * a.cand_row_stride)
        : nullptr;

    if (k_sel == 0u || count <= k_sel) {
        for (uint32_t i = tid; i < a.topk; i += 256u) {
            out_idx[i] = (i < k_sel) ? ((in_crows != nullptr) ? in_crows[i] : static_cast<int32_t>(i)) : -1;
        }
    } else if (k_sel <= 2048u) {
        if (direct_1tg) {
            ds41_lds_radix_select_f32_range(
                sc, 0u, count, k_sel, tid, wave, lane, s_hist, s_cnt, s_sort, nullptr,
                s_wh, s_rem_w, s_win, s_krem, s_early, s_emit);
        } else {
            const uint32_t n_tg = min(a.n_tg, 32u);
            device const uint2* part_pairs = reinterpret_cast<device const uint2*>(ws);
            ds41_2pass_flat_idx(
                k_sel, part_pairs, n_tg * k_sel, count, tid, wave, lane,
                s_hist, s_cnt, s_sort, s_wh, s_rem_w, s_win, s_krem, s_early, s_emit);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_bitonic_sort_i32_lds(s_sort, k_sel, tid);
        for (uint32_t i = tid; i < a.topk; i += 256u) {
            out_idx[i] = (i < k_sel) ? ((in_crows != nullptr) ? in_crows[s_sort[i]] : s_sort[i]) : -1;
        }
    } else {
        for (uint32_t i = tid; i < a.topk; i += 256u) {
            out_idx[i] = (i < count) ? ((in_crows != nullptr) ? in_crows[i] : static_cast<int32_t>(i)) : -1;
        }
    }

    if (a.candidate_blocks > 0u && a.block_size > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t nblocks = (count + a.block_size - 1u) / a.block_size;
        const uint32_t last_b = direct_1tg ? ((nblocks > 0u) ? (nblocks - 1u) : 0u) : meta[34];
        const uint32_t target_b = min(nblocks, min(a.candidate_blocks, 2048u));
        const uint32_t c_sel = direct_1tg ? ((target_b > 0u) ? (target_b - 1u) : 0u) : meta[35];
        const bool has_tail = (count > 0u);
        uint32_t tot_blks = has_tail ? (c_sel + 1u) : 0u;
        if (last_b > DS41_TK_BMAX_CAP) {
            if (a.out_cand_va != 0ull) {
                device uint8_t* cand = reinterpret_cast<device uint8_t*>(a.out_cand_va) + uint64_t(m) * a.score_stride;
                for (uint32_t r = tid; r < a.score_stride; r += 256u) cand[r] = (r < count) ? 1u : 0u;
            }
            if (a.out_cand_rows_va != 0ull) {
                device int32_t* crows = reinterpret_cast<device int32_t*>(a.out_cand_rows_va) + uint64_t(m) * a.cand_row_stride;
                const uint32_t total_rows = min(count, a.cand_row_stride);
                for (uint32_t idx = tid; idx < total_rows; idx += 256u) crows[idx] = static_cast<int32_t>(idx);
                if (a.out_cand_len_va != 0ull && tid == 0u) {
                    reinterpret_cast<device uint32_t*>(a.out_cand_len_va)[m] = total_rows;
                }
            }
            return;
        }
        if (last_b <= c_sel) {
            for (uint32_t i = tid; i < last_b && i < 2048u; i += 256u) s_sort[i] = static_cast<int32_t>(i);
            if (has_tail && tid == 0u && last_b < 2048u) s_sort[last_b] = static_cast<int32_t>(last_b);
            tot_blks = has_tail ? min(last_b + 1u, 2048u) : 0u;
        } else {
            device float* cand_bmax = reinterpret_cast<device float*>(ws + 524544ull);
            if (direct_1tg) {
                for (uint32_t b = tid; b < last_b; b += 256u) cand_bmax[b] = ds41_block_max(sc, b, a.block_size, count);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (c_sel > 0u) {
                ds41_lds_radix_select_f32_range(
                    cand_bmax, 0u, last_b, c_sel, tid, wave, lane, s_hist, s_cnt, s_sort, nullptr,
                    s_wh, s_rem_w, s_win, s_krem, s_early, s_emit);
            }
            if (has_tail && tid == 0u && c_sel < 2048u) s_sort[c_sel] = static_cast<int32_t>(last_b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ds41_bitonic_sort_i32_lds(s_sort, tot_blks, tid);

        if (a.out_cand_va != 0ull) {
            device uint8_t* cand = reinterpret_cast<device uint8_t*>(a.out_cand_va) + uint64_t(m) * a.score_stride;
            if (direct_1tg) {
                for (uint32_t r = tid; r < a.score_stride; r += 256u) cand[r] = 0u;
                threadgroup_barrier(mem_flags::mem_device);
            }
            for (uint32_t idx = tid; idx < tot_blks * a.block_size; idx += 256u) {
                const uint32_t bi = idx / a.block_size;
                const uint32_t off = idx - bi * a.block_size;
                const uint32_t r = static_cast<uint32_t>(s_sort[bi]) * a.block_size + off;
                if (r < count) cand[r] = 1u;
            }
        }
        if (a.out_cand_rows_va != 0ull) {
            device int32_t* crows = reinterpret_cast<device int32_t*>(a.out_cand_rows_va) + uint64_t(m) * a.cand_row_stride;
            const uint32_t n_full = (has_tail && tot_blks > 0u) ? (tot_blks - 1u) : tot_blks;
            const uint32_t tail_len = has_tail ? (count - last_b * a.block_size) : 0u;
            const uint32_t total_rows = min(n_full * a.block_size + tail_len, a.cand_row_stride);
            for (uint32_t idx = tid; idx < total_rows; idx += 256u) {
                const uint32_t bi = idx / a.block_size;
                const uint32_t off = idx - bi * a.block_size;
                crows[idx] = static_cast<int32_t>(static_cast<uint32_t>(s_sort[bi]) * a.block_size + off);
            }
            if (a.out_cand_len_va != 0ull && tid == 0u) {
                reinterpret_cast<device uint32_t*>(a.out_cand_len_va)[m] = total_rows;
            }
        }
    }
}

// Symmetric per-row int8 quantizer for index_k [n_rows, 128] -> int8[n_rows, 128] + f16 scale[n_rows]
// Grid: (n_rows, 1, 1), Block: (128, 1, 1)
kernel void hix2_ds41_idx_k_quant_i8(
    constant Hix2Ds41Int8QuantizeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t r = gid.x;
    const uint32_t d = lid.x;
    if (r >= a.n_rows || a.dim == 0u || a.dim > 128u) return;
    const bool in_row = (d < a.dim);
    const float v = in_row
        ? hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.src_f16_va)[uint64_t(r) * a.dim + d])
        : 0.0f;
    float am = simd_max(fabs(v));
    threadgroup float s_am[4];
    if ((d & 31u) == 0u) s_am[d >> 5] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0u) {
        s_am[0] = max(max(s_am[0], s_am[1]), max(s_am[2], s_am[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_am = s_am[0];
    const half sc_h = half(row_am * (1.0f / 127.0f));
    const float sc_f = float(sc_h);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (d == 0u) reinterpret_cast<device uint16_t*>(a.dst_sc_va)[r] = as_type<uint16_t>(sc_h);
    if (in_row) {
        reinterpret_cast<device int8_t*>(a.dst_i8_va)[uint64_t(r) * a.dim + d] =
            static_cast<int8_t>(clamp(int(rint(v * inv)), -127, 127));
    }
}

// INT8 NAX indexer scoring (m=1..15 or compact cand_rows): 1 matmul2d(32 heads, 32 KV rows, 128, int8->int32)
// Grid: (ceil(active_cols / 32), m_tokens, 1), Block: (256, 1, 1)
kernel void hix2_ds41_indexer_score_i8_m1_nax(
    constant Hix2Ds41IndexerScoreI8CrowsArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row0 = gid.x * 32u;
    const uint32_t gm = gid.y;
    const uint32_t tid = lid.x;
    if (gm >= a.m_tokens || a.head_dim != 128u || a.n_heads > 32u) return;

    const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + gm + 1u) / a.ratio) : a.kv_len;
    device const int32_t* crows = (a.cand_rows_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.cand_rows_va) + uint64_t(gm) * a.cand_row_stride)
        : nullptr;
    const uint32_t valid_len = (a.cand_len_va != 0ull)
        ? min(reinterpret_cast<device const uint32_t*>(a.cand_len_va)[gm], a.out_stride)
        : min(a.kv_len, a.out_stride);
    if (row0 >= valid_len) return;

    device const uint8_t* cand_mask = reinterpret_cast<device const uint8_t*>(a.cand_mask_va);
    device float* out_sc = reinterpret_cast<device float*>(a.out_scores_va);

    threadgroup int32_t s_gr[32];
    threadgroup uint8_t s_act[32];
    threadgroup float s_ksc[32];
    threadgroup atomic_uint s_any;
    if (tid == 0u) atomic_store_explicit(&s_any, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint16_t* ksc_base = reinterpret_cast<device const uint16_t*>(a.k_idx_sc_va);
    if (tid < 32u) {
        const uint32_t c_idx = row0 + tid;
        int32_t gr_i = -1;
        bool act = (c_idx < valid_len);
        if (act) {
            gr_i = (crows != nullptr) ? crows[c_idx] : static_cast<int32_t>(c_idx);
            if (gr_i < 0 || static_cast<uint32_t>(gr_i) >= causal_len) act = false;
            else if (crows == nullptr && a.use_cand_mask != 0u && cand_mask != nullptr &&
                     cand_mask[uint64_t(gm) * a.kv_len + static_cast<uint32_t>(gr_i)] == 0u) {
                act = false;
            }
        }
        s_gr[tid] = gr_i;
        s_act[tid] = act ? 1u : 0u;
        s_ksc[tid] = (act && gr_i >= 0) ? hix2_h_bits2f(ksc_base[gr_i]) : 0.0f;
        if (simd_any(act) && tid == 0u) atomic_store_explicit(&s_any, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&s_any, memory_order_relaxed) == 0u) {
        if (tid < 32u) {
            const uint32_t c_idx = row0 + tid;
            if (c_idx < valid_len) out_sc[uint64_t(gm) * a.out_stride + c_idx] = -INFINITY;
        }
        return;
    }

    device const int8_t* k_base = reinterpret_cast<device const int8_t*>(a.k_idx_i8_va);
    device const uint16_t* q_tok = reinterpret_cast<device const uint16_t*>(a.q_idx_va) + uint64_t(gm) * a.n_heads * 128u;
    device const uint16_t* w_tok = reinterpret_cast<device const uint16_t*>(a.weights_va) + uint64_t(gm) * a.n_heads;

    threadgroup int8_t s_k[32][128];
    threadgroup union {
        int8_t q[32][128];
        int32_t d[32][32];
    } s_qd;
    threadgroup float s_qw[32];

    // Load k_i8[32][128]: 256 threads * 16B (16 threads per 128B row -> 16 rows/pass, 2 passes)
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t kr = pass * 16u + (tid >> 4);
        const uint32_t kc = (tid & 15u) * 8u;
        // 8 bytes per thread -> 2 threads per 16B, wait: 16 * 8 = 128B -> exact!
        const int32_t gr_i = s_gr[kr];
        uint2 kv = uint2(0u);
        if (s_act[kr] != 0u && gr_i >= 0) {
            kv = *reinterpret_cast<device const uint2*>(k_base + uint64_t(uint32_t(gr_i)) * 128ull + kc);
        }
        *reinterpret_cast<threadgroup uint2*>(&s_k[kr][kc]) = kv;
    }

    // Quantize Q[32][128] -> int8 in LDS: 8 waves, 4 heads per wave, 32 lanes * 4 halfs = 128
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    #pragma unroll
    for (uint32_t hp = 0u; hp < 4u; ++hp) {
        const uint32_t h = hp * 8u + wave;
        if (h < a.n_heads) {
            const uint2 qpk0 = *reinterpret_cast<device const uint2*>(q_tok + uint64_t(h) * 128u + lane * 4u);
            float f0, f1, f2, f3;
            hix2_unpack_h2_word(qpk0.x, f0, f1);
            hix2_unpack_h2_word(qpk0.y, f2, f3);
            const float am = simd_max(fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
            const float q_sc = am * (1.0f / 127.0f);
            const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
            if (lane == 0u) s_qw[h] = q_sc * (hix2_h_bits2f(w_tok[h]) * a.weight_scale);
            *reinterpret_cast<threadgroup uint32_t*>(&s_qd.q[h][lane * 4u]) = ds41_pack_i8x4(f0, f1, f2, f3, inv);
        } else {
            if (lane == 0u) s_qw[h] = 0.0f;
            *reinterpret_cast<threadgroup uint32_t*>(&s_qd.q[h][lane * 4u]) = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(
        32, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ(&s_qd.q[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tK(&s_k[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tD(&s_qd.d[0][0], dextents<int32_t, 2>(32, 32));

    auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), int32_t>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }
    op.run(tQ, tK, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT.store(tD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t kr = tid >> 3;
    const uint32_t hq = tid & 7u;
    const uint32_t c_idx = row0 + kr;
    if (c_idx < valid_len) {
        float acc = 0.0f;
        const float ksc = s_ksc[kr];
        if (s_act[kr] != 0u) {
            for (uint32_t hi = hq; hi < a.n_heads; hi += 8u) {
                const float dot_f = float(s_qd.d[hi][kr]) * ksc;
                acc += fmax(dot_f, 0.0f) * s_qw[hi];
            }
        }
        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u);
        if (hq == 0u) out_sc[uint64_t(gm) * a.out_stride + c_idx] = (s_act[kr] != 0u) ? acc : -INFINITY;
    }
#else
    if (tid < 32u) {
        const uint32_t c_idx = row0 + tid;
        if (c_idx < valid_len) {
            float sc_v = -INFINITY;
            if (s_act[tid] != 0u) {
                sc_v = 0.0f;
                const float ksc = s_ksc[tid];
                for (uint32_t hi = 0u; hi < a.n_heads; ++hi) {
                    int32_t d = 0;
                    for (uint32_t c = 0u; c < 128u; ++c) d += int32_t(s_qd.q[hi][c]) * int32_t(s_k[tid][c]);
                    sc_v += fmax(float(d) * ksc, 0.0f) * s_qw[hi];
                }
            }
            out_sc[uint64_t(gm) * a.out_stride + c_idx] = sc_v;
        }
    }
#endif
}

// INT8 NAX prefill indexer scoring (32x32x128 int8->int32): Grid = (ceil(kv_len/32), ceil(m_tokens/32), 1), Block = (256, 1, 1)
kernel void hix2_ds41_indexer_score_i8_nax(
    constant Hix2Ds41IndexerScoreI8CrowsArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row0 = gid.x * 32u;
    const uint32_t m0 = gid.y * 32u;
    const uint32_t tid = lid.x;
    if (m0 >= a.m_tokens || row0 >= a.out_stride || a.head_dim != 128u) return;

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
        bool act = (gm < a.m_tokens && gr < a.out_stride);
        if (act) {
            const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + gm + 1u) / a.ratio) : a.kv_len;
            if (gr >= causal_len) act = false;
            else if (a.use_cand_mask != 0u && cand != nullptr && cand[uint64_t(gm) * a.kv_len + gr] == 0u) act = false;
        }
        s_act[mr][kr] = act ? 1u : 0u;
        if (act) local_any = true;
    }
    if (simd_any(local_any) && (tid & 31u) == 0u) atomic_store_explicit(&s_any, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&s_any, memory_order_relaxed) == 0u) {
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kr = idx & 31u;
            const uint32_t gm = m0 + mr;
            const uint32_t gr = row0 + kr;
            if (gm < a.m_tokens && gr < a.out_stride) out_sc[uint64_t(gm) * a.out_stride + gr] = -INFINITY;
        }
        return;
    }

    device const int8_t* k_base = reinterpret_cast<device const int8_t*>(a.k_idx_i8_va);
    device const uint16_t* ksc_base = reinterpret_cast<device const uint16_t*>(a.k_idx_sc_va);
    device const uint16_t* q_base = reinterpret_cast<device const uint16_t*>(a.q_idx_va);
    device const uint16_t* w_base = reinterpret_cast<device const uint16_t*>(a.weights_va);

    threadgroup int8_t s_k[32][128];
    threadgroup float s_ksc[32];
    threadgroup union {
        int8_t q[32][128];
        int32_t d[32][32];
    } s_qd;
    threadgroup float s_qw[32];
    threadgroup float s_acc[32][32];

    for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
        const uint32_t mr = idx >> 5;
        const uint32_t kr = idx & 31u;
        s_acc[mr][kr] = (s_act[mr][kr] != 0u) ? 0.0f : -INFINITY;
    }
    if (tid < 32u) {
        const uint32_t gr = row0 + tid;
        s_ksc[tid] = (gr < a.kv_len) ? hix2_h_bits2f(ksc_base[gr]) : 0.0f;
    }
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t kr = pass * 16u + (tid >> 4);
        const uint32_t kc = (tid & 15u) * 8u;
        const uint32_t gr = row0 + kr;
        const uint2 kv = (gr < a.kv_len) ? *reinterpret_cast<device const uint2*>(k_base + uint64_t(gr) * 128ull + kc) : uint2(0u);
        *reinterpret_cast<threadgroup uint2*>(&s_k[kr][kc]) = kv;
    }

#if HIX2_HAS_NAX_TENSOR_OPS
    constexpr auto mm_desc = matmul2d_descriptor(
        32, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ(&s_qd.q[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tK(&s_k[0][0], dextents<int32_t, 2>(128, 32));
    tensor<threadgroup int32_t, dextents<int32_t, 2>, tensor_inline> tD(&s_qd.d[0][0], dextents<int32_t, 2>(32, 32));
#endif

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        #pragma unroll
        for (uint32_t mp = 0u; mp < 4u; ++mp) {
            const uint32_t mr = mp * 8u + wave;
            const uint32_t gm = m0 + mr;
            if (gm < a.m_tokens) {
                const uint2 qpk0 = *reinterpret_cast<device const uint2*>(
                    q_base + (uint64_t(gm) * a.n_heads + h) * 128ull + lane * 4u);
                float f0, f1, f2, f3;
                hix2_unpack_h2_word(qpk0.x, f0, f1);
                hix2_unpack_h2_word(qpk0.y, f2, f3);
                const float am = simd_max(fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
                const float q_sc = am * (1.0f / 127.0f);
                const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
                if (lane == 0u) s_qw[mr] = q_sc * (hix2_h_bits2f(w_base[uint64_t(gm) * a.n_heads + h]) * a.weight_scale);
                *reinterpret_cast<threadgroup uint32_t*>(&s_qd.q[mr][lane * 4u]) = ds41_pack_i8x4(f0, f1, f2, f3, inv);
            } else {
                if (lane == 0u) s_qw[mr] = 0.0f;
                *reinterpret_cast<threadgroup uint32_t*>(&s_qd.q[mr][lane * 4u]) = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HIX2_HAS_NAX_TENSOR_OPS
        auto cT = op.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), int32_t>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0;
        }
        op.run(tQ, tK, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT.store(tD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kr = idx & 31u;
            if (s_act[mr][kr] != 0u) {
                s_acc[mr][kr] += fmax(float(s_qd.d[mr][kr]) * s_ksc[kr], 0.0f) * s_qw[mr];
            }
        }
#else
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t mr = idx >> 5;
            const uint32_t kr = idx & 31u;
            if (s_act[mr][kr] != 0u) {
                int32_t d = 0;
                for (uint32_t c = 0u; c < 128u; ++c) d += int32_t(s_qd.q[mr][c]) * int32_t(s_k[kr][c]);
                s_acc[mr][kr] += fmax(float(d) * s_ksc[kr], 0.0f) * s_qw[mr];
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
        if (gm < a.m_tokens && gr < a.out_stride) out_sc[uint64_t(gm) * a.out_stride + gr] = s_acc[mr][kr];
    }
}

// ============================================================================
// Wave 6B: INT8 per-32 compressed KV quantizer + Sparse MLA MQA NAX kernels
// ============================================================================

// Per-32 symmetric int8 quantizer for main_kv [n_rows, dim] -> int8[n_rows, dim] + f16[n_rows, dim/32]
// Grid: (n_rows, 1, 1), Block: (512, 1, 1)
kernel void hix2_ds41_kv_quant_i8_g32(
    constant Hix2Ds41Int8QuantizeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t r = gid.x;
    const uint32_t tid = lid.x;
    if (r >= a.n_rows || a.dim == 0u) return;
    const uint32_t n_groups = (a.dim + 31u) >> 5;
    const uint32_t g = tid >> 5;
    const uint32_t lane = tid & 31u;
    device const uint16_t* src_row = reinterpret_cast<device const uint16_t*>(a.src_f16_va) + uint64_t(r) * a.dim;
    device int8_t* dst_row = reinterpret_cast<device int8_t*>(a.dst_i8_va) + uint64_t(r) * a.dim;
    device uint16_t* sc_row = reinterpret_cast<device uint16_t*>(a.dst_sc_va) + uint64_t(r) * n_groups;
    for (uint32_t gr = g; gr < n_groups; gr += 16u) {
        const uint32_t d = gr * 32u + lane;
        const float v = (d < a.dim) ? hix2_h_bits2f(src_row[d]) : 0.0f;
        const float am = simd_max(fabs(v));
        const half sc_h = half(am * (1.0f / 127.0f));
        const float sc_f = float(sc_h);
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        if (lane == 0u) sc_row[gr] = as_type<uint16_t>(sc_h);
        if (d < a.dim) dst_row[d] = static_cast<int8_t>(clamp(int(rint(v * inv)), -127, 127));
    }
}

#if HIX2_HAS_NAX_TENSOR_OPS
static inline void ds41_store_k_tile_i8_or_f16(
    threadgroup half (*s_k)[512],
    threadgroup const uint64_t* s_kptr,
    threadgroup const uint8_t* s_kvld,
    device const int8_t* main_i8_ptr,
    device const uint16_t* main_sc_ptr,
    uint32_t k_ld_row,
    uint32_t k_ld_col) {
    const uint32_t g_col = k_ld_col >> 5;
    #pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t kr = p * 4u + k_ld_row;
        const uint8_t vld = s_kvld[kr];
        if (vld == 1u) {
            const uint4 kv = *reinterpret_cast<device const uint4*>(
                reinterpret_cast<device const uint16_t*>(s_kptr[kr]) + k_ld_col);
            *reinterpret_cast<threadgroup uint4*>(&s_k[kr][k_ld_col]) = kv;
        } else if (vld == 2u) {
            const uint64_t crow = s_kptr[kr];
            const uint2 qpk = *reinterpret_cast<device const uint2*>(main_i8_ptr + crow * 512ull + k_ld_col);
            const float gsc = hix2_h_bits2f(main_sc_ptr[crow * 16ull + g_col]);
            const char4 c0 = as_type<char4>(qpk.x);
            const char4 c1 = as_type<char4>(qpk.y);
            *reinterpret_cast<threadgroup half4*>(&s_k[kr][k_ld_col]) = half4(float4(c0) * gsc);
            *reinterpret_cast<threadgroup half4*>(&s_k[kr][k_ld_col + 4u]) = half4(float4(c1) * gsc);
        } else {
            *reinterpret_cast<threadgroup uint4*>(&s_k[kr][k_ld_col]) = uint4(0u);
        }
    }
}

kernel void hix2_ds41_sparse_mla_mqa_i8_nax(
    constant Hix2Ds41SparseMlaMqaI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head0 = gid.x * 32u;
    const uint32_t m = gid.y;
    const uint32_t sp = gid.z;
    const uint32_t split_k = max(a.split_k, 1u);
    if (head0 >= a.n_heads || m >= a.m_tokens || sp >= split_k || a.head_dim != 512u) return;

    const uint32_t tid = lid.x;
    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = min(cur_pos + 1u, a.window_cap);
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
    device const uint16_t* rec_ptr = reinterpret_cast<device const uint16_t*>(a.recent_kv_va);
    device const int8_t* main_i8_ptr = reinterpret_cast<device const int8_t*>(a.main_kv_i8_va);
    device const uint16_t* main_sc_ptr = reinterpret_cast<device const uint16_t*>(a.main_kv_sc_va);
    device const int32_t* sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.selected_va) + uint64_t(m) * a.selected_stride) : nullptr;
    const uint32_t sel_count = (a.ratio > 0u && sel_ptr != nullptr)
        ? min((cur_pos + 1u) / a.ratio, a.selected_k) : 0u;
    const uint32_t total_keys = swa_count + sel_count;

    uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    chunk = (chunk + 15u) & ~15u;
    const uint32_t k_start = min(sp * chunk, total_keys);
    const uint32_t k_end = min(k_start + chunk, total_keys);

    if (split_k > 1u && k_start >= k_end) {
        if (tid < 32u && head0 + tid < a.n_heads) {
            const uint64_t lse_idx = (uint64_t(m) * split_k + sp) * a.n_heads + (head0 + tid);
            reinterpret_cast<device float2*>(a.partial_lse_va)[lse_idx] = float2(-1.0e30f, 0.0f);
        }
        return;
    }

    device half* q_base = reinterpret_cast<device half*>(a.q_va) +
        (uint64_t(m) * a.n_heads + head0) * 512ull;

    threadgroup half s_k[16][512];
    threadgroup union {
        float s[32][16];
        float out_f[32][64];
    } s_u;
    threadgroup half s_p[32][16];
    threadgroup float s_high[32];
    threadgroup float s_denom[32];
    threadgroup float s_corr[32];
    threadgroup uint64_t s_kptr[16];
    threadgroup uint8_t s_kvld[16];
    threadgroup uint32_t s_any;

    if (tid < 32u) {
        s_high[tid] = -1.0e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    constexpr auto mm_qk_desc = matmul2d_descriptor(
        32, 16, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_qk_desc, execution_simdgroups<8>> op_qk;

    constexpr auto mm_pv_desc = matmul2d_descriptor(
        32, 64, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_pv_desc, execution_simdgroups<8>> op_pv;

    const uint32_t q_valid_rows = min(32u, a.n_heads - head0);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_dev(q_base, dextents<int32_t, 2>(512, int(q_valid_rows)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(&s_k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(&s_u.s[0][0], dextents<int32_t, 2>(16, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(&s_p[0][0], dextents<int32_t, 2>(16, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(&s_k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutF(&s_u.out_f[0][0], dextents<int32_t, 2>(64, 32));

    auto cT_o0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    constexpr uint16_t CAP_O_MAX = 64u;
    const uint16_t cap_o = min(cT_o0.get_capacity(), CAP_O_MAX);
    uint8_t o_row[CAP_O_MAX];
    #pragma unroll
    for (uint16_t i = 0u; i < cap_o; ++i) {
        if (cT_o0.is_valid_element(i)) {
            o_row[i] = static_cast<uint8_t>(cT_o0.get_multidimensional_index(i)[1]);
            cT_o0[i] = 0.0f; cT_o1[i] = 0.0f; cT_o2[i] = 0.0f; cT_o3[i] = 0.0f;
            cT_o4[i] = 0.0f; cT_o5[i] = 0.0f; cT_o6[i] = 0.0f; cT_o7[i] = 0.0f;
        } else {
            o_row[i] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_ld_row = tid >> 6;
    const uint32_t k_ld_col = (tid & 63u) * 8u;
    const uint32_t sm_r = tid >> 3;
    const uint32_t sm_g = tid & 7u;
    const uint32_t j0 = sm_g * 2u;
    const uint32_t j1 = j0 + 1u;

    for (uint32_t k_base = k_start; k_base < k_end; k_base += 16u) {
        if (tid < 16u) {
            const uint32_t k_idx = k_base + tid;
            uint64_t val = 0ull;
            uint8_t kind = 0u;
            if (k_idx < k_end) {
                if (k_idx < swa_count) {
                    const uint32_t kpos = swa_first + k_idx;
                    device const uint16_t* kp = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                        ? (rec_ptr + uint64_t(kpos - a.start_pos) * 512ull)
                        : (win_ptr + uint64_t(kpos % a.window_cap) * 512ull);
                    val = reinterpret_cast<uint64_t>(kp);
                    kind = 1u;
                } else {
                    const int32_t crow = sel_ptr[k_idx - swa_count];
                    if (crow >= 0 && main_i8_ptr != nullptr && main_sc_ptr != nullptr) {
                        val = uint64_t(uint32_t(crow));
                        kind = 2u;
                    }
                }
            }
            s_kptr[tid] = val;
            s_kvld[tid] = kind;
        }
        if (tid == 0u) s_any = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wave == 0u) {
            const bool v = (lane < 16u) && (s_kvld[lane] != 0u);
            if (simd_any(v) && lane == 0u) s_any = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_any == 0u) continue;

        ds41_store_k_tile_i8_or_f16(s_k, s_kptr, s_kvld, main_i8_ptr, main_sc_ptr, k_ld_row, k_ld_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT_s = op_qk.get_destination_cooperative_tensor<decltype(tQ_dev), decltype(tK), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT_s.get_capacity(); ++i) {
            if (cT_s.is_valid_element(i)) cT_s[i] = 0.0f;
        }
        op_qk.run(tQ_dev, tK, cT_s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sc0 = (s_kvld[j0] != 0u) ? (s_u.s[sm_r][j0] * a.scale) : -1.0e30f;
        const float sc1 = (s_kvld[j1] != 0u) ? (s_u.s[sm_r][j1] * a.scale) : -1.0e30f;
        float tm = fmax(sc0, sc1);
        tm = fmax(tm, simd_shuffle_xor(tm, 1u));
        tm = fmax(tm, simd_shuffle_xor(tm, 2u));
        tm = fmax(tm, simd_shuffle_xor(tm, 4u));
        const float old_h = s_high[sm_r];
        const float new_h = fmax(old_h, tm);
        const float corr = (s_denom[sm_r] > 0.0f) ? exp(old_h - new_h) : 1.0f;
        const float p0 = (s_kvld[j0] != 0u) ? exp(sc0 - new_h) : 0.0f;
        const float p1 = (s_kvld[j1] != 0u) ? exp(sc1 - new_h) : 0.0f;
        float ps = p0 + p1;
        ps += simd_shuffle_xor(ps, 1u);
        ps += simd_shuffle_xor(ps, 2u);
        ps += simd_shuffle_xor(ps, 4u);
        s_p[sm_r][j0] = half(p0);
        s_p[sm_r][j1] = half(p1);
        if (sm_g == 0u) {
            s_high[sm_r] = new_h;
            s_denom[sm_r] = s_denom[sm_r] * corr + ps;
            s_corr[sm_r] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < cap_o; ++i) {
            const float cr = s_corr[o_row[i]];
            cT_o0[i] *= cr; cT_o1[i] *= cr; cT_o2[i] *= cr; cT_o3[i] *= cr;
            cT_o4[i] *= cr; cT_o5[i] *= cr; cT_o6[i] *= cr; cT_o7[i] *= cr;
        }
        auto tV0 = tV.slice(0, 0); op_pv.run(tP, tV0, cT_o0);
        auto tV1 = tV.slice(64, 0); op_pv.run(tP, tV1, cT_o1);
        auto tV2 = tV.slice(128, 0); op_pv.run(tP, tV2, cT_o2);
        auto tV3 = tV.slice(192, 0); op_pv.run(tP, tV3, cT_o3);
        auto tV4 = tV.slice(256, 0); op_pv.run(tP, tV4, cT_o4);
        auto tV5 = tV.slice(320, 0); op_pv.run(tP, tV5, cT_o5);
        auto tV6 = tV.slice(384, 0); op_pv.run(tP, tV6, cT_o6);
        auto tV7 = tV.slice(448, 0); op_pv.run(tP, tV7, cT_o7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (split_k == 1u) {
        device const float* sink_ptr = reinterpret_cast<device const float*>(a.sink_va);
        if (tid < 32u && head0 + tid < a.n_heads) {
            const float sv = sink_ptr[head0 + tid];
            const float mh = fmax(s_high[tid], sv);
            const float td = ((s_denom[tid] > 0.0f) ? s_denom[tid] * exp(s_high[tid] - mh) : 0.0f) + exp(sv - mh);
            s_corr[tid] = (s_denom[tid] > 0.0f) ? (exp(s_high[tid] - mh) / td) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device uint16_t* out_base = reinterpret_cast<device uint16_t*>(a.out_va) +
            (uint64_t(m) * a.n_heads + head0) * 512ull;
        for (uint32_t sl = 0u; sl < 8u; ++sl) {
            if (sl == 0u) cT_o0.store(tOutF);
            else if (sl == 1u) cT_o1.store(tOutF);
            else if (sl == 2u) cT_o2.store(tOutF);
            else if (sl == 3u) cT_o3.store(tOutF);
            else if (sl == 4u) cT_o4.store(tOutF);
            else if (sl == 5u) cT_o5.store(tOutF);
            else if (sl == 6u) cT_o6.store(tOutF);
            else cT_o7.store(tOutF);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t dc = idx & 63u;
                if (head0 + mr < a.n_heads) {
                    out_base[uint64_t(mr) * 512ull + sl * 64u + dc] = hix2_f2h_bits(s_u.out_f[mr][dc] * s_corr[mr]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        if (tid < 32u && head0 + tid < a.n_heads) {
            const uint64_t lse_idx = (uint64_t(m) * split_k + sp) * a.n_heads + (head0 + tid);
            reinterpret_cast<device float2*>(a.partial_lse_va)[lse_idx] = float2(s_high[tid], s_denom[tid]);
        }
        device float* po_base = reinterpret_cast<device float*>(a.partial_o_va) +
            ((uint64_t(m) * split_k + sp) * a.n_heads + head0) * 512ull;
        for (uint32_t sl = 0u; sl < 8u; ++sl) {
            if (sl == 0u) cT_o0.store(tOutF);
            else if (sl == 1u) cT_o1.store(tOutF);
            else if (sl == 2u) cT_o2.store(tOutF);
            else if (sl == 3u) cT_o3.store(tOutF);
            else if (sl == 4u) cT_o4.store(tOutF);
            else if (sl == 5u) cT_o5.store(tOutF);
            else if (sl == 6u) cT_o6.store(tOutF);
            else cT_o7.store(tOutF);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
                const uint32_t mr = idx >> 6;
                const uint32_t dc = idx & 63u;
                if (head0 + mr < a.n_heads) {
                    po_base[uint64_t(mr) * 512ull + sl * 64u + dc] = s_u.out_f[mr][dc];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void hix2_ds41_sparse_mla_mqa_i8_nax_64h(
    constant Hix2Ds41SparseMlaMqaI8Args& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.y;
    if (m >= a.m_tokens || a.n_heads > 64u || a.head_dim != 512u || a.split_k > 1u) return;

    const uint32_t tid = lid.x;
    const uint32_t lane = tid & 31u;
    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = min(cur_pos + 1u, a.window_cap);
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
    device const uint16_t* rec_ptr = reinterpret_cast<device const uint16_t*>(a.recent_kv_va);
    device const int8_t* main_i8_ptr = reinterpret_cast<device const int8_t*>(a.main_kv_i8_va);
    device const uint16_t* main_sc_ptr = reinterpret_cast<device const uint16_t*>(a.main_kv_sc_va);
    device const int32_t* sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.selected_va) + uint64_t(m) * a.selected_stride) : nullptr;
    const uint32_t sel_count = (a.ratio > 0u && sel_ptr != nullptr)
        ? min((cur_pos + 1u) / a.ratio, a.selected_k) : 0u;
    const uint32_t total_keys = swa_count + sel_count;

    device half* q_base = reinterpret_cast<device half*>(a.q_va) + uint64_t(m) * a.n_heads * 512ull;

    threadgroup union {
        struct {
            half k[16][512];
            float s[64][16];
            half p[64][16];
        } loop;
        float out_f[64][64];
    } s_mem;
    threadgroup float s_high[64];
    threadgroup float s_denom[64];
    threadgroup float s_corr[64];
    threadgroup uint64_t s_kptr[16];
    threadgroup uint8_t s_kvld[16];
    threadgroup uint32_t s_any;

    if (tid < 64u) {
        s_high[tid] = -1.0e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    constexpr auto mm_qk_desc = matmul2d_descriptor(
        64, 16, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<mm_qk_desc, execution_simdgroups<8>> op_qk;

    constexpr auto mm_pv_desc = matmul2d_descriptor(
        64, 64, 16, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_pv_desc, execution_simdgroups<8>> op_pv;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ_dev(q_base, dextents<int32_t, 2>(512, int(a.n_heads)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(&s_mem.loop.k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(&s_mem.loop.s[0][0], dextents<int32_t, 2>(16, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(&s_mem.loop.p[0][0], dextents<int32_t, 2>(16, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(&s_mem.loop.k[0][0], dextents<int32_t, 2>(512, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutF(&s_mem.out_f[0][0], dextents<int32_t, 2>(64, 64));

    auto cT_o0 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o1 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o2 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o3 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o4 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o5 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o6 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto cT_o7 = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();

    constexpr uint16_t CAP_O_MAX = 64u;
    const uint16_t cap_o = min(cT_o0.get_capacity(), CAP_O_MAX);
    uint8_t o_row[CAP_O_MAX];
    #pragma unroll
    for (uint16_t i = 0u; i < cap_o; ++i) {
        if (cT_o0.is_valid_element(i)) {
            o_row[i] = static_cast<uint8_t>(cT_o0.get_multidimensional_index(i)[1]);
            cT_o0[i] = 0.0f; cT_o1[i] = 0.0f; cT_o2[i] = 0.0f; cT_o3[i] = 0.0f;
            cT_o4[i] = 0.0f; cT_o5[i] = 0.0f; cT_o6[i] = 0.0f; cT_o7[i] = 0.0f;
        } else {
            o_row[i] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t k_ld_row = tid >> 6;
    const uint32_t k_ld_col = (tid & 63u) * 8u;
    const uint32_t sm_r = tid >> 2;
    const uint32_t sm_g = tid & 3u;
    const uint32_t j_base = sm_g * 4u;

    for (uint32_t k_base = 0u; k_base < total_keys; k_base += 16u) {
        if (tid < 32u) {
            uint8_t kind = 0u;
            if (lane < 16u) {
                const uint32_t k_idx = k_base + lane;
                uint64_t val = 0ull;
                if (k_idx < total_keys) {
                    if (k_idx < swa_count) {
                        const uint32_t kpos = swa_first + k_idx;
                        device const uint16_t* kp = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                            ? (rec_ptr + uint64_t(kpos - a.start_pos) * 512ull)
                            : (win_ptr + uint64_t(kpos % a.window_cap) * 512ull);
                        val = reinterpret_cast<uint64_t>(kp);
                        kind = 1u;
                    } else {
                        const int32_t crow = sel_ptr[k_idx - swa_count];
                        if (crow >= 0 && main_i8_ptr != nullptr && main_sc_ptr != nullptr) {
                            val = uint64_t(uint32_t(crow));
                            kind = 2u;
                        }
                    }
                }
                s_kptr[lane] = val;
                s_kvld[lane] = kind;
            }
            const bool v = (lane < 16u) && (kind != 0u);
            if (lane == 0u) s_any = simd_any(v) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_any == 0u) continue;

        ds41_store_k_tile_i8_or_f16(s_mem.loop.k, s_kptr, s_kvld, main_i8_ptr, main_sc_ptr, k_ld_row, k_ld_col);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT_s = op_qk.get_destination_cooperative_tensor<decltype(tQ_dev), decltype(tK), float>();
        #pragma unroll
        for (uint16_t i = 0u; i < cT_s.get_capacity(); ++i) {
            if (cT_s.is_valid_element(i)) cT_s[i] = 0.0f;
        }
        op_qk.run(tQ_dev, tK, cT_s);
        cT_s.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[4];
        float tm = -1.0e30f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t j = j_base + c;
            sc[c] = (s_kvld[j] != 0u) ? (s_mem.loop.s[sm_r][j] * a.scale) : -1.0e30f;
            tm = fmax(tm, sc[c]);
        }
        tm = fmax(tm, simd_shuffle_xor(tm, 1u));
        tm = fmax(tm, simd_shuffle_xor(tm, 2u));
        const float old_h = s_high[sm_r];
        const float new_h = fmax(old_h, tm);
        const float corr = (s_denom[sm_r] > 0.0f) ? exp(old_h - new_h) : 1.0f;
        float ps = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t j = j_base + c;
            const float pv = (s_kvld[j] != 0u) ? exp(sc[c] - new_h) : 0.0f;
            s_mem.loop.p[sm_r][j] = half(pv);
            ps += pv;
        }
        ps += simd_shuffle_xor(ps, 1u);
        ps += simd_shuffle_xor(ps, 2u);
        if (sm_g == 0u) {
            s_high[sm_r] = new_h;
            s_denom[sm_r] = s_denom[sm_r] * corr + ps;
            s_corr[sm_r] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < cap_o; ++i) {
            const float cr = s_corr[o_row[i]];
            cT_o0[i] *= cr; cT_o1[i] *= cr; cT_o2[i] *= cr; cT_o3[i] *= cr;
            cT_o4[i] *= cr; cT_o5[i] *= cr; cT_o6[i] *= cr; cT_o7[i] *= cr;
        }
        auto tV0 = tV.slice(0, 0); op_pv.run(tP, tV0, cT_o0);
        auto tV1 = tV.slice(64, 0); op_pv.run(tP, tV1, cT_o1);
        auto tV2 = tV.slice(128, 0); op_pv.run(tP, tV2, cT_o2);
        auto tV3 = tV.slice(192, 0); op_pv.run(tP, tV3, cT_o3);
        auto tV4 = tV.slice(256, 0); op_pv.run(tP, tV4, cT_o4);
        auto tV5 = tV.slice(320, 0); op_pv.run(tP, tV5, cT_o5);
        auto tV6 = tV.slice(384, 0); op_pv.run(tP, tV6, cT_o6);
        auto tV7 = tV.slice(448, 0); op_pv.run(tP, tV7, cT_o7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* sink_ptr = reinterpret_cast<device const float*>(a.sink_va);
    if (tid < a.n_heads) {
        const float sv = sink_ptr[tid];
        const float mh = fmax(s_high[tid], sv);
        const float td = ((s_denom[tid] > 0.0f) ? s_denom[tid] * exp(s_high[tid] - mh) : 0.0f) + exp(sv - mh);
        s_corr[tid] = (s_denom[tid] > 0.0f) ? (exp(s_high[tid] - mh) / td) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(m) * a.n_heads * 512ull;
    for (uint32_t sl = 0u; sl < 8u; ++sl) {
        if (sl == 0u) cT_o0.store(tOutF);
        else if (sl == 1u) cT_o1.store(tOutF);
        else if (sl == 2u) cT_o2.store(tOutF);
        else if (sl == 3u) cT_o3.store(tOutF);
        else if (sl == 4u) cT_o4.store(tOutF);
        else if (sl == 5u) cT_o5.store(tOutF);
        else if (sl == 6u) cT_o6.store(tOutF);
        else cT_o7.store(tOutF);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            const uint32_t mr = idx >> 6;
            const uint32_t dc = idx & 63u;
            if (mr < a.n_heads) {
                out_base[uint64_t(mr) * 512ull + sl * 64u + dc] = hix2_f2h_bits(s_mem.out_f[mr][dc] * s_corr[mr]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// ============================================================================
// DeepSeek-V4.1 Sparse MLA HI2-KV / HI4-KV / FP8 (E4M3FN + E5M2)
// Reuses kernels/metal/common/hix2_metal_rkv{,_gqa}.h (zero copy-paste).
// Mirrors kernels/hip/deepseek41/dsv41_rkv_mla.hip:
//   - Exact FP16 k_pe tail (last rope_dim dims, 16 B-aligned).
//   - Exact FP16 SWA window (Phase 1a) + S4 sink rows (Phase 1b) before FWHT-32.
//   - Double-buffered TG tiles in rotated FWHT-32 basis (Phase 2, <= 9.7 KiB TG).
// ============================================================================

namespace hix2_ds41_rkv {

using namespace hix2_metal;

constant constexpr uint32_t kTileKeys = 8u;
constant constexpr uint32_t kMaxSinkRows = 4u;
constant constexpr uint32_t kFp8HeadDim = 512u;
constant constexpr uint32_t kFp8RopeDim = 64u;
constant constexpr uint32_t kFp8CGrp = 14u;

static inline float exp_f32(float x) {
    return metal::exp2(x * 1.4426950408889634f);
}

static inline uint32_t k_pe_off(uint32_t kv_mode, uint32_t c_dim) {
    const uint32_t c_bytes = rkv_record_bytes(kv_mode, c_dim);
    return (c_bytes + 15u) & ~15u;
}

static inline bool valid_geom(uint32_t head_dim, uint32_t rope_dim, uint32_t kv_mode) {
    // Metal DSv4.1 RKV kernels and LDS tiles are sized for head_dim=512, rope_dim=64 (c_dim=448).
    if (head_dim != 512u || rope_dim != 64u) return false;
    const uint32_t bits = rkv_mode_bits(kv_mode);
    return (bits == 8u || bits == 6u || bits == 5u || bits == 4u);
}

template <uint32_t Bits>
static inline constexpr uint32_t mode_for_bits() {
    return (Bits == 8u) ? kRkvModeHi2_8b
         : (Bits == 6u) ? kRkvModeHi2_6b
         : (Bits == 5u) ? kRkvModeHi2_5b
                        : kRkvModeHi2_4b;
}

// Row stride in u32 for head_dim=512, rope_dim=64 (c_dim=448).
template <uint32_t Bits>
static inline constexpr uint32_t lds_row_u32() {
    return (Bits == 8u) ? 152u : (Bits == 6u) ? 124u : (Bits == 5u) ? 112u : 96u;
}

template <uint32_t Bits>
struct RkvLds {
    enum : uint32_t { kRowU32 = lds_row_u32<Bits>() };
    union {
        uint2 k_f16[kTileKeys][128];
        uint32_t k_rkv[2][kTileKeys][kRowU32];
    } u;
    uint8_t valid[2][kTileKeys];
    atomic_uint sink_cnt[kMaxSinkRows];
};

struct Fp8Lds {
    union {
        uint2 k_f16[kTileKeys][128];
        uint32_t k_fp8[2][kTileKeys][128];
    } u;
    float row_sc[2][kTileKeys];
    uint8_t valid[2][kTileKeys];
    atomic_uint sink_cnt[kMaxSinkRows];
};

static inline uint8_t f32_to_e5m2_rne(float x) {
    const uint16_t h = hix2_f2h_bits(x);
    const uint32_t sign = (h >> 8) & 0x80u;
    const uint32_t mag = h & 0x7FFFu;
    if (mag > 0x7C00u) return uint8_t(sign | 0x7Fu);
    if (mag == 0x7C00u) return uint8_t(sign | 0x7Bu);
    const uint32_t round_bit = 0x7Fu + ((mag >> 8) & 1u);
    uint32_t q = (mag + round_bit) >> 8;
    if (q > 0x7Bu) q = 0x7Bu;
    return uint8_t(sign | q);
}

static inline uint8_t f32_to_e4m3fn_rne(float x) {
    const uint32_t bits = as_type<uint32_t>(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const float ax = metal::abs(x);
    if (!(ax > 0.0f)) return uint8_t(sign);
    const float clamped = (ax > 448.0f) ? 448.0f : ax;
    const uint32_t cb = as_type<uint32_t>(clamped);
    const int32_t exp_unb = int32_t((cb >> 23) & 0xFFu) - 127;
    if (exp_unb < -6) {
        const uint32_t man = uint32_t(metal::rint(clamped * 512.0f));
        return uint8_t(sign | ((man > 8u) ? 8u : man));
    }
    const int32_t e = exp_unb + 7;
    const uint32_t frac23 = cb & 0x7FFFFFu;
    const uint32_t round_add = 0x07FFFFu + ((frac23 >> 20) & 1u);
    uint32_t q = (uint32_t(e) << 3) | (frac23 >> 20);
    if ((frac23 & 0x0FFFFFu) > (0x0FFFFFu - round_add)) {
        q += 1u;
    }
    if (q > 0x7Eu) q = 0x7Eu;
    return uint8_t(sign | q);
}

static inline uint2 e5m2x4_to_h2_pair(uint32_t w) {
    const uint32_t p0 = ((w & 0x000000FFu) << 8) | ((w & 0x0000FF00u) << 16);
    const uint32_t p1 = ((w & 0x00FF0000u) >> 8) | (w & 0xFF000000u);
    return uint2(p0, p1);
}

static inline uint2 e4m3x4_to_h2_pair_scaled(uint32_t w) {
    const uint2 p = e5m2x4_to_h2_pair(w);
    return uint2(
        (p.x & 0x80008000u) | ((p.x & 0x7F007F00u) >> 1),
        (p.y & 0x80008000u) | ((p.y & 0x7F007F00u) >> 1));
}

static inline void online_softmax_update(
    float score, thread float& high, thread float& denom, thread float* acc, thread float& p) {
    if (score > high) {
        const float corr = exp_f32(high - score);
        denom *= corr;
        for (int i = 0; i < 16; ++i) acc[i] *= corr;
        high = score;
        p = 1.0f;
    } else {
        p = exp_f32(score - high);
    }
    denom += p;
}

static inline void phase1b_attend_sinks(
    uint32_t sel_lo,
    uint32_t sel_hi,
    uint32_t sink_rows,
    uint32_t head_dim,
    device const int32_t* sel_ptr,
    device const uint16_t* sink_kv_ptr,
    threadgroup atomic_uint* s_sink_cnt,
    bool active,
    uint tid,
    uint32_t lane,
    float scale,
    thread const uint2* qp,
    thread float* acc,
    thread float& high,
    thread float& denom) {
    if (sel_lo >= sel_hi || sink_kv_ptr == nullptr || sel_ptr == nullptr) return;
    if (sink_rows <= kMaxSinkRows) {
        if (tid < kMaxSinkRows) {
            atomic_store_explicit(&s_sink_cnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t s_idx = sel_lo + tid; s_idx < sel_hi; s_idx += 256u) {
            const int32_t crow = sel_ptr[s_idx];
            if (crow >= 0 && uint32_t(crow) < sink_rows) {
                atomic_fetch_add_explicit(&s_sink_cnt[uint32_t(crow)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint32_t r = 0u; r < sink_rows; ++r) {
                const uint32_t cnt = atomic_load_explicit(&s_sink_cnt[r], memory_order_relaxed);
                if (cnt == 0u) continue;
                device const uint16_t* srow = sink_kv_ptr + uint64_t(r) * head_dim;
                float dot = 0.0f;
                uint2 kv_reg[4];
                for (int b = 0; b < 4; ++b) {
                    const uint32_t d = uint32_t(b) * 128u + lane * 4u;
                    kv_reg[b] = (d + 3u < head_dim) ? *reinterpret_cast<device const uint2*>(srow + d) : uint2(0u, 0u);
                    dot = hix2_dot2_u32(qp[b].x, kv_reg[b].x, dot);
                    dot = hix2_dot2_u32(qp[b].y, kv_reg[b].y, dot);
                }
                const float score = rkv_wave_sum_asc_f32(dot) * scale;
                for (uint32_t ci = 0u; ci < cnt; ++ci) {
                    float p = 0.0f;
                    online_softmax_update(score, high, denom, acc, p);
                    for (int b = 0; b < 4; ++b) {
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv_reg[b].x, k0, k1);
                        hix2_unpack_h2_word(kv_reg[b].y, k2, k3);
                        acc[b * 4 + 0] = metal::fma(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
        }
        return;
    }
    if (!active) return;
    for (uint32_t s_idx = sel_lo; s_idx < sel_hi; ++s_idx) {
        const int32_t crow = sel_ptr[s_idx];
        if (crow < 0 || uint32_t(crow) >= sink_rows) continue;
        device const uint16_t* srow = sink_kv_ptr + uint64_t(uint32_t(crow)) * head_dim;
        float dot = 0.0f;
        uint2 kv_reg[4];
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = uint32_t(b) * 128u + lane * 4u;
            kv_reg[b] = (d + 3u < head_dim) ? *reinterpret_cast<device const uint2*>(srow + d) : uint2(0u, 0u);
            dot = hix2_dot2_u32(qp[b].x, kv_reg[b].x, dot);
            dot = hix2_dot2_u32(qp[b].y, kv_reg[b].y, dot);
        }
        const float score = rkv_wave_sum_asc_f32(dot) * scale;
        float p = 0.0f;
        online_softmax_update(score, high, denom, acc, p);
        for (int b = 0; b < 4; ++b) {
            float k0, k1, k2, k3;
            hix2_unpack_h2_word(kv_reg[b].x, k0, k1);
            hix2_unpack_h2_word(kv_reg[b].y, k2, k3);
            acc[b * 4 + 0] = metal::fma(p, k0, acc[b * 4 + 0]);
            acc[b * 4 + 1] = metal::fma(p, k1, acc[b * 4 + 1]);
            acc[b * 4 + 2] = metal::fma(p, k2, acc[b * 4 + 2]);
            acc[b * 4 + 3] = metal::fma(p, k3, acc[b * 4 + 3]);
        }
    }
}

static inline void store_output_or_split(
    constant Hix2Ds41SparseMlaRkvArgs& a,
    uint32_t m, uint32_t sp, uint32_t split_k, uint32_t head, uint32_t lane,
    thread const float* acc, float high, float denom) {
    if (split_k > 1u) {
        const uint64_t lse_idx = (uint64_t(m) * split_k + sp) * a.n_heads + head;
        reinterpret_cast<device float2*>(a.partial_lse_va)[lse_idx] = (denom > 0.0f)
            ? float2(high, denom)
            : float2(-1.0e30f, 0.0f);
        if (denom > 0.0f) {
            device float* po_row = reinterpret_cast<device float*>(a.partial_o_va) +
                lse_idx * uint64_t(a.head_dim);
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = uint32_t(b) * 128u + lane * 4u;
                if (d + 3u < a.head_dim) {
                    *reinterpret_cast<device float4*>(po_row + d) = float4(
                        acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
                }
            }
        }
        return;
    }
    const float sink_val = reinterpret_cast<device const float*>(a.sink_va)[head];
    const float max_high = metal::max(high, sink_val);
    const float corr_w = (denom > 0.0f) ? exp_f32(high - max_high) : 0.0f;
    const float tot_denom = exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        if (d + 3u < a.head_dim) {
            *reinterpret_cast<device uint2*>(out_row + d) = uint2(
                rkv_gqa_pack_h2(acc[b * 4 + 0] * scale_out, acc[b * 4 + 1] * scale_out),
                rkv_gqa_pack_h2(acc[b * 4 + 2] * scale_out, acc[b * 4 + 3] * scale_out));
        }
    }
}

template <uint32_t Bits, bool FastCDim448>
static inline void sparse_mla_rkv_impl(
    constant Hix2Ds41SparseMlaRkvArgs& a,
    uint3 bg,
    uint tid,
    threadgroup RkvLds<Bits>& lds) {
    constexpr uint32_t kMode = mode_for_bits<Bits>();
    constexpr uint32_t kRowU32 = lds_row_u32<Bits>();
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t t = lane & 7u;
    const uint32_t head = bg.x * 8u + wave;
    const uint32_t m = bg.y;
    const uint32_t sp = bg.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;
    if (m >= a.m_tokens || sp >= split_k) return;
    if (!valid_geom(a.head_dim, a.rope_dim, kMode)) return;
    if constexpr (FastCDim448) {
        if ((a.head_dim - a.rope_dim) != 448u) return;
    }
    const bool active = (head < a.n_heads);

    const uint32_t c_dim = FastCDim448 ? 448u : (a.head_dim - a.rope_dim);
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t pe_off = k_pe_off(kMode, c_dim);
    const uint32_t min_rb = pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;
    const uint32_t row_u4 = row_bytes >> 4;
    const uint32_t fp16_u4 = a.head_dim >> 3;
    const bool fast_rkv_lds = (row_u4 <= (kRowU32 >> 2)) && ((a.main_kv_va & 15ull) == 0ull);

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    device const int32_t* sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.selected_va) + uint64_t(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;
    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    uint2 qp[4];
    float acc[16];
    device const uint16_t* q_ptr = active
        ? (reinterpret_cast<device const uint16_t*>(a.q_va) + (uint64_t(m) * a.n_heads + head) * a.head_dim)
        : nullptr;
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        qp[b] = (active && d + 3u < a.head_dim) ? *reinterpret_cast<device const uint2*>(q_ptr + d) : uint2(0u, 0u);
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    // Phase 1a: Exact FP16 sliding window.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
        device const uint16_t* rec_ptr = reinterpret_cast<device const uint16_t*>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kTileKeys) ? rem : kTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                device const uint16_t* k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + uint64_t(kpos - a.start_pos) * a.head_dim)
                    : (win_ptr + uint64_t(kpos % a.window_cap) * a.head_dim);
                for (uint32_t ui = lane; ui < 64u; ui += 32u) {
                    *reinterpret_cast<threadgroup uint4*>(&lds.u.k_f16[wave][ui * 2u]) =
                        (ui < fp16_u4) ? reinterpret_cast<device const uint4*>(k_row)[ui] : uint4(0u);
                }
                if (lane == 0u) lds.valid[0][wave] = 1u;
            } else if (lane == 0u) {
                lds.valid[0][wave] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (lds.valid[0][kt] == 0u) continue;
                    float dot = 0.0f;
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = lds.u.k_f16[kt][uint32_t(b) * 32u + lane];
                        dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                    }
                    const float score = rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p = 0.0f;
                    online_softmax_update(score, high, denom, acc, p);
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = lds.u.k_f16[kt][uint32_t(b) * 32u + lane];
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv.x, k0, k1);
                        hix2_unpack_h2_word(kv.y, k2, k3);
                        acc[b * 4 + 0] = metal::fma(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Phase 1b: Exact FP16 S4 sink rows hoisted before FWHT-32 basis change.
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    device const uint16_t* sink_kv_ptr = (a.sink_kv_va != 0ull && a.sink_rows > 0u)
        ? reinterpret_cast<device const uint16_t*>(a.sink_kv_va)
        : nullptr;
    phase1b_attend_sinks(
        sel_lo, sel_hi, a.sink_rows, a.head_dim, sel_ptr, sink_kv_ptr,
        lds.sink_cnt, active, tid, lane, a.scale, qp, acc, high, denom);

    // Phase 2: Double-buffered compressed HI2-KV / HI4-KV rows in rotated FWHT-32 basis.
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        if (active) {
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = uint32_t(b) * 4u + g_in_b;
                if (g < c_grp) {
                    float q0, q1, q2, q3;
                    hix2_unpack_h2_word(qp[b].x, q0, q1);
                    hix2_unpack_h2_word(qp[b].y, q2, q3);
                    rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                    qp[b] = uint2(rkv_gqa_pack_h2(q0, q1), rkv_gqa_pack_h2(q2, q3));
                    rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                }
            }
        }
        device const uint8_t* main_ptr = reinterpret_cast<device const uint8_t*>(a.main_kv_va);
        const uint32_t skip_sink = (sink_kv_ptr != nullptr) ? a.sink_rows : 0u;
        const uint32_t n_u32 = row_bytes >> 2;

        auto load_tile = [&](uint32_t buf, uint32_t s_idx) {
            if (s_idx >= sel_hi) {
                if (lane == 0u) lds.valid[buf][wave] = 0u;
                return;
            }
            const int32_t crow = sel_ptr[s_idx];
            if (crow < 0 || uint32_t(crow) < skip_sink) {
                if (lane == 0u) lds.valid[buf][wave] = 0u;
                return;
            }
            device const uint8_t* rec = main_ptr + uint64_t(uint32_t(crow)) * row_bytes;
            if (fast_rkv_lds) {
                for (uint32_t ui = lane; ui < row_u4; ui += 32u) {
                    *reinterpret_cast<threadgroup uint4*>(&lds.u.k_rkv[buf][wave][ui * 4u]) =
                        reinterpret_cast<device const uint4*>(rec)[ui];
                }
            } else {
                for (uint32_t wi = lane; wi < n_u32; wi += 32u) {
                    lds.u.k_rkv[buf][wave][wi] = reinterpret_cast<device const uint32_t*>(rec)[wi];
                }
            }
            if (lane == 0u) lds.valid[buf][wave] = 1u;
        };

        load_tile(0u, sel_lo + wave);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t cur_buf = 0u;
        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += kTileKeys) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (s_base + kTileKeys < sel_hi);
            if (has_next) {
                load_tile(nxt_buf, s_base + kTileKeys + wave);
            }
            if (active) {
                const uint32_t rem = sel_hi - s_base;
                const uint32_t n_kt = (rem < kTileKeys) ? rem : kTileKeys;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (lds.valid[cur_buf][kt] == 0u) continue;
                    threadgroup const uint8_t* rec = reinterpret_cast<threadgroup const uint8_t*>(&lds.u.k_rkv[cur_buf][kt][0]);
                    threadgroup const uint16_t* pe_ptr = reinterpret_cast<threadgroup const uint16_t*>(rec + pe_off);
                    uint2 kh2[4];
                    float dot = 0.0f;
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t g = uint32_t(b) * 4u + g_in_b;
                        if (g < c_grp) {
                            uint32_t kw = 0u;
                            float sc = 0.0f;
                            if constexpr (FastCDim448) {
                                rkv_decode_x4_i8_tg<Bits, 448u>(rec, g, t, kw, sc);
                            } else {
                                kw = *reinterpret_cast<threadgroup const uint32_t*>(rec + g * 32u + t * 4u);
                                sc = hix2_h_bits2f(reinterpret_cast<threadgroup const uint16_t*>(rec + c_dim)[g]);
                            }
                            kh2[b] = rkv_i8x4_to_h2_pair<Bits>(kw, sc);
                        } else {
                            const uint32_t pe_d = (g - c_grp) * 32u + t * 4u;
                            kh2[b] = (pe_d + 3u < a.rope_dim)
                                ? *reinterpret_cast<threadgroup const uint2*>(pe_ptr + pe_d)
                                : uint2(0u, 0u);
                        }
                        dot = hix2_dot2_u32(qp[b].x, kh2[b].x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kh2[b].y, dot);
                    }
                    const float score = rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p = 0.0f;
                    online_softmax_update(score, high, denom, acc, p);
                    for (int b = 0; b < 4; ++b) {
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kh2[b].x, k0, k1);
                        hix2_unpack_h2_word(kh2[b].y, k2, k3);
                        acc[b * 4 + 0] = metal::fma(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
            if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
            cur_buf = nxt_buf;
        }
        if (active) {
            for (int b = 0; b < 4; ++b) {
                const uint32_t g = uint32_t(b) * 4u + g_in_b;
                if (g < c_grp) {
                    rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                }
            }
        }
    }

    if (!active) return;
    store_output_or_split(a, m, sp, split_k, head, lane, acc, high, denom);
}

template <bool IsE4M3, bool IsRot>
static inline void fp8_quant_512_64_impl(
    constant Hix2Ds41KvQuantRkvArgs& a,
    uint3 bg,
    uint tid,
    threadgroup float* s_x,
    threadgroup float* s_max) {
    const uint32_t row = bg.x;
    if (row >= a.n_rows || tid >= 256u) return;
    if (a.head_dim != kFp8HeadDim || a.rope_dim != kFp8RopeDim) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t min_rb = IsE4M3 ? 528u : 512u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;
    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : kFp8HeadDim;

    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.src_f16_va) + uint64_t(row) * src_stride;
    device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.dst_rkv_va) + uint64_t(row) * row_bytes;

    const uint32_t d0 = tid * 2u;
    const uint16_t h0 = src[d0 + 0u];
    const uint16_t h1 = src[d0 + 1u];

    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < kMaxSinkRows) {
        device uint16_t* srow = reinterpret_cast<device uint16_t*>(a.sink_f16_va) +
            uint64_t(logical_row) * kFp8HeadDim;
        srow[d0 + 0u] = h0;
        srow[d0 + 1u] = h1;
    }

    float v0 = hix2_h_bits2f(h0);
    float v1 = hix2_h_bits2f(h1);

    if constexpr (IsRot) {
        s_x[d0 + 0u] = v0;
        s_x[d0 + 1u] = v1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t g0 = wave;
        if (g0 < kFp8CGrp) {
            s_x[g0 * 32u + lane] = rkv_fwht32_fwd(s_x[g0 * 32u + lane], lane, g0);
        }
        const uint32_t g1 = wave + 8u;
        if (g1 < kFp8CGrp) {
            s_x[g1 * 32u + lane] = rkv_fwht32_fwd(s_x[g1 * 32u + lane], lane, g1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v0 = s_x[d0 + 0u];
        v1 = s_x[d0 + 1u];
    }

    if constexpr (IsE4M3) {
        float am = metal::max(metal::abs(v0), metal::abs(v1));
        am = rkv_wave_max_f32(am);
        if (lane == 0u) s_max[wave] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float m = s_max[0];
            for (int w = 1; w < 8; ++w) m = metal::max(m, s_max[w]);
            const float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
            uint16_t sc_h = hix2_f2h_bits(sc);
            if (m > 0.0f && (sc_h & 0x7FFFu) == 0u) sc_h = 0x0001u;
            reinterpret_cast<device uint16_t*>(dst + 512u)[0] = sc_h;
            const float sc_f = hix2_h_bits2f(sc_h);
            s_max[0] = (m > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = s_max[0];
        dst[d0 + 0u] = f32_to_e4m3fn_rne(v0 * inv);
        dst[d0 + 1u] = f32_to_e4m3fn_rne(v1 * inv);
    } else {
        dst[d0 + 0u] = f32_to_e5m2_rne(v0);
        dst[d0 + 1u] = f32_to_e5m2_rne(v1);
    }
}

template <bool IsE4M3, bool IsRot>
static inline void fp8_mla_512_64_impl(
    constant Hix2Ds41SparseMlaRkvArgs& a,
    uint3 bg,
    uint tid,
    threadgroup Fp8Lds& lds) {
    constexpr uint32_t kMinRowBytes = IsE4M3 ? 528u : 512u;
    const uint32_t row_bytes = (a.row_bytes >= kMinRowBytes) ? a.row_bytes : kMinRowBytes;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g_in_b = lane >> 3;
    const uint32_t head = bg.x * 8u + wave;
    const uint32_t m = bg.y;
    const uint32_t sp = bg.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;
    if (m >= a.m_tokens || sp >= split_k) return;
    if (a.head_dim != kFp8HeadDim || a.rope_dim != kFp8RopeDim) return;
    const bool active = (head < a.n_heads);

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    device const int32_t* sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.selected_va) + uint64_t(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;
    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    uint2 qp[4];
    float acc[16];
    device const uint16_t* q_ptr = active
        ? (reinterpret_cast<device const uint16_t*>(a.q_va) + (uint64_t(m) * a.n_heads + head) * kFp8HeadDim)
        : nullptr;
    for (int b = 0; b < 4; ++b) {
        const uint32_t d = uint32_t(b) * 128u + lane * 4u;
        acc[b * 4 + 0] = 0.0f; acc[b * 4 + 1] = 0.0f;
        acc[b * 4 + 2] = 0.0f; acc[b * 4 + 3] = 0.0f;
        qp[b] = active ? *reinterpret_cast<device const uint2*>(q_ptr + d) : uint2(0u, 0u);
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    // Phase 1a: Exact FP16 sliding window.
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
        device const uint16_t* rec_ptr = reinterpret_cast<device const uint16_t*>(a.recent_kv_va);
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += kTileKeys) {
            const uint32_t rem = swa_hi - k_base;
            const uint32_t n_kt = (rem < kTileKeys) ? rem : kTileKeys;
            if (wave < n_kt) {
                const uint32_t kpos = swa_first + k_base + wave;
                device const uint16_t* k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                    ? (rec_ptr + uint64_t(kpos - a.start_pos) * kFp8HeadDim)
                    : (win_ptr + uint64_t(kpos % a.window_cap) * kFp8HeadDim);
                for (uint32_t ui = lane; ui < 64u; ui += 32u) {
                    *reinterpret_cast<threadgroup uint4*>(&lds.u.k_f16[wave][ui * 2u]) =
                        reinterpret_cast<device const uint4*>(k_row)[ui];
                }
                if (lane == 0u) lds.valid[0][wave] = 1u;
            } else if (lane == 0u) {
                lds.valid[0][wave] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (lds.valid[0][kt] == 0u) continue;
                    float dot = 0.0f;
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = lds.u.k_f16[kt][uint32_t(b) * 32u + lane];
                        dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                    }
                    const float score = rkv_wave_sum_asc_f32(dot) * a.scale;
                    float p = 0.0f;
                    online_softmax_update(score, high, denom, acc, p);
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = lds.u.k_f16[kt][uint32_t(b) * 32u + lane];
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kv.x, k0, k1);
                        hix2_unpack_h2_word(kv.y, k2, k3);
                        acc[b * 4 + 0] = metal::fma(p, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(p, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(p, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(p, k3, acc[b * 4 + 3]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Phase 1b: Exact FP16 S4 sink rows hoisted before FWHT-32 basis change.
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    device const uint16_t* sink_kv_ptr = (a.sink_kv_va != 0ull && a.sink_rows > 0u)
        ? reinterpret_cast<device const uint16_t*>(a.sink_kv_va)
        : nullptr;
    phase1b_attend_sinks(
        sel_lo, sel_hi, a.sink_rows, kFp8HeadDim, sel_ptr, sink_kv_ptr,
        lds.sink_cnt, active, tid, lane, a.scale, qp, acc, high, denom);

    // Phase 2: Double-buffered FP8 (512 B = 1x uint4/lane).
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        if constexpr (IsRot) {
            if (active) {
                for (int b = 0; b < 4; ++b) {
                    const uint32_t g = uint32_t(b) * 4u + g_in_b;
                    if (g < kFp8CGrp) {
                        float q0, q1, q2, q3;
                        hix2_unpack_h2_word(qp[b].x, q0, q1);
                        hix2_unpack_h2_word(qp[b].y, q2, q3);
                        rkv_fwht32_fwd_b4(q0, q1, q2, q3, g, lane);
                        qp[b] = uint2(rkv_gqa_pack_h2(q0, q1), rkv_gqa_pack_h2(q2, q3));
                        rkv_fwht32_fwd_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                    }
                }
            }
        }
        device const uint8_t* main_ptr = reinterpret_cast<device const uint8_t*>(a.main_kv_va);
        const uint32_t skip_sink = (sink_kv_ptr != nullptr) ? a.sink_rows : 0u;

        auto load_fp8 = [&](uint32_t buf, uint32_t s_idx) {
            if (s_idx >= sel_hi) {
                if (lane == 0u) lds.valid[buf][wave] = 0u;
                return;
            }
            const int32_t crow = sel_ptr[s_idx];
            if (crow < 0 || uint32_t(crow) < skip_sink) {
                if (lane == 0u) lds.valid[buf][wave] = 0u;
                return;
            }
            device const uint8_t* rec = main_ptr + uint64_t(uint32_t(crow)) * row_bytes;
            *reinterpret_cast<threadgroup uint4*>(&lds.u.k_fp8[buf][wave][lane * 4u]) =
                reinterpret_cast<device const uint4*>(rec)[lane];
            if (lane == 0u) {
                lds.valid[buf][wave] = 1u;
                if constexpr (IsE4M3) {
                    lds.row_sc[buf][wave] = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(rec + 512u)[0]) * 256.0f;
                }
            }
        };

        load_fp8(0u, sel_lo + wave);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t cur_buf = 0u;
        for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += kTileKeys) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (s_base + kTileKeys < sel_hi);
            if (has_next) load_fp8(nxt_buf, s_base + kTileKeys + wave);
            if (active) {
                const uint32_t rem = sel_hi - s_base;
                const uint32_t n_kt = (rem < kTileKeys) ? rem : kTileKeys;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (lds.valid[cur_buf][kt] == 0u) continue;
                    threadgroup const uint32_t* rec_u32 = &lds.u.k_fp8[cur_buf][kt][0];
                    const float row_sc = IsE4M3 ? lds.row_sc[cur_buf][kt] : 1.0f;
                    uint2 kh2[4];
                    float dot = 0.0f;
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t kw = rec_u32[uint32_t(b) * 32u + lane];
                        kh2[b] = IsE4M3 ? e4m3x4_to_h2_pair_scaled(kw) : e5m2x4_to_h2_pair(kw);
                        dot = hix2_dot2_u32(qp[b].x, kh2[b].x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kh2[b].y, dot);
                    }
                    const float score = rkv_wave_sum_asc_f32(dot) * (IsE4M3 ? (row_sc * a.scale) : a.scale);
                    float p = 0.0f;
                    online_softmax_update(score, high, denom, acc, p);
                    const float p_pv = IsE4M3 ? (p * row_sc) : p;
                    for (int b = 0; b < 4; ++b) {
                        float k0, k1, k2, k3;
                        hix2_unpack_h2_word(kh2[b].x, k0, k1);
                        hix2_unpack_h2_word(kh2[b].y, k2, k3);
                        acc[b * 4 + 0] = metal::fma(p_pv, k0, acc[b * 4 + 0]);
                        acc[b * 4 + 1] = metal::fma(p_pv, k1, acc[b * 4 + 1]);
                        acc[b * 4 + 2] = metal::fma(p_pv, k2, acc[b * 4 + 2]);
                        acc[b * 4 + 3] = metal::fma(p_pv, k3, acc[b * 4 + 3]);
                    }
                }
            }
            if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
            cur_buf = nxt_buf;
        }
        if constexpr (IsRot) {
            if (active) {
                for (int b = 0; b < 4; ++b) {
                    const uint32_t g = uint32_t(b) * 4u + g_in_b;
                    if (g < kFp8CGrp) {
                        rkv_fwht32_inv_b4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3], g, lane);
                    }
                }
            }
        }
    }

    if (!active) return;
    store_output_or_split(a, m, sp, split_k, head, lane, acc, high, denom);
}

} // namespace hix2_ds41_rkv

kernel void hix2_ds41_kv_quant_rkv(
    constant Hix2Ds41KvQuantRkvArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t row = bg.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = bg.y * 8u + wave;
    if (row >= a.n_rows || !hix2_ds41_rkv::valid_geom(a.head_dim, a.rope_dim, a.kv_mode)) return;
    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t pe_grp = a.rope_dim >> 5;
    if (g >= c_grp + pe_grp) return;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : a.head_dim;
    const uint32_t pe_off = hix2_ds41_rkv::k_pe_off(a.kv_mode, c_dim);
    const uint32_t min_rb = pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;

    const uint16_t x_bits = reinterpret_cast<device const uint16_t*>(a.src_f16_va)[
        uint64_t(row) * src_stride + g * 32u + lane];
    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < hix2_ds41_rkv::kMaxSinkRows) {
        reinterpret_cast<device uint16_t*>(a.sink_f16_va)[
            uint64_t(logical_row) * a.head_dim + g * 32u + lane] = x_bits;
    }

    device uint8_t* dst_rec = reinterpret_cast<device uint8_t*>(a.dst_rkv_va) + uint64_t(row) * row_bytes;
    if (g < c_grp) {
        const float y = hix2_metal::rkv_fwht32_fwd(hix2_h_bits2f(x_bits), lane, g);
        hix2_metal::rkv_encode_group32(y, lane, g, c_dim, a.kv_mode, dst_rec);
    } else {
        reinterpret_cast<device uint16_t*>(dst_rec + pe_off)[(g - c_grp) * 32u + lane] = x_bits;
    }
}

#define DEFINE_DS41_RKV_MLA(NAME, BITS, FAST448)                                              \
kernel void hix2_ds41_sparse_mla_rkv_##NAME(                                                  \
    constant Hix2Ds41SparseMlaRkvArgs& a [[buffer(0)]],                                       \
    uint3 bg [[threadgroup_position_in_grid]],                                                \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_ds41_rkv::RkvLds<BITS> lds;                                              \
    hix2_ds41_rkv::sparse_mla_rkv_impl<BITS, FAST448>(a, bg, tid, lds);                       \
}

DEFINE_DS41_RKV_MLA(8b, 8u, true)
DEFINE_DS41_RKV_MLA(8b_gen, 8u, false)
DEFINE_DS41_RKV_MLA(8b_pf_sdot4, 8u, true)
DEFINE_DS41_RKV_MLA(6b, 6u, true)
DEFINE_DS41_RKV_MLA(5b, 5u, true)
DEFINE_DS41_RKV_MLA(4b, 4u, true)
DEFINE_DS41_RKV_MLA(hi4, 4u, true)

#undef DEFINE_DS41_RKV_MLA

kernel void hix2_ds41_kv_quant_fp8_e4m3(
    constant Hix2Ds41KvQuantRkvArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_x[hix2_ds41_rkv::kFp8HeadDim];
    threadgroup float s_max[8];
    hix2_ds41_rkv::fp8_quant_512_64_impl<true, true>(a, bg, tid, s_x, s_max);
}

kernel void hix2_ds41_kv_quant_fp8_e5m2(
    constant Hix2Ds41KvQuantRkvArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_x[1];
    threadgroup float s_max[1];
    hix2_ds41_rkv::fp8_quant_512_64_impl<false, false>(a, bg, tid, s_x, s_max);
}

kernel void hix2_ds41_sparse_mla_rkv_fp8_e4m3(
    constant Hix2Ds41SparseMlaRkvArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup hix2_ds41_rkv::Fp8Lds lds;
    hix2_ds41_rkv::fp8_mla_512_64_impl<true, true>(a, bg, tid, lds);
}

kernel void hix2_ds41_sparse_mla_rkv_fp8_e5m2(
    constant Hix2Ds41SparseMlaRkvArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup hix2_ds41_rkv::Fp8Lds lds;
    hix2_ds41_rkv::fp8_mla_512_64_impl<false, false>(a, bg, tid, lds);
}
