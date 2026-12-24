// HIX2-KIR-METAL Phase 1: SIMDgroup-32 Zero-Sync Speculative Verify & Bank Rollback Kernels.
// Mirrors kernels/hip/common/hix2_kir_spec_verify.h & kir_spec_ops.hip bit-for-algorithm.

#include "hix2_metal_common.h"
#include "hix2_metal_reduce.h"
#include "common/hix2_spec_abi.h"

namespace hix2_metal {

constant constexpr uint32_t kSpecBlockThreads = 256u;
constant constexpr uint32_t kSpecNumWaves = 8u;
constant constexpr uint32_t kSpecMaxRejSiblings = 8u;
constant constexpr uint32_t kSpecMaxAllRej = HIX2_SPEC_MAX_BLOCK_M - 1u;
constant constexpr float kSpecNegInf = -1.0e30f;
constant constexpr float kSpecPosInf = 1.0e30f;

constant constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constant constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constant constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constant constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

static inline void spec_philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1,
    thread uint32_t& r0, thread uint32_t& r1, thread uint32_t& r2, thread uint32_t& r3) {
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = mulhi(kPhiloxM0, c0);
        const uint32_t lo0 = kPhiloxM0 * c0;
        const uint32_t hi1 = mulhi(kPhiloxM1, c2);
        const uint32_t lo1 = kPhiloxM1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    r0 = c0;
    r1 = c1;
    r2 = c2;
    r3 = c3;
}

static inline float spec_philox_u01(
    uint64_t seed, uint32_t row_idx, uint32_t draw_idx, uint32_t stream_tag) {
    uint32_t r0, r1, r2, r3;
    spec_philox4x32_10(
        row_idx,
        draw_idx,
        stream_tag,
        0u,
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32),
        r0, r1, r2, r3);
    return float(r0 >> 8) * (1.0f / 16777216.0f);
}

static inline uint32_t spec_float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = as_type<uint32_t>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline float spec_ordered_u32_to_float(uint32_t u) {
    const uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return as_type<float>(raw);
}

static inline float spec_sanitize_softcap(float v, float softcap) {
    if (isnan(v)) return kSpecNegInf;
    if (!(softcap > 0.0f)) return v;
    const float x = v / softcap;
    if (x > 10.0f) return softcap;
    if (x < -10.0f) return -softcap;
    if (fabs(x) < 1.0e-3f) return softcap * x;
    const float e2 = exp2(2.0f * x * HIX2_LOG2E);
    return softcap * ((e2 - 1.0f) / (e2 + 1.0f));
}

static inline float spec_load_logit_row(
    uint64_t row_va, uint32_t idx, bool is_f16, float softcap, uint32_t mask_token_id) {
    if (idx == mask_token_id) return kSpecNegInf;
    float v;
    if (is_f16) {
        v = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(row_va)[idx]);
    } else {
        v = reinterpret_cast<device const float*>(row_va)[idx];
    }
    return spec_sanitize_softcap(v, softcap);
}

static inline float spec_load_raw_logit_row(uint64_t row_va, uint32_t idx, bool is_f16) {
    float v = is_f16
        ? hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(row_va)[idx])
        : reinterpret_cast<device const float*>(row_va)[idx];
    return isnan(v) ? kSpecNegInf : v;
}

static inline uint32_t spec_pack_decision_flags(
    uint32_t status_bits, uint32_t last_node_idx, uint32_t active_k) {
    return (status_bits & 0xFFFFu) |
           ((last_node_idx & HIX2_SPEC_DEC_LAST_NODE_MASK) << HIX2_SPEC_DEC_LAST_NODE_SHIFT) |
           ((active_k & HIX2_SPEC_DEC_ACTIVE_K_MASK) << HIX2_SPEC_DEC_ACTIVE_K_SHIFT);
}

static inline uint32_t spec_compute_bank_idx(
    uint32_t base_bank, uint32_t num_banks, uint32_t n_accepted,
    uint32_t last_node_idx, bool bank_by_node) {
    const uint32_t delta = bank_by_node ? last_node_idx : n_accepted;
    const uint32_t raw = base_bank + delta;
    if (num_banks == 0u) return raw;
    if ((num_banks & (num_banks - 1u)) == 0u) return raw & (num_banks - 1u);
    return raw % num_banks;
}

static inline void spec_write_decision(
    uint64_t out_va, uint32_t n_accepted, uint32_t bonus_or_fix_tok,
    uint32_t commit_bank_idx, uint32_t flags) {
    if (out_va == 0ull) return;
    device uint4* dst = reinterpret_cast<device uint4*>(out_va);
    *dst = uint4(n_accepted, bonus_or_fix_tok, commit_bank_idx, flags);
}

static inline uint32_t spec_clz64(uint64_t x) {
    const uint32_t hi = static_cast<uint32_t>(x >> 32);
    if (hi != 0u) return clz(hi);
    return 32u + clz(static_cast<uint32_t>(x));
}

static inline uint32_t spec_tree_parent(uint64_t block_mask_va, uint32_t node) {
    if (node == 0u || node >= HIX2_SPEC_MAX_BLOCK_M) return 0xFFFFFFFFu;
    device const uint64_t* rows = reinterpret_cast<device const uint64_t*>(block_mask_va);
    const uint64_t mask = rows[node] & ((1ull << node) - 1ull);
    if (mask == 0ull) return 0xFFFFFFFFu;
    return 63u - spec_clz64(mask);
}

static inline uint32_t spec_tree_next_child(
    uint64_t block_mask_va, uint32_t parent, uint32_t start_c, uint32_t m_tokens) {
    for (uint32_t c = start_c; c < m_tokens; ++c) {
        if (spec_tree_parent(block_mask_va, c) == parent) return c;
    }
    return 0xFFFFFFFFu;
}

static inline uint32_t spec_mask_m_tokens(uint64_t block_mask_va, uint32_t active_k) {
    if (block_mask_va == 0ull) return active_k + 1u;
    device const uint32_t* meta = reinterpret_cast<device const uint32_t*>(block_mask_va + 512ull);
    const uint32_t m = meta[0];
    return (m > 0u && m <= HIX2_SPEC_MAX_BLOCK_M) ? m : (active_k + 1u);
}

static inline bool spec_mask_bank_by_node(uint64_t block_mask_va) {
    if (block_mask_va == 0ull) return false;
    device const uint32_t* meta = reinterpret_cast<device const uint32_t*>(block_mask_va + 512ull);
    return (meta[2] & HIX2_SPEC_MASK_FLAG_BANK_NODE) != 0u;
}

struct SpecMetalSmem {
    atomic_uint s_cnt[kSpecBlockThreads];
    float s_ps[kSpecBlockThreads];
    float s_wval[kSpecNumWaves];
    uint32_t s_widx[kSpecNumWaves];
    uint32_t s_sparse_id[HIX2_SPEC_MAX_SPARSE_CAND];
    float s_sparse_q[HIX2_SPEC_MAX_SPARSE_CAND];
    uint8_t s_sparse_orig[HIX2_SPEC_MAX_SPARSE_CAND];
    uint32_t s_rej_row[kSpecMaxAllRej];
    float s_rej_max[kSpecMaxAllRej];
    float s_rej_thr[kSpecMaxAllRej];
    uint32_t s_rej_tie[kSpecMaxAllRej];
    float s_rej_invz[kSpecMaxAllRej];
    float s_rej_res_invz[kSpecMaxAllRej];
    uint64_t s_rej_sp_keep[kSpecMaxAllRej];
    uint32_t s_rej_sp_id[kSpecMaxRejSiblings][HIX2_SPEC_MAX_SPARSE_CAND];
    float s_rej_sp_q[kSpecMaxRejSiblings][HIX2_SPEC_MAX_SPARSE_CAND];
    uint64_t s_q_keep;
    float s_q_max;
    float s_q_invz;
    uint32_t s_cur;
    uint32_t s_child;
    uint32_t s_n_acc;
    uint32_t s_win_tid;
    uint32_t s_out_tok;
    uint32_t s_accept;
    uint32_t s_prefix;
    uint32_t s_rem_k;
    uint32_t s_n_rej;
    float s_res_sum;
    float s_u_samp;
};

struct SpecDistParams {
    float g_max;
    float thr;
    uint32_t tie_lim;
    float inv_z;
    uint32_t argmax_i;
    bool valid;
};

static inline bool spec_in_dist(float v, uint32_t idx, float thr, uint32_t tie_lim) {
    return v > thr || (v == thr && idx < tie_lim);
}

static inline float spec_load_dist_logit(
    uint64_t row_va, uint64_t hot_ids_va, uint32_t idx,
    bool is_f16, float softcap, uint32_t mask_token_id) {
    if (mask_token_id != HIX2_SPEC_MASK_TOKEN_NONE) {
        const uint32_t gid = (hot_ids_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(hot_ids_va)[idx]
            : idx;
        if (gid == mask_token_id) return kSpecNegInf;
    }
    return spec_load_logit_row(row_va, idx, is_f16, softcap, HIX2_SPEC_MASK_TOKEN_NONE);
}

static inline SpecDistParams spec_build_dense_dist(
    uint64_t row_va, uint64_t hot_ids_va, uint32_t vocab_size, bool is_f16, float softcap, float inv_t,
    uint32_t top_k, float top_p, uint32_t mask_token_id, uint32_t tid,
    threadgroup SpecMetalSmem& sm) {
    SpecDistParams out{kSpecNegInf, kSpecNegInf, 0xFFFFFFFFu, 0.0f, 0u, false};
    if (vocab_size == 0u || row_va == 0ull) return out;

    float bv = kSpecNegInf;
    float mv = kSpecPosInf;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
        const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
        mv = fmin(mv, v);
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    kir_metal_block_argmax<kSpecBlockThreads>(bv, bi, tid, sm.s_wval, sm.s_widx);
    const float g_min = -kir_metal_block_max_f32<kSpecBlockThreads>(-mv, tid, sm.s_wval);
    const float g_max = bv;
    const uint32_t argmax_i = (bi == 0xFFFFFFFFu) ? 0u : bi;
    out.g_max = g_max;
    out.argmax_i = argmax_i;

    const float inv_t_log2e = inv_t * HIX2_LOG2E;
    float thr = g_min - 1.0f;
    uint32_t k_tie_lim = 0xFFFFFFFFu;
    if (top_k > 0u && top_k < vocab_size) {
        uint32_t prefix = 0u;
        uint32_t rem_k = top_k;
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
            const uint32_t mask = (pass == 0) ? 0u : (~0u << static_cast<uint32_t>((4 - pass) * 8));
            atomic_store_explicit(&sm.s_cnt[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
                const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
                const uint32_t key = spec_float_to_ordered_u32(v);
                if ((key & mask) == prefix) {
                    atomic_fetch_add_explicit(&sm.s_cnt[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = atomic_load_explicit(&sm.s_cnt[b], memory_order_relaxed);
                    if (acc + c >= rem_k) {
                        chosen = static_cast<uint32_t>(b);
                        rem_k -= acc;
                        break;
                    }
                    acc += c;
                }
                prefix |= (chosen << shift);
                sm.s_prefix = prefix;
                sm.s_rem_k = rem_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix = sm.s_prefix;
            rem_k = sm.s_rem_k;
        }
        thr = spec_ordered_u32_to_float(prefix);

        if (tid == 0u) atomic_store_explicit(&sm.s_cnt[0], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
            const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
            if (v > thr) atomic_fetch_add_explicit(&sm.s_cnt[0], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t n_above = atomic_load_explicit(&sm.s_cnt[0], memory_order_relaxed);
        if (n_above >= top_k) {
            k_tie_lim = 0u;
        } else {
            uint32_t iprefix = 0u;
            uint32_t irem = top_k - n_above;
            for (int pass = 0; pass < 4; ++pass) {
                const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
                const uint32_t mask = (pass == 0) ? 0u : (~0u << static_cast<uint32_t>((4 - pass) * 8));
                atomic_store_explicit(&sm.s_cnt[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
                    const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
                    if (v == thr && (i & mask) == iprefix) {
                        atomic_fetch_add_explicit(&sm.s_cnt[(i >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        const uint32_t c = atomic_load_explicit(&sm.s_cnt[b], memory_order_relaxed);
                        if (acc + c >= irem) {
                            chosen = b;
                            irem -= acc;
                            break;
                        }
                        acc += c;
                    }
                    iprefix |= (chosen << shift);
                    sm.s_prefix = iprefix;
                    sm.s_rem_k = irem;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                iprefix = sm.s_prefix;
                irem = sm.s_rem_k;
            }
            k_tie_lim = iprefix + 1u;
        }
    }

    float tot_k = 0.0f;
    for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
        const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
        if (spec_in_dist(v, i, thr, k_tie_lim)) tot_k += exp2((v - g_max) * inv_t_log2e);
    }
    tot_k = kir_metal_block_sum_f32<kSpecBlockThreads>(tot_k, tid, sm.s_wval);
    if (!(tot_k > 0.0f)) {
        out.thr = g_max;
        out.tie_lim = 0xFFFFFFFFu;
        out.inv_z = 0.0f;
        out.valid = false;
        return out;
    }

    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    float final_thr = thr;
    uint32_t final_tie = k_tie_lim;
    float final_tot = tot_k;
    if (has_top_p) {
        float lo = thr;
        float hi = g_max;
        const float target_sum = top_p * tot_k;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            float partial = 0.0f;
            for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
                const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
                if (spec_in_dist(v, i, thr, k_tie_lim) && v >= mid) partial += exp2((v - g_max) * inv_t_log2e);
            }
            const float psum = kir_metal_block_sum_f32<kSpecBlockThreads>(partial, tid, sm.s_wval);
            if (psum >= target_sum) lo = mid; else hi = mid;
        }
        final_thr = lo;
        final_tie = (final_thr > thr) ? 0xFFFFFFFFu : k_tie_lim;
        float ft = 0.0f;
        for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
            const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_token_id);
            if (spec_in_dist(v, i, thr, k_tie_lim) && v >= final_thr) ft += exp2((v - g_max) * inv_t_log2e);
        }
        final_tot = kir_metal_block_sum_f32<kSpecBlockThreads>(ft, tid, sm.s_wval);
    }

    if (!(final_tot > 0.0f)) {
        out.thr = g_max;
        out.tie_lim = 0xFFFFFFFFu;
        out.inv_z = 0.0f;
        out.valid = false;
        return out;
    }
    out.thr = final_thr;
    out.tie_lim = final_tie;
    out.inv_z = 1.0f / final_tot;
    out.valid = true;
    return out;
}

static inline float spec_eval_dense_prob(
    uint64_t row_va, uint32_t tok, uint32_t vocab_size, bool is_f16, float softcap,
    float inv_t, uint32_t mask_token_id, float g_max, float thr, uint32_t tie_lim, float inv_z) {
    if (tok >= vocab_size || !(inv_z > 0.0f)) return 0.0f;
    const float v = spec_load_logit_row(row_va, tok, is_f16, softcap, mask_token_id);
    if (!spec_in_dist(v, tok, thr, tie_lim)) return 0.0f;
    return exp2((v - g_max) * (inv_t * HIX2_LOG2E)) * inv_z;
}

static inline void spec_build_sparse_q_lds(
    uint64_t cand_ids_va, uint64_t scores_va, uint32_t cand_k, bool scores_f16,
    float softcap, float inv_t, uint32_t top_k, float top_p, uint32_t mask_token_id,
    uint32_t tid, threadgroup SpecMetalSmem& sm) {
    if (tid == 0u) {
        device const uint32_t* cids = reinterpret_cast<device const uint32_t*>(cand_ids_va);
        float mx = kSpecNegInf;
        for (uint32_t j = 0u; j < cand_k; ++j) {
            const uint32_t cid = cids[j];
            const float v = spec_load_logit_row(
                scores_va, j, scores_f16, softcap, (cid == mask_token_id) ? j : 0xFFFFFFFFu);
            sm.s_sparse_id[j] = cid;
            sm.s_sparse_q[j] = v;
            sm.s_sparse_orig[j] = static_cast<uint8_t>(j);
            if (v > mx) mx = v;
        }
        const float inv_t_log2e = inv_t * HIX2_LOG2E;
        float tot = 0.0f;
        for (uint32_t j = 0u; j < cand_k; ++j) {
            const float p = exp2((sm.s_sparse_q[j] - mx) * inv_t_log2e);
            sm.s_sparse_q[j] = p;
            tot += p;
        }
        const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        for (uint32_t j = 0u; j < cand_k; ++j) sm.s_sparse_q[j] *= inv;

        uint64_t keep_mask = (cand_k == 64u) ? ~0ull : ((1ull << cand_k) - 1ull);
        float post_inv = inv;
        const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
        if ((top_k > 0u && top_k < cand_k) || use_top_p) {
            for (uint32_t i = 1u; i < cand_k; ++i) {
                const float kp = sm.s_sparse_q[i];
                const uint32_t ki = sm.s_sparse_id[i];
                const uint8_t ko = sm.s_sparse_orig[i];
                int32_t j = static_cast<int32_t>(i) - 1;
                while (j >= 0 && (sm.s_sparse_q[j] < kp ||
                       (sm.s_sparse_q[j] == kp && sm.s_sparse_id[j] > ki))) {
                    sm.s_sparse_q[j + 1] = sm.s_sparse_q[j];
                    sm.s_sparse_id[j + 1] = sm.s_sparse_id[j];
                    sm.s_sparse_orig[j + 1] = sm.s_sparse_orig[j];
                    --j;
                }
                sm.s_sparse_q[j + 1] = kp;
                sm.s_sparse_id[j + 1] = ki;
                sm.s_sparse_orig[j + 1] = ko;
            }
            const uint32_t k_lim = (top_k > 0u && top_k < cand_k) ? top_k : cand_k;
            float tot_k = 0.0f;
            for (uint32_t i = 0u; i < k_lim; ++i) tot_k += sm.s_sparse_q[i];
            const float target = top_p * tot_k;
            uint32_t keep = 0u;
            float cum = 0.0f;
            while (keep < k_lim) {
                cum += sm.s_sparse_q[keep];
                ++keep;
                if (use_top_p && cum >= target) {
                    if (top_k == 0u || top_k >= cand_k) {
                        const float cut = sm.s_sparse_q[keep - 1u];
                        while (keep < k_lim && sm.s_sparse_q[keep] == cut) ++keep;
                    }
                    break;
                }
            }
            if (keep == 0u) keep = 1u;
            keep_mask = 0ull;
            for (uint32_t i = 0u; i < keep; ++i) keep_mask |= (1ull << sm.s_sparse_orig[i]);
            for (uint32_t i = keep; i < cand_k; ++i) sm.s_sparse_q[i] = 0.0f;
            float rsum = 0.0f;
            for (uint32_t i = 0u; i < keep; ++i) rsum += sm.s_sparse_q[i];
            if (rsum > 0.0f) {
                const float rinv = 1.0f / rsum;
                for (uint32_t i = 0u; i < keep; ++i) sm.s_sparse_q[i] *= rinv;
                post_inv = inv / rsum;
            } else {
                keep_mask = 0ull;
                post_inv = 0.0f;
            }
        }
        sm.s_q_max = mx;
        sm.s_q_invz = post_inv;
        sm.s_q_keep = keep_mask;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float spec_eval_sparse_q_lds(
    uint32_t tok, uint32_t cand_k, threadgroup const SpecMetalSmem& sm) {
    float qv = 0.0f;
    for (uint32_t j = 0u; j < cand_k; ++j) {
        if (sm.s_sparse_id[j] == tok) qv += sm.s_sparse_q[j];
    }
    return qv;
}

static inline float spec_eval_sparse_q_global(
    uint64_t cand_ids_va, uint64_t scores_va, uint32_t tok, uint32_t cand_k,
    bool scores_f16, float softcap, float inv_t, uint32_t mask_token_id,
    float mx, float inv_z, uint64_t keep_mask) {
    if (tok == mask_token_id || !(inv_z > 0.0f) || keep_mask == 0ull) return 0.0f;
    device const uint32_t* cids = reinterpret_cast<device const uint32_t*>(cand_ids_va);
    const float inv_t_log2e = inv_t * HIX2_LOG2E;
    float qv = 0.0f;
    for (uint32_t j = 0u; j < cand_k; ++j) {
        if (((keep_mask >> j) & 1ull) == 0ull) continue;
        if (cids[j] == tok) {
            const float v = spec_load_logit_row(scores_va, j, scores_f16, softcap, 0xFFFFFFFFu);
            qv += exp2((v - mx) * inv_t_log2e) * inv_z;
        }
    }
    return qv;
}

static inline float spec_eval_hot_q(
    uint64_t hot_ids_va, uint64_t q_row_va, uint32_t tok, uint32_t hot_k,
    bool q_is_f16, float softcap, float inv_t, uint32_t mask_token_id,
    float q_max, float q_thr, uint32_t q_tie, float q_invz) {
    if (tok == mask_token_id || !(q_invz > 0.0f)) return 0.0f;
    device const uint32_t* hids = reinterpret_cast<device const uint32_t*>(hot_ids_va);
    for (uint32_t j = 0u; j < hot_k; ++j) {
        if (hids[j] == tok) {
            return spec_eval_dense_prob(q_row_va, j, hot_k, q_is_f16, softcap, inv_t,
                                        0xFFFFFFFFu, q_max, q_thr, q_tie, q_invz);
        }
    }
    return 0.0f;
}

static inline float spec_apply_rej_history(
    float val, uint32_t i,
    uint64_t draft_logits_base_va, uint64_t draft_cand_base_va,
    uint32_t draft_vocab_size, bool q_is_f16, bool q_is_sparse_lds,
    bool q_is_sparse_rows, bool q_is_hot_ids,
    float softcap, float inv_t, uint32_t mask_token_id,
    threadgroup const SpecMetalSmem& sm) {
    const uint32_t n_rej = sm.s_n_rej;
    if (n_rej == 0u || !(val > 0.0f)) return val;
    for (uint32_t r = 0u; r < n_rej; ++r) {
        float rq = 0.0f;
        if (q_is_sparse_lds) {
            if (r < kSpecMaxRejSiblings) {
                for (uint32_t j = 0u; j < draft_vocab_size; ++j) {
                    if (sm.s_rej_sp_id[r][j] == i) rq += sm.s_rej_sp_q[r][j];
                }
            } else {
                const uint32_t rr = sm.s_rej_row[r];
                const uint64_t rs_va = draft_logits_base_va +
                    uint64_t(rr) * uint64_t(draft_vocab_size) * (q_is_f16 ? 2ull : 4ull);
                const uint64_t rc_va = q_is_sparse_rows
                    ? (draft_cand_base_va + uint64_t(rr) * uint64_t(draft_vocab_size) * 4ull)
                    : draft_cand_base_va;
                rq = spec_eval_sparse_q_global(
                    rc_va, rs_va, i, draft_vocab_size, q_is_f16, softcap, inv_t,
                    mask_token_id, sm.s_rej_max[r], sm.s_rej_invz[r], sm.s_rej_sp_keep[r]);
            }
        } else {
            const uint32_t r_row = sm.s_rej_row[r];
            const uint64_t rs_va = draft_logits_base_va +
                uint64_t(r_row) * uint64_t(draft_vocab_size) * (q_is_f16 ? 2ull : 4ull);
            rq = q_is_hot_ids
                ? spec_eval_hot_q(draft_cand_base_va, rs_va, i, draft_vocab_size, q_is_f16,
                                  softcap, inv_t, mask_token_id,
                                  sm.s_rej_max[r], sm.s_rej_thr[r], sm.s_rej_tie[r], sm.s_rej_invz[r])
                : spec_eval_dense_prob(rs_va, i, draft_vocab_size, q_is_f16, softcap, inv_t,
                                       mask_token_id, sm.s_rej_max[r], sm.s_rej_thr[r], sm.s_rej_tie[r], sm.s_rej_invz[r]);
        }
        val = fmax(0.0f, val - rq) * sm.s_rej_res_invz[r];
        if (!(val > 0.0f)) return 0.0f;
    }
    return val;
}

static inline float spec_apply_subtract_q(
    float val, uint32_t i,
    uint64_t q_row_va, uint64_t draft_cand_ids_va,
    uint64_t draft_logits_base_va, uint64_t draft_cand_base_va,
    uint32_t draft_vocab_size, bool q_is_f16, bool q_is_sparse_lds,
    bool q_is_sparse_rows, bool q_is_hot_ids,
    float softcap, float inv_t, uint32_t mask_token_id,
    float q_max, float q_thr, uint32_t q_tie, float q_invz,
    threadgroup const SpecMetalSmem& sm) {
    if (!(val > 0.0f)) return 0.0f;
    val = spec_apply_rej_history(
        val, i, draft_logits_base_va, draft_cand_base_va,
        draft_vocab_size, q_is_f16, q_is_sparse_lds, q_is_sparse_rows, q_is_hot_ids,
        softcap, inv_t, mask_token_id, sm);
    if (!(val > 0.0f)) return 0.0f;
    if (q_is_sparse_lds) {
        val = fmax(0.0f, val - spec_eval_sparse_q_lds(i, draft_vocab_size, sm));
    } else if (q_is_hot_ids) {
        val = fmax(0.0f, val - spec_eval_hot_q(
            draft_cand_ids_va, q_row_va, i, draft_vocab_size, q_is_f16,
            softcap, inv_t, mask_token_id, q_max, q_thr, q_tie, q_invz));
    } else if (q_row_va != 0ull) {
        val = fmax(0.0f, val - spec_eval_dense_prob(
            q_row_va, i, draft_vocab_size, q_is_f16, softcap, inv_t,
            mask_token_id, q_max, q_thr, q_tie, q_invz));
    }
    return val;
}

static inline uint32_t spec_sample_streaming(
    uint64_t p_row_va, uint64_t q_row_va, uint64_t draft_cand_ids_va,
    uint32_t vocab_size, uint32_t draft_vocab_size,
    bool t_is_f16, bool q_is_f16, bool q_is_sparse_lds, bool q_is_sparse_rows, bool q_is_hot_ids, bool subtract_q,
    float softcap, float inv_t, uint32_t mask_token_id,
    float p_max, float p_thr, uint32_t p_tie, float p_invz,
    float q_max, float q_thr, uint32_t q_tie, float q_invz,
    uint32_t fallback_tok, float rand_u01, uint32_t tid,
    threadgroup SpecMetalSmem& sm,
    uint64_t draft_logits_base_va, uint64_t draft_cand_base_va) {
    float local_sum = 0.0f;
    for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
        float val = spec_eval_dense_prob(
            p_row_va, i, vocab_size, t_is_f16, softcap, inv_t,
            0xFFFFFFFFu, p_max, p_thr, p_tie, p_invz);
        if (subtract_q) {
            val = spec_apply_subtract_q(
                val, i, q_row_va, draft_cand_ids_va, draft_logits_base_va, draft_cand_base_va,
                draft_vocab_size, q_is_f16, q_is_sparse_lds, q_is_sparse_rows, q_is_hot_ids,
                softcap, inv_t, mask_token_id, q_max, q_thr, q_tie, q_invz, sm);
        }
        local_sum += val;
    }

    sm.s_ps[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < kSpecBlockThreads; ++t) {
            acc += sm.s_ps[t];
            sm.s_ps[t] = acc;
        }
        sm.s_res_sum = acc;
        const float tgt = rand_u01 * acc;
        uint32_t wtid = kSpecBlockThreads - 1u;
        for (uint32_t t = 0u; t < kSpecBlockThreads; ++t) {
            const float prev = (t == 0u) ? 0.0f : sm.s_ps[t - 1u];
            if (sm.s_ps[t] >= tgt && sm.s_ps[t] > prev) {
                wtid = t;
                break;
            }
        }
        sm.s_win_tid = wtid;
        sm.s_out_tok = fallback_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(sm.s_res_sum > 0.0f)) return 0xFFFFFFFFu;
    if (tid == sm.s_win_tid) {
        const float tgt = rand_u01 * sm.s_res_sum;
        float cdf = (tid == 0u) ? 0.0f : sm.s_ps[tid - 1u];
        uint32_t picked = fallback_tok;
        for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
            float val = spec_eval_dense_prob(
                p_row_va, i, vocab_size, t_is_f16, softcap, inv_t,
                0xFFFFFFFFu, p_max, p_thr, p_tie, p_invz);
            if (subtract_q) {
                val = spec_apply_subtract_q(
                    val, i, q_row_va, draft_cand_ids_va, draft_logits_base_va, draft_cand_base_va,
                    draft_vocab_size, q_is_f16, q_is_sparse_lds, q_is_sparse_rows, q_is_hot_ids,
                    softcap, inv_t, mask_token_id, q_max, q_thr, q_tie, q_invz, sm);
            }
            if (val > 0.0f) {
                cdf += val;
                picked = i;
                if (cdf >= tgt) break;
            }
        }
        sm.s_out_tok = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm.s_out_tok;
}

static inline void spec_verify_greedy_impl(
    constant Hix2SpecVerifyDesc& args, uint32_t tid, threadgroup SpecMetalSmem& sm) {
    const uint32_t vocab = args.vocab_size;
    const uint32_t active_k = args.active_k;
    const bool t_is_f16 = (args.flags & HIX2_SPEC_FLAG_TARGET_IS_F16) != 0u;
    const bool tree_mode = (args.flags & HIX2_SPEC_FLAG_TREE_MASK) != 0u && args.block_mask_va != 0ull;
    const bool write_bank = (args.flags & HIX2_SPEC_FLAG_WRITE_BANK_IDX) != 0u;
    const bool bank_by_node = tree_mode && spec_mask_bank_by_node(args.block_mask_va);
    const uint32_t m_tokens = tree_mode ? spec_mask_m_tokens(args.block_mask_va, active_k) : (active_k + 1u);

    if (vocab == 0u || args.target_logits_va == 0ull || active_k >= HIX2_SPEC_MAX_BLOCK_M ||
        (active_k > 0u && args.draft_tokens_va == 0ull) || m_tokens == 0u || m_tokens > HIX2_SPEC_MAX_BLOCK_M) {
        if (tid == 0u) {
            spec_write_decision(
                args.out_decision_va, 0u, 0u,
                write_bank ? spec_compute_bank_idx(args.base_bank, args.num_banks, 0u, 0u, false) : 0u,
                spec_pack_decision_flags(HIX2_SPEC_DEC_INVALID_INPUT, 0u, active_k));
        }
        return;
    }

    const uint64_t row_bytes = uint64_t(vocab) * (t_is_f16 ? 2ull : 4ull);
    device const uint32_t* draft_toks = reinterpret_cast<device const uint32_t*>(args.draft_tokens_va);
    if (tid == 0u) {
        sm.s_cur = 0u;
        sm.s_n_acc = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t out_tok = 0u;
    uint32_t cur = 0u;
    uint32_t n_acc = 0u;
    for (;;) {
        const uint64_t row_va = args.target_logits_va + uint64_t(cur) * row_bytes;
        float bv = kSpecNegInf;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < vocab; i += kSpecBlockThreads) {
            const float v = spec_load_raw_logit_row(row_va, i, t_is_f16);
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        kir_metal_block_argmax<kSpecBlockThreads>(bv, bi, tid, sm.s_wval, sm.s_widx);
        const uint32_t pred = (bi == 0xFFFFFFFFu) ? 0u : bi;

        if (tid == 0u) {
            uint32_t matched_child = 0xFFFFFFFFu;
            if (n_acc < active_k) {
                if (tree_mode) {
                    uint32_t c = cur + 1u;
                    while (c < m_tokens) {
                        const uint32_t nc = spec_tree_next_child(args.block_mask_va, cur, c, m_tokens);
                        if (nc == 0xFFFFFFFFu) break;
                        if (draft_toks[nc - 1u] == pred) {
                            matched_child = nc;
                            break;
                        }
                        c = nc + 1u;
                    }
                } else if (cur + 1u < m_tokens && draft_toks[cur] == pred) {
                    matched_child = cur + 1u;
                }
            }
            if (matched_child != 0xFFFFFFFFu) {
                sm.s_cur = matched_child;
                sm.s_n_acc = n_acc + 1u;
                sm.s_accept = 1u;
            } else {
                sm.s_out_tok = pred;
                sm.s_accept = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.s_accept == 0u) {
            out_tok = sm.s_out_tok;
            break;
        }
        cur = sm.s_cur;
        n_acc = sm.s_n_acc;
    }

    if (tid == 0u) {
        uint32_t status = HIX2_SPEC_DEC_OK;
        if (tree_mode) status |= HIX2_SPEC_DEC_TREE_MODE;
        if (n_acc == active_k) status |= HIX2_SPEC_DEC_ALL_ACCEPTED;
        const uint32_t bank_idx = write_bank
            ? spec_compute_bank_idx(args.base_bank, args.num_banks, n_acc, cur, bank_by_node)
            : 0u;
        spec_write_decision(
            args.out_decision_va, n_acc, out_tok, bank_idx,
            spec_pack_decision_flags(status, cur, active_k));
    }
}

} // namespace hix2_metal

kernel void hix2_kir_spec_verify_greedy(
    constant Hix2SpecVerifyDesc& args [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup hix2_metal::SpecMetalSmem sm;
    hix2_metal::spec_verify_greedy_impl(args, lid.x, sm);
}

kernel void hix2_kir_spec_verify_stochastic(
    constant Hix2SpecVerifyDesc& args [[buffer(0)]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    using namespace hix2_metal;
    threadgroup SpecMetalSmem sm;
    const uint32_t tid = lid.x;

    if (args.temperature <= 0.0f || args.top_k == 1u) {
        spec_verify_greedy_impl(args, tid, sm);
        return;
    }

    const uint32_t vocab = args.vocab_size;
    const uint32_t active_k = args.active_k;
    const bool t_is_f16 = (args.flags & HIX2_SPEC_FLAG_TARGET_IS_F16) != 0u;
    const bool q_is_f16 = (args.flags & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u;
    const bool q_is_sparse = (args.flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
    const bool q_is_hot = !q_is_sparse && (args.flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
    const bool tree_mode = (args.flags & HIX2_SPEC_FLAG_TREE_MASK) != 0u && args.block_mask_va != 0ull;
    const bool write_bank = (args.flags & HIX2_SPEC_FLAG_WRITE_BANK_IDX) != 0u;
    const bool bank_by_node = tree_mode && spec_mask_bank_by_node(args.block_mask_va);
    const uint32_t mask_tok = (args.flags & HIX2_SPEC_FLAG_HAS_MASK_TOKEN) != 0u
        ? args.mask_token_id
        : HIX2_SPEC_MASK_TOKEN_NONE;
    const uint32_t draft_v = (args.draft_vocab_size != 0u) ? args.draft_vocab_size : vocab;
    const uint32_t m_tokens = tree_mode ? spec_mask_m_tokens(args.block_mask_va, active_k) : (active_k + 1u);

    const bool bad_sparse = q_is_sparse && (draft_v == 0u || draft_v > HIX2_SPEC_MAX_SPARSE_CAND || args.draft_cand_ids_va == 0ull);
    const bool bad_hot = q_is_hot && (draft_v == 0u || args.draft_cand_ids_va == 0ull);
    const bool bad_draft = (active_k > 0u) && (args.draft_tokens_va == 0ull || args.draft_logits_va == 0ull);
    if (vocab == 0u || args.target_logits_va == 0ull || active_k >= HIX2_SPEC_MAX_BLOCK_M ||
        m_tokens == 0u || m_tokens > HIX2_SPEC_MAX_BLOCK_M || bad_sparse || bad_hot || bad_draft) {
        if (tid == 0u) {
            spec_write_decision(
                args.out_decision_va, 0u, 0u,
                write_bank ? spec_compute_bank_idx(args.base_bank, args.num_banks, 0u, 0u, false) : 0u,
                spec_pack_decision_flags(HIX2_SPEC_DEC_INVALID_INPUT | HIX2_SPEC_DEC_STOCHASTIC, 0u, active_k));
        }
        return;
    }

    const float inv_t = 1.0f / args.temperature;
    const uint64_t t_row_bytes = uint64_t(vocab) * (t_is_f16 ? 2ull : 4ull);
    const uint64_t q_row_bytes = uint64_t(draft_v) * (q_is_f16 ? 2ull : 4ull);
    const bool q_hot_lds = q_is_hot && (draft_v <= HIX2_SPEC_MAX_SPARSE_CAND);
    const uint32_t stream_tag = tree_mode ? 0x54524545u : 0x4C494E45u;
    device const uint32_t* draft_toks = reinterpret_cast<device const uint32_t*>(args.draft_tokens_va);

    uint32_t cur = 0u;
    uint32_t n_acc = 0u;
    uint32_t out_tok = 0u;
    uint32_t fallback_flag = 0u;

    for (;;) {
        const uint64_t p_row_va = args.target_logits_va + uint64_t(cur) * t_row_bytes;
        const SpecDistParams pd = spec_build_dense_dist(
            p_row_va, 0ull, vocab, t_is_f16, args.softcap, inv_t,
            args.top_k, args.top_p, HIX2_SPEC_MASK_TOKEN_NONE, tid, sm);
        if (tid == 0u) sm.s_n_rej = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!pd.valid) {
            out_tok = pd.argmax_i;
            fallback_flag = HIX2_SPEC_DEC_FALLBACK_ARGMAX;
            break;
        }

        uint32_t child = 0xFFFFFFFFu;
        if (n_acc < active_k) {
            if (tid == 0u) {
                sm.s_child = tree_mode
                    ? spec_tree_next_child(args.block_mask_va, cur, cur + 1u, m_tokens)
                    : ((cur + 1u < m_tokens) ? (cur + 1u) : 0xFFFFFFFFu);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            child = sm.s_child;
        }

        if (child == 0xFFFFFFFFu) {
            if (tid == 0u) sm.s_u_samp = spec_philox_u01(args.seed, cur, 1u, stream_tag);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint32_t picked = spec_sample_streaming(
                p_row_va, 0ull, 0ull, vocab, draft_v, t_is_f16, q_is_f16,
                false, false, false, false, args.softcap, inv_t, mask_tok,
                pd.g_max, pd.thr, pd.tie_lim, pd.inv_z, 0.0f, 0.0f, 0xFFFFFFFFu, 0.0f,
                pd.argmax_i, sm.s_u_samp, tid, sm,
                args.draft_logits_va, args.draft_cand_ids_va);
            if (picked == 0xFFFFFFFFu) {
                out_tok = pd.argmax_i;
                fallback_flag = HIX2_SPEC_DEC_FALLBACK_ARGMAX;
            } else {
                out_tok = picked;
            }
            break;
        }

        bool accepted_any = false;
        while (child != 0xFFFFFFFFu) {
            const uint32_t d_row = child - 1u;
            const uint32_t dt = draft_toks[d_row];
            const uint64_t q_row_va = args.draft_logits_va + uint64_t(d_row) * q_row_bytes;
            const uint64_t q_cand_va = q_is_sparse
                ? (args.draft_cand_ids_va + uint64_t(d_row) * uint64_t(draft_v) * 4ull)
                : args.draft_cand_ids_va;

            SpecDistParams qd{kSpecNegInf, kSpecNegInf, 0xFFFFFFFFu, 0.0f, 0u, false};
            if (q_is_sparse || q_hot_lds) {
                spec_build_sparse_q_lds(
                    q_cand_va, q_row_va, draft_v, q_is_f16, args.softcap, inv_t,
                    args.top_k, args.top_p, mask_tok, tid, sm);
            } else {
                qd = spec_build_dense_dist(
                    q_row_va, q_is_hot ? q_cand_va : 0ull, draft_v, q_is_f16, args.softcap, inv_t,
                    args.top_k, args.top_p, mask_tok, tid, sm);
            }

            if (tid == 0u) {
                float pv = spec_eval_dense_prob(
                    p_row_va, dt, vocab, t_is_f16, args.softcap, inv_t,
                    HIX2_SPEC_MASK_TOKEN_NONE, pd.g_max, pd.thr, pd.tie_lim, pd.inv_z);
                if (tree_mode && pv > 0.0f) {
                    pv = spec_apply_rej_history(
                        pv, dt, args.draft_logits_va, args.draft_cand_ids_va,
                        draft_v, q_is_f16, (q_is_sparse || q_hot_lds), q_is_sparse,
                        (q_is_hot && !q_hot_lds), args.softcap, inv_t, mask_tok, sm);
                }
                const float qv = (q_is_sparse || q_hot_lds)
                    ? spec_eval_sparse_q_lds(dt, draft_v, sm)
                    : (q_is_hot
                        ? spec_eval_hot_q(args.draft_cand_ids_va, q_row_va, dt, draft_v,
                                          q_is_f16, args.softcap, inv_t, mask_tok,
                                          qd.g_max, qd.thr, qd.tie_lim, qd.inv_z)
                        : spec_eval_dense_prob(q_row_va, dt, draft_v, q_is_f16, args.softcap,
                                               inv_t, mask_tok, qd.g_max, qd.thr, qd.tie_lim, qd.inv_z));
                const float u_acc = spec_philox_u01(args.seed, tree_mode ? child : cur, 0u, stream_tag);
                sm.s_accept = (qv > 0.0f && u_acc * qv < pv) ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sm.s_accept != 0u) {
                cur = child;
                n_acc += 1u;
                accepted_any = true;
                break;
            }

            uint32_t next_child = 0xFFFFFFFFu;
            if (tree_mode) {
                if (tid == 0u) {
                    sm.s_child = spec_tree_next_child(args.block_mask_va, cur, child + 1u, m_tokens);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                next_child = sm.s_child;
            }

            if (next_child == 0xFFFFFFFFu) {
                if (tid == 0u) sm.s_u_samp = spec_philox_u01(args.seed, tree_mode ? child : cur, 1u, stream_tag);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t picked = spec_sample_streaming(
                    p_row_va, q_row_va, q_cand_va, vocab, draft_v, t_is_f16, q_is_f16,
                    (q_is_sparse || q_hot_lds), q_is_sparse, (q_is_hot && !q_hot_lds), true,
                    args.softcap, inv_t, mask_tok,
                    pd.g_max, pd.thr, pd.tie_lim, pd.inv_z, qd.g_max, qd.thr, qd.tie_lim, qd.inv_z,
                    pd.argmax_i, sm.s_u_samp, tid, sm,
                    args.draft_logits_va, args.draft_cand_ids_va);
                if (picked == 0xFFFFFFFFu) {
                    picked = spec_sample_streaming(
                        p_row_va, 0ull, 0ull, vocab, draft_v, t_is_f16, q_is_f16,
                        false, false, false, false, args.softcap, inv_t, mask_tok,
                        pd.g_max, pd.thr, pd.tie_lim, pd.inv_z, 0.0f, 0.0f, 0xFFFFFFFFu, 0.0f,
                        pd.argmax_i, sm.s_u_samp, tid, sm,
                        args.draft_logits_va, args.draft_cand_ids_va);
                }
                if (picked == 0xFFFFFFFFu) {
                    out_tok = pd.argmax_i;
                    fallback_flag = HIX2_SPEC_DEC_FALLBACK_ARGMAX;
                } else {
                    out_tok = picked;
                }
                accepted_any = false;
                break;
            }

            if (tid == 0u && sm.s_n_rej < kSpecMaxAllRej) {
                const uint32_t slot = sm.s_n_rej;
                sm.s_rej_row[slot] = d_row;
                if (q_is_sparse || q_hot_lds) {
                    sm.s_rej_max[slot] = sm.s_q_max;
                    sm.s_rej_thr[slot] = kSpecNegInf;
                    sm.s_rej_tie[slot] = 0xFFFFFFFFu;
                    sm.s_rej_invz[slot] = sm.s_q_invz;
                    sm.s_rej_sp_keep[slot] = sm.s_q_keep;
                    if (slot < kSpecMaxRejSiblings) {
                        for (uint32_t j = 0u; j < draft_v; ++j) {
                            sm.s_rej_sp_id[slot][j] = sm.s_sparse_id[j];
                            sm.s_rej_sp_q[slot][j] = sm.s_sparse_q[j];
                        }
                    }
                } else {
                    sm.s_rej_max[slot] = qd.g_max;
                    sm.s_rej_thr[slot] = qd.thr;
                    sm.s_rej_tie[slot] = qd.tie_lim;
                    sm.s_rej_invz[slot] = qd.inv_z;
                    sm.s_rej_sp_keep[slot] = 0ull;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Compute normalized residual mass before testing the next sibling.
            float local_sum = 0.0f;
            for (uint32_t i = tid; i < vocab; i += kSpecBlockThreads) {
                const float base_p = spec_eval_dense_prob(
                    p_row_va, i, vocab, t_is_f16, args.softcap, inv_t,
                    HIX2_SPEC_MASK_TOKEN_NONE, pd.g_max, pd.thr, pd.tie_lim, pd.inv_z);
                local_sum += spec_apply_subtract_q(
                    base_p, i, q_row_va, q_cand_va, args.draft_logits_va, args.draft_cand_ids_va,
                    draft_v, q_is_f16, (q_is_sparse || q_hot_lds), q_is_sparse,
                    (q_is_hot && !q_hot_lds), args.softcap, inv_t, mask_tok,
                    qd.g_max, qd.thr, qd.tie_lim, qd.inv_z, sm);
            }
            const float z = kir_metal_block_sum_f32<kSpecBlockThreads>(local_sum, tid, sm.s_wval);
            if (tid == 0u && sm.s_n_rej < kSpecMaxAllRej) {
                const uint32_t slot = sm.s_n_rej;
                const float rz = (z > 0.0f) ? (1.0f / z) : 0.0f;
                sm.s_rej_res_invz[slot] = isfinite(rz) ? rz : 0.0f;
                sm.s_n_rej = slot + 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            child = next_child;
        }

        if (!accepted_any) break;
    }

    if (tid == 0u) {
        uint32_t status = HIX2_SPEC_DEC_OK | HIX2_SPEC_DEC_STOCHASTIC | fallback_flag;
        if (tree_mode) status |= HIX2_SPEC_DEC_TREE_MODE;
        if (n_acc == active_k) status |= HIX2_SPEC_DEC_ALL_ACCEPTED;
        const uint32_t bank_idx = write_bank
            ? spec_compute_bank_idx(args.base_bank, args.num_banks, n_acc, cur, bank_by_node)
            : 0u;
        spec_write_decision(
            args.out_decision_va, n_acc, out_tok, bank_idx,
            spec_pack_decision_flags(status, cur, active_k));
    }
}

kernel void hix2_kir_spec_rollback_copy(
    constant Hix2SpecRollbackDesc& args [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    if (args.entries_va == 0ull || args.num_entries == 0u) return;
    uint32_t bank_idx = args.fallback_bank;
    if (args.decision_va != 0ull) {
        device const uint32_t* dec_bank = reinterpret_cast<device const uint32_t*>(args.decision_va + 8ull);
        bank_idx = *dec_bank;
    }
    if (args.num_banks > 0u) {
        bank_idx = ((args.num_banks & (args.num_banks - 1u)) == 0u)
            ? (bank_idx & (args.num_banks - 1u))
            : (bank_idx % args.num_banks);
    }

    device const Hix2SpecRollbackEntry* entries =
        reinterpret_cast<device const Hix2SpecRollbackEntry*>(args.entries_va);
    const uint64_t t_linear = uint64_t(gid.y) * 256ull + uint64_t(lid.x);
    const uint64_t stride = uint64_t(grid_dim.y) * 256ull;
    const bool is_commit = (args.mode == HIX2_SPEC_ROLLBACK_COMMIT);

    for (uint32_t ei = gid.x; ei < args.num_entries; ei += grid_dim.x) {
        if (args.active_mask != 0u && ei < 32u && ((args.active_mask >> ei) & 1u) == 0u) continue;
        const Hix2SpecRollbackEntry e = entries[ei];
        if (e.nbytes == 0ull || e.live_va == 0ull || e.bank_base_va == 0ull) continue;
        const uint64_t bank_va = e.bank_base_va + uint64_t(bank_idx) * e.bank_stride;
        const uint64_t src_va = is_commit ? e.live_va : bank_va;
        const uint64_t dst_va = is_commit ? bank_va : e.live_va;
        if (src_va == dst_va) continue;

        uint64_t pos = 0ull;
        if (((src_va | dst_va) & 15ull) == 0ull) {
            const uint64_t n16 = e.nbytes >> 4;
            device const uint4* s4 = reinterpret_cast<device const uint4*>(src_va);
            device uint4* d4 = reinterpret_cast<device uint4*>(dst_va);
            for (uint64_t i = t_linear; i < n16; i += stride) d4[i] = s4[i];
            pos = n16 << 4;
        }
        device const uint8_t* s1 = reinterpret_cast<device const uint8_t*>(src_va);
        device uint8_t* d1 = reinterpret_cast<device uint8_t*>(dst_va);
        for (uint64_t i = pos + t_linear; i < e.nbytes; i += stride) d1[i] = s1[i];
    }
}
