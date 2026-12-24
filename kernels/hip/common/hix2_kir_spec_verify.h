#pragma once
// HIX2-KIR Phase 1: Zero-Sync Wave32 Speculative Verification & Bank Rollback Primitives.
//
// Reuses hix2_arch_spec.h, hix2_kir_tiles.h, hix2_kir_reduce.h (DPP + v_permlanex16_b32),
// and hix2_kir_math.h. All global memory accesses strictly go through address_space(1)
// pointers or uniform raw buffer descriptors (zero flat_*, zero v_movrel, zero scratch).
// Uniform cross-phase state & runtime-indexed arrays live in __shared__ LDS to keep
// SGPR pressure well below 96 with 0v/0s spills across gfx1011 / gfx1030 / gfx1100.

#include "hix2_arch_spec.h"
#include "hix2_kir_tiles.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_math.h"
#include "common/hix2_spec_abi.h"

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "hix2_kir_spec_verify.h requires Wave32 targets");

inline constexpr uint32_t kSpecBlockThreads = 256u;
inline constexpr uint32_t kSpecNumWaves = kSpecBlockThreads / static_cast<uint32_t>(kWaveSize);
inline constexpr uint32_t kSpecMaxRejSiblings = 8u;
inline constexpr uint32_t kSpecMaxAllRej = HIX2_SPEC_MAX_BLOCK_M - 1u;
inline constexpr float kSpecNegInf = -1.0e30f;
inline constexpr float kSpecPosInf = 1.0e30f;

// Philox-4x32-10 constants (Salmon et al. 2011 / Random123 standard).
inline constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
inline constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
inline constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
inline constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

__device__ __forceinline__ uint32_t spec_mulhi_u32(uint32_t a, uint32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __umulhi(a, b);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
}

__device__ __forceinline__ void philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint32_t hi0 = spec_mulhi_u32(kPhiloxM0, c0);
        const uint32_t lo0 = kPhiloxM0 * c0;
        const uint32_t hi1 = spec_mulhi_u32(kPhiloxM1, c2);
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

// Exact 24-bit uniform float in [0.0f, 1.0f), bit-identical to CPU f64 oracle.
__device__ __forceinline__ float spec_philox_u01(
    uint64_t seed, uint32_t row_idx, uint32_t draw_idx, uint32_t stream_tag) {
    uint32_t r0, r1, r2, r3;
    philox4x32_10(
        row_idx,
        draw_idx,
        stream_tag,
        0u,
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(seed >> 32),
        r0, r1, r2, r3);
    return static_cast<float>(r0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint32_t spec_float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = f32_to_bits(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float spec_ordered_u32_to_float(uint32_t u) {
    const uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return bits_to_f32(raw);
}

__device__ __forceinline__ float spec_sanitize_softcap(float v, float softcap) {
    if (isnan(v)) return kSpecNegInf;
    if (!(softcap > 0.0f)) return v;
    const float x = v / softcap;
    if (x > 10.0f) return softcap;
    if (x < -10.0f) return -softcap;
    if (fabsf(x) < 1.0e-3f) return softcap * x;
    const float e2 = hw_exp2_f32(2.0f * x * kLog2e);
    return softcap * ((e2 - 1.0f) / (e2 + 1.0f));
}

__device__ __forceinline__ float spec_load_logit_row(
    uint64_t row_va,
    uint32_t idx,
    bool is_f16,
    float softcap,
    uint32_t mask_token_id) {
    if (idx == mask_token_id) return kSpecNegInf;
    float v;
    if (is_f16) {
        G_CPTR(uint16_t) p16 = reinterpret_cast<G_CPTR(uint16_t)>(row_va);
        v = f16_bits_to_f32(p16[idx]);
    } else {
        G_CPTR(float) p32 = reinterpret_cast<G_CPTR(float)>(row_va);
        v = p32[idx];
    }
    return spec_sanitize_softcap(v, softcap);
}

__device__ __forceinline__ float spec_load_raw_logit_row(
    uint64_t row_va,
    uint32_t idx,
    bool is_f16) {
    float v;
    if (is_f16) {
        G_CPTR(uint16_t) p16 = reinterpret_cast<G_CPTR(uint16_t)>(row_va);
        v = f16_bits_to_f32(p16[idx]);
    } else {
        G_CPTR(float) p32 = reinterpret_cast<G_CPTR(float)>(row_va);
        v = p32[idx];
    }
    return isnan(v) ? kSpecNegInf : v;
}

__device__ __forceinline__ uint32_t spec_pack_decision_flags(
    uint32_t status_bits, uint32_t last_node_idx, uint32_t active_k) {
    return (status_bits & 0xFFFFu) |
           ((last_node_idx & HIX2_SPEC_DEC_LAST_NODE_MASK) << HIX2_SPEC_DEC_LAST_NODE_SHIFT) |
           ((active_k & HIX2_SPEC_DEC_ACTIVE_K_MASK) << HIX2_SPEC_DEC_ACTIVE_K_SHIFT);
}

__device__ __forceinline__ uint32_t spec_compute_bank_idx(
    uint32_t base_bank,
    uint32_t num_banks,
    uint32_t n_accepted,
    uint32_t last_node_idx,
    bool bank_by_node) {
    const uint32_t delta = bank_by_node ? last_node_idx : n_accepted;
    const uint32_t raw = base_bank + delta;
    if (num_banks == 0u) return raw;
    if ((num_banks & (num_banks - 1u)) == 0u) return raw & (num_banks - 1u);
    return raw % num_banks;
}

__device__ __forceinline__ void spec_write_decision(
    uint64_t out_va,
    uint32_t n_accepted,
    uint32_t bonus_or_fix_tok,
    uint32_t commit_bank_idx,
    uint32_t flags) {
    if (out_va == 0ull) return;
    const auto rsrc = kir_uniform_srsrc(out_va, HIX2_SPEC_DECISION_BYTES);
    const kir_u32x4 vec = kir_u32x4{n_accepted, bonus_or_fix_tok, commit_bank_idx, flags};
    kir_raw_buffer_store_b128<KirCoherency::SYSTEM_COHERENT>(vec, rsrc, 0u, 0u);
}

__device__ __forceinline__ uint32_t spec_read_decision_bank(
    uint64_t decision_va,
    uint32_t fallback_bank,
    uint32_t num_banks) {
    uint32_t bank = fallback_bank;
    if (decision_va != 0ull) {
        const auto rsrc = kir_uniform_srsrc(decision_va, HIX2_SPEC_DECISION_BYTES);
        bank = kir_raw_buffer_load_b32<KirCoherency::SYSTEM_COHERENT>(rsrc, 8u, 0u);
    }
#if defined(HIX2_RDNA)
    bank = __builtin_amdgcn_readfirstlane(bank);
#endif
    if (num_banks > 0u) {
        bank = ((num_banks & (num_banks - 1u)) == 0u) ? (bank & (num_banks - 1u)) : (bank % num_banks);
    }
    return bank;
}

__device__ __forceinline__ uint32_t spec_clz64(uint64_t x) {
    const uint32_t hi = static_cast<uint32_t>(x >> 32);
    if (hi != 0u) return static_cast<uint32_t>(__builtin_clz(hi));
    return 32u + static_cast<uint32_t>(__builtin_clz(static_cast<uint32_t>(x)));
}

__device__ __forceinline__ uint32_t spec_tree_parent(uint64_t block_mask_va, uint32_t node) {
    if (node == 0u || node >= HIX2_SPEC_MAX_BLOCK_M) return 0xFFFFFFFFu;
    G_CPTR(uint64_t) rows = reinterpret_cast<G_CPTR(uint64_t)>(block_mask_va);
    const uint64_t mask = rows[node] & ((1ull << node) - 1ull);
    if (mask == 0ull) return 0xFFFFFFFFu;
    return 63u - spec_clz64(mask);
}

__device__ __forceinline__ uint32_t spec_tree_next_child(
    uint64_t block_mask_va,
    uint32_t parent,
    uint32_t start_c,
    uint32_t m_tokens) {
    for (uint32_t c = start_c; c < m_tokens; ++c) {
        if (spec_tree_parent(block_mask_va, c) == parent) return c;
    }
    return 0xFFFFFFFFu;
}

__device__ __forceinline__ uint32_t spec_mask_m_tokens(uint64_t block_mask_va, uint32_t active_k) {
    if (block_mask_va == 0ull) return active_k + 1u;
    G_CPTR(uint32_t) meta = reinterpret_cast<G_CPTR(uint32_t)>(block_mask_va + 512ull);
    const uint32_t m = meta[0];
    return (m > 0u && m <= HIX2_SPEC_MAX_BLOCK_M) ? m : (active_k + 1u);
}

__device__ __forceinline__ bool spec_mask_bank_by_node(uint64_t block_mask_va) {
    if (block_mask_va == 0ull) return false;
    G_CPTR(uint32_t) meta = reinterpret_cast<G_CPTR(uint32_t)>(block_mask_va + 512ull);
    return (meta[2] & HIX2_SPEC_MASK_FLAG_BANK_NODE) != 0u;
}

// Minimal 80-byte LDS footprint for greedy verify (max occupancy on RDNA1/2/3).
struct Hix2SpecGreedySmem {
    float s_wval[kSpecNumWaves];
    uint32_t s_widx[kSpecNumWaves];
    uint32_t s_cur;
    uint32_t s_n_acc;
    uint32_t s_out_tok;
    uint32_t s_accept;
};

struct Hix2SpecVerifySmem {
    Hix2SpecGreedySmem g;
    Hix2SpecVerifyDesc s_args;
    union {
        uint32_t u[kSpecBlockThreads];
        float f[kSpecBlockThreads];
    } s_bin;
    uint32_t s_sparse_id[HIX2_SPEC_MAX_SPARSE_CAND];
    float s_sparse_q[HIX2_SPEC_MAX_SPARSE_CAND];
    uint8_t s_sparse_orig[HIX2_SPEC_MAX_SPARSE_CAND];
    uint32_t s_rej_row[kSpecMaxAllRej];
    float s_rej_max[kSpecMaxAllRej];
    float s_rej_thr[kSpecMaxAllRej];
    uint32_t s_rej_tie[kSpecMaxAllRej];
    float s_rej_invz[kSpecMaxAllRej];
    float s_rej_res_invz[kSpecMaxAllRej];
    uint32_t s_rej_sp_keep_lo[kSpecMaxAllRej];
    uint32_t s_rej_sp_keep_hi[kSpecMaxAllRej];
    uint32_t s_rej_sp_id[kSpecMaxRejSiblings][HIX2_SPEC_MAX_SPARSE_CAND];
    float s_rej_sp_q[kSpecMaxRejSiblings][HIX2_SPEC_MAX_SPARSE_CAND];
    uint64_t s_p_row_va;
    uint64_t s_q_row_va;
    uint64_t s_q_cand_va;
    uint32_t s_q_keep_lo;
    uint32_t s_q_keep_hi;
    uint32_t s_child;
    uint32_t s_d_row;
    uint32_t s_dt;
    uint32_t s_win_tid;
    uint32_t s_prefix;
    uint32_t s_rem_k;
    uint32_t s_argmax;
    uint32_t s_fallback;
    uint32_t s_n_rej;
    uint32_t s_p_valid;
    uint32_t s_accept_any;
    uint32_t s_res_mode;
    uint32_t s_pass;
    uint32_t s_have_pv;
    uint32_t s_build_target;
    uint32_t s_phase;
    float s_inv_t_log2e;
    float s_pv;
    float s_p_max;
    float s_p_thr;
    uint32_t s_p_tie;
    float s_p_invz;
    float s_q_max;
    float s_q_thr;
    uint32_t s_q_tie;
    float s_q_invz;
    float s_res_sum;
    float s_u_samp;
};

// Phase-local LDS read helper; paired with the compiler memory barrier at the
// phase-loop header so Clang keeps AS3 inference (zero flat_*, low VGPRs) while
// preventing LLVM from hoisting all 28 descriptor fields into persistent SGPRs.
template <typename T>
__device__ __forceinline__ T spec_lds_read(const T& ref) {
    return ref;
}

__device__ __forceinline__ bool spec_args_tree_mode(const Hix2SpecVerifySmem& sm) {
    return (spec_lds_read(sm.s_args.flags) & HIX2_SPEC_FLAG_TREE_MASK) != 0u &&
           spec_lds_read(sm.s_args.block_mask_va) != 0ull;
}

__device__ __forceinline__ uint32_t spec_args_draft_v(const Hix2SpecVerifySmem& sm) {
    const uint32_t dv = spec_lds_read(sm.s_args.draft_vocab_size);
    return (dv != 0u) ? dv : spec_lds_read(sm.s_args.vocab_size);
}

__device__ __forceinline__ uint32_t spec_args_mask_tok(const Hix2SpecVerifySmem& sm) {
    return (spec_lds_read(sm.s_args.flags) & HIX2_SPEC_FLAG_HAS_MASK_TOKEN) != 0u
        ? spec_lds_read(sm.s_args.mask_token_id)
        : HIX2_SPEC_MASK_TOKEN_NONE;
}

__device__ __forceinline__ bool spec_in_dist(float v, uint32_t idx, float thr, uint32_t tie_lim) {
    return v > thr || (v == thr && idx < tie_lim);
}

__device__ __forceinline__ float spec_eval_dense_prob(
    uint64_t row_va,
    uint32_t tok,
    uint32_t vocab_size,
    bool is_f16,
    float softcap,
    float inv_t_log2e,
    uint32_t mask_token_id,
    float g_max,
    float thr,
    uint32_t tie_lim,
    float inv_z) {
    if (tok >= vocab_size || !(inv_z > 0.0f)) return 0.0f;
    const float v = spec_load_logit_row(row_va, tok, is_f16, softcap, mask_token_id);
    if (!spec_in_dist(v, tok, thr, tie_lim)) return 0.0f;
    return hw_exp2_f32((v - g_max) * inv_t_log2e) * inv_z;
}

__device__ __forceinline__ float spec_eval_sparse_q_lds(
    uint32_t tok, uint32_t cand_k, const Hix2SpecVerifySmem& sm) {
    float qv = 0.0f;
    for (uint32_t j = 0u; j < cand_k; ++j) {
        if (sm.s_sparse_id[j] == tok) qv += sm.s_sparse_q[j];
    }
    return qv;
}

__device__ __forceinline__ float spec_eval_sparse_q_global(
    uint64_t cand_ids_va,
    uint64_t scores_va,
    uint32_t tok,
    uint32_t cand_k,
    bool scores_f16,
    float softcap,
    float inv_t_log2e,
    uint32_t mask_token_id,
    float mx,
    float inv_z,
    uint32_t keep_lo,
    uint32_t keep_hi) {
    if (tok == mask_token_id || !(inv_z > 0.0f) || (keep_lo | keep_hi) == 0u) return 0.0f;
    G_CPTR(uint32_t) cids = reinterpret_cast<G_CPTR(uint32_t)>(cand_ids_va);
    float qv = 0.0f;
    for (uint32_t j = 0u; j < cand_k; ++j) {
        const uint32_t kw = (j < 32u) ? keep_lo : keep_hi;
        if (((kw >> (j & 31u)) & 1u) == 0u) continue;
        if (cids[j] == tok) {
            const float v = spec_load_logit_row(scores_va, j, scores_f16, softcap, HIX2_SPEC_MASK_TOKEN_NONE);
            qv += hw_exp2_f32((v - mx) * inv_t_log2e) * inv_z;
        }
    }
    return qv;
}

__device__ __forceinline__ float spec_eval_hot_q(
    uint64_t hot_ids_va,
    uint64_t q_row_va,
    uint32_t tok,
    uint32_t hot_k,
    bool q_is_f16,
    float softcap,
    float inv_t_log2e,
    uint32_t mask_token_id,
    float q_max,
    float q_thr,
    uint32_t q_tie,
    float q_invz) {
    if (tok == mask_token_id || !(q_invz > 0.0f)) return 0.0f;
    G_CPTR(uint32_t) hids = reinterpret_cast<G_CPTR(uint32_t)>(hot_ids_va);
    for (uint32_t j = 0u; j < hot_k; ++j) {
        if (hids[j] == tok) {
            return spec_eval_dense_prob(q_row_va, j, hot_k, q_is_f16, softcap, inv_t_log2e,
                                        HIX2_SPEC_MASK_TOKEN_NONE, q_max, q_thr, q_tie, q_invz);
        }
    }
    return 0.0f;
}

// Writes target (sm.s_build_target!=0) or dense draft params into LDS.
__device__ __forceinline__ float spec_load_dist_logit(
    uint64_t row_va,
    uint64_t hot_ids_va,
    uint32_t idx,
    bool is_f16,
    float softcap,
    uint32_t mask_tok) {
    if (mask_tok != HIX2_SPEC_MASK_TOKEN_NONE) {
        const uint32_t gid = (hot_ids_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint32_t)>(hot_ids_va)[idx]
            : idx;
        if (gid == mask_tok) return kSpecNegInf;
    }
    return spec_load_logit_row(row_va, idx, is_f16, softcap, HIX2_SPEC_MASK_TOKEN_NONE);
}

// Invoked from a single call site in spec_verify_stochastic_impl so LLVM does
// not duplicate the radix top-k / top-p binary search or spill SGPRs on gfx1011.
__device__ __forceinline__ void spec_build_dense_dist_lds(
    uint32_t tid,
    Hix2SpecVerifySmem& sm) {
    const bool is_target = (spec_lds_read(sm.s_build_target) != 0u);
    const uint64_t row_va = is_target ? spec_lds_read(sm.s_p_row_va) : spec_lds_read(sm.s_q_row_va);
    const uint32_t vocab_size = is_target ? spec_lds_read(sm.s_args.vocab_size) : spec_args_draft_v(sm);
    const uint32_t flags = spec_lds_read(sm.s_args.flags);
    const bool is_f16 = is_target
        ? ((flags & HIX2_SPEC_FLAG_TARGET_IS_F16) != 0u)
        : ((flags & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u);
    const bool q_is_hot = !is_target && (flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) == 0u &&
                          (flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
    const uint64_t hot_ids_va = q_is_hot ? spec_lds_read(sm.s_q_cand_va) : 0ull;
    const uint32_t mask_tok = is_target ? HIX2_SPEC_MASK_TOKEN_NONE : spec_args_mask_tok(sm);
    const float softcap = spec_lds_read(sm.s_args.softcap);
    const float inv_t_log2e = spec_lds_read(sm.s_inv_t_log2e);

    if (vocab_size == 0u || row_va == 0ull) {
        if (tid == 0u) {
            if (is_target) {
                sm.s_p_max = kSpecNegInf; sm.s_p_thr = kSpecNegInf; sm.s_p_tie = 0xFFFFFFFFu;
                sm.s_p_invz = 0.0f; sm.s_argmax = 0u; sm.s_p_valid = 0u;
            } else {
                sm.s_q_max = kSpecNegInf; sm.s_q_thr = kSpecNegInf; sm.s_q_tie = 0xFFFFFFFFu;
                sm.s_q_invz = 0.0f;
            }
        }
        __syncthreads();
        return;
    }

    float bv = kSpecNegInf;
    float mv = kSpecPosInf;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
        const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
        mv = fminf(mv, v);
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    block_argmax<kSpecBlockThreads>(bv, bi, tid, sm.g.s_wval, sm.g.s_widx);
    const float g_min = -block_max_f32<kSpecBlockThreads>(-mv, tid, sm.g.s_wval);
    const float g_max = bv;
    const uint32_t argmax_i = (bi == 0xFFFFFFFFu) ? 0u : bi;

    float thr = g_min - 1.0f;
    uint32_t k_tie_lim = 0xFFFFFFFFu;
    const uint32_t top_k = spec_lds_read(sm.s_args.top_k);
    if (top_k > 0u && top_k < vocab_size) {
        uint32_t prefix = 0u;
        uint32_t rem_k = top_k;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
            const uint32_t mask = (pass == 0) ? 0u : (~0u << static_cast<uint32_t>((4 - pass) * 8));
            sm.s_bin.u[tid] = 0u;
            __syncthreads();
            for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
                const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
                const uint32_t key = spec_float_to_ordered_u32(v);
                if ((key & mask) == prefix) {
                    atomicAdd(&sm.s_bin.u[(key >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = sm.s_bin.u[b];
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
            __syncthreads();
            prefix = sm.s_prefix;
            rem_k = sm.s_rem_k;
        }
        thr = spec_ordered_u32_to_float(prefix);

        // Break ties at the kth cutoff deterministically by ascending index so
        // top-k support contains strictly top_k tokens (matching spec.applyTopKTopP).
        if (tid == 0u) sm.s_bin.u[0] = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
            const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
            if (v > thr) atomicAdd(&sm.s_bin.u[0], 1u);
        }
        __syncthreads();
        const uint32_t n_above = sm.s_bin.u[0];
        if (n_above >= top_k) {
            k_tie_lim = 0u;
        } else {
            uint32_t iprefix = 0u;
            uint32_t irem = top_k - n_above;
            for (int pass = 0; pass < 4; ++pass) {
                const uint32_t shift = static_cast<uint32_t>((3 - pass) * 8);
                const uint32_t mask = (pass == 0) ? 0u : (~0u << static_cast<uint32_t>((4 - pass) * 8));
                sm.s_bin.u[tid] = 0u;
                __syncthreads();
                for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
                    const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
                    if (v == thr && (i & mask) == iprefix) {
                        atomicAdd(&sm.s_bin.u[(i >> shift) & 0xFFu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t acc = 0u;
                    uint32_t chosen = 0u;
                    for (uint32_t b = 0u; b < 256u; ++b) {
                        const uint32_t c = sm.s_bin.u[b];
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
                __syncthreads();
                iprefix = sm.s_prefix;
                irem = sm.s_rem_k;
            }
            k_tie_lim = iprefix + 1u;
        }
    }

    float tot_k = 0.0f;
    for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
        const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
        if (spec_in_dist(v, i, thr, k_tie_lim)) {
            tot_k += hw_exp2_f32((v - g_max) * inv_t_log2e);
        }
    }
    tot_k = block_sum_f32<kSpecBlockThreads>(tot_k, tid, sm.g.s_wval);

    float final_thr = thr;
    uint32_t final_tie = k_tie_lim;
    float final_tot = tot_k;
    const float top_p = spec_lds_read(sm.s_args.top_p);
    if (tot_k > 0.0f && top_p > 0.0f && top_p < 1.0f) {
        float lo = thr;
        float hi = g_max;
        const float target_sum = top_p * tot_k;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            float partial = 0.0f;
            for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
                const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
                if (spec_in_dist(v, i, thr, k_tie_lim) && v >= mid) {
                    partial += hw_exp2_f32((v - g_max) * inv_t_log2e);
                }
            }
            const float psum = block_sum_f32<kSpecBlockThreads>(partial, tid, sm.g.s_wval);
            if (psum >= target_sum) lo = mid; else hi = mid;
        }
        final_thr = lo;
        final_tie = (final_thr > thr) ? 0xFFFFFFFFu : k_tie_lim;
        float ft = 0.0f;
        for (uint32_t i = tid; i < vocab_size; i += kSpecBlockThreads) {
            const float v = spec_load_dist_logit(row_va, hot_ids_va, i, is_f16, softcap, mask_tok);
            if (spec_in_dist(v, i, thr, k_tie_lim) && v >= final_thr) {
                ft += hw_exp2_f32((v - g_max) * inv_t_log2e);
            }
        }
        final_tot = block_sum_f32<kSpecBlockThreads>(ft, tid, sm.g.s_wval);
    }

    if (tid == 0u) {
        const bool ok = (final_tot > 0.0f);
        if (is_target) {
            sm.s_p_max = g_max;
            sm.s_p_thr = ok ? final_thr : g_max;
            sm.s_p_tie = ok ? final_tie : 0xFFFFFFFFu;
            sm.s_p_invz = ok ? (1.0f / final_tot) : 0.0f;
            sm.s_argmax = argmax_i;
            sm.s_p_valid = ok ? 1u : 0u;
        } else {
            sm.s_q_max = g_max;
            sm.s_q_thr = ok ? final_thr : g_max;
            sm.s_q_tie = ok ? final_tie : 0xFFFFFFFFu;
            sm.s_q_invz = ok ? (1.0f / final_tot) : 0.0f;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void spec_build_sparse_q_lds(
    uint32_t tid,
    Hix2SpecVerifySmem& sm) {
    if (tid == 0u) {
        const uint32_t cand_k = spec_args_draft_v(sm);
        const bool scores_f16 = (spec_lds_read(sm.s_args.flags) & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u;
        const uint32_t mask_tok = spec_args_mask_tok(sm);
        const float softcap = spec_lds_read(sm.s_args.softcap);
        const float inv_t_log2e = spec_lds_read(sm.s_inv_t_log2e);
        G_CPTR(uint32_t) cids = reinterpret_cast<G_CPTR(uint32_t)>(spec_lds_read(sm.s_q_cand_va));
        const uint64_t scores_va = spec_lds_read(sm.s_q_row_va);

        float mx = kSpecNegInf;
        for (uint32_t j = 0u; j < cand_k; ++j) {
            const uint32_t cid = cids[j];
            const float v = spec_load_logit_row(
                scores_va, j, scores_f16, softcap,
                (cid == mask_tok) ? j : HIX2_SPEC_MASK_TOKEN_NONE);
            sm.s_sparse_id[j] = cid;
            sm.s_sparse_q[j] = v;
            sm.s_sparse_orig[j] = static_cast<uint8_t>(j);
            if (v > mx) mx = v;
        }
        float tot = 0.0f;
        for (uint32_t j = 0u; j < cand_k; ++j) {
            const float p = hw_exp2_f32((sm.s_sparse_q[j] - mx) * inv_t_log2e);
            sm.s_sparse_q[j] = p;
            tot += p;
        }
        const float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        for (uint32_t j = 0u; j < cand_k; ++j) sm.s_sparse_q[j] *= inv;

        uint32_t keep_lo = (cand_k >= 32u) ? ~0u : ((1u << cand_k) - 1u);
        uint32_t keep_hi = (cand_k == 64u) ? ~0u : ((cand_k > 32u) ? ((1u << (cand_k - 32u)) - 1u) : 0u);
        float post_inv = inv;
        const uint32_t top_k = spec_lds_read(sm.s_args.top_k);
        const float top_p = spec_lds_read(sm.s_args.top_p);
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
            keep_lo = 0u;
            keep_hi = 0u;
            for (uint32_t i = 0u; i < keep; ++i) {
                const uint32_t oi = sm.s_sparse_orig[i];
                if (oi < 32u) keep_lo |= (1u << oi); else keep_hi |= (1u << (oi - 32u));
            }
            for (uint32_t i = keep; i < cand_k; ++i) sm.s_sparse_q[i] = 0.0f;
            float rsum = 0.0f;
            for (uint32_t i = 0u; i < keep; ++i) rsum += sm.s_sparse_q[i];
            if (rsum > 0.0f) {
                const float rinv = 1.0f / rsum;
                for (uint32_t i = 0u; i < keep; ++i) sm.s_sparse_q[i] *= rinv;
                post_inv = inv / rsum;
            } else {
                keep_lo = 0u;
                keep_hi = 0u;
                post_inv = 0.0f;
            }
        }
        sm.s_q_max = mx;
        sm.s_q_thr = kSpecNegInf;
        sm.s_q_tie = 0xFFFFFFFFu;
        sm.s_q_invz = post_inv;
        sm.s_q_keep_lo = keep_lo;
        sm.s_q_keep_hi = keep_hi;
    }
    __syncthreads();
}

__device__ __forceinline__ float spec_apply_rej_history(
    const Hix2SpecVerifySmem& sm,
    uint32_t tok,
    float val) {
    const uint32_t n_rej = spec_lds_read(sm.s_n_rej);
    if (n_rej == 0u || !(val > 0.0f)) return val;
    const float inv_t_log2e = spec_lds_read(sm.s_inv_t_log2e);
    const float softcap = spec_lds_read(sm.s_args.softcap);
    const uint32_t flags = spec_lds_read(sm.s_args.flags);
    const bool q_is_f16 = (flags & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u;
    const bool q_is_sparse = (flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
    const bool q_is_hot = !q_is_sparse && (flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
    const uint32_t draft_v = spec_args_draft_v(sm);
    const bool q_sparse_lds = q_is_sparse || (q_is_hot && draft_v <= HIX2_SPEC_MAX_SPARSE_CAND);
    const uint32_t mask_tok = spec_args_mask_tok(sm);
    const uint64_t q_row_bytes = static_cast<uint64_t>(draft_v) * (q_is_f16 ? 2ull : 4ull);
    const uint64_t draft_logits_va = spec_lds_read(sm.s_args.draft_logits_va);
    const uint64_t draft_cand_ids_va = spec_lds_read(sm.s_args.draft_cand_ids_va);

    for (uint32_t r = 0u; r < n_rej; ++r) {
        float rq = 0.0f;
        if (q_sparse_lds) {
            if (r < kSpecMaxRejSiblings) {
                for (uint32_t j = 0u; j < draft_v; ++j) {
                    if (sm.s_rej_sp_id[r][j] == tok) rq += sm.s_rej_sp_q[r][j];
                }
            } else {
                const uint32_t rr = spec_lds_read(sm.s_rej_row[r]);
                const uint64_t rs_va = draft_logits_va + static_cast<uint64_t>(rr) * q_row_bytes;
                const uint64_t rc_va = q_is_sparse
                    ? (draft_cand_ids_va + static_cast<uint64_t>(rr) * static_cast<uint64_t>(draft_v) * 4ull)
                    : draft_cand_ids_va;
                rq = spec_eval_sparse_q_global(
                    rc_va, rs_va, tok, draft_v, q_is_f16, softcap, inv_t_log2e,
                    mask_tok, spec_lds_read(sm.s_rej_max[r]), spec_lds_read(sm.s_rej_invz[r]),
                    spec_lds_read(sm.s_rej_sp_keep_lo[r]), spec_lds_read(sm.s_rej_sp_keep_hi[r]));
            }
        } else {
            const uint64_t rs_va = draft_logits_va + static_cast<uint64_t>(spec_lds_read(sm.s_rej_row[r])) * q_row_bytes;
            rq = q_is_hot
                ? spec_eval_hot_q(draft_cand_ids_va, rs_va, tok, draft_v, q_is_f16,
                                  softcap, inv_t_log2e, mask_tok,
                                  spec_lds_read(sm.s_rej_max[r]), spec_lds_read(sm.s_rej_thr[r]),
                                  spec_lds_read(sm.s_rej_tie[r]), spec_lds_read(sm.s_rej_invz[r]))
                : spec_eval_dense_prob(rs_va, tok, draft_v, q_is_f16, softcap, inv_t_log2e,
                                       mask_tok, spec_lds_read(sm.s_rej_max[r]),
                                       spec_lds_read(sm.s_rej_thr[r]), spec_lds_read(sm.s_rej_tie[r]),
                                       spec_lds_read(sm.s_rej_invz[r]));
        }
        // Normalize residual distribution after each rejected sibling (SpecInfer exactness).
        val = fmaxf(0.0f, val - rq) * spec_lds_read(sm.s_rej_res_invz[r]);
        if (!(val > 0.0f)) return 0.0f;
    }
    return val;
}

__device__ __forceinline__ float spec_eval_residual_elem(
    const Hix2SpecVerifySmem& sm,
    uint32_t tok,
    bool apply_rej,
    bool subtract_q) {
    const float inv_t_log2e = spec_lds_read(sm.s_inv_t_log2e);
    const float softcap = spec_lds_read(sm.s_args.softcap);
    const uint32_t flags = spec_lds_read(sm.s_args.flags);
    const bool t_is_f16 = (flags & HIX2_SPEC_FLAG_TARGET_IS_F16) != 0u;
    float val = spec_eval_dense_prob(
        spec_lds_read(sm.s_p_row_va), tok, spec_lds_read(sm.s_args.vocab_size), t_is_f16,
        softcap, inv_t_log2e, HIX2_SPEC_MASK_TOKEN_NONE,
        spec_lds_read(sm.s_p_max), spec_lds_read(sm.s_p_thr),
        spec_lds_read(sm.s_p_tie), spec_lds_read(sm.s_p_invz));
    if (apply_rej && val > 0.0f) {
        val = spec_apply_rej_history(sm, tok, val);
    }
    if (!subtract_q || !(val > 0.0f)) return val;

    const bool q_is_f16 = (flags & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u;
    const bool q_is_sparse = (flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
    const bool q_is_hot = !q_is_sparse && (flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
    const uint32_t draft_v = spec_args_draft_v(sm);
    const bool q_sparse_lds = q_is_sparse || (q_is_hot && draft_v <= HIX2_SPEC_MAX_SPARSE_CAND);
    const uint32_t mask_tok = spec_args_mask_tok(sm);
    const uint64_t q_row_va = spec_lds_read(sm.s_q_row_va);
    if (q_sparse_lds) {
        val = fmaxf(0.0f, val - spec_eval_sparse_q_lds(tok, draft_v, sm));
    } else if (q_is_hot) {
        val = fmaxf(0.0f, val - spec_eval_hot_q(
            spec_lds_read(sm.s_q_cand_va), q_row_va, tok, draft_v, q_is_f16,
            softcap, inv_t_log2e, mask_tok,
            spec_lds_read(sm.s_q_max), spec_lds_read(sm.s_q_thr),
            spec_lds_read(sm.s_q_tie), spec_lds_read(sm.s_q_invz)));
    } else if (q_row_va != 0ull) {
        val = fmaxf(0.0f, val - spec_eval_dense_prob(
            q_row_va, tok, draft_v, q_is_f16, softcap, inv_t_log2e,
            mask_tok, spec_lds_read(sm.s_q_max), spec_lds_read(sm.s_q_thr),
            spec_lds_read(sm.s_q_tie), spec_lds_read(sm.s_q_invz)));
    }
    return val;
}

__device__ __forceinline__ void spec_verify_greedy_impl(
    const Hix2SpecVerifyDesc& args,
    uint32_t tid,
    Hix2SpecGreedySmem& gsm) {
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

    const uint64_t row_bytes = static_cast<uint64_t>(vocab) * (t_is_f16 ? 2ull : 4ull);
    G_CPTR(uint32_t) draft_toks = reinterpret_cast<G_CPTR(uint32_t)>(args.draft_tokens_va);
    if (tid == 0u) {
        gsm.s_cur = 0u;
        gsm.s_n_acc = 0u;
    }
    __syncthreads();

    uint32_t cur = 0u;
    uint32_t n_acc = 0u;
    for (;;) {
        const uint64_t row_va = args.target_logits_va + static_cast<uint64_t>(cur) * row_bytes;
        float bv = kSpecNegInf;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = tid; i < vocab; i += kSpecBlockThreads) {
            const float v = spec_load_raw_logit_row(row_va, i, t_is_f16);
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        block_argmax<kSpecBlockThreads>(bv, bi, tid, gsm.s_wval, gsm.s_widx);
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
                gsm.s_cur = matched_child;
                gsm.s_n_acc = n_acc + 1u;
                gsm.s_accept = 1u;
            } else {
                gsm.s_out_tok = pred;
                gsm.s_accept = 0u;
            }
        }
        __syncthreads();
        if (gsm.s_accept == 0u) break;
        cur = gsm.s_cur;
        n_acc = gsm.s_n_acc;
    }

    if (tid == 0u) {
        uint32_t status = HIX2_SPEC_DEC_OK;
        if (tree_mode) status |= HIX2_SPEC_DEC_TREE_MODE;
        if (n_acc == active_k) status |= HIX2_SPEC_DEC_ALL_ACCEPTED;
        const uint32_t bank_idx = write_bank
            ? spec_compute_bank_idx(args.base_bank, args.num_banks, n_acc, cur, bank_by_node)
            : 0u;
        spec_write_decision(
            args.out_decision_va, n_acc, gsm.s_out_tok, bank_idx,
            spec_pack_decision_flags(status, cur, active_k));
    }
}

__device__ __forceinline__ void spec_verify_stochastic_impl(
    const Hix2SpecVerifyDesc& args,
    uint32_t tid,
    Hix2SpecVerifySmem& sm) {
    if (args.temperature <= 0.0f || args.top_k == 1u) {
        spec_verify_greedy_impl(args, tid, sm.g);
        return;
    }

    if (tid == 0u) {
        sm.s_args = args;
        const uint32_t vocab = args.vocab_size;
        const uint32_t active_k = args.active_k;
        const uint32_t draft_v = (args.draft_vocab_size != 0u) ? args.draft_vocab_size : vocab;
        const bool q_is_sparse = (args.flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
        const bool q_is_hot = !q_is_sparse && (args.flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
        const bool tree_mode = (args.flags & HIX2_SPEC_FLAG_TREE_MASK) != 0u && args.block_mask_va != 0ull;
        const uint32_t m_tokens = tree_mode ? spec_mask_m_tokens(args.block_mask_va, active_k) : (active_k + 1u);
        const bool bad_sparse = q_is_sparse && (draft_v == 0u || draft_v > HIX2_SPEC_MAX_SPARSE_CAND || args.draft_cand_ids_va == 0ull);
        const bool bad_hot = q_is_hot && (draft_v == 0u || args.draft_cand_ids_va == 0ull);
        const bool bad_draft = (active_k > 0u) && (args.draft_tokens_va == 0ull || args.draft_logits_va == 0ull);
        const bool invalid = (vocab == 0u || args.target_logits_va == 0ull ||
            active_k >= HIX2_SPEC_MAX_BLOCK_M || m_tokens == 0u || m_tokens > HIX2_SPEC_MAX_BLOCK_M ||
            bad_sparse || bad_hot || bad_draft);
        sm.g.s_cur = 0u;
        sm.g.s_n_acc = 0u;
        sm.s_fallback = 0u;
        sm.s_res_mode = 0u;
        sm.s_pass = 0u;
        sm.s_have_pv = 0u;
        sm.s_pv = 0.0f;
        sm.s_phase = 0u;
        sm.s_build_target = 1u;
        sm.s_inv_t_log2e = (1.0f / args.temperature) * kLog2e;
        sm.g.s_accept = invalid ? 0xFFFFFFFFu : 0u;
    }
    __syncthreads();

    if (spec_lds_read(sm.g.s_accept) == 0xFFFFFFFFu) {
        if (tid == 0u) {
            const uint32_t flags = spec_lds_read(sm.s_args.flags);
            const uint32_t active_k = spec_lds_read(sm.s_args.active_k);
            const bool write_bank = (flags & HIX2_SPEC_FLAG_WRITE_BANK_IDX) != 0u;
            spec_write_decision(
                spec_lds_read(sm.s_args.out_decision_va), 0u, 0u,
                write_bank ? spec_compute_bank_idx(spec_lds_read(sm.s_args.base_bank),
                                                   spec_lds_read(sm.s_args.num_banks), 0u, 0u, false) : 0u,
                spec_pack_decision_flags(HIX2_SPEC_DEC_INVALID_INPUT | HIX2_SPEC_DEC_STOCHASTIC, 0u, active_k));
        }
        return;
    }

    // Flat uniform state machine reading descriptor/state from LDS via spec_lds_read
    // so zero kernarg/cross-phase SGPRs persist across iterations:
    //   0 = build dense dist, 1 = prepare child q, 2 = verify child q,
    //   3 = unified residual engine (s_res_mode: 0=sample p, 1=sample p_r-q,
    //       2=normalize rejected sibling Z, 3=single-tok pv=p_r(dt); s_pass: 0=scan, 1=pick),
    //   4 = done.
    while (spec_lds_read(sm.s_phase) != 4u) {
        asm volatile("" ::: "memory");
        const uint32_t phase = spec_lds_read(sm.s_phase);
        if (phase == 0u) {
            if (spec_lds_read(sm.s_build_target) != 0u && tid == 0u) {
                const bool t_is_f16 = (spec_lds_read(sm.s_args.flags) & HIX2_SPEC_FLAG_TARGET_IS_F16) != 0u;
                sm.s_p_row_va = spec_lds_read(sm.s_args.target_logits_va) +
                    static_cast<uint64_t>(sm.g.s_cur) * static_cast<uint64_t>(spec_lds_read(sm.s_args.vocab_size)) *
                    (t_is_f16 ? 2ull : 4ull);
                sm.s_n_rej = 0u;
                sm.s_accept_any = 0u;
            }
            __syncthreads();

            spec_build_dense_dist_lds(tid, sm);

            if (spec_lds_read(sm.s_build_target) != 0u) {
                if (spec_lds_read(sm.s_p_valid) == 0u) {
                    if (tid == 0u) {
                        sm.g.s_out_tok = sm.s_argmax;
                        sm.s_fallback = HIX2_SPEC_DEC_FALLBACK_ARGMAX;
                        sm.s_phase = 4u;
                    }
                    __syncthreads();
                } else {
                    if (tid == 0u) {
                        const bool tree_mode = spec_args_tree_mode(sm);
                        const uint32_t active_k = spec_lds_read(sm.s_args.active_k);
                        const uint64_t bmask_va = spec_lds_read(sm.s_args.block_mask_va);
                        const uint32_t m_tokens = tree_mode ? spec_mask_m_tokens(bmask_va, active_k) : (active_k + 1u);
                        const uint32_t cur = sm.g.s_cur;
                        uint32_t child = 0xFFFFFFFFu;
                        if (sm.g.s_n_acc < active_k) {
                            child = tree_mode
                                ? spec_tree_next_child(bmask_va, cur, cur + 1u, m_tokens)
                                : ((cur + 1u < m_tokens) ? (cur + 1u) : 0xFFFFFFFFu);
                        }
                        sm.s_child = child;
                        if (child == 0xFFFFFFFFu) {
                            const uint32_t tag = tree_mode ? 0x54524545u : 0x4C494E45u;
                            sm.s_u_samp = spec_philox_u01(spec_lds_read(sm.s_args.seed), cur, 1u, tag);
                            sm.s_res_mode = 0u;
                            sm.s_pass = 0u;
                            sm.s_phase = 3u;
                        } else {
                            sm.s_have_pv = 0u;
                            sm.s_phase = 1u;
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (tid == 0u) sm.s_phase = 2u;
                __syncthreads();
            }
        } else if (phase == 1u) {
            if (tid == 0u) {
                const uint32_t flags = spec_lds_read(sm.s_args.flags);
                const bool q_is_f16 = (flags & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u;
                const bool q_is_sparse = (flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
                const uint32_t draft_v = spec_args_draft_v(sm);
                const uint32_t d_row = sm.s_child - 1u;
                sm.s_d_row = d_row;
                sm.s_dt = reinterpret_cast<G_CPTR(uint32_t)>(spec_lds_read(sm.s_args.draft_tokens_va))[d_row];
                sm.s_q_row_va = spec_lds_read(sm.s_args.draft_logits_va) +
                    static_cast<uint64_t>(d_row) * static_cast<uint64_t>(draft_v) * (q_is_f16 ? 2ull : 4ull);
                const uint64_t cids_va = spec_lds_read(sm.s_args.draft_cand_ids_va);
                sm.s_q_cand_va = q_is_sparse
                    ? (cids_va + static_cast<uint64_t>(d_row) * static_cast<uint64_t>(draft_v) * 4ull)
                    : cids_va;
            }
            __syncthreads();

            const uint32_t flags = spec_lds_read(sm.s_args.flags);
            const bool q_is_sparse = (flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
            const bool q_is_hot = !q_is_sparse && (flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
            const bool q_sparse_lds = q_is_sparse || (q_is_hot && spec_args_draft_v(sm) <= HIX2_SPEC_MAX_SPARSE_CAND);
            if (q_sparse_lds) {
                spec_build_sparse_q_lds(tid, sm);
                if (tid == 0u) sm.s_phase = 2u;
                __syncthreads();
            } else {
                if (tid == 0u) {
                    sm.s_build_target = 0u;
                    sm.s_phase = 0u;
                }
                __syncthreads();
            }
        } else if (phase == 2u) {
            if (tid == 0u) {
                if (spec_lds_read(sm.s_have_pv) == 0u) {
                    sm.s_res_mode = 3u;
                    sm.s_pass = 0u;
                    sm.s_phase = 3u;
                } else {
                    const uint32_t flags = spec_lds_read(sm.s_args.flags);
                    const bool q_is_sparse = (flags & HIX2_SPEC_FLAG_DRAFT_SPARSE) != 0u;
                    const bool q_is_hot = !q_is_sparse && (flags & HIX2_SPEC_FLAG_DRAFT_HOT_IDS) != 0u;
                    const uint32_t draft_v = spec_args_draft_v(sm);
                    const bool q_sparse_lds = q_is_sparse || (q_is_hot && draft_v <= HIX2_SPEC_MAX_SPARSE_CAND);
                    const bool q_is_f16 = (flags & HIX2_SPEC_FLAG_DRAFT_IS_F16) != 0u;
                    const bool tree_mode = spec_args_tree_mode(sm);
                    const uint32_t mask_tok = spec_args_mask_tok(sm);
                    const float inv_t_log2e = spec_lds_read(sm.s_inv_t_log2e);
                    const uint32_t dt = spec_lds_read(sm.s_dt);
                    const float pv = spec_lds_read(sm.s_pv);
                    sm.s_have_pv = 0u;

                    const float qv = q_sparse_lds
                        ? spec_eval_sparse_q_lds(dt, draft_v, sm)
                        : (q_is_hot
                            ? spec_eval_hot_q(spec_lds_read(sm.s_q_cand_va), spec_lds_read(sm.s_q_row_va), dt, draft_v,
                                              q_is_f16, spec_lds_read(sm.s_args.softcap), inv_t_log2e, mask_tok,
                                              spec_lds_read(sm.s_q_max), spec_lds_read(sm.s_q_thr),
                                              spec_lds_read(sm.s_q_tie), spec_lds_read(sm.s_q_invz))
                            : spec_eval_dense_prob(spec_lds_read(sm.s_q_row_va), dt, draft_v, q_is_f16,
                                                   spec_lds_read(sm.s_args.softcap), inv_t_log2e, mask_tok,
                                                   spec_lds_read(sm.s_q_max), spec_lds_read(sm.s_q_thr),
                                                   spec_lds_read(sm.s_q_tie), spec_lds_read(sm.s_q_invz)));
                    const uint32_t tag = tree_mode ? 0x54524545u : 0x4C494E45u;
                    const uint32_t rng_row = tree_mode ? sm.s_child : sm.g.s_cur;
                    const float u_acc = spec_philox_u01(spec_lds_read(sm.s_args.seed), rng_row, 0u, tag);
                    if (qv > 0.0f && u_acc * qv < pv) {
                        sm.g.s_cur = sm.s_child;
                        sm.g.s_n_acc += 1u;
                        sm.s_accept_any = 1u;
                        sm.g.s_accept = 1u;
                        sm.s_build_target = 1u;
                        sm.s_phase = 0u;
                    } else {
                        const uint32_t active_k = spec_lds_read(sm.s_args.active_k);
                        const uint64_t bmask_va = spec_lds_read(sm.s_args.block_mask_va);
                        const uint32_t m_tokens = tree_mode
                            ? spec_mask_m_tokens(bmask_va, active_k)
                            : (active_k + 1u);
                        const uint32_t nc = tree_mode
                            ? spec_tree_next_child(bmask_va, sm.g.s_cur, sm.s_child + 1u, m_tokens)
                            : 0xFFFFFFFFu;
                        sm.g.s_accept = 0u;
                        if (nc == 0xFFFFFFFFu) {
                            sm.s_u_samp = spec_philox_u01(spec_lds_read(sm.s_args.seed), rng_row, 1u, tag);
                            sm.s_res_mode = 1u;
                            sm.s_pass = 0u;
                            sm.s_child = 0xFFFFFFFFu;
                            sm.s_phase = 3u;
                        } else {
                            if (sm.s_n_rej < kSpecMaxAllRej) {
                                const uint32_t slot = sm.s_n_rej;
                                sm.s_rej_row[slot] = sm.s_d_row;
                                sm.s_rej_max[slot] = sm.s_q_max;
                                sm.s_rej_thr[slot] = sm.s_q_thr;
                                sm.s_rej_tie[slot] = sm.s_q_tie;
                                sm.s_rej_invz[slot] = sm.s_q_invz;
                                sm.s_rej_sp_keep_lo[slot] = sm.s_q_keep_lo;
                                sm.s_rej_sp_keep_hi[slot] = sm.s_q_keep_hi;
                                if (q_sparse_lds && slot < kSpecMaxRejSiblings) {
                                    for (uint32_t j = 0u; j < draft_v; ++j) {
                                        sm.s_rej_sp_id[slot][j] = sm.s_sparse_id[j];
                                        sm.s_rej_sp_q[slot][j] = sm.s_sparse_q[j];
                                    }
                                }
                            }
                            sm.s_child = nc;
                            sm.s_res_mode = 2u;
                            sm.s_pass = 0u;
                            sm.s_phase = 3u;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            const uint32_t mode = spec_lds_read(sm.s_res_mode);
            const uint32_t pass = spec_lds_read(sm.s_pass);
            const bool single_pv = (mode == 3u);
            const bool apply_rej = (mode != 0u);
            const bool subtract_q = (mode == 1u || mode == 2u);
            const uint32_t vocab_size = spec_lds_read(sm.s_args.vocab_size);
            const bool run_scan = (pass == 0u) ? (!single_pv || tid == 0u) : (tid == spec_lds_read(sm.s_win_tid));
            float acc = 0.0f;
            float cdf = (pass == 1u && tid != 0u) ? sm.s_bin.f[tid - 1u] : 0.0f;
            const float tgt = (pass == 1u) ? (spec_lds_read(sm.s_u_samp) * spec_lds_read(sm.s_res_sum)) : 0.0f;
            uint32_t picked = spec_lds_read(sm.s_argmax);
            if (run_scan) {
                uint32_t i = single_pv ? spec_lds_read(sm.s_dt) : tid;
                while (single_pv || i < vocab_size) {
                    const float val = spec_eval_residual_elem(sm, i, apply_rej, subtract_q);
                    if (pass == 0u) {
                        acc += val;
                    } else if (val > 0.0f) {
                        cdf += val;
                        picked = i;
                        if (cdf >= tgt) break;
                    }
                    if (single_pv) break;
                    i += kSpecBlockThreads;
                }
            }
            if (pass == 0u) {
                if (single_pv) {
                    if (tid == 0u) {
                        sm.s_pv = acc;
                        sm.s_have_pv = 1u;
                        sm.s_phase = 2u;
                    }
                    __syncthreads();
                } else {
                    sm.s_bin.f[tid] = acc;
                    __syncthreads();
                    if (tid == 0u) {
                        float sum = 0.0f;
                        for (uint32_t t = 0u; t < kSpecBlockThreads; ++t) {
                            sum += sm.s_bin.f[t];
                            sm.s_bin.f[t] = sum;
                        }
                        sm.s_res_sum = sum;
                        if (mode == 2u) {
                            if (sm.s_n_rej < kSpecMaxAllRej) {
                                const uint32_t slot = sm.s_n_rej;
                                const float rz = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                                sm.s_rej_res_invz[slot] = isfinite(rz) ? rz : 0.0f;
                                sm.s_n_rej = slot + 1u;
                            }
                            sm.s_phase = 1u;
                        } else if (!(sum > 0.0f)) {
                            if (mode == 1u) {
                                sm.s_res_mode = 0u;
                            } else {
                                sm.g.s_out_tok = sm.s_argmax;
                                sm.s_fallback = HIX2_SPEC_DEC_FALLBACK_ARGMAX;
                                sm.s_phase = 4u;
                            }
                        } else {
                            const float stgt = sm.s_u_samp * sum;
                            uint32_t wtid = kSpecBlockThreads - 1u;
                            for (uint32_t t = 0u; t < kSpecBlockThreads; ++t) {
                                const float prev = (t == 0u) ? 0.0f : sm.s_bin.f[t - 1u];
                                if (sm.s_bin.f[t] >= stgt && sm.s_bin.f[t] > prev) {
                                    wtid = t;
                                    break;
                                }
                            }
                            sm.s_win_tid = wtid;
                            sm.s_pass = 1u;
                        }
                    }
                    __syncthreads();
                }
            } else {
                if (tid == spec_lds_read(sm.s_win_tid)) sm.g.s_out_tok = picked;
                if (tid == 0u) {
                    sm.s_pass = 0u;
                    sm.s_phase = 4u;
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0u) {
        const bool tree_mode = spec_args_tree_mode(sm);
        const uint32_t flags = spec_lds_read(sm.s_args.flags);
        const uint32_t active_k = spec_lds_read(sm.s_args.active_k);
        const bool write_bank = (flags & HIX2_SPEC_FLAG_WRITE_BANK_IDX) != 0u;
        const bool bank_by_node = tree_mode && spec_mask_bank_by_node(spec_lds_read(sm.s_args.block_mask_va));
        const uint32_t n_acc = sm.g.s_n_acc;
        const uint32_t cur = sm.g.s_cur;
        uint32_t status = HIX2_SPEC_DEC_OK | HIX2_SPEC_DEC_STOCHASTIC | sm.s_fallback;
        if (tree_mode) status |= HIX2_SPEC_DEC_TREE_MODE;
        if (n_acc == active_k) status |= HIX2_SPEC_DEC_ALL_ACCEPTED;
        const uint32_t bank_idx = write_bank
            ? spec_compute_bank_idx(spec_lds_read(sm.s_args.base_bank),
                                    spec_lds_read(sm.s_args.num_banks), n_acc, cur, bank_by_node)
            : 0u;
        spec_write_decision(
            spec_lds_read(sm.s_args.out_decision_va), n_acc, sm.g.s_out_tok, bank_idx,
            spec_pack_decision_flags(status, cur, active_k));
    }
}

__device__ __forceinline__ void spec_rollback_copy_impl(
    const Hix2SpecRollbackDesc& args,
    uint32_t tid) {
    if (args.entries_va == 0ull || args.num_entries == 0u) return;
    const uint32_t bank_idx = spec_read_decision_bank(args.decision_va, args.fallback_bank, args.num_banks);
    G_CPTR(Hix2SpecRollbackEntry) entries = reinterpret_cast<G_CPTR(Hix2SpecRollbackEntry)>(args.entries_va);
    const uint64_t t_linear = static_cast<uint64_t>(blockIdx.y) * kSpecBlockThreads + static_cast<uint64_t>(tid);
    const uint64_t stride = static_cast<uint64_t>(gridDim.y) * kSpecBlockThreads;
    const bool is_commit = (args.mode == HIX2_SPEC_ROLLBACK_COMMIT);

    for (uint32_t ei = static_cast<uint32_t>(blockIdx.x); ei < args.num_entries; ei += static_cast<uint32_t>(gridDim.x)) {
        if (args.active_mask != 0u && ei < 32u && ((args.active_mask >> ei) & 1u) == 0u) continue;
        const Hix2SpecRollbackEntry e = entries[ei];
        if (e.nbytes == 0ull || e.live_va == 0ull || e.bank_base_va == 0ull) continue;
        const uint64_t bank_va = e.bank_base_va + static_cast<uint64_t>(bank_idx) * e.bank_stride;
        const uint64_t src_va = is_commit ? e.live_va : bank_va;
        const uint64_t dst_va = is_commit ? bank_va : e.live_va;
        if (src_va == dst_va) continue;

        uint64_t pos = 0ull;
        if (((src_va | dst_va) & 15ull) == 0ull) {
            const uint64_t n16 = e.nbytes >> 4;
            G_CPTR(kir_u32x4_vec) s4 = reinterpret_cast<G_CPTR(kir_u32x4_vec)>(src_va);
            G_PTR(kir_u32x4_vec) d4 = reinterpret_cast<G_PTR(kir_u32x4_vec)>(dst_va);
            for (uint64_t i = t_linear; i < n16; i += stride) {
                store_nt_u4(d4 + i, load_v4u32<true>(s4 + i));
            }
            pos = n16 << 4;
        }
        G_CPTR(uint8_t) s1 = reinterpret_cast<G_CPTR(uint8_t)>(src_va);
        G_PTR(uint8_t) d1 = reinterpret_cast<G_PTR(uint8_t)>(dst_va);
        for (uint64_t i = pos + t_linear; i < e.nbytes; i += stride) {
            d1[i] = s1[i];
        }
    }
}

} // namespace hix2_kir
