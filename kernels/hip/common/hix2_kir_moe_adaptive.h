#pragma once
// HIX2-KIR Wave32 Adaptive MoE Expert Skipping (ACE / ASET) Primitives.
//
// Zero-LDS, zero-spill, zero-scratch Wave32 helper emitting compact `skip_mask`
// and `HIX2_MOE_SKIP_EID` sentinels with `token_alpha` norm rescaling via
// `hix2_kir_reduce.h` (DPP + v_permlanex16_b32). 100% AQL/Metal graph-capturable.

#include "hix2_rdna.h"
#include "hix2_arch_spec.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

#include <stdint.h>

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

struct Hix2MoeAdaptiveSkipArgs {
    uint64_t eids_va;       // uint32_t[m_tokens * top_k], masked in place with HIX2_MOE_SKIP_EID
    uint64_t wts_va;        // float[m_tokens * top_k], rescaled in place by token_alpha
    uint64_t skip_mask_va;  // optional uint32_t[m_tokens] bitmask of skipped slots (0 = omit)
    uint32_t m_tokens;
    uint32_t top_k;         // <= 32 (one Wave32 lane per routed slot)
    uint32_t min_active;    // guaranteed minimum active experts per token (>= 1 when valid)
    uint32_t mode;          // 0 = off (no-op), 1 = auto (orig_sum), 2 = auto (unit_sum)
    float base_top_p;       // nucleus threshold for high-entropy / uniform routing
    float min_top_p;        // nucleus threshold for low-entropy / peaked routing
    float entropy_gamma;    // shaping exponent on normalized entropy H_norm in [0, 1]
    uint32_t pad;
};

static_assert(sizeof(Hix2MoeAdaptiveSkipArgs) == 56, "Hix2MoeAdaptiveSkipArgs size mismatch");

namespace hix2_kir {

__device__ __forceinline__ uint32_t bpermute_u32_lane(uint32_t src_lane, uint32_t val) {
#if defined(HIX2_RDNA)
    return static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(static_cast<int>(src_lane << 2), static_cast<int>(val)));
#else
    (void)src_lane;
    return val;
#endif
}

__device__ __forceinline__ float bpermute_f32_lane(uint32_t src_lane, float val) {
    return bits_to_f32(bpermute_u32_lane(src_lane, f32_to_bits(val)));
}

// One full Wave32 processes one token (`k <= 32`, zero LDS, uniform exec across reductions).
__device__ __forceinline__ void moe_adaptive_skip_wave32(
    G_PTR(uint32_t) eids_row,
    G_PTR(float) wts_row,
    G_PTR(uint32_t) skip_mask_out,
    uint32_t k,
    uint32_t min_active_cfg,
    uint32_t mode,
    float base_top_p,
    float min_top_p,
    float entropy_gamma) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t eid = (lane < k) ? eids_row[lane] : HIX2_MOE_SKIP_EID;
    const float w_raw = (lane < k) ? wts_row[lane] : 0.0f;

    const bool valid_eid = (lane < k) && (eid != HIX2_MOE_SKIP_EID);
    const bool valid_pos = valid_eid && isfinite(w_raw) && (w_raw > 0.0f);
    const float w = valid_pos ? w_raw : 0.0f;

    const float orig_sum = wave_sum_f32_dpp(w);
    const uint32_t valid_eid_cnt = static_cast<uint32_t>(wave_sum_f32_dpp(valid_eid ? 1.0f : 0.0f) + 0.5f);
    const uint32_t valid_pos_cnt = static_cast<uint32_t>(wave_sum_f32_dpp(valid_pos ? 1.0f : 0.0f) + 0.5f);

    if (valid_eid_cnt == 0u) {
        if (lane < k) {
            eids_row[lane] = HIX2_MOE_SKIP_EID;
            wts_row[lane] = 0.0f;
        }
        if (lane == 0u && skip_mask_out != nullptr) {
            *skip_mask_out = (k == 32u) ? 0xFFFFFFFFu : ((1u << k) - 1u);
        }
        return;
    }

    const uint32_t min_act_raw = (min_active_cfg > 0u) ? min_active_cfg : 1u;
    const uint32_t min_active = (min_act_raw < valid_eid_cnt) ? min_act_raw : valid_eid_cnt;

    if (orig_sum <= 0.0f || valid_pos_cnt == 0u) {
        uint32_t rank_zero = 0u;
        for (uint32_t j = 0u; j < k; ++j) {
            const uint32_t ej = bpermute_u32_lane(j, eid);
            const bool j_valid = (ej != HIX2_MOE_SKIP_EID);
            if (j_valid && (ej < eid || (ej == eid && j < lane))) {
                rank_zero += 1u;
            }
        }
        const bool keep = valid_eid && (rank_zero < min_active);
        const float out_w = (keep && mode == 2u) ? (1.0f / static_cast<float>(min_active)) : 0.0f;
        if (lane < k) {
            eids_row[lane] = keep ? eid : HIX2_MOE_SKIP_EID;
            wts_row[lane] = out_w;
        }
        const uint32_t skip_bits = static_cast<uint32_t>(__ballot((lane < k) && !keep));
        if (lane == 0u && skip_mask_out != nullptr) {
            *skip_mask_out = skip_bits;
        }
        return;
    }

    const float p = w / orig_sum;
    const float h_term = (p > 0.0f) ? (-p * log2f(p)) : 0.0f;
    const float h_bits = wave_sum_f32_dpp(h_term);
    float h_norm = (valid_pos_cnt <= 1u)
        ? 0.0f
        : fmaxf(0.0f, fminf(1.0f, h_bits / log2f(static_cast<float>(valid_pos_cnt))));

    const float gamma = (isfinite(entropy_gamma) && entropy_gamma > 0.0f) ? entropy_gamma : 1.0f;
    if (h_norm > 0.0f && gamma != 1.0f) {
        h_norm = fmaxf(0.0f, fminf(1.0f, hw_exp2_f32(gamma * log2f(h_norm))));
    }

    const float p_lo = fmaxf(0.0f, fminf(1.0f, fminf(min_top_p, base_top_p)));
    const float p_hi = fmaxf(p_lo, fminf(1.0f, fmaxf(min_top_p, base_top_p)));
    const float eff_top_p = fmaxf(0.0f, fminf(1.0f, p_lo + (p_hi - p_lo) * h_norm));

    // Zero-LDS exact descending rank & prefix probability mass matching CPU tie-breaking.
    uint32_t rank = 0u;
    float cum_before = 0.0f;
    for (uint32_t j = 0u; j < k; ++j) {
        const uint32_t ej = bpermute_u32_lane(j, eid);
        const float wj = bpermute_f32_lane(j, w);
        const float pj = bpermute_f32_lane(j, p);
        const bool j_valid = (ej != HIX2_MOE_SKIP_EID);
        const bool j_beats =
            (j_valid && !valid_eid) ||
            (j_valid == valid_eid && (wj > w || (wj == w && (ej < eid || (ej == eid && j < lane)))));
        if (j_beats) {
            rank += 1u;
            cum_before += pj;
        }
    }

    const bool keep = valid_eid && ((rank < min_active) || (valid_pos && (cum_before < eff_top_p)));
    const float kept_sum = wave_sum_f32_dpp(keep ? w : 0.0f);
    const float target_sum = (mode == 2u) ? 1.0f : orig_sum;
    const float token_alpha = (kept_sum > 0.0f) ? (target_sum / kept_sum) : 1.0f;

    if (lane < k) {
        eids_row[lane] = keep ? eid : HIX2_MOE_SKIP_EID;
        wts_row[lane] = keep ? (w * token_alpha) : 0.0f;
    }
    const uint32_t skip_bits = static_cast<uint32_t>(__ballot((lane < k) && !keep));
    if (lane == 0u && skip_mask_out != nullptr) {
        *skip_mask_out = skip_bits;
    }
}

} // namespace hix2_kir
