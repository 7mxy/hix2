// HIX2-KIR Wave32 DeepSeek-V4.1 MLA Spotlight Kernels (RDNA1/2/3).
//
// Zero-LDS, zero-atomic, zero-spill kernels for exact Sparse MLA attention mass
// scoring over (q_nope . c_kv + q_pe . k_pe) with SWA window + DSA sparse
// selected compressed KV (FP16, INT8 g32, and optional VRAM CLOCK ring):
//   - hix2_ds41_spotlight_mla_lse_f16:   grid=(q_m, n_heads, 1), block=(32, 1, 1)
//   - hix2_ds41_spotlight_mla_accum_f16: grid=(ctx_len, head_weights_va != 0 ? 1 : n_heads, 1), block=(32, 1, 1)
//
// Strictly uses hix2_kir:: capability-driven primitives (kTargetArch, kir_dot2_f16,
// wave_sum_f32_dpp, wave_sum_i32, unpack_h2_word, hw_exp2_f32, G_CPTR/G_PTR).
// Zero #ifdef HIX2_RDNA*, zero raw v_dot2/sdot4/ds_bpermute, zero flat_* ops.

#include <stddef.h>
#include "deepseek41/hix2_dsv41_spotlight_mla_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace hix2_kir {

/* Compressed main KV quantization modes matching DeepSeek-V4.1 runtime. */
static constexpr uint32_t HIX2_DS41_SPOTLIGHT_MLA_KV_FP16 = 0u;
static constexpr uint32_t HIX2_DS41_SPOTLIGHT_MLA_KV_INT8_G32 = 1u;

template <typename T>
__device__ __forceinline__ T dsv41_spot_ka_load(size_t off) {
    const auto* __restrict__ p =
        static_cast<const __constant__ uint8_t*>(__builtin_amdgcn_kernarg_segment_ptr()) + off;
    return *reinterpret_cast<const __constant__ T*>(p);
}

#define DSV41_SPOT_KA(field) \
    dsv41_spot_ka_load<decltype(Hix2Ds41SpotlightMlaArgs::field)>(offsetof(Hix2Ds41SpotlightMlaArgs, field))

static_assert(kTargetArch.wave_size == 32, "dsv41_spotlight_mla requires Wave32 target");

__device__ __forceinline__ bool dsv41_spot_valid_common(const Hix2Ds41SpotlightMlaArgs& a) {
    if (a.q_m == 0u || a.n_heads == 0u) return false;
    if (a.head_dim == 0u || a.head_dim > 512u || (a.head_dim & 3u) != 0u) return false;
    if (a.rope_dim > a.head_dim) return false;
    if (a.kv_mode > HIX2_DS41_SPOTLIGHT_MLA_KV_INT8_G32) return false;
    if (a.kv_mode == HIX2_DS41_SPOTLIGHT_MLA_KV_INT8_G32 && (a.head_dim & 31u) != 0u) return false;
    if (a.q_va == 0ull || a.lse_l2_va == 0ull) return false;
    if (a.window_cap > 0u && a.window_va == 0ull && a.recent_kv_va == 0ull) return false;
    if (a.selected_va != 0ull && a.ratio > 0u && a.selected_stride < a.selected_k) return false;
    return true;
}

__device__ __forceinline__ float dsv41_spot_attn_scale(const Hix2Ds41SpotlightMlaArgs& a) {
    return (a.attn_scale > 0.0f) ? a.attn_scale : rsqrtf(static_cast<float>(a.head_dim));
}

__device__ __forceinline__ uint32_t dsv41_spot_swa_count(uint32_t cur_pos, uint32_t window_cap) {
    if (window_cap == 0u) return 0u;
    const uint32_t avail = cur_pos + 1u;
    return (avail < window_cap) ? avail : window_cap;
}

__device__ __forceinline__ uint32_t dsv41_spot_sel_count(
    uint32_t cur_pos,
    uint32_t ratio,
    uint32_t selected_k,
    uint64_t selected_va,
    uint64_t main_kv_va) {
    if (ratio == 0u || selected_k == 0u || selected_va == 0ull || main_kv_va == 0ull) return 0u;
    const uint32_t avail = (cur_pos + 1u) / ratio;
    return (avail < selected_k) ? avail : selected_k;
}

__device__ __forceinline__ uint64_t dsv41_spot_resolve_swa_row(uint32_t kpos) {
    const uint32_t window_cap = DSV41_SPOT_KA(window_cap);
    if (window_cap == 0u) return 0ull;
    const uint32_t head_dim = DSV41_SPOT_KA(head_dim);
    const uint64_t recent_va = DSV41_SPOT_KA(recent_kv_va);
    const uint32_t recent_pos = DSV41_SPOT_KA(recent_pos_start);
    if (recent_va != 0ull && kpos >= recent_pos) {
        return recent_va + static_cast<uint64_t>(kpos - recent_pos) * head_dim * 2ull;
    }
    const uint64_t win_va = DSV41_SPOT_KA(window_va);
    if (win_va == 0ull) return 0ull;
    const uint32_t slot = ((window_cap & (window_cap - 1u)) == 0u)
        ? (kpos & (window_cap - 1u))
        : (kpos % window_cap);
    return win_va + static_cast<uint64_t>(slot) * head_dim * 2ull;
}

__device__ __forceinline__ uint64_t dsv41_spot_resolve_comp_row(int32_t crow) {
    if (crow < 0) return 0ull;
    const uint64_t main_va = DSV41_SPOT_KA(main_kv_va);
    if (main_va == 0ull) return 0ull;
    uint32_t eff_row = static_cast<uint32_t>(crow);
    const uint64_t res_va = DSV41_SPOT_KA(res_va);
    if (res_va != 0ull) {
        const uint32_t n_rows = DSV41_SPOT_KA(n_rows);
        if (n_rows != 0u && eff_row >= n_rows) return 0ull;
        const int32_t slot = reinterpret_cast<G_CPTR(int32_t)>(res_va)[eff_row];
        if (slot < 0) return 0ull;
        const uint32_t n_slots = DSV41_SPOT_KA(n_slots);
        if (n_slots != 0u && static_cast<uint32_t>(slot) >= n_slots) return 0ull;
        eff_row = static_cast<uint32_t>(slot);
    }
    const uint32_t head_dim = DSV41_SPOT_KA(head_dim);
    const bool is_i8 = (DSV41_SPOT_KA(kv_mode) == HIX2_DS41_SPOTLIGHT_MLA_KV_INT8_G32);
    const uint64_t row_bytes = is_i8
        ? (static_cast<uint64_t>(head_dim) + static_cast<uint64_t>(head_dim >> 5) * 4ull)
        : (static_cast<uint64_t>(head_dim) * 2ull);
    return main_va + static_cast<uint64_t>(eff_row) * row_bytes;
}

// Computes (q_nope . c_kv + q_pe . k_pe) for FP16 row k_va against FP16 row q_va.
__device__ __forceinline__ float dsv41_spot_dot_f16_l2(
    uint64_t q_row_va,
    uint64_t k_row_va,
    uint32_t head_dim,
    uint32_t nope_dim,
    uint32_t lane,
    float eff_scale_l2) {
    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(q_row_va);
    G_CPTR(uint16_t) k_ptr = reinterpret_cast<G_CPTR(uint16_t)>(k_row_va);
    float dot_nope = 0.0f;
    float dot_pe = 0.0f;

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t d = b * 128u + lane * 4u;
        if (d + 3u < head_dim) {
            const uint2 qv = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
            const uint2 kv = *reinterpret_cast<G_CPTR(uint2)>(k_ptr + d);
            if (d + 2u <= nope_dim) {
                dot_nope = kir_dot2_f16(qv.x, kv.x, dot_nope);
            } else if (d >= nope_dim) {
                dot_pe = kir_dot2_f16(qv.x, kv.x, dot_pe);
            } else {
                float q0, q1, k0, k1;
                unpack_h2_word(qv.x, q0, q1);
                unpack_h2_word(kv.x, k0, k1);
                dot_nope = fmaf(q0, k0, dot_nope);
                dot_pe = fmaf(q1, k1, dot_pe);
            }
            const uint32_t d2 = d + 2u;
            if (d2 + 2u <= nope_dim) {
                dot_nope = kir_dot2_f16(qv.y, kv.y, dot_nope);
            } else if (d2 >= nope_dim) {
                dot_pe = kir_dot2_f16(qv.y, kv.y, dot_pe);
            } else {
                float q0, q1, k0, k1;
                unpack_h2_word(qv.y, q0, q1);
                unpack_h2_word(kv.y, k0, k1);
                dot_nope = fmaf(q0, k0, dot_nope);
                dot_pe = fmaf(q1, k1, dot_pe);
            }
        }
    }
    return wave_sum_f32_dpp(dot_nope + dot_pe) * eff_scale_l2;
}

// Computes (q_nope . c_kv + q_pe . k_pe) for INT8 g32 row k_rec_va against FP16 row q_va.
__device__ __forceinline__ float dsv41_spot_dot_i8_g32_l2(
    uint64_t q_row_va,
    uint64_t k_rec_va,
    uint32_t head_dim,
    uint32_t nope_dim,
    uint32_t lane,
    float eff_scale_l2) {
    G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(q_row_va);
    G_CPTR(uint8_t) k_rec = reinterpret_cast<G_CPTR(uint8_t)>(k_rec_va);
    float dot_nope = 0.0f;
    float dot_pe = 0.0f;

    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t d = b * 128u + lane * 4u;
        if (d + 3u < head_dim) {
            const uint2 qv = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
            const uint32_t kw = *reinterpret_cast<G_CPTR(uint32_t)>(k_rec + d);
            const uint32_t km = *reinterpret_cast<G_CPTR(uint32_t)>(
                k_rec + static_cast<uint64_t>(head_dim) + static_cast<uint64_t>(d >> 5) * 4ull);
            float k_sc = 0.0f;
            float k_zp = 0.0f;
            unpack_h2_word(km, k_sc, k_zp);
            float q0, q1, q2, q3;
            unpack_h2_word(qv.x, q0, q1);
            unpack_h2_word(qv.y, q2, q3);
            const float k0 = fmaf(static_cast<float>(static_cast<int8_t>(kw & 0xFFu)), k_sc, k_zp);
            const float k1 = fmaf(static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu)), k_sc, k_zp);
            const float k2 = fmaf(static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu)), k_sc, k_zp);
            const float k3 = fmaf(static_cast<float>(static_cast<int8_t>(kw >> 24)), k_sc, k_zp);
            if (d + 0u < nope_dim) dot_nope = fmaf(q0, k0, dot_nope); else dot_pe = fmaf(q0, k0, dot_pe);
            if (d + 1u < nope_dim) dot_nope = fmaf(q1, k1, dot_nope); else dot_pe = fmaf(q1, k1, dot_pe);
            if (d + 2u < nope_dim) dot_nope = fmaf(q2, k2, dot_nope); else dot_pe = fmaf(q2, k2, dot_pe);
            if (d + 3u < nope_dim) dot_nope = fmaf(q3, k3, dot_nope); else dot_pe = fmaf(q3, k3, dot_pe);
        }
    }
    return wave_sum_f32_dpp(dot_nope + dot_pe) * eff_scale_l2;
}

__device__ __forceinline__ float dsv41_spot_dot_comp_l2(
    uint64_t q_row_va,
    uint64_t k_comp_va,
    uint32_t head_dim,
    uint32_t nope_dim,
    uint32_t kv_mode,
    uint32_t lane,
    float eff_scale_l2) {
    if (kv_mode == HIX2_DS41_SPOTLIGHT_MLA_KV_INT8_G32) {
        return dsv41_spot_dot_i8_g32_l2(q_row_va, k_comp_va, head_dim, nope_dim, lane, eff_scale_l2);
    }
    return dsv41_spot_dot_f16_l2(q_row_va, k_comp_va, head_dim, nope_dim, lane, eff_scale_l2);
}

__device__ __forceinline__ void dsv41_spot_lse_update(float score_l2, float& m_l2, float& l_i) {
    if (score_l2 > m_l2) {
        const float alpha = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - score_l2) : 0.0f;
        l_i = l_i * alpha + 1.0f;
        m_l2 = score_l2;
    } else if (m_l2 > -1.0e29f) {
        l_i += hw_exp2_f32(score_l2 - m_l2);
    }
}

__device__ __forceinline__ int32_t dsv41_spot_count_selected(
    uint64_t selected_va,
    uint32_t selected_stride,
    uint32_t qi,
    uint32_t sel_count,
    int32_t crow,
    uint32_t lane) {
    G_CPTR(int32_t) sel_ptr = reinterpret_cast<G_CPTR(int32_t)>(selected_va) +
                              static_cast<uint64_t>(qi) * selected_stride;
    int32_t local_cnt = 0;
    for (uint32_t idx = lane; idx < sel_count; idx += 32u) {
        if (sel_ptr[idx] == crow) ++local_cnt;
    }
    return wave_sum_i32<true>(local_cnt);
}

__device__ __forceinline__ void dsv41_spot_lse_body(const Hix2Ds41SpotlightMlaArgs& a) {
    const uint32_t qi = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n_heads = DSV41_SPOT_KA(n_heads);
    const uint32_t q_m = DSV41_SPOT_KA(q_m);
    if (qi >= q_m || h >= n_heads) return;

    const uint32_t head_dim = DSV41_SPOT_KA(head_dim);
    const uint32_t nope_dim = head_dim - DSV41_SPOT_KA(rope_dim);
    const uint32_t kv_mode = DSV41_SPOT_KA(kv_mode);
    const uint32_t cur_pos = DSV41_SPOT_KA(q_pos_start) + qi;
    const uint64_t q_row_va = DSV41_SPOT_KA(q_va) +
        (static_cast<uint64_t>(qi) * n_heads + h) * head_dim * 2ull;

    const uint64_t inv_t_va = DSV41_SPOT_KA(head_inv_temps_va);
    const float inv_temp = (inv_t_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(inv_t_va)[h]
        : 1.0f;
    const float eff_scale_l2 = dsv41_spot_attn_scale(a) * inv_temp * kLog2e;

    float m_l2 = -1.0e30f;
    float l_i = 0.0f;

    // 1. Sliding window keys (always FP16).
    const uint32_t swa_n = dsv41_spot_swa_count(cur_pos, DSV41_SPOT_KA(window_cap));
    const uint32_t swa_first = cur_pos + 1u - swa_n;
    for (uint32_t i = 0u; i < swa_n; ++i) {
        const uint64_t k_va = dsv41_spot_resolve_swa_row(swa_first + i);
        if (k_va == 0ull) continue;
        const float score_l2 = dsv41_spot_dot_f16_l2(q_row_va, k_va, head_dim, nope_dim, lane, eff_scale_l2);
        dsv41_spot_lse_update(score_l2, m_l2, l_i);
    }

    // 2. DSA sparse selected compressed keys (FP16 or INT8 g32, direct or VRAM ring).
    const uint64_t sel_va = DSV41_SPOT_KA(selected_va);
    const uint32_t sel_n = dsv41_spot_sel_count(
        cur_pos, DSV41_SPOT_KA(ratio), DSV41_SPOT_KA(selected_k), sel_va, DSV41_SPOT_KA(main_kv_va));
    if (sel_n > 0u) {
        G_CPTR(int32_t) sel_ptr = reinterpret_cast<G_CPTR(int32_t)>(sel_va) +
            static_cast<uint64_t>(qi) * DSV41_SPOT_KA(selected_stride);
        for (uint32_t i = 0u; i < sel_n; ++i) {
            const uint64_t k_va = dsv41_spot_resolve_comp_row(sel_ptr[i]);
            if (k_va == 0ull) continue;
            const float score_l2 = dsv41_spot_dot_comp_l2(
                q_row_va, k_va, head_dim, nope_dim, kv_mode, lane, eff_scale_l2);
            dsv41_spot_lse_update(score_l2, m_l2, l_i);
        }
    }

    // 3. Per-head attention sink logit (natural-log base e -> base-2).
    const uint64_t sink_va = DSV41_SPOT_KA(sink_va);
    if (sink_va != 0ull) {
        const float sink_raw = reinterpret_cast<G_CPTR(float)>(sink_va)[h];
        if (sink_raw > -1.0e29f) {
            dsv41_spot_lse_update(sink_raw * inv_temp * kLog2e, m_l2, l_i);
        }
    }

    if (lane == 0u) {
        const float out_lse = (l_i > 0.0f && m_l2 > -1.0e29f)
            ? (m_l2 + log2f(fmaxf(l_i, 1.0e-30f)))
            : -1.0e30f;
        reinterpret_cast<G_PTR(float)>(DSV41_SPOT_KA(lse_l2_va))[
            static_cast<uint64_t>(qi) * n_heads + h] = out_lse;
    }
}

__device__ __forceinline__ void dsv41_spot_accum_body(const Hix2Ds41SpotlightMlaArgs& a) {
    const uint32_t kp = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (kp >= DSV41_SPOT_KA(ctx_len)) return;

    const bool weighted = (DSV41_SPOT_KA(head_weights_va) != 0ull);
    const uint32_t h_single = static_cast<uint32_t>(blockIdx.y);
    if (!weighted && h_single >= DSV41_SPOT_KA(n_heads)) return;

    const uint32_t k_pos = DSV41_SPOT_KA(ctx_start) + kp;
    const uint64_t swa_k_va = dsv41_spot_resolve_swa_row(k_pos);
    const float attn_scale_l2 = dsv41_spot_attn_scale(a) * kLog2e;
    const uint32_t h0 = weighted ? 0u : h_single;
    const uint32_t h1 = weighted ? DSV41_SPOT_KA(n_heads) : (h_single + 1u);

    uint64_t comp_k_va = 0ull;
    bool comp_resolved = false;

    float acc = 0.0f;
    for (uint32_t qi = 0u; qi < DSV41_SPOT_KA(q_m); ++qi) {
        const uint32_t q_pos = DSV41_SPOT_KA(q_pos_start) + qi;
        if (k_pos > q_pos) continue;

        const uint32_t swa_n = dsv41_spot_swa_count(q_pos, DSV41_SPOT_KA(window_cap));
        const bool in_swa = (swa_n > 0u) && (swa_k_va != 0ull) && (k_pos >= (q_pos + 1u - swa_n));

        const uint32_t ratio = DSV41_SPOT_KA(ratio);
        const int32_t crow = (ratio > 0u) ? static_cast<int32_t>(k_pos / ratio) : -1;
        int32_t comp_matches = 0;
        const uint32_t sel_n = dsv41_spot_sel_count(
            q_pos, ratio, DSV41_SPOT_KA(selected_k), DSV41_SPOT_KA(selected_va), DSV41_SPOT_KA(main_kv_va));
        if (sel_n > 0u && static_cast<uint32_t>(crow) < ((q_pos + 1u) / ratio)) {
            if (!comp_resolved) {
                comp_k_va = dsv41_spot_resolve_comp_row(crow);
                comp_resolved = true;
            }
            if (comp_k_va != 0ull) {
                comp_matches = dsv41_spot_count_selected(
                    DSV41_SPOT_KA(selected_va), DSV41_SPOT_KA(selected_stride), qi, sel_n, crow, lane);
            }
        }
        if (!in_swa && comp_matches == 0) continue;

        const uint32_t head_dim = DSV41_SPOT_KA(head_dim);
        const uint32_t nope_dim = head_dim - DSV41_SPOT_KA(rope_dim);
        const uint32_t kv_mode = DSV41_SPOT_KA(kv_mode);
        const uint32_t n_heads = DSV41_SPOT_KA(n_heads);
        const float comp_mult = (comp_matches > 0)
            ? (static_cast<float>(comp_matches) / static_cast<float>(ratio))
            : 0.0f;
        const uint64_t q_tok_va = DSV41_SPOT_KA(q_va) + static_cast<uint64_t>(qi) * n_heads * head_dim * 2ull;
        const uint64_t lse_row_off = static_cast<uint64_t>(qi) * n_heads;

        for (uint32_t h = h0; h < h1; ++h) {
            const float w = weighted
                ? reinterpret_cast<G_CPTR(float)>(DSV41_SPOT_KA(head_weights_va))[h]
                : 1.0f;
            if (w == 0.0f) continue;
            const float lse_val = reinterpret_cast<G_CPTR(float)>(DSV41_SPOT_KA(lse_l2_va))[lse_row_off + h];
            if (lse_val <= -1.0e29f) continue;

            const uint64_t inv_t_va = DSV41_SPOT_KA(head_inv_temps_va);
            const float inv_temp = (inv_t_va != 0ull)
                ? reinterpret_cast<G_CPTR(float)>(inv_t_va)[h]
                : 1.0f;
            const float eff_scale_l2 = attn_scale_l2 * inv_temp;
            const uint64_t q_row_va = q_tok_va + static_cast<uint64_t>(h) * head_dim * 2ull;

            float mass = 0.0f;
            if (in_swa) {
                const float score_l2 = dsv41_spot_dot_f16_l2(
                    q_row_va, swa_k_va, head_dim, nope_dim, lane, eff_scale_l2);
                if (lane == 0u) {
                    mass += hw_exp2_f32(score_l2 - lse_val);
                }
            }
            if (comp_matches > 0) {
                const float score_l2 = dsv41_spot_dot_comp_l2(
                    q_row_va, comp_k_va, head_dim, nope_dim, kv_mode, lane, eff_scale_l2);
                if (lane == 0u) {
                    mass += hw_exp2_f32(score_l2 - lse_val) * comp_mult;
                }
            }
            if (lane == 0u) {
                acc = fmaf(mass, w, acc);
            }
        }
    }

    if (lane == 0u) {
        const uint64_t out_off = weighted
            ? static_cast<uint64_t>(kp)
            : (static_cast<uint64_t>(h_single) * DSV41_SPOT_KA(ctx_len) + kp);
        G_PTR(float) out_scores = reinterpret_cast<G_PTR(float)>(DSV41_SPOT_KA(out_scores_va));
        out_scores[out_off] += acc * DSV41_SPOT_KA(inv_q_total);
    }
}

} // namespace hix2_kir

extern "C" __global__ __launch_bounds__(32)
void hix2_ds41_spotlight_mla_lse_f16(Hix2Ds41SpotlightMlaArgs a) {
    if (!hix2_kir::dsv41_spot_valid_common(a)) return;
    hix2_kir::dsv41_spot_lse_body(a);
}

extern "C" __global__ __launch_bounds__(32)
void hix2_ds41_spotlight_mla_accum_f16(Hix2Ds41SpotlightMlaArgs a) {
    if (!hix2_kir::dsv41_spot_valid_common(a)) return;
    if (a.ctx_len == 0u || a.out_scores_va == 0ull) return;
    hix2_kir::dsv41_spot_accum_body(a);
}
