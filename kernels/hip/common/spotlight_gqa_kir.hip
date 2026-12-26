// HIX2-KIR Wave32 Cross-Model GQA Spotlight Kernels (RDNA1/2/3).
//
// Shared, zero-LDS, zero-atomic, zero-spill kernels for causal attention mass
// scoring on any GQA model (Inkling-2, Muse-Glimmer-1.5, Mistral-5, LFM3, Qwen4):
//   - hix2_spotlight_gqa_lse_f16:   grid=(q_m, num_q_heads, 1), block=(32, 1, 1)
//   - hix2_spotlight_gqa_accum_f16: grid=(ctx_len, head_weights_va != 0 ? 1 : num_q_heads, 1), block=(32, 1, 1)
//
// Strictly uses hix2_kir:: capability-driven primitives (kTargetArch, kir_dot2_f16,
// wave_sum_f32_dpp, unpack_h2_word, pack_h2_bits_rn, hw_exp2_f32, G_CPTR/G_PTR).
// Zero #ifdef HIX2_RDNA*, zero raw v_dot2/sdot4/ds_bpermute, zero flat_* ops.
// Note: optional Inkling-2 relative positional bias (dist < 1024) is omitted in
// the shared Q*K Spotlight path; long-context tokens (dist >= 1024) are exact.

#include "common/hix2_spotlight_gqa_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "spotlight_gqa_kir requires Wave32 target");

__device__ __forceinline__ bool spotlight_gqa_valid_common(const Hix2SpotlightGqaArgs& a) {
    if (a.q_m == 0u || a.num_q_heads == 0u || a.num_kv_heads == 0u || a.block_size == 0u) return false;
    if ((a.num_q_heads % a.num_kv_heads) != 0u) return false;
    if (a.kv_mode > HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PER32) return false;
    if (a.kv_layout > HIX2_SPOTLIGHT_GQA_KV_FLAT_SLOT_K) return false;
    if (a.q_va == 0ull || a.kv_pool_va == 0ull || a.lse_l2_va == 0ull) return false;
    if (a.head_dim != 64u && a.head_dim != 128u && a.head_dim != 256u) return false;
    return true;
}

__device__ __forceinline__ float spotlight_gqa_attn_scale(const Hix2SpotlightGqaArgs& a) {
    return (a.attn_scale > 0.0f) ? a.attn_scale : rsqrtf(static_cast<float>(a.head_dim));
}

__device__ __forceinline__ float spotlight_gqa_query_tau(
    uint32_t q_pos,
    float q_log_alpha,
    float q_log_n_floor) {
    if (q_log_alpha != 0.0f && q_log_n_floor > 0.0f) {
        const float ratio = static_cast<float>(q_pos + 1u) / q_log_n_floor;
        if (ratio > 1.0f) {
            return 1.0f + q_log_alpha * logf(ratio);
        }
    }
    return 1.0f;
}

__device__ __forceinline__ uint32_t spotlight_gqa_window_lo(uint32_t q_pos, uint32_t window) {
    return (window > 0u && q_pos >= window) ? (q_pos - window + 1u) : 0u;
}

__device__ __forceinline__ uint32_t spotlight_gqa_eff_pos(uint32_t kp, uint32_t window) {
    if (window == 0u) return kp;
    return ((window & (window - 1u)) == 0u) ? (kp & (window - 1u)) : (kp % window);
}

__device__ __forceinline__ uint64_t spotlight_gqa_k_rec_va(
    const Hix2SpotlightGqaArgs& a,
    uint32_t kp,
    uint32_t kvh,
    uint64_t rec_bytes) {
    const uint32_t eff_pos = spotlight_gqa_eff_pos(kp, a.window);
    uint32_t pb = eff_pos / a.block_size;
    const uint32_t slot = eff_pos - pb * a.block_size;
    uint64_t pool_va = a.kv_pool_va;

    if (a.block_table_va != 0ull) {
        G_CPTR(uint32_t) bt = reinterpret_cast<G_CPTR(uint32_t)>(a.block_table_va);
        pb = bt[pb];
        if (pb == HIX2_SPOTLIGHT_GQA_INVALID_BLOCK) return 0ull;
        if (a.kv_res_va != 0ull) {
            if (a.kv_res_count != 0u && pb >= a.kv_res_count) {
                if (a.kv_host_pool_va != 0ull) {
                    pool_va = a.kv_host_pool_va;
                } else {
                    return 0ull;
                }
            } else {
                const int32_t mapped = reinterpret_cast<G_CPTR(int32_t)>(a.kv_res_va)[pb];
                if (mapped >= 0) {
                    pb = static_cast<uint32_t>(mapped);
                } else if (a.kv_host_pool_va != 0ull) {
                    pool_va = a.kv_host_pool_va;
                } else {
                    return 0ull;
                }
            }
        }
    }

    uint64_t rec_idx = 0ull;
    if (a.kv_layout == HIX2_SPOTLIGHT_GQA_KV_TOKEN_MAJOR) {
        rec_idx = ((static_cast<uint64_t>(pb) * a.block_size + slot) * a.num_kv_heads + kvh) * 2ull;
    } else if (a.kv_layout == HIX2_SPOTLIGHT_GQA_KV_BLOCK_HEAD_MAJOR) {
        const uint64_t pool_recs = static_cast<uint64_t>(a.num_kv_heads) * a.block_size;
        rec_idx = static_cast<uint64_t>(pb) * 2ull * pool_recs +
                  static_cast<uint64_t>(kvh) * a.block_size + slot;
    } else {
        rec_idx = (static_cast<uint64_t>(pb) * a.block_size + slot) * a.num_kv_heads + kvh;
    }
    return pool_va + rec_idx * rec_bytes;
}

template <uint32_t HeadDim>
struct SpotlightGqaTraits {
    static constexpr uint32_t kElemsPerLane = HeadDim / 32u;       // 2, 4, 8
    static constexpr uint32_t kPairsPerLane = kElemsPerLane / 2u;  // 1, 2, 4
    static constexpr uint32_t kGrpShift = (HeadDim == 64u) ? 4u : ((HeadDim == 128u) ? 3u : 2u);
    static constexpr uint64_t kFp16RecBytes = static_cast<uint64_t>(HeadDim) * 2ull;
    static constexpr uint64_t kI8RecBytes = static_cast<uint64_t>(HeadDim) + static_cast<uint64_t>(HeadDim / 32u) * 4ull;
};

template <uint32_t HeadDim>
struct SpotlightQRegs {
    static constexpr uint32_t kE = SpotlightGqaTraits<HeadDim>::kElemsPerLane;
    static constexpr uint32_t kP = SpotlightGqaTraits<HeadDim>::kPairsPerLane;
    uint32_t q_p[kP];
    float q_f[kE];
    float q_sum_lane;
};

template <uint32_t HeadDim>
__device__ __forceinline__ SpotlightQRegs<HeadDim> load_spotlight_q(
    const Hix2SpotlightGqaArgs& a,
    uint32_t qi,
    uint32_t h,
    uint32_t lane,
    bool is_fp16) {
    constexpr uint32_t kE = SpotlightGqaTraits<HeadDim>::kElemsPerLane;
    constexpr uint32_t kP = SpotlightGqaTraits<HeadDim>::kPairsPerLane;
    SpotlightQRegs<HeadDim> qr;
    qr.q_sum_lane = 0.0f;

    G_CPTR(uint16_t) q_row = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
                             (static_cast<uint64_t>(qi) * a.num_q_heads + h) * HeadDim +
                             lane * kE;
    if constexpr (HeadDim == 64u) {
        qr.q_p[0] = *reinterpret_cast<G_CPTR(uint32_t)>(q_row);
    } else if constexpr (HeadDim == 128u) {
        const uint2 v = *reinterpret_cast<G_CPTR(uint2)>(q_row);
        qr.q_p[0] = v.x;
        qr.q_p[1] = v.y;
    } else {
        const uint4 v = *reinterpret_cast<G_CPTR(uint4)>(q_row);
        qr.q_p[0] = v.x;
        qr.q_p[1] = v.y;
        qr.q_p[2] = v.z;
        qr.q_p[3] = v.w;
    }

    const bool need_q_f = (!is_fp16) || (a.q_scale_va != 0ull) || (a.qk_clip > 0.0f);
    if (need_q_f) {
        #pragma unroll
        for (uint32_t i = 0u; i < kP; ++i) {
            unpack_h2_word(qr.q_p[i], qr.q_f[2u * i], qr.q_f[2u * i + 1u]);
        }
        if (a.q_scale_va != 0ull) {
            G_CPTR(float) qs = reinterpret_cast<G_CPTR(float)>(a.q_scale_va) +
                               static_cast<uint64_t>(h) * HeadDim + lane * kE;
            #pragma unroll
            for (uint32_t i = 0u; i < kE; ++i) {
                qr.q_f[i] *= qs[i];
            }
        }
        if (a.qk_clip > 0.0f) {
            float q_sq = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < kE; ++i) {
                q_sq = fmaf(qr.q_f[i], qr.q_f[i], q_sq);
            }
            const float tot_sq = wave_sum_f32_dpp(q_sq);
            const float clip_mul = fminf(1.0f, a.qk_clip / (sqrtf(tot_sq) + 1.0e-6f));
            #pragma unroll
            for (uint32_t i = 0u; i < kE; ++i) {
                qr.q_f[i] *= clip_mul;
            }
        }
        if (is_fp16) {
            #pragma unroll
            for (uint32_t i = 0u; i < kP; ++i) {
                qr.q_p[i] = pack_h2_bits_rn(qr.q_f[2u * i], qr.q_f[2u * i + 1u]);
            }
        } else {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < kE; ++i) s += qr.q_f[i];
            qr.q_sum_lane = s;
        }
    }
    return qr;
}

template <uint32_t HeadDim>
struct SpotlightKRegs {
    static constexpr uint32_t kP = SpotlightGqaTraits<HeadDim>::kPairsPerLane;
    uint32_t w[kP];
    uint32_t meta;
    bool valid;
};

template <uint32_t HeadDim>
__device__ __forceinline__ SpotlightKRegs<HeadDim> load_spotlight_k(
    const Hix2SpotlightGqaArgs& a,
    uint32_t kp,
    uint32_t kvh,
    uint32_t lane,
    bool is_fp16) {
    using T = SpotlightGqaTraits<HeadDim>;
    SpotlightKRegs<HeadDim> kr;
    kr.meta = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < T::kPairsPerLane; ++i) kr.w[i] = 0u;

    const uint64_t rec_bytes = is_fp16 ? T::kFp16RecBytes : T::kI8RecBytes;
    const uint64_t rec = spotlight_gqa_k_rec_va(a, kp, kvh, rec_bytes);
    if (rec == 0ull) {
        kr.valid = false;
        return kr;
    }
    kr.valid = true;
    if (is_fp16) {
        if constexpr (HeadDim == 64u) {
            kr.w[0] = reinterpret_cast<G_CPTR(uint32_t)>(rec)[lane];
        } else if constexpr (HeadDim == 128u) {
            const uint2 v = reinterpret_cast<G_CPTR(uint2)>(rec)[lane];
            kr.w[0] = v.x;
            kr.w[1] = v.y;
        } else {
            const uint4 v = reinterpret_cast<G_CPTR(uint4)>(rec)[lane];
            kr.w[0] = v.x;
            kr.w[1] = v.y;
            kr.w[2] = v.z;
            kr.w[3] = v.w;
        }
    } else {
        if constexpr (HeadDim == 64u) {
            const uint16_t b2 = reinterpret_cast<G_CPTR(uint16_t)>(rec)[lane];
            kr.w[0] = static_cast<uint32_t>(b2);
        } else if constexpr (HeadDim == 128u) {
            kr.w[0] = reinterpret_cast<G_CPTR(uint32_t)>(rec)[lane];
        } else {
            const uint2 v = reinterpret_cast<G_CPTR(uint2)>(rec)[lane];
            kr.w[0] = v.x;
            kr.w[1] = v.y;
        }
        kr.meta = *reinterpret_cast<G_CPTR(uint32_t)>(
            rec + static_cast<uint64_t>(HeadDim) + static_cast<uint64_t>(lane >> T::kGrpShift) * 4ull);
    }
    return kr;
}

template <uint32_t HeadDim>
__device__ __forceinline__ float dot_spotlight_qk_l2(
    const SpotlightQRegs<HeadDim>& qr,
    const SpotlightKRegs<HeadDim>& kr,
    bool is_fp16,
    float eff_scale_l2) {
    constexpr uint32_t kP = SpotlightGqaTraits<HeadDim>::kPairsPerLane;
    float acc = 0.0f;
    if (is_fp16) {
        #pragma unroll
        for (uint32_t i = 0u; i < kP; ++i) {
            acc = kir_dot2_f16(qr.q_p[i], kr.w[i], acc);
        }
    } else {
        float k_sc = 0.0f;
        float k_zp = 0.0f;
        unpack_h2_word(kr.meta, k_sc, k_zp);
        float qk_i = 0.0f;
        if constexpr (HeadDim == 64u) {
            const float k0 = static_cast<float>(static_cast<int8_t>(kr.w[0] & 0xFFu));
            const float k1 = static_cast<float>(static_cast<int8_t>((kr.w[0] >> 8) & 0xFFu));
            qk_i = fmaf(qr.q_f[0], k0, qr.q_f[1] * k1);
        } else if constexpr (HeadDim == 128u) {
            const uint32_t u = kr.w[0];
            #pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b) {
                const float kb = static_cast<float>(static_cast<int8_t>((u >> (b * 8u)) & 0xFFu));
                qk_i = fmaf(qr.q_f[b], kb, qk_i);
            }
        } else {
            #pragma unroll
            for (uint32_t w_idx = 0u; w_idx < 2u; ++w_idx) {
                const uint32_t u = kr.w[w_idx];
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const float kb = static_cast<float>(static_cast<int8_t>((u >> (b * 8u)) & 0xFFu));
                    qk_i = fmaf(qr.q_f[w_idx * 4u + b], kb, qk_i);
                }
            }
        }
        acc = fmaf(k_sc, qk_i, k_zp * qr.q_sum_lane);
    }
    return wave_sum_f32_dpp(acc) * eff_scale_l2;
}

template <uint32_t HeadDim>
__device__ __forceinline__ void spotlight_gqa_lse_body(const Hix2SpotlightGqaArgs& a) {
    const uint32_t qi = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (qi >= a.q_m || h >= a.num_q_heads) return;

    const bool is_fp16 = (a.kv_mode == HIX2_SPOTLIGHT_GQA_KV_MODE_FP16);
    const uint32_t g_ratio = a.num_q_heads / a.num_kv_heads;
    const uint32_t kvh = h / g_ratio;
    const uint32_t q_pos = a.q_pos_start + qi;
    const uint32_t kv_lo = spotlight_gqa_window_lo(q_pos, a.window);
    const uint32_t kv_hi = q_pos + 1u;

    const float inv_temp = (a.head_inv_temps_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va)[h]
        : 1.0f;
    const float tau = spotlight_gqa_query_tau(q_pos, a.q_log_alpha, a.q_log_n_floor);
    const float eff_scale_l2 = spotlight_gqa_attn_scale(a) * inv_temp * tau * kLog2e;

    const SpotlightQRegs<HeadDim> qr = load_spotlight_q<HeadDim>(a, qi, h, lane, is_fp16);

    float m_l2 = -1.0e30f;
    float l_i = 0.0f;
    for (uint32_t kp = kv_lo; kp < kv_hi; ++kp) {
        const SpotlightKRegs<HeadDim> kr = load_spotlight_k<HeadDim>(a, kp, kvh, lane, is_fp16);
        if (!kr.valid) continue;
        const float score_l2 = dot_spotlight_qk_l2<HeadDim>(qr, kr, is_fp16, eff_scale_l2);
        if (score_l2 > m_l2) {
            const float alpha = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - score_l2) : 0.0f;
            l_i = l_i * alpha + 1.0f;
            m_l2 = score_l2;
        } else if (m_l2 > -1.0e29f) {
            l_i += hw_exp2_f32(score_l2 - m_l2);
        }
    }

    if (a.sinks_va != 0ull) {
        // Match Inkling-2's attention denominator (kernels/hip/inkling2/inkling2_prefill_attn.hip:651-657):
        // fold per-(query, head) sink logit into the base-2 online softmax LSE.
        const float sink_raw = reinterpret_cast<G_CPTR(float)>(a.sinks_va)[
            static_cast<uint64_t>(qi) * a.num_q_heads + h];
        if (sink_raw > -1.0e29f) {
            const float sink_l2 = sink_raw * inv_temp * kLog2e;
            if (sink_l2 > m_l2) {
                const float alpha = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sink_l2) : 0.0f;
                l_i = l_i * alpha + 1.0f;
                m_l2 = sink_l2;
            } else if (m_l2 > -1.0e29f) {
                l_i += hw_exp2_f32(sink_l2 - m_l2);
            }
        }
    }

    if (lane == 0u) {
        const float out_lse = (l_i > 0.0f && m_l2 > -1.0e29f)
            ? (m_l2 + log2f(fmaxf(l_i, 1.0e-30f)))
            : -1.0e30f;
        reinterpret_cast<G_PTR(float)>(a.lse_l2_va)[
            static_cast<uint64_t>(qi) * a.num_q_heads + h] = out_lse;
    }
}

template <uint32_t HeadDim>
__device__ __forceinline__ void spotlight_gqa_accum_body(const Hix2SpotlightGqaArgs& a) {
    const uint32_t kp = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    if (kp >= a.ctx_len) return;

    const bool weighted = (a.head_weights_va != 0ull);
    const bool is_fp16 = (a.kv_mode == HIX2_SPOTLIGHT_GQA_KV_MODE_FP16);
    const uint32_t num_q = a.num_q_heads;
    const uint32_t num_kv = a.num_kv_heads;
    const uint32_t g_ratio = num_q / num_kv;
    const uint32_t k_pos = a.ctx_start + kp;
    const uint32_t h_single = static_cast<uint32_t>(blockIdx.y);
    if (!weighted && h_single >= num_q) return;

    const float attn_scale = spotlight_gqa_attn_scale(a);
    G_CPTR(float) lse = reinterpret_cast<G_CPTR(float)>(a.lse_l2_va);
    G_CPTR(float) head_w = reinterpret_cast<G_CPTR(float)>(a.head_weights_va);
    G_CPTR(float) head_inv_t = reinterpret_cast<G_CPTR(float)>(a.head_inv_temps_va);

    const uint32_t kvh0 = weighted ? 0u : (h_single / g_ratio);
    const uint32_t kvh1 = weighted ? num_kv : (kvh0 + 1u);

    float acc = 0.0f;
    for (uint32_t kvh = kvh0; kvh < kvh1; ++kvh) {
        const SpotlightKRegs<HeadDim> kr = load_spotlight_k<HeadDim>(a, k_pos, kvh, lane, is_fp16);
        if (!kr.valid) continue;

        const uint32_t h0 = weighted ? (kvh * g_ratio) : h_single;
        const uint32_t h1 = weighted ? ((kvh + 1u) * g_ratio) : (h_single + 1u);
        for (uint32_t h = h0; h < h1; ++h) {
            const float w = weighted ? head_w[h] : 1.0f;
            if (w == 0.0f) continue;
            const float inv_temp = (head_inv_t != nullptr) ? head_inv_t[h] : 1.0f;
            const float head_scale_l2 = attn_scale * inv_temp * kLog2e;

            for (uint32_t qi = 0u; qi < a.q_m; ++qi) {
                const uint32_t q_pos = a.q_pos_start + qi;
                if (k_pos > q_pos) continue;
                const uint32_t kv_lo = spotlight_gqa_window_lo(q_pos, a.window);
                if (k_pos < kv_lo) continue;
                const float lse_val = lse[static_cast<uint64_t>(qi) * num_q + h];
                if (lse_val <= -1.0e29f) continue;

                const float tau = spotlight_gqa_query_tau(q_pos, a.q_log_alpha, a.q_log_n_floor);
                const SpotlightQRegs<HeadDim> qr = load_spotlight_q<HeadDim>(a, qi, h, lane, is_fp16);
                const float score_l2 = dot_spotlight_qk_l2<HeadDim>(qr, kr, is_fp16, head_scale_l2 * tau);
                if (lane == 0u) {
                    acc = fmaf(hw_exp2_f32(score_l2 - lse_val), w, acc);
                }
            }
        }
    }

    if (lane == 0u) {
        const uint64_t out_off = weighted
            ? static_cast<uint64_t>(kp)
            : (static_cast<uint64_t>(h_single) * a.ctx_len + kp);
        G_PTR(float) out_scores = reinterpret_cast<G_PTR(float)>(a.out_scores_va);
        out_scores[out_off] += acc * a.inv_q_total;
    }
}

} // namespace hix2_kir

extern "C" __global__ __launch_bounds__(32)
void hix2_spotlight_gqa_lse_f16(Hix2SpotlightGqaArgs a) {
    if (!hix2_kir::spotlight_gqa_valid_common(a)) return;
    switch (a.head_dim) {
        case 64u:  hix2_kir::spotlight_gqa_lse_body<64u>(a);  break;
        case 128u: hix2_kir::spotlight_gqa_lse_body<128u>(a); break;
        case 256u: hix2_kir::spotlight_gqa_lse_body<256u>(a); break;
        default: break;
    }
}

extern "C" __global__ __launch_bounds__(32)
void hix2_spotlight_gqa_accum_f16(Hix2SpotlightGqaArgs a) {
    if (!hix2_kir::spotlight_gqa_valid_common(a)) return;
    if (a.ctx_len == 0u || a.out_scores_va == 0ull) return;
    switch (a.head_dim) {
        case 64u:  hix2_kir::spotlight_gqa_accum_body<64u>(a);  break;
        case 128u: hix2_kir::spotlight_gqa_accum_body<128u>(a); break;
        case 256u: hix2_kir::spotlight_gqa_accum_body<256u>(a); break;
        default: break;
    }
}
