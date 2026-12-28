#pragma once
// Shared HIX2-KIR RDNA2/RDNA3 Wave32 MoE router score, softmax, and top-k selection primitives.

#include "hix2_abi.h"
#include "hix2_common.h"

namespace hix2_kir_moe_router {

__device__ __forceinline__ void decode_norm_flags(
    uint32_t norm_flags,
    uint32_t ne,
    uint32_t top_k,
    bool& norm_topk,
    uint32_t& alpha_k,
    uint32_t& sel_k) {
    norm_topk = (norm_flags & HIX2_QWEN4_ROUTER_NORM_BIT) != 0u;
    const uint32_t alpha_k_raw =
        (norm_flags & HIX2_QWEN4_ROUTER_ALPHA_K_MASK) >> HIX2_QWEN4_ROUTER_ALPHA_K_SHIFT;
    alpha_k = (alpha_k_raw > ne) ? ne : alpha_k_raw;
    sel_k = (alpha_k > top_k) ? alpha_k : top_k;
}

template <typename WtPtr>
__device__ __forceinline__ void finalize_topk_weights_lane0(
    WtPtr out_wts,
    uint32_t top_k,
    bool norm_topk,
    uint32_t alpha_k,
    float sum_r,
    float sum_k) {
    if (norm_topk) {
        const float denom = (alpha_k > 0u) ? sum_k : sum_r;
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_wts[k] *= inv;
        }
    } else if (alpha_k > 0u) {
        const float alpha = (sum_k > 0.0f) ? (sum_r / sum_k) : 1.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_wts[k] *= alpha;
        }
    }
}

__device__ __forceinline__ void wave_argmax_32(float& bv, uint32_t& bi) {
    hix2_argmax_step<16>(bv, bi);
    hix2_argmax_step<8>(bv, bi);
    hix2_argmax_step<4>(bv, bi);
    hix2_argmax_step<2>(bv, bi);
    hix2_argmax_step<1>(bv, bi);
}

template <bool HasBias, bool AlwaysNorm, typename IdPtr, typename WtPtr, typename BiasPtr>
__device__ __forceinline__ void topk_select_lds_wave32(
    float* s_scores,
    BiasPtr bias,
    IdPtr out_ids,
    WtPtr out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t lane,
    uint32_t norm_topk_prob,
    float route_scale) {
    bool norm_topk = false;
    uint32_t alpha_k = 0u;
    uint32_t sel_k = top_k;
    if constexpr (!AlwaysNorm) {
        decode_norm_flags(norm_topk_prob, ne, top_k, norm_topk, alpha_k, sel_k);
    }

    uint32_t used_mask = 0u;
    float sum_r = 0.0f;
    float sum_k = 0.0f;
    const uint32_t n_chunks = (ne + 31u) >> 5;
    for (uint32_t k = 0u; k < sel_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < n_chunks; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float key = HasBias ? (s_scores[e] + bias[e]) : s_scores[e];
                if (key > bv || (key == bv && e < be)) {
                    bv = key;
                    be = e;
                }
            }
        }
        wave_argmax_32(bv, be);
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            const float w_sel = HasBias ? s_scores[be] : bv;
            if constexpr (AlwaysNorm) {
                out_ids[k] = be;
                out_wts[k] = w_sel;
                sum_r += w_sel;
            } else {
                if (k < top_k) {
                    out_ids[k] = be;
                    out_wts[k] = w_sel;
                    sum_r += w_sel;
                }
                if (k < alpha_k) {
                    sum_k += w_sel;
                }
            }
        }
    }
    if constexpr (AlwaysNorm) {
        if (lane == 0u) {
            const float inv = route_scale / (sum_r + 1.0e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                out_wts[k] *= inv;
            }
        }
    } else if (lane == 0u) {
        finalize_topk_weights_lane0(out_wts, top_k, norm_topk, alpha_k, sum_r, sum_k);
    }
}

// Register-cached Wave32 top-k selector for ne <= 256 (falls back to LDS path when ne > 256).
// Loads s_scores[e] (+ bias[e]) once per lane across up to 8 chunks, avoiding top_k redundant
// global bias reads and LDS score scans while preserving exact lower-index tie-breaking.
template <bool HasBias, bool AlwaysNorm, typename IdPtr, typename WtPtr, typename BiasPtr>
__device__ __forceinline__ void topk_select_reg_wave32(
    float* s_scores,
    BiasPtr bias,
    IdPtr out_ids,
    WtPtr out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t lane,
    uint32_t norm_topk_prob,
    float route_scale) {
    if (ne > 256u) {
        topk_select_lds_wave32<HasBias, AlwaysNorm>(
            s_scores, bias, out_ids, out_wts, ne, top_k, lane, norm_topk_prob, route_scale);
        return;
    }

    bool norm_topk = false;
    uint32_t alpha_k = 0u;
    uint32_t sel_k = top_k;
    if constexpr (!AlwaysNorm) {
        decode_norm_flags(norm_topk_prob, ne, top_k, norm_topk, alpha_k, sel_k);
    }

    const uint32_t n_chunks = (ne + 31u) >> 5;
    float sb[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        sb[j] = (j < n_chunks && e < ne)
            ? (HasBias ? (s_scores[e] + bias[e]) : s_scores[e])
            : -1.0e30f;
    }

    uint32_t used_mask = 0u;
    float sum_r = 0.0f;
    float sum_k = 0.0f;
    for (uint32_t k = 0u; k < sel_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            if (j < n_chunks && e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float key = sb[j];
                if (key > bv || (key == bv && e < be)) {
                    bv = key;
                    be = e;
                }
            }
        }
        wave_argmax_32(bv, be);
        if ((be & 31u) == lane && (be >> 5) < 8u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u && be < ne) {
            const float w_sel = HasBias ? s_scores[be] : bv;
            if constexpr (AlwaysNorm) {
                out_ids[k] = be;
                out_wts[k] = w_sel;
                sum_r += w_sel;
            } else {
                if (k < top_k) {
                    out_ids[k] = be;
                    out_wts[k] = w_sel;
                    sum_r += w_sel;
                }
                if (k < alpha_k) {
                    sum_k += w_sel;
                }
            }
        }
    }
    if constexpr (AlwaysNorm) {
        if (lane == 0u) {
            const float inv = route_scale / (sum_r + 1.0e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                out_wts[k] *= inv;
            }
        }
    } else if (lane == 0u) {
        finalize_topk_weights_lane0(out_wts, top_k, norm_topk, alpha_k, sum_r, sum_k);
    }
}

__device__ __forceinline__ void softmax_lds_wave32(
    float* s_logits,
    uint32_t ne,
    uint32_t lane) {
    const uint32_t n_chunks = (ne + 31u) >> 5;
    float max_v = -1.0e30f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) max_v = fmaxf(max_v, s_logits[e]);
    }
    max_v = hix2_wave_max_f32(max_v);

    float sum_exp = 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) {
            const float ex = expf(s_logits[e] - max_v);
            s_logits[e] = ex;
            sum_exp += ex;
        }
    }
    sum_exp = hix2_wave_sum_f32(sum_exp);
    const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint32_t j = 0u; j < n_chunks; ++j) {
        const uint32_t e = j * 32u + lane;
        if (e < ne) s_logits[e] *= inv_exp;
    }
}

template <typename SrcPtr, typename IdPtr, typename WtPtr>
__device__ __forceinline__ void softmax_topk_reg_wave32(
    SrcPtr src,
    IdPtr out_ids,
    WtPtr out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane) {
    const uint32_t n_chunks = (ne + 31u) >> 5;
    float p_reg[8];
    float max_v = -1.0e30f;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        const float v = (j < n_chunks && e < ne) ? src[e] : -1.0e30f;
        p_reg[j] = v;
        max_v = fmaxf(max_v, v);
    }
    max_v = hix2_wave_max_f32(max_v);

    float sum_exp = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t e = j * 32u + lane;
        const float ex = (j < n_chunks && e < ne) ? expf(p_reg[j] - max_v) : 0.0f;
        p_reg[j] = ex;
        sum_exp += ex;
    }
    sum_exp = hix2_wave_sum_f32(sum_exp);
    const float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        p_reg[j] *= inv_exp;
    }

    bool norm_topk = false;
    uint32_t alpha_k = 0u;
    uint32_t sel_k = top_k;
    decode_norm_flags(norm_topk_prob, ne, top_k, norm_topk, alpha_k, sel_k);

    uint32_t used_mask = 0u;
    float sum_r = 0.0f;
    float sum_k = 0.0f;
    for (uint32_t k = 0u; k < sel_k; ++k) {
        float bv = -1.0e30f;
        uint32_t be = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            if (j < n_chunks && e < ne && ((used_mask >> j) & 1u) == 0u) {
                const float p = p_reg[j];
                if (p > bv || (p == bv && e < be)) {
                    bv = p;
                    be = e;
                }
            }
        }
        wave_argmax_32(bv, be);
        if ((be & 31u) == lane && (be >> 5) < 16u) {
            used_mask |= (1u << (be >> 5));
        }
        if (lane == 0u) {
            if (k < top_k) {
                out_ids[k] = be;
                out_wts[k] = bv;
                sum_r += bv;
            }
            if (k < alpha_k) {
                sum_k += bv;
            }
        }
    }
    if (lane == 0u) {
        finalize_topk_weights_lane0(out_wts, top_k, norm_topk, alpha_k, sum_r, sum_k);
    }
}

template <bool UseRegFastPath = true, typename IdPtr, typename WtPtr>
__device__ __forceinline__ void softmax_topk_lds_wave32(
    float* s_logits,
    IdPtr out_ids,
    WtPtr out_wts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane) {
    if constexpr (UseRegFastPath) {
        if (ne <= 256u) {
            softmax_topk_reg_wave32(s_logits, out_ids, out_wts, ne, top_k, norm_topk_prob, lane);
            return;
        }
    }
    softmax_lds_wave32(s_logits, ne, lane);
    topk_select_lds_wave32<false, false>(
        s_logits, static_cast<const float*>(nullptr), out_ids, out_wts,
        ne, top_k, lane, norm_topk_prob, 1.0f);
}

template <bool CanX2 = false, typename XPtr>
__device__ __forceinline__ void sigmoid_router_scores_wave(
    XPtr x_row,
    uint64_t w_router_va,
    float* s_scores,
    uint32_t H,
    uint32_t ne,
    uint32_t wave,
    uint32_t n_waves,
    uint32_t lane) {
    const bool can_w4 = ((H & 3u) == 0u) && ((w_router_va & 15ull) == 0ull);
    for (uint32_t e = wave; e < ne; e += n_waves) {
        float dot = 0.0f;
        if (can_w4) {
            G_CPTR(float4) w_row = reinterpret_cast<G_CPTR(float4)>(
                reinterpret_cast<G_CPTR(float)>(w_router_va) + static_cast<uint64_t>(e) * H);
            for (uint32_t h4 = lane; h4 < (H >> 2); h4 += 32u) {
                const float4 w4 = w_row[h4];
                float x0, x1, x2, x3;
                if constexpr (CanX2) {
                    const uint2 xv = reinterpret_cast<const uint2*>(x_row)[h4];
                    hix2_unpack_h2_word(xv.x, x0, x1);
                    hix2_unpack_h2_word(xv.y, x2, x3);
                } else {
                    const uint32_t h = h4 * 4u;
                    x0 = hix2_h_bits2f(x_row[h + 0u]);
                    x1 = hix2_h_bits2f(x_row[h + 1u]);
                    x2 = hix2_h_bits2f(x_row[h + 2u]);
                    x3 = hix2_h_bits2f(x_row[h + 3u]);
                }
                dot += x0 * w4.x + x1 * w4.y + x2 * w4.z + x3 * w4.w;
            }
        } else {
            G_CPTR(float) wr = reinterpret_cast<G_CPTR(float)>(w_router_va) + static_cast<uint64_t>(e) * H;
            for (uint32_t h = lane; h < H; h += 32u) {
                dot += hix2_h_bits2f(x_row[h]) * wr[h];
            }
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            s_scores[e] = 1.0f / (1.0f + expf(-dot));
        }
    }
}

}  // namespace hix2_kir_moe_router
