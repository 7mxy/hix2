#pragma once
// Shared HIX2-KIR RDNA2/RDNA3 Wave32 MoE router score, softmax, and top-k selection primitives.

#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_reduce.h"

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
            const bool valid = (be < ne);
            const uint32_t sel_id = valid ? be : 0u;
            const float w_sel = valid ? (HasBias ? s_scores[be] : bv) : 0.0f;
            if constexpr (AlwaysNorm) {
                out_ids[k] = sel_id;
                out_wts[k] = w_sel;
                sum_r += w_sel;
            } else {
                if (k < top_k) {
                    out_ids[k] = sel_id;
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
        if (lane == 0u) {
            const bool valid = (be < ne);
            const uint32_t sel_id = valid ? be : 0u;
            const float w_sel = valid ? (HasBias ? s_scores[be] : bv) : 0.0f;
            if constexpr (AlwaysNorm) {
                out_ids[k] = sel_id;
                out_wts[k] = w_sel;
                sum_r += w_sel;
            } else {
                if (k < top_k) {
                    out_ids[k] = sel_id;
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
        const float ex = (j < n_chunks && e < ne) ? hw_exp2_f32((p_reg[j] - max_v) * HIX2_LOG2E) : 0.0f;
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
    if (sel_k <= 8u && top_k <= 8u) {
        uint32_t sel_ids[8];
        float sel_wts[8];
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t e = j * 32u + lane;
            if (j >= n_chunks || e >= ne) p_reg[j] = -1.0e30f;
        }
        for (uint32_t k = 0u; k < sel_k; ++k) {
            float bv = -1.0e30f;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                if (((used_mask >> j) & 1u) == 0u) {
                    bv = fmaxf(bv, p_reg[j]);
                }
            }
            bv = hix2_wave_max_f32(bv);
            uint32_t be = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = static_cast<uint32_t>(__ballot(
                    (((used_mask >> j) & 1u) == 0u && p_reg[j] == bv) ? 1 : 0));
                if (m != 0u) {
                    be = j * 32u + static_cast<uint32_t>(__ffs(m) - 1);
                    if ((be & 31u) == lane) used_mask |= (1u << j);
                    break;
                }
            }
            // Guard against all-NaN logits leaving be=0xFFFFFFFFu (which crashes/hangs downstream MoE routing).
            const bool valid = (be < ne);
            const uint32_t sel_id = valid ? be : 0u;
            const float sel_wt = valid ? bv : 0.0f;
            // Use constant-index select so LLVM emits v_cndmask instead of forbidden v_movrel.
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                if (kk == k) {
                    sel_ids[kk] = sel_id;
                    sel_wts[kk] = sel_wt;
                }
            }
            if (k < top_k) sum_r += sel_wt;
            if (k < alpha_k) sum_k += sel_wt;
        }
        if (lane == 0u) {
            float mult = 1.0f;
            if (norm_topk) {
                const float denom = (alpha_k > 0u) ? sum_k : sum_r;
                mult = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            } else if (alpha_k > 0u) {
                mult = (sum_k > 0.0f) ? (sum_r / sum_k) : 1.0f;
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (k < top_k) {
                    out_ids[k] = sel_ids[k];
                    out_wts[k] = sel_wts[k] * mult;
                }
            }
        }
        return;
    }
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
            const bool valid = (be < ne);
            const uint32_t sel_id = valid ? be : 0u;
            const float sel_wt = valid ? bv : 0.0f;
            if (k < top_k) {
                out_ids[k] = sel_id;
                out_wts[k] = sel_wt;
                sum_r += sel_wt;
            }
            if (k < alpha_k) {
                sum_k += sel_wt;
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

// Atomic-free, deterministic Wave32-portable MoE unique-group builder for
// hix2_fitq2_<code>_gemv_a8_grouped[_m4]. Packs up to 8 (xrow, out_pid) pairs
// per expert into Hix2MoeUniqueGroup chunks in ascending (eid, pair) order.
// Uses hix2_kir::kTargetArch.wave_size + hix2_kir::kir_bpermute_lane for an
// exact exclusive prefix sum across the CTA (zero atomicAdd, zero raw threadIdx).
template <uint32_t kThreads = 256u>
__device__ __forceinline__ void build_moe_unique_groups_cta(
    uint32_t tid,
    G_CPTR(uint32_t) rids_g,
    G_PTR(Hix2MoeUniqueGroup) dst_g,
    G_PTR(uint32_t) num_uniq_g,
    uint32_t m_batch,
    uint32_t top_k,
    uint32_t expert_mod,
    uint32_t max_groups,
    uint32_t* lds_rids,
    uint32_t* lds_wave_totals) {
    constexpr uint32_t kWave = hix2_kir::kTargetArch.wave_size;
    constexpr uint32_t kWaves = kThreads / kWave;
    static_assert((kThreads % kWave) == 0u && kWaves <= kWave, "kThreads must be <= kWave^2 and multiple of wave_size");

    const uint32_t pairs = m_batch * top_k;
    if (pairs == 0u || pairs > kThreads || top_k == 0u || expert_mod == 0u || expert_mod > kThreads || max_groups == 0u) {
        if (tid == 0u) {
            *num_uniq_g = 0u;
        }
        return;
    }

    const uint32_t wave = tid / kWave;
    const uint32_t lane = tid & (kWave - 1u);

    if (tid < pairs) {
        const uint32_t raw_rid = rids_g[tid];
        lds_rids[tid] = (raw_rid == HIX2_MOE_SKIP_EID) ? 0xFFFFFFFFu : (raw_rid % expert_mod);
    }
    __syncthreads();

    uint32_t my_hits = 0u;
    if (tid < expert_mod) {
        for (uint32_t p = 0u; p < pairs; ++p) {
            if (lds_rids[p] == tid) {
                my_hits += 1u;
            }
        }
    }
    const uint32_t my_groups = (my_hits + 7u) >> 3;

    // Intra-wave inclusive prefix sum via hix2_kir::kir_bpermute_lane.
    uint32_t wave_inc = my_groups;
    #pragma unroll
    for (uint32_t d = 1u; d < kWave; d <<= 1) {
        const uint32_t prev = hix2_kir::kir_bpermute_lane((lane - d) & (kWave - 1u), wave_inc);
        if (lane >= d) {
            wave_inc += prev;
        }
    }
    if (lane == (kWave - 1u)) {
        lds_wave_totals[wave] = wave_inc;
    }
    __syncthreads();

    // Cross-wave exclusive prefix sum (all threads compute identically from LDS).
    uint32_t wave_excl = 0u;
    uint32_t total_groups = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < kWaves; ++w) {
        const uint32_t wt = lds_wave_totals[w];
        if (w < wave) {
            wave_excl += wt;
        }
        total_groups += wt;
    }
    const uint32_t my_base = wave_excl + wave_inc - my_groups;

    if (tid < expert_mod && my_groups > 0u) {
        uint8_t cur_xr[8];
        uint8_t cur_op[8];
        uint32_t cnt = 0u;
        uint32_t gi = my_base;
        for (uint32_t p = 0u; p < pairs; ++p) {
            if (lds_rids[p] != tid) continue;
            cur_xr[cnt] = static_cast<uint8_t>(p / top_k);
            cur_op[cnt] = static_cast<uint8_t>(p);
            cnt += 1u;
            if (cnt == 8u) {
                if (gi < max_groups) {
                    Hix2MoeUniqueGroup g;
                    g.eid = tid;
                    g.count = 8u;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        g.xrow[i] = cur_xr[i];
                        g.out_pid[i] = cur_op[i];
                    }
                    dst_g[gi] = g;
                }
                gi += 1u;
                cnt = 0u;
            }
        }
        if (cnt > 0u && gi < max_groups) {
            Hix2MoeUniqueGroup g;
            g.eid = tid;
            g.count = cnt;
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                g.xrow[i] = (i < cnt) ? cur_xr[i] : 0u;
                g.out_pid[i] = (i < cnt) ? cur_op[i] : 0u;
            }
            dst_g[gi] = g;
        }
    }

    if (tid == 0u) {
        *num_uniq_g = (total_groups < max_groups) ? total_groups : max_groups;
    }
}

// 4-way load-overlapped FP16 router dot product for single-token (M=1) decode.
// Gating `USE_SLC` via `hix2_kir::kTargetArch.has_mall()` avoids non-temporal load
// overhead on RDNA1 while preserving RDNA2/RDNA3 Infinity Cache streaming.
template <uint32_t USE_SLC>
__device__ __forceinline__ float router_logits_m1_u4(
    G_CPTR(uint4) x0,
    G_CPTR(uint4) gw4,
    uint32_t h_v4,
    uint32_t lane) {
    float acc = 0.0f;
    uint32_t v = lane;
    for (; v + 96u < h_v4; v += 128u) {
        const uint4 g0 = hix2_load_uint4_slc(&gw4[v], USE_SLC);
        const uint4 g1 = hix2_load_uint4_slc(&gw4[v + 32u], USE_SLC);
        const uint4 g2 = hix2_load_uint4_slc(&gw4[v + 64u], USE_SLC);
        const uint4 g3 = hix2_load_uint4_slc(&gw4[v + 96u], USE_SLC);
        const uint4 q0 = x0[v];
        const uint4 q1 = x0[v + 32u];
        const uint4 q2 = x0[v + 64u];
        const uint4 q3 = x0[v + 96u];
        acc = hix2_dot2_u32(q0.x, g0.x, acc);
        acc = hix2_dot2_u32(q0.y, g0.y, acc);
        acc = hix2_dot2_u32(q0.z, g0.z, acc);
        acc = hix2_dot2_u32(q0.w, g0.w, acc);
        acc = hix2_dot2_u32(q1.x, g1.x, acc);
        acc = hix2_dot2_u32(q1.y, g1.y, acc);
        acc = hix2_dot2_u32(q1.z, g1.z, acc);
        acc = hix2_dot2_u32(q1.w, g1.w, acc);
        acc = hix2_dot2_u32(q2.x, g2.x, acc);
        acc = hix2_dot2_u32(q2.y, g2.y, acc);
        acc = hix2_dot2_u32(q2.z, g2.z, acc);
        acc = hix2_dot2_u32(q2.w, g2.w, acc);
        acc = hix2_dot2_u32(q3.x, g3.x, acc);
        acc = hix2_dot2_u32(q3.y, g3.y, acc);
        acc = hix2_dot2_u32(q3.z, g3.z, acc);
        acc = hix2_dot2_u32(q3.w, g3.w, acc);
    }
    for (; v < h_v4; v += 32u) {
        const uint4 gq = hix2_load_uint4_slc(&gw4[v], USE_SLC);
        const uint4 xq = x0[v];
        acc = hix2_dot2_u32(xq.x, gq.x, acc);
        acc = hix2_dot2_u32(xq.y, gq.y, acc);
        acc = hix2_dot2_u32(xq.z, gq.z, acc);
        acc = hix2_dot2_u32(xq.w, gq.w, acc);
    }
    return acc;
}

}  // namespace hix2_kir_moe_router
