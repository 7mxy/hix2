// HIX2-KIR: Hy4.1-Flash Compressed Indexer (compress_ratio=4, FP32 gated pool,
// 16-head ReLU-weighted scoring, causal top-511 prior groups + own-group expansion).
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"

// FP32 gated pooling of `compress_ratio` token keys -> one compressed group key [head_dim].
//   values[r] = W_val @ token_k[r], gates[r] = W_gate @ token_k[r] + intra_group_ape[r]
//   pooled = sum_r (values[r] * softmax_r(gates[r]))
//   out = key_norm(pooled)
// Grid: (n_groups, 1, 1), Block: (128, 1, 1) (1 thread per head_dim channel, fixed ratio=4)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_indexer_pool_gated(Hix2Hy41IndexerArgs a) {
    const uint32_t g = static_cast<uint32_t>(blockIdx.x);
    if (g >= a.n_groups) return;
    const uint32_t d = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = d >> 5;
    const uint32_t lane = d & 31u;
    const uint32_t D = a.head_dim;
    const uint32_t R = a.compress_ratio;
    if (R == 0u || R > 4u || d >= D) return;

    __shared__ float s_tk[4][129];
    __shared__ float s_red[4];
    __shared__ float s_rstd;

    G_CPTR(uint16_t) tk_base = reinterpret_cast<G_CPTR(uint16_t)>(a.token_k_va) +
        static_cast<uint64_t>(g) * R * D;
    for (uint32_t r = 0u; r < R && r < 4u; ++r) {
        s_tk[r][d] = hix2_kir::f16_bits_to_f32(tk_base[static_cast<uint64_t>(r) * D + d]);
    }
    __syncthreads();

    G_CPTR(float) wv_row = reinterpret_cast<G_CPTR(float)>(a.val_proj_f32_va) + static_cast<uint64_t>(d) * D;
    G_CPTR(float) wg_row = reinterpret_cast<G_CPTR(float)>(a.gate_proj_f32_va) + static_cast<uint64_t>(d) * D;
    G_CPTR(float) ape = reinterpret_cast<G_CPTR(float)>(a.ape_f32_va);
    G_CPTR(float) knorm = reinterpret_cast<G_CPTR(float)>(a.key_norm_f32_va);

    // Compute per-slot value & gate in scalars (fixed R=4 avoids dynamic array / v_movrel).
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float g0 = ape[d], g1 = (R > 1u) ? ape[D + d] : -3.402823466e+38f;
    float g2 = (R > 2u) ? ape[2u * D + d] : -3.402823466e+38f;
    float g3 = (R > 3u) ? ape[3u * D + d] : -3.402823466e+38f;

    for (uint32_t k = 0u; k < D; ++k) {
        const float wvk = wv_row[k];
        const float wgk = wg_row[k];
        if (R > 0u) { const float x = s_tk[0][k]; v0 = fmaf(wvk, x, v0); g0 = fmaf(wgk, x, g0); }
        if (R > 1u) { const float x = s_tk[1][k]; v1 = fmaf(wvk, x, v1); g1 = fmaf(wgk, x, g1); }
        if (R > 2u) { const float x = s_tk[2][k]; v2 = fmaf(wvk, x, v2); g2 = fmaf(wgk, x, g2); }
        if (R > 3u) { const float x = s_tk[3][k]; v3 = fmaf(wvk, x, v3); g3 = fmaf(wgk, x, g3); }
    }

    const float gmax = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = (R > 0u) ? hw_exp2_f32((g0 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float e1 = (R > 1u) ? hw_exp2_f32((g1 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float e2 = (R > 2u) ? hw_exp2_f32((g2 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float e3 = (R > 3u) ? hw_exp2_f32((g3 - gmax) * hix2_kir::kLog2e) : 0.0f;
    const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled = (v0 * e0 + v1 * e1 + v2 * e2 + v3 * e3) * inv_s;

    const float w_sq = hix2_kir::wave_sum_f32(pooled * pooled);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (d == 0u) {
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_rstd = rsqrtf(tot / static_cast<float>(D) + a.eps);
    }
    __syncthreads();

    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.k_grp_va) + static_cast<uint64_t>(g) * D;
    out[d] = hix2_kir::f32_to_f16_bits_rn(pooled * s_rstd * knorm[d]);
}

// 16-head ReLU-weighted compressed group scoring:
//   score[m, g] = sum_h (head_w[m, h] * scale) * ReLU(dot(q_idx[m, h, :], k_grp[g, :]))
// Grid: ((n_groups + 3) / 4, m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void hix2_hy41_indexer_score_16h(Hix2Hy41IndexerArgs a) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = static_cast<uint32_t>(blockIdx.x) * 4u + wave;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (m >= a.m_tokens) return;

    const uint32_t D = a.head_dim;
    const uint32_t H = a.n_heads;
    const uint32_t q_pos = a.query_pos_base + m;
    const uint32_t own_grp = q_pos / a.compress_ratio;
    G_PTR(float) scores = reinterpret_cast<G_PTR(float)>(a.scores_f32_va) + static_cast<uint64_t>(m) * a.n_groups;
    const float scale = rsqrtf(static_cast<float>(H)) * rsqrtf(static_cast<float>(D));
    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_idx_va) + static_cast<uint64_t>(m) * H * D;
    G_CPTR(uint16_t) hw = reinterpret_cast<G_CPTR(uint16_t)>(a.head_w_va) + static_cast<uint64_t>(m) * H;

    // Fast Wave32 path for D=128, H<=16: cooperatively stage q_idx + head_w*scale once in LDS
    // (before any divergent early exit), load k_grp[g] ONCE per lane via uint2 (16x fewer global
    // key loads), and compute inner products with packed v_dot2_f32_f16 (kir_dot2_f16).
    const bool fast_d128 = (D == 128u) && (H <= 16u) &&
        ((a.k_grp_va & 7ull) == 0ull) && ((a.q_idx_va & 15ull) == 0ull);
    if (fast_d128) {
        __shared__ __attribute__((aligned(16))) uint32_t s_q[16][64];
        __shared__ float s_hw[16];

        const uint32_t total_q4 = H * 16u;  // 16 uint4s (128 f16) per head
        G_CPTR(uint4) q4_g = reinterpret_cast<G_CPTR(uint4)>(q_base);
        uint4* sq4 = reinterpret_cast<uint4*>(&s_q[0][0]);
        for (uint32_t idx = tid; idx < total_q4; idx += 128u) {
            sq4[idx] = q4_g[idx];
        }
        if (tid < H) {
            s_hw[tid] = hix2_kir::f16_bits_to_f32(hw[tid]) * scale;
        }
        __syncthreads();

        if (g >= a.n_groups) return;
        if (g >= own_grp) {
            if (lane == 0u) scores[g] = -3.402823466e+38f;
            return;
        }

        G_CPTR(uint2) kg_v2 = reinterpret_cast<G_CPTR(uint2)>(
            reinterpret_cast<G_CPTR(uint16_t)>(a.k_grp_va) + static_cast<uint64_t>(g) * 128u);
        const uint2 kg = kg_v2[lane];
        float total = 0.0f;
        for (uint32_t h = 0u; h < H; ++h) {
            const uint2 qv = *reinterpret_cast<const uint2*>(&s_q[h][lane * 2u]);
            float dot = hix2_kir::kir_dot2_f16(qv.x, kg.x, 0.0f);
            dot = hix2_kir::kir_dot2_f16(qv.y, kg.y, dot);
            dot = hix2_kir::wave_sum_f32(dot);
            if (lane == 0u) {
                const float r = (dot > 0.0f) ? dot : 0.0f;
                total = fmaf(s_hw[h], r, total);
            }
        }
        if (lane == 0u) scores[g] = total;
        return;
    }

    if (g >= a.n_groups) return;
    if (g >= own_grp) {
        if (lane == 0u) scores[g] = -3.402823466e+38f;
        return;
    }

    G_CPTR(uint16_t) kg = reinterpret_cast<G_CPTR(uint16_t)>(a.k_grp_va) + static_cast<uint64_t>(g) * D;
    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
        G_CPTR(uint16_t) qh = q_base + static_cast<uint64_t>(h) * D;
        float dot = 0.0f;
        for (uint32_t d = lane; d < D; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(qh[d]), hix2_kir::f16_bits_to_f32(kg[d]), dot);
        }
        dot = hix2_kir::wave_sum_f32(dot);
        if (lane == 0u) {
            const float r = (dot > 0.0f) ? dot : 0.0f;
            total = fmaf(hix2_kir::f16_bits_to_f32(hw[h]) * scale, r, total);
        }
    }
    if (lane == 0u) scores[g] = total;
}

// Causal group top-k selection (prior groups < own_group) expanded to token indices,
// unconditionally appending all causal tokens in own_group (-1 padded to group_topk * ratio).
// Exact 4-pass 256-bin IEEE-754 order-preserving radix select: O(5 * n_groups) scans
// instead of O(511 * n_groups) (~102x fewer global reads at 262K!), deterministic tie-breaks.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_indexer_select_groups(Hix2Hy41IndexerArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    const uint32_t q_pos = a.query_pos_base + m;
    const uint32_t own_grp = q_pos / a.compress_ratio;
    const uint32_t prior_k = (a.group_topk > 0u) ? (a.group_topk - 1u) : 0u;
    const uint32_t budget = a.group_topk * a.compress_ratio;
    const uint32_t valid_prior = (own_grp < a.n_groups) ? own_grp : a.n_groups;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_sel_key[512];
    __shared__ uint32_t s_sel_grp[512];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_emit;

    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(a.scores_f32_va) + static_cast<uint64_t>(m) * a.n_groups;
    G_PTR(int32_t) out = reinterpret_cast<G_PTR(int32_t)>(a.out_idx_i32_va) + static_cast<uint64_t>(m) * budget;

    const uint32_t cap_picks = (prior_k < 512u) ? prior_k : 512u;
    const uint32_t picks = (cap_picks < valid_prior) ? cap_picks : valid_prior;
    if (picks > 0u && valid_prior <= cap_picks) {
        // Fast path: every prior group fits in budget — deterministic ascending group order.
        for (uint32_t g = tid; g < valid_prior; g += 256u) {
            const uint32_t base_tok = g * a.compress_ratio;
            for (uint32_t r = 0u; r < a.compress_ratio; ++r) {
                out[g * a.compress_ratio + r] = static_cast<int32_t>(base_tok + r);
            }
        }
    } else if (picks > 0u) {
        auto score_to_key = [](float s) -> uint32_t {
            uint32_t bits = __float_as_uint(s);
            // Integer NaN guard (immune to -ffast-math / -Wnan-infinity-disabled).
            if (((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u)) {
                bits = 0xFF7FFFFFu;  // -FLT_MAX
            }
            return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
        };

        if (tid == 0u) {
            s_prefix = 0u;
            s_rem = picks;
            s_emit = 0u;
        }
        __syncthreads();

        uint32_t mask = 0u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            for (uint32_t g = tid; g < valid_prior; g += 256u) {
                const uint32_t key = score_to_key(scores[g]);
                if ((key & mask) == pref) {
                    const uint32_t bin = (key >> shift) & 0xFFu;
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t acc = 0u;
                uint32_t chosen = 0u;
                const uint32_t rem = s_rem;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (acc + c >= rem) {
                        chosen = static_cast<uint32_t>(b);
                        s_rem = rem - acc;
                        break;
                    }
                    acc += c;
                }
                s_prefix = pref | (chosen << shift);
            }
            mask |= (0xFFu << shift);
            __syncthreads();
        }

        const uint32_t thresh_key = s_prefix;
        // Pass 1: gather ALL strictly greater groups (guaranteed <= picks - 1) into LDS.
        for (uint32_t g = tid; g < valid_prior; g += 256u) {
            const uint32_t k = score_to_key(scores[g]);
            if (k > thresh_key) {
                const uint32_t slot = atomicAdd(&s_emit, 1u);
                if (slot < picks) {
                    s_sel_key[slot] = k;
                    s_sel_grp[slot] = g;
                }
            }
        }
        __syncthreads();
        // Pass 2: deterministic ascending-index fill for ties == thresh_key (single thread, exact).
        if (tid == 0u) {
            uint32_t emit = s_emit;
            for (uint32_t g = 0u; g < valid_prior && emit < picks; ++g) {
                if (score_to_key(scores[g]) == thresh_key) {
                    s_sel_key[emit] = thresh_key;
                    s_sel_grp[emit] = g;
                    ++emit;
                }
            }
            s_emit = emit;
        }
        __syncthreads();

        // Pad LDS tail to 512 with sentinel (key=0, grp=0xFFFFFFFF) for bitonic sort.
        for (uint32_t i = tid; i < 512u; i += 256u) {
            if (i >= picks) {
                s_sel_key[i] = 0u;
                s_sel_grp[i] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();

        // Deterministic bitonic sort in LDS: descending score key, ascending group index.
        for (uint32_t size = 2u; size <= 512u; size <<= 1) {
            for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                const uint32_t i = tid;
                const uint32_t pos = 2u * stride * (i / stride) + (i % stride);
                const uint32_t ixj = pos + stride;
                const bool desc = ((pos & size) == 0u);
                const uint32_t ka = s_sel_key[pos], ga = s_sel_grp[pos];
                const uint32_t kb = s_sel_key[ixj], gb = s_sel_grp[ixj];
                const bool a_before_b = (ka > kb) || (ka == kb && ga < gb);
                const bool do_swap = desc ? !a_before_b : a_before_b;
                if (do_swap) {
                    s_sel_key[pos] = kb; s_sel_grp[pos] = gb;
                    s_sel_key[ixj] = ka; s_sel_grp[ixj] = ga;
                }
                __syncthreads();
            }
        }

        // Emit sorted groups deterministically into out[].
        for (uint32_t i = tid; i < picks; i += 256u) {
            const uint32_t base_tok = s_sel_grp[i] * a.compress_ratio;
            for (uint32_t r = 0u; r < a.compress_ratio; ++r) {
                out[i * a.compress_ratio + r] = static_cast<int32_t>(base_tok + r);
            }
        }
        __syncthreads();
    }

    // Pad unused prior slots with -1.
    for (uint32_t idx = picks * a.compress_ratio + tid; idx < prior_k * a.compress_ratio; idx += 256u) {
        out[idx] = -1;
    }
    // Always append causal tokens in query's own group.
    if (tid < a.compress_ratio) {
        const uint32_t tok = own_grp * a.compress_ratio + tid;
        out[prior_k * a.compress_ratio + tid] = (tok <= q_pos) ? static_cast<int32_t>(tok) : -1;
    }
}
