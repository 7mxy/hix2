#pragma once
// HIX2-KIR Clean-Room O(1) Constant-Memory KV-Cache Kernels (KirKvO1).
// Targets: RDNA1 (gfx1011), RDNA2 (gfx1030), RDNA3 (gfx1100) — Wave32, zero flat_*, zero v_movrel.
// Built on hix2_kir_tiles.h, hix2_kir_reduce.h, hix2_kir_math.h (pairs with hix2_kv_ring.h in Phase 2).

#include "hix2_kir_tiles.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_epilogue.h"
#include "common/hix2_kv_o1_abi.h"

#include <float.h>

namespace hix2_kir {

inline constexpr int kKvO1SalThreads = 256;
inline constexpr int kKvO1SalWaves = kKvO1SalThreads / kWaveSize;
inline constexpr int kKvO1FwThreads = 128;
inline constexpr int kKvO1FwWaves = kKvO1FwThreads / kWaveSize;
inline constexpr int kKvO1LmUpdateThreads = 128;
inline constexpr int kKvO1LmUpdateWaves = kKvO1LmUpdateThreads / kWaveSize;
inline constexpr int kKvO1LmScoreThreads = 256;
inline constexpr int kKvO1LmTopkThreads = 256;
inline constexpr int kKvO1LmTopkWaves = kKvO1LmTopkThreads / kWaveSize;
inline constexpr int kKvO1LmMergeThreads = 128;

__device__ __forceinline__ float kvo1_exp_f32(float x) {
    return hw_exp2_f32(x * kLog2e);
}

__device__ __forceinline__ float kvo1_sigmoid_stable_f32(float x) {
    if (x >= 0.0f) {
        const float e = kvo1_exp_f32(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = kvo1_exp_f32(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float kvo1_phi_positive_f32(float x) {
    return (x >= 0.0f) ? (x + 1.0f) : kvo1_exp_f32(x);
}

struct KvO1Top2State {
    float m1;
    uint32_t idx1;
    float m2;
    float sum_exp;
};

__device__ __forceinline__ KvO1Top2State kvo1_merge_top2(KvO1Top2State a, KvO1Top2State b) {
    if (a.sum_exp == 0.0f) return b;
    if (b.sum_exp == 0.0f) return a;
    KvO1Top2State out;
    if (b.m1 > a.m1 || (b.m1 == a.m1 && b.idx1 < a.idx1)) {
        out.m1 = b.m1;
        out.idx1 = b.idx1;
        out.m2 = fmaxf(a.m1, b.m2);
    } else {
        out.m1 = a.m1;
        out.idx1 = a.idx1;
        out.m2 = fmaxf(a.m2, b.m1);
    }
    const float sa = (a.m1 == out.m1) ? 1.0f : kvo1_exp_f32(a.m1 - out.m1);
    const float sb = (b.m1 == out.m1) ? 1.0f : kvo1_exp_f32(b.m1 - out.m1);
    out.sum_exp = a.sum_exp * sa + b.sum_exp * sb;
    return out;
}

template <int Mask>
__device__ __forceinline__ KvO1Top2State kvo1_shfl_merge_top2(KvO1Top2State st) {
    KvO1Top2State other;
    other.m1 = shfl_xor_f32<Mask>(st.m1);
    other.idx1 = shfl_xor_u32<Mask>(st.idx1);
    other.m2 = shfl_xor_f32<Mask>(st.m2);
    other.sum_exp = shfl_xor_f32<Mask>(st.sum_exp);
    return kvo1_merge_top2(st, other);
}

__device__ __forceinline__ void kvo1_salience_score_body(const Hix2KvO1SalienceArgs& args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.n_rows ||
        args.logits_va == 0ull ||
        args.out_salience_va == 0ull ||
        args.vocab_size == 0u) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t stride = (args.logits_stride >= args.vocab_size) ? args.logits_stride : args.vocab_size;

    const kir_gl<float, 1, 1, -1, -1, false> logits_gl(
        reinterpret_cast<G_CPTR(float)>(args.logits_va),
        1u, 1u, args.n_rows, args.vocab_size, stride);
    G_CPTR(float) logits_row = logits_gl.at(0u, 0u, row, 0u);

    KvO1Top2State st = { -INFINITY, 0u, -INFINITY, 0.0f };
    for (uint32_t i = tid; i < args.vocab_size; i += static_cast<uint32_t>(kKvO1SalThreads)) {
        const float x = logits_row[i];
        if (st.sum_exp == 0.0f) {
            st.m1 = x;
            st.idx1 = i;
            st.m2 = -INFINITY;
            st.sum_exp = 1.0f;
        } else if (x > st.m1) {
            st.sum_exp = st.sum_exp * kvo1_exp_f32(st.m1 - x) + 1.0f;
            st.m2 = st.m1;
            st.m1 = x;
            st.idx1 = i;
        } else {
            if (x > st.m2) st.m2 = x;
            st.sum_exp += kvo1_exp_f32(x - st.m1);
        }
    }

    st = kvo1_shfl_merge_top2<16>(st);
    st = kvo1_shfl_merge_top2<8>(st);
    st = kvo1_shfl_merge_top2<4>(st);
    st = kvo1_shfl_merge_top2<2>(st);
    st = kvo1_shfl_merge_top2<1>(st);

    __shared__ float s_m1[kKvO1SalWaves];
    __shared__ float s_m2[kKvO1SalWaves];
    __shared__ float s_sum[kKvO1SalWaves];
    __shared__ uint32_t s_idx[kKvO1SalWaves];
    if (lane == 0u) {
        s_m1[wave] = st.m1;
        s_m2[wave] = st.m2;
        s_sum[wave] = st.sum_exp;
        s_idx[wave] = st.idx1;
    }
    __syncthreads();

    if (tid == 0u) {
        KvO1Top2State g = { s_m1[0], s_idx[0], s_m2[0], s_sum[0] };
        #pragma unroll
        for (int w = 1; w < kKvO1SalWaves; ++w) {
            KvO1Top2State bw = { s_m1[w], s_idx[w], s_m2[w], s_sum[w] };
            g = kvo1_merge_top2(g, bw);
        }
        const float eps = fmaxf(args.eps, 1e-12f);
        const float log_z = g.m1 + logf(fmaxf(g.sum_exp, eps));
        float y_logit = g.m1;
        if (args.target_ids_va != 0ull) {
            G_CPTR(uint32_t) targets = reinterpret_cast<G_CPTR(uint32_t)>(args.target_ids_va);
            const uint32_t tok = targets[row];
            if (tok < args.vocab_size) {
                y_logit = logits_row[tok];
            }
        }
        const float surprisal = fmaxf(0.0f, log_z - y_logit);
        const float h_prev = (args.h_ema_va != 0ull)
            ? reinterpret_cast<G_CPTR(float)>(args.h_ema_va)[0]
            : 0.0f;
        const float excess_surprisal = fmaxf(0.0f, surprisal - h_prev);
        const float margin = (args.vocab_size >= 2u && isfinite(g.m2))
            ? fmaxf(0.0f, g.m1 - g.m2)
            : 0.0f;
        float ext = 0.0f;
        if ((args.flags & HIX2_KVO1_SAL_FLAG_EXT_BOOST) != 0u && args.ext_boost_va != 0ull) {
            ext = fmaxf(0.0f, reinterpret_cast<G_CPTR(float)>(args.ext_boost_va)[row]);
        }
        const float salience = args.w_surprisal * excess_surprisal
                             + args.w_fork * (1.0f / (1.0f + margin))
                             + args.w_ext * ext;

        reinterpret_cast<G_PTR(float)>(args.out_salience_va)[row] = salience;
        if (args.out_surprisal_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_surprisal_va)[row] = surprisal;
        }
        if (args.out_margin_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_margin_va)[row] = margin;
        }
        if (args.out_top1_id_va != 0ull) {
            reinterpret_cast<G_PTR(uint32_t)>(args.out_top1_id_va)[row] = g.idx1;
        }
        if (args.n_rows == 1u &&
            args.h_ema_va != 0ull &&
            (args.flags & HIX2_KVO1_SAL_FLAG_READ_ONLY_EMA) == 0u) {
            reinterpret_cast<G_PTR(float)>(args.h_ema_va)[0] =
                (1.0f - args.ema_alpha) * h_prev + args.ema_alpha * surprisal;
        }
    }
}

__device__ __forceinline__ void kvo1_fw_delta_update_body(const Hix2KvO1FwDeltaArgs& args) {
    const uint32_t h = blockIdx.x;
    if (h >= args.n_kv_heads ||
        args.n_tokens == 0u ||
        args.d_k == 0u || args.d_k > HIX2_KVO1_MAX_HEAD_DIM ||
        args.d_v == 0u || args.d_v > HIX2_KVO1_MAX_HEAD_DIM ||
        args.k_va == 0ull || args.v_va == 0ull ||
        args.state_s_va == 0ull || args.norm_z_va == 0ull) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t d_k = args.d_k;
    const uint32_t d_v = args.d_v;
    const uint64_t dk_dv = static_cast<uint64_t>(d_k) * static_cast<uint64_t>(d_v);
    const float eps = fmaxf(args.eps, 1e-12f);
    const float gamma = args.gamma;
    const float eta = args.eta;
    const float trust_max = args.trust_max_norm;

    G_CPTR(uint16_t) k_base = reinterpret_cast<G_CPTR(uint16_t)>(args.k_va);
    G_CPTR(uint16_t) v_base = reinterpret_cast<G_CPTR(uint16_t)>(args.v_va);
    G_PTR(float) S = reinterpret_cast<G_PTR(float)>(args.state_s_va) + static_cast<uint64_t>(h) * dk_dv;
    G_PTR(float) z = reinterpret_cast<G_PTR(float)>(args.norm_z_va) + static_cast<uint64_t>(h) * static_cast<uint64_t>(d_k);
    G_PTR(float) err_ratio_out = (args.err_ratio_va != 0ull)
        ? reinterpret_cast<G_PTR(float)>(args.err_ratio_va)
        : nullptr;

    __shared__ float s_phi[HIX2_KVO1_MAX_HEAD_DIM];
    __shared__ float s_red[kKvO1FwWaves];

    for (uint32_t t = 0u; t < args.n_tokens; ++t) {
        const uint64_t tok_h = static_cast<uint64_t>(t) * static_cast<uint64_t>(args.n_kv_heads) + static_cast<uint64_t>(h);
        G_CPTR(uint16_t) k_row = k_base + tok_h * static_cast<uint64_t>(d_k);
        G_CPTR(uint16_t) v_row = v_base + tok_h * static_cast<uint64_t>(d_v);

        float phi_sq = 0.0f;
        for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
            const float p = kvo1_phi_positive_f32(f16_bits_to_f32(k_row[i]));
            s_phi[i] = p;
            phi_sq = fmaf(p, p, phi_sq);
        }
        const float phi_sum_sq = block_sum_f32<kKvO1FwThreads>(phi_sq, tid, s_red);
        const float inv_phi_norm = rsqrtf(phi_sum_sq + eps);
        float z_dot_part = 0.0f;
        for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
            const float pn = s_phi[i] * inv_phi_norm;
            s_phi[i] = pn;
            z_dot_part = fmaf(pn, gamma * z[i], z_dot_part);
        }
        const float z_dot = block_sum_f32<kKvO1FwThreads>(z_dot_part, tid, s_red);

        float err_sq_part = 0.0f;
        float v_sq_part = 0.0f;
        float e0 = 0.0f;
        float e1 = 0.0f;

        const uint32_t j0 = tid;
        if (j0 < d_v) {
            float pred = 0.0f;
            for (uint32_t i = 0u; i < d_k; ++i) {
                pred = fmaf(s_phi[i], S[static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j0], pred);
            }
            const float vj = f16_bits_to_f32(v_row[j0]);
            e0 = vj - gamma * pred;
            err_sq_part = fmaf(e0, e0, err_sq_part);
            v_sq_part = fmaf(vj, vj, v_sq_part);
        }

        const uint32_t j1 = tid + static_cast<uint32_t>(kKvO1FwThreads);
        if (j1 < d_v) {
            float pred = 0.0f;
            for (uint32_t i = 0u; i < d_k; ++i) {
                pred = fmaf(s_phi[i], S[static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j1], pred);
            }
            const float vj = f16_bits_to_f32(v_row[j1]);
            e1 = vj - gamma * pred;
            err_sq_part = fmaf(e1, e1, err_sq_part);
            v_sq_part = fmaf(vj, vj, v_sq_part);
        }

        const float err_sq = block_sum_f32<kKvO1FwThreads>(err_sq_part, tid, s_red);
        const float v_sq = block_sum_f32<kKvO1FwThreads>(v_sq_part, tid, s_red);
        const float err_norm = sqrtf(err_sq);
        const float v_norm = sqrtf(v_sq);
        const float eta_eff = (trust_max > 0.0f && eta * err_norm > trust_max)
            ? (trust_max / fmaxf(err_norm, eps))
            : eta;
        const float eta_z = fminf(fmaxf(eta_eff, 0.0f), 1.0f);

        if (tid == 0u && err_ratio_out != nullptr) {
            err_ratio_out[tok_h] = err_norm / fmaxf(v_norm, eps);
        }

        if (j0 < d_v) {
            const float scale_e = eta_eff * e0;
            for (uint32_t i = 0u; i < d_k; ++i) {
                const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j0;
                S[idx] = fmaf(scale_e, s_phi[i], gamma * S[idx]);
            }
        }
        if (j1 < d_v) {
            const float scale_e = eta_eff * e1;
            for (uint32_t i = 0u; i < d_k; ++i) {
                const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j1;
                S[idx] = fmaf(scale_e, s_phi[i], gamma * S[idx]);
            }
        }
        const float z_delta = eta_z * (1.0f - z_dot);
        for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
            z[i] = fmaf(z_delta, s_phi[i], gamma * z[i]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float kvo1_read_kv_elem_f32(
    G_CPTR(uint8_t) rec_bytes,
    G_CPTR(uint16_t) planar_sc_row,
    uint32_t elem,
    uint32_t dim,
    uint32_t kv_mode) {
    if (kv_mode == HIX2_KV_MODE_FP16) {
        G_CPTR(uint16_t) rec_f16 = reinterpret_cast<G_CPTR(uint16_t)>(rec_bytes);
        return f16_bits_to_f32(rec_f16[elem]);
    }
    const uint32_t grp = elem >> 5;
    if (kv_mode == HIX2_KV_MODE_INT8_PLANAR_SYM) {
        const float sc = f16_bits_to_f32(planar_sc_row[grp]);
        const int32_t qv = static_cast<int8_t>(rec_bytes[elem]);
        return static_cast<float>(qv) * sc;
    }
    const uint32_t meta = *reinterpret_cast<G_CPTR(uint32_t)>(rec_bytes + static_cast<uint64_t>(dim) + static_cast<uint64_t>(grp) * 4u);
    const float sc = f16_bits_to_f32(static_cast<uint16_t>(meta & 0xFFFFu));
    const float zp = f16_bits_to_f32(static_cast<uint16_t>(meta >> 16));
    const int32_t qv = static_cast<int8_t>(rec_bytes[elem]);
    return fmaf(static_cast<float>(qv), sc, zp);
}

__device__ __forceinline__ void kvo1_fw_delta_update_kv_block_body(const Hix2KvO1FwDeltaKvBlockArgs& args) {
    const uint32_t h = blockIdx.x;
    if (h >= args.n_kv_heads ||
        args.n_tokens == 0u || args.block_size == 0u || args.n_tokens > args.block_size ||
        args.d_k == 0u || args.d_k > HIX2_KVO1_MAX_HEAD_DIM ||
        args.d_v == 0u || args.d_v > HIX2_KVO1_MAX_HEAD_DIM ||
        args.kv_pool_va == 0ull ||
        args.state_s_va == 0ull || args.norm_z_va == 0ull) {
        return;
    }
    if (args.kv_mode != HIX2_KV_MODE_FP16 &&
        args.kv_mode != HIX2_KV_MODE_INT8_PER32 &&
        args.kv_mode != HIX2_KV_MODE_INT8_PLANAR_SYM) {
        return;
    }
    if (args.kv_mode != HIX2_KV_MODE_FP16 &&
        ((args.d_k & 31u) != 0u || (args.d_v & 31u) != 0u)) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t d_k = args.d_k;
    const uint32_t d_v = args.d_v;
    const uint32_t kv_mode = args.kv_mode;
    const bool is_planar_sym = (kv_mode == HIX2_KV_MODE_INT8_PLANAR_SYM);
    const uint64_t dk_dv = static_cast<uint64_t>(d_k) * static_cast<uint64_t>(d_v);
    const uint64_t k_groups = static_cast<uint64_t>(d_k >> 5);
    const uint64_t v_groups = static_cast<uint64_t>(d_v >> 5);
    const uint64_t k_rec_bytes = (kv_mode == HIX2_KV_MODE_FP16)
        ? (static_cast<uint64_t>(d_k) * 2ull)
        : (is_planar_sym ? static_cast<uint64_t>(d_k) : (static_cast<uint64_t>(d_k) + k_groups * 4ull));
    const uint64_t v_rec_bytes = (kv_mode == HIX2_KV_MODE_FP16)
        ? (static_cast<uint64_t>(d_v) * 2ull)
        : (is_planar_sym ? static_cast<uint64_t>(d_v) : (static_cast<uint64_t>(d_v) + v_groups * 4ull));
    const uint64_t pool_recs = static_cast<uint64_t>(args.n_kv_heads) * static_cast<uint64_t>(args.block_size);
    const uint64_t k_data_bytes = pool_recs * k_rec_bytes;
    const uint64_t v_data_bytes = pool_recs * v_rec_bytes;
    const uint64_t k_pool_bytes = is_planar_sym ? (k_data_bytes + pool_recs * k_groups * 2ull) : k_data_bytes;
    const uint64_t v_pool_bytes = is_planar_sym ? (v_data_bytes + pool_recs * v_groups * 2ull) : v_data_bytes;
    const uint64_t k_blk_base = (args.v_pool_va != 0ull)
        ? (args.kv_pool_va + static_cast<uint64_t>(args.block_idx) * k_pool_bytes)
        : (args.kv_pool_va + static_cast<uint64_t>(args.block_idx) * (k_pool_bytes + v_pool_bytes));
    const uint64_t v_blk_base = (args.v_pool_va != 0ull)
        ? (args.v_pool_va + static_cast<uint64_t>(args.block_idx) * v_pool_bytes)
        : (k_blk_base + k_pool_bytes);
    const uint64_t head_row_base = static_cast<uint64_t>(h) * static_cast<uint64_t>(args.block_size);
    const uint64_t k_head_base = k_blk_base + head_row_base * k_rec_bytes;
    const uint64_t v_head_base = v_blk_base + head_row_base * v_rec_bytes;
    const uint64_t k_sc_base = k_blk_base + k_data_bytes + head_row_base * k_groups * 2ull;
    const uint64_t v_sc_base = v_blk_base + v_data_bytes + head_row_base * v_groups * 2ull;

    const float eps = fmaxf(args.eps, 1e-12f);
    const float gamma = args.gamma;
    const float eta = args.eta;
    const float trust_max = args.trust_max_norm;

    G_PTR(float) S = reinterpret_cast<G_PTR(float)>(args.state_s_va) + static_cast<uint64_t>(h) * dk_dv;
    G_PTR(float) z = reinterpret_cast<G_PTR(float)>(args.norm_z_va) + static_cast<uint64_t>(h) * static_cast<uint64_t>(d_k);
    G_PTR(float) err_ratio_out = (args.err_ratio_va != 0ull)
        ? reinterpret_cast<G_PTR(float)>(args.err_ratio_va)
        : nullptr;

    __shared__ float s_phi[HIX2_KVO1_MAX_HEAD_DIM];
    __shared__ float s_red[kKvO1FwWaves];

    for (uint32_t t = 0u; t < args.n_tokens; ++t) {
        G_CPTR(uint8_t) k_rec = reinterpret_cast<G_CPTR(uint8_t)>(k_head_base + static_cast<uint64_t>(t) * k_rec_bytes);
        G_CPTR(uint8_t) v_rec = reinterpret_cast<G_CPTR(uint8_t)>(v_head_base + static_cast<uint64_t>(t) * v_rec_bytes);
        G_CPTR(uint16_t) k_sc_row = is_planar_sym
            ? reinterpret_cast<G_CPTR(uint16_t)>(k_sc_base + static_cast<uint64_t>(t) * k_groups * 2ull)
            : nullptr;
        G_CPTR(uint16_t) v_sc_row = is_planar_sym
            ? reinterpret_cast<G_CPTR(uint16_t)>(v_sc_base + static_cast<uint64_t>(t) * v_groups * 2ull)
            : nullptr;

        float phi_sq = 0.0f;
        for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
            const float kv = kvo1_read_kv_elem_f32(k_rec, k_sc_row, i, d_k, kv_mode);
            const float p = kvo1_phi_positive_f32(kv);
            s_phi[i] = p;
            phi_sq = fmaf(p, p, phi_sq);
        }
        const float phi_sum_sq = block_sum_f32<kKvO1FwThreads>(phi_sq, tid, s_red);
        const float inv_phi_norm = rsqrtf(phi_sum_sq + eps);
        float z_dot_part = 0.0f;
        for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
            const float pn = s_phi[i] * inv_phi_norm;
            s_phi[i] = pn;
            z_dot_part = fmaf(pn, gamma * z[i], z_dot_part);
        }
        const float z_dot = block_sum_f32<kKvO1FwThreads>(z_dot_part, tid, s_red);

        float err_sq_part = 0.0f;
        float v_sq_part = 0.0f;
        float e0 = 0.0f;
        float e1 = 0.0f;

        const uint32_t j0 = tid;
        if (j0 < d_v) {
            float pred = 0.0f;
            for (uint32_t i = 0u; i < d_k; ++i) {
                pred = fmaf(s_phi[i], S[static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j0], pred);
            }
            const float vj = kvo1_read_kv_elem_f32(v_rec, v_sc_row, j0, d_v, kv_mode);
            e0 = vj - gamma * pred;
            err_sq_part = fmaf(e0, e0, err_sq_part);
            v_sq_part = fmaf(vj, vj, v_sq_part);
        }

        const uint32_t j1 = tid + static_cast<uint32_t>(kKvO1FwThreads);
        if (j1 < d_v) {
            float pred = 0.0f;
            for (uint32_t i = 0u; i < d_k; ++i) {
                pred = fmaf(s_phi[i], S[static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j1], pred);
            }
            const float vj = kvo1_read_kv_elem_f32(v_rec, v_sc_row, j1, d_v, kv_mode);
            e1 = vj - gamma * pred;
            err_sq_part = fmaf(e1, e1, err_sq_part);
            v_sq_part = fmaf(vj, vj, v_sq_part);
        }

        const float err_sq = block_sum_f32<kKvO1FwThreads>(err_sq_part, tid, s_red);
        const float v_sq = block_sum_f32<kKvO1FwThreads>(v_sq_part, tid, s_red);
        const float err_norm = sqrtf(err_sq);
        const float v_norm = sqrtf(v_sq);
        const float eta_eff = (trust_max > 0.0f && eta * err_norm > trust_max)
            ? (trust_max / fmaxf(err_norm, eps))
            : eta;
        const float eta_z = fminf(fmaxf(eta_eff, 0.0f), 1.0f);

        if (tid == 0u && err_ratio_out != nullptr) {
            const uint64_t tok_h = static_cast<uint64_t>(t) * static_cast<uint64_t>(args.n_kv_heads) + static_cast<uint64_t>(h);
            err_ratio_out[tok_h] = err_norm / fmaxf(v_norm, eps);
        }

        if (j0 < d_v) {
            const float scale_e = eta_eff * e0;
            for (uint32_t i = 0u; i < d_k; ++i) {
                const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j0;
                S[idx] = fmaf(scale_e, s_phi[i], gamma * S[idx]);
            }
        }
        if (j1 < d_v) {
            const float scale_e = eta_eff * e1;
            for (uint32_t i = 0u; i < d_k; ++i) {
                const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j1;
                S[idx] = fmaf(scale_e, s_phi[i], gamma * S[idx]);
            }
        }
        const float z_delta = eta_z * (1.0f - z_dot);
        for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
            z[i] = fmaf(z_delta, s_phi[i], gamma * z[i]);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void kvo1_fw_query_fuse_body(const Hix2KvO1FwQueryFuseArgs& args) {
    const uint32_t q_h = blockIdx.x;
    if (q_h >= args.n_q_heads ||
        args.n_kv_heads == 0u || (args.n_q_heads % args.n_kv_heads) != 0u ||
        args.d_k == 0u || args.d_k > HIX2_KVO1_MAX_HEAD_DIM ||
        args.d_v == 0u || args.d_v > HIX2_KVO1_MAX_HEAD_DIM ||
        args.q_va == 0ull || args.state_s_va == 0ull || args.norm_z_va == 0ull ||
        args.exact_out_va == 0ull || args.fused_out_va == 0ull) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t d_k = args.d_k;
    const uint32_t d_v = args.d_v;
    const uint32_t kv_h = q_h / (args.n_q_heads / args.n_kv_heads);
    const float eps = fmaxf(args.eps, 1e-12f);

    G_CPTR(uint16_t) q_row = reinterpret_cast<G_CPTR(uint16_t)>(args.q_va) + static_cast<uint64_t>(q_h) * static_cast<uint64_t>(d_k);
    G_CPTR(float) S = reinterpret_cast<G_CPTR(float)>(args.state_s_va) + static_cast<uint64_t>(kv_h) * static_cast<uint64_t>(d_k) * static_cast<uint64_t>(d_v);
    G_CPTR(float) z = reinterpret_cast<G_CPTR(float)>(args.norm_z_va) + static_cast<uint64_t>(kv_h) * static_cast<uint64_t>(d_k);
    G_CPTR(uint16_t) exact_row = reinterpret_cast<G_CPTR(uint16_t)>(args.exact_out_va) + static_cast<uint64_t>(q_h) * static_cast<uint64_t>(d_v);
    G_PTR(uint16_t) fused_row = reinterpret_cast<G_PTR(uint16_t)>(args.fused_out_va) + static_cast<uint64_t>(q_h) * static_cast<uint64_t>(d_v);

    __shared__ float s_phi[HIX2_KVO1_MAX_HEAD_DIM];
    __shared__ float s_red[kKvO1FwWaves];

    float phi_sq = 0.0f;
    for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
        const float p = kvo1_phi_positive_f32(f16_bits_to_f32(q_row[i]));
        s_phi[i] = p;
        phi_sq = fmaf(p, p, phi_sq);
    }
    const float phi_sum_sq = block_sum_f32<kKvO1FwThreads>(phi_sq, tid, s_red);
    const float inv_phi_norm = rsqrtf(phi_sum_sq + eps);
    float z_dot_part = 0.0f;
    for (uint32_t i = tid; i < d_k; i += static_cast<uint32_t>(kKvO1FwThreads)) {
        const float pn = s_phi[i] * inv_phi_norm;
        s_phi[i] = pn;
        z_dot_part = fmaf(pn, z[i], z_dot_part);
    }
    const float raw_z_dot = block_sum_f32<kKvO1FwThreads>(z_dot_part, tid, s_red);
    const float z_dot = fmaxf(0.0f, raw_z_dot);
    const float raw_gate = (args.gate_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(args.gate_va)[q_h]
        : args.gate_logit;
    const float alpha_exact = kvo1_sigmoid_stable_f32(raw_gate);
    const float fw_conf = z_dot / (z_dot + eps);
    const float w_fw = (1.0f - alpha_exact) * fw_conf;
    const float norm = alpha_exact + w_fw;
    const float inv_denom = 1.0f / (z_dot + eps);

    for (uint32_t j = tid; j < d_v; j += static_cast<uint32_t>(kKvO1FwThreads)) {
        float num = 0.0f;
        for (uint32_t i = 0u; i < d_k; ++i) {
            num = fmaf(s_phi[i], S[static_cast<uint64_t>(i) * static_cast<uint64_t>(d_v) + j], num);
        }
        const float o_fw = num * inv_denom;
        const float o_exact = f16_bits_to_f32(exact_row[j]);
        const float o_fused = (norm > 0.0f)
            ? ((alpha_exact * o_exact + w_fw * o_fw) / norm)
            : o_exact;
        fused_row[j] = f32_to_f16_bits_rn(o_fused);
    }
}

__device__ __forceinline__ uint32_t kvo1_abs_pack_i8x4(uint32_t w) {
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t v = static_cast<int8_t>((w >> (i * 8)) & 0xFFu);
        const int32_t a = (v == -128) ? 127 : ((v < 0) ? -v : v);
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(a)) << (i * 8));
    }
    return out;
}

__device__ __forceinline__ void kvo1_landmark_update_kv_block_body(const Hix2KvO1LandmarkUpdateArgs& args) {
    const uint32_t h = blockIdx.x;
    if (h >= args.n_kv_heads ||
        args.n_tokens == 0u || args.block_size == 0u || args.n_tokens > args.block_size ||
        args.d_k == 0u || args.d_k > HIX2_KVO1_MAX_HEAD_DIM ||
        args.d_lm < 4u || args.d_lm > HIX2_KVO1_MAX_HEAD_DIM || (args.d_lm & 3u) != 0u ||
        args.d_v > HIX2_KVO1_MAX_HEAD_DIM ||
        args.k_pool_va == 0ull || args.lm_data_va == 0ull || args.lm_scale_va == 0ull) {
        return;
    }
    if (args.kv_mode != HIX2_KV_MODE_FP16 &&
        args.kv_mode != HIX2_KV_MODE_INT8_PER32 &&
        args.kv_mode != HIX2_KV_MODE_INT8_PLANAR_SYM) {
        return;
    }
    if (args.kv_mode != HIX2_KV_MODE_FP16 &&
        ((args.d_k & 31u) != 0u || (args.d_v & 31u) != 0u)) {
        return;
    }
    if (args.lm_mode != HIX2_KVO1_LM_MODE_FULL_INT8 &&
        args.lm_mode != HIX2_KVO1_LM_MODE_SKETCH_CALIB) {
        return;
    }
    const bool use_proj = (args.lm_mode == HIX2_KVO1_LM_MODE_SKETCH_CALIB);
    if (use_proj && args.proj_va == 0ull) return;
    if (!use_proj && args.d_lm != args.d_k) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t d_k = args.d_k;
    const uint32_t d_lm = args.d_lm;
    const uint32_t kv_mode = args.kv_mode;
    const bool is_planar_sym = (kv_mode == HIX2_KV_MODE_INT8_PLANAR_SYM);
    const bool write_range = (args.flags & HIX2_KVO1_LM_FLAG_QUEST_RANGE) != 0u &&
                             args.lm_range_data_va != 0ull &&
                             args.lm_range_scale_va != 0ull;

    const uint64_t k_groups = static_cast<uint64_t>(d_k >> 5);
    const uint64_t v_groups = static_cast<uint64_t>(args.d_v >> 5);
    const uint64_t k_rec_bytes = (kv_mode == HIX2_KV_MODE_FP16)
        ? (static_cast<uint64_t>(d_k) * 2ull)
        : (is_planar_sym ? static_cast<uint64_t>(d_k) : (static_cast<uint64_t>(d_k) + k_groups * 4ull));
    const uint64_t v_rec_bytes = (kv_mode == HIX2_KV_MODE_FP16)
        ? (static_cast<uint64_t>(args.d_v) * 2ull)
        : (is_planar_sym ? static_cast<uint64_t>(args.d_v) : (static_cast<uint64_t>(args.d_v) + v_groups * 4ull));
    const uint64_t pool_recs = static_cast<uint64_t>(args.n_kv_heads) * static_cast<uint64_t>(args.block_size);
    const uint64_t k_data_bytes = pool_recs * k_rec_bytes;
    const uint64_t k_pool_bytes = is_planar_sym ? (k_data_bytes + pool_recs * k_groups * 2ull) : k_data_bytes;
    const uint64_t v_pool_bytes = (args.d_v > 0u)
        ? (is_planar_sym ? (pool_recs * v_rec_bytes + pool_recs * v_groups * 2ull) : (pool_recs * v_rec_bytes))
        : 0ull;

    const uint64_t k_blk_base = args.k_pool_va + static_cast<uint64_t>(args.block_idx) * (k_pool_bytes + v_pool_bytes);
    const uint64_t head_row_base = static_cast<uint64_t>(h) * static_cast<uint64_t>(args.block_size);
    const uint64_t k_head_base = k_blk_base + head_row_base * k_rec_bytes;
    const uint64_t k_sc_base = k_blk_base + k_data_bytes + head_row_base * k_groups * 2ull;

    const uint64_t lm_head_idx = static_cast<uint64_t>(args.lm_slot_idx) * static_cast<uint64_t>(args.n_kv_heads) + static_cast<uint64_t>(h);
    G_PTR(int8_t) out_mean = reinterpret_cast<G_PTR(int8_t)>(args.lm_data_va) + lm_head_idx * static_cast<uint64_t>(d_lm);
    G_PTR(uint16_t) out_mean_sc = reinterpret_cast<G_PTR(uint16_t)>(args.lm_scale_va) + lm_head_idx;
    G_PTR(int8_t) out_range = write_range
        ? (reinterpret_cast<G_PTR(int8_t)>(args.lm_range_data_va) + lm_head_idx * static_cast<uint64_t>(d_lm))
        : nullptr;
    G_PTR(uint16_t) out_range_sc = write_range
        ? (reinterpret_cast<G_PTR(uint16_t)>(args.lm_range_scale_va) + lm_head_idx)
        : nullptr;

    const float inv_n = 1.0f / static_cast<float>(args.n_tokens);
    __shared__ float s_red[kKvO1LmUpdateWaves];

    const uint32_t c0 = tid;
    const uint32_t c1 = tid + static_cast<uint32_t>(kKvO1LmUpdateThreads);

    if (!use_proj) {
        float sum0 = 0.0f, mn0 = FLT_MAX, mx0 = -FLT_MAX;
        float sum1 = 0.0f, mn1 = FLT_MAX, mx1 = -FLT_MAX;
        const bool has0 = (c0 < d_k);
        const bool has1 = (c1 < d_k);
        for (uint32_t t = 0u; t < args.n_tokens; ++t) {
            G_CPTR(uint8_t) k_rec = reinterpret_cast<G_CPTR(uint8_t)>(k_head_base + static_cast<uint64_t>(t) * k_rec_bytes);
            G_CPTR(uint16_t) k_sc_row = is_planar_sym
                ? reinterpret_cast<G_CPTR(uint16_t)>(k_sc_base + static_cast<uint64_t>(t) * k_groups * 2ull)
                : nullptr;
            if (has0) {
                const float v = kvo1_read_kv_elem_f32(k_rec, k_sc_row, c0, d_k, kv_mode);
                sum0 += v;
                if (write_range) {
                    mn0 = fminf(mn0, v);
                    mx0 = fmaxf(mx0, v);
                }
            }
            if (has1) {
                const float v = kvo1_read_kv_elem_f32(k_rec, k_sc_row, c1, d_k, kv_mode);
                sum1 += v;
                if (write_range) {
                    mn1 = fminf(mn1, v);
                    mx1 = fmaxf(mx1, v);
                }
            }
        }
        const float m0 = has0 ? (sum0 * inv_n) : 0.0f;
        const float m1 = has1 ? (sum1 * inv_n) : 0.0f;
        const float r0 = (has0 && write_range) ? (0.5f * (mx0 - mn0)) : 0.0f;
        const float r1 = (has1 && write_range) ? (0.5f * (mx1 - mn1)) : 0.0f;
        KirEpiBlockLandmarkAccum<kKvO1LmUpdateThreads>::emit_pair(
            m0, m1, r0, r1, has0, has1, write_range, c0, c1,
            out_mean, out_mean_sc, out_range, out_range_sc,
            args.eps, tid, s_red);
        return;
    }

    __shared__ float s_mean[HIX2_KVO1_MAX_HEAD_DIM];
    __shared__ float s_hr[HIX2_KVO1_MAX_HEAD_DIM];
    {
        float sum0 = 0.0f, mn0 = FLT_MAX, mx0 = -FLT_MAX;
        float sum1 = 0.0f, mn1 = FLT_MAX, mx1 = -FLT_MAX;
        const bool has0 = (c0 < d_k);
        const bool has1 = (c1 < d_k);
        for (uint32_t t = 0u; t < args.n_tokens; ++t) {
            G_CPTR(uint8_t) k_rec = reinterpret_cast<G_CPTR(uint8_t)>(k_head_base + static_cast<uint64_t>(t) * k_rec_bytes);
            G_CPTR(uint16_t) k_sc_row = is_planar_sym
                ? reinterpret_cast<G_CPTR(uint16_t)>(k_sc_base + static_cast<uint64_t>(t) * k_groups * 2ull)
                : nullptr;
            if (has0) {
                const float v = kvo1_read_kv_elem_f32(k_rec, k_sc_row, c0, d_k, kv_mode);
                sum0 += v;
                if (write_range) {
                    mn0 = fminf(mn0, v);
                    mx0 = fmaxf(mx0, v);
                }
            }
            if (has1) {
                const float v = kvo1_read_kv_elem_f32(k_rec, k_sc_row, c1, d_k, kv_mode);
                sum1 += v;
                if (write_range) {
                    mn1 = fminf(mn1, v);
                    mx1 = fmaxf(mx1, v);
                }
            }
        }
        if (has0) {
            s_mean[c0] = sum0 * inv_n;
            if (write_range) s_hr[c0] = 0.5f * (mx0 - mn0);
        }
        if (has1) {
            s_mean[c1] = sum1 * inv_n;
            if (write_range) s_hr[c1] = 0.5f * (mx1 - mn1);
        }
    }
    __syncthreads();

    G_CPTR(float) proj = reinterpret_cast<G_CPTR(float)>(args.proj_va);
    const bool has_j0 = (c0 < d_lm);
    const bool has_j1 = (c1 < d_lm);
    float pm0 = 0.0f, pr0 = 0.0f;
    float pm1 = 0.0f, pr1 = 0.0f;
    for (uint32_t i = 0u; i < d_k; ++i) {
        const float mi = s_mean[i];
        const float ri = write_range ? s_hr[i] : 0.0f;
        const uint64_t row_off = static_cast<uint64_t>(i) * static_cast<uint64_t>(d_lm);
        if (has_j0) {
            const float w = proj[row_off + c0];
            pm0 = fmaf(mi, w, pm0);
            if (write_range) pr0 = fmaf(ri, fabsf(w), pr0);
        }
        if (has_j1) {
            const float w = proj[row_off + c1];
            pm1 = fmaf(mi, w, pm1);
            if (write_range) pr1 = fmaf(ri, fabsf(w), pr1);
        }
    }
    KirEpiBlockLandmarkAccum<kKvO1LmUpdateThreads>::emit_pair(
        pm0, pm1, pr0, pr1, has_j0, has_j1, write_range, c0, c1,
        out_mean, out_mean_sc, out_range, out_range_sc,
        args.eps, tid, s_red);
}

__device__ __forceinline__ void kvo1_landmark_score_i8_body(const Hix2KvO1LandmarkScoreArgs& args) {
    const uint32_t blk = blockIdx.x * static_cast<uint32_t>(kKvO1LmScoreThreads) + threadIdx.x;
    if (blk >= args.n_blocks ||
        args.n_kv_heads == 0u ||
        args.d_lm < 4u || args.d_lm > HIX2_KVO1_MAX_HEAD_DIM || (args.d_lm & 3u) != 0u ||
        args.q_i8_va == 0ull || args.lm_data_va == 0ull ||
        args.lm_scale_va == 0ull || args.out_scores_va == 0ull) {
        return;
    }

    const uint32_t n_words = args.d_lm >> 2;
    const bool use_quest = (args.flags & HIX2_KVO1_LM_FLAG_QUEST_RANGE) != 0u &&
                           args.lm_range_data_va != 0ull &&
                           args.lm_range_scale_va != 0ull;
    const bool use_head_sum = (args.flags & HIX2_KVO1_LM_FLAG_HEAD_SUM) != 0u;

    G_CPTR(uint32_t) q_words = reinterpret_cast<G_CPTR(uint32_t)>(args.q_i8_va);
    G_CPTR(float) q_scales = (args.q_scale_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(args.q_scale_va)
        : nullptr;
    const uint64_t blk_head_base = static_cast<uint64_t>(blk) * static_cast<uint64_t>(args.n_kv_heads);
    G_CPTR(uint32_t) lm_words = reinterpret_cast<G_CPTR(uint32_t)>(args.lm_data_va) + blk_head_base * n_words;
    G_CPTR(uint16_t) lm_scales = reinterpret_cast<G_CPTR(uint16_t)>(args.lm_scale_va) + blk_head_base;
    G_CPTR(uint32_t) range_words = use_quest
        ? (reinterpret_cast<G_CPTR(uint32_t)>(args.lm_range_data_va) + blk_head_base * n_words)
        : nullptr;
    G_CPTR(uint16_t) range_scales = use_quest
        ? (reinterpret_cast<G_CPTR(uint16_t)>(args.lm_range_scale_va) + blk_head_base)
        : nullptr;

    float agg = use_head_sum ? 0.0f : -FLT_MAX;
    for (uint32_t h = 0u; h < args.n_kv_heads; ++h) {
        G_CPTR(uint32_t) qh = q_words + static_cast<uint64_t>(h) * n_words;
        G_CPTR(uint32_t) lh = lm_words + static_cast<uint64_t>(h) * n_words;
        int32_t dot_m = 0;
        int32_t dot_r = 0;
        if (use_quest) {
            G_CPTR(uint32_t) rh = range_words + static_cast<uint64_t>(h) * n_words;
            for (uint32_t w = 0u; w < n_words; ++w) {
                const uint32_t qw = KirStreamPolicy<kKirCacheHintNone>::load_u32(qh + w);
                const uint32_t lw = KirStreamPolicy<kKirCacheHintNone>::load_u32(lh + w);
                const uint32_t rw = KirStreamPolicy<kKirCacheHintNone>::load_u32(rh + w);
                dot_m = kir_dot4_i8(qw, lw, dot_m);
                dot_r = kir_dot4_i8(kvo1_abs_pack_i8x4(qw), rw, dot_r);
            }
        } else {
            for (uint32_t w = 0u; w < n_words; ++w) {
                const uint32_t qw = KirStreamPolicy<kKirCacheHintNone>::load_u32(qh + w);
                const uint32_t lw = KirStreamPolicy<kKirCacheHintNone>::load_u32(lh + w);
                dot_m = kir_dot4_i8(qw, lw, dot_m);
            }
        }
        const float q_sc = (q_scales != nullptr) ? q_scales[h] : 1.0f;
        const float lm_sc = f16_bits_to_f32(lm_scales[h]);
        float score = q_sc * lm_sc * static_cast<float>(dot_m);
        if (use_quest) {
            const float r_sc = f16_bits_to_f32(range_scales[h]);
            score += q_sc * r_sc * static_cast<float>(dot_r);
        }
        agg = use_head_sum ? (agg + score) : fmaxf(agg, score);
    }
    reinterpret_cast<G_PTR(float)>(args.out_scores_va)[blk] = agg;
}

__device__ __forceinline__ void kvo1_landmark_topk_select_body(const Hix2KvO1LandmarkTopkArgs& args) {
    if (blockIdx.x != 0u) return;
    if (args.out_indices_va == 0ull ||
        (args.n_blocks > 0u && args.scores_va == 0ull) ||
        args.k_select == 0u || args.k_select > HIX2_KVO1_MAX_TOPK) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t k_lim = (args.k_select < args.n_blocks) ? args.k_select : args.n_blocks;
    G_CPTR(float) scores = reinterpret_cast<G_CPTR(float)>(args.scores_va);
    G_PTR(uint32_t) out_idx = reinterpret_cast<G_PTR(uint32_t)>(args.out_indices_va);
    G_PTR(float) out_sc = (args.out_scores_va != 0ull)
        ? reinterpret_cast<G_PTR(float)>(args.out_scores_va)
        : nullptr;

    __shared__ float s_val[kKvO1LmTopkWaves];
    __shared__ uint32_t s_idx[kKvO1LmTopkWaves];

    bool has_prev = false;
    float prev_val = INFINITY;
    uint32_t prev_idx = 0u;
    uint32_t out_k = 0u;

    for (uint32_t r = 0u; r < k_lim; ++r) {
        float best_val = -INFINITY;
        uint32_t best_idx = HIX2_KVO1_TOPK_INVALID;
        for (uint32_t i = tid; i < args.n_blocks; i += static_cast<uint32_t>(kKvO1LmTopkThreads)) {
            const float s = scores[i];
            if (isnan(s) || s < args.min_score) continue;
            if (has_prev) {
                const bool after_prev = (s < prev_val) || (s == prev_val && i > prev_idx);
                if (!after_prev) continue;
            }
            if (s > best_val || (s == best_val && i < best_idx)) {
                best_val = s;
                best_idx = i;
            }
        }
        block_argmax<kKvO1LmTopkThreads>(best_val, best_idx, tid, s_val, s_idx);
        if (best_idx == HIX2_KVO1_TOPK_INVALID) {
            break;
        }
        if (tid == 0u) {
            out_idx[r] = best_idx;
            if (out_sc != nullptr) out_sc[r] = best_val;
        }
        out_k = r + 1u;
        has_prev = true;
        prev_val = best_val;
        prev_idx = best_idx;
    }

    // Explicitly sentinel-fill any unused trailing slots so callers never read stale data.
    if (tid == 0u) {
        for (uint32_t slot = out_k; slot < args.k_select; ++slot) {
            out_idx[slot] = HIX2_KVO1_TOPK_INVALID;
            if (out_sc != nullptr) out_sc[slot] = -INFINITY;
        }
    }
}

__device__ __forceinline__ void kvo1_landmark_merge_attn_f16_body(const Hix2KvO1LandmarkMergeArgs& args) {
    const uint32_t q_h = blockIdx.x;
    if (q_h >= args.n_q_heads ||
        args.d_v == 0u || args.d_v > HIX2_KVO1_MAX_HEAD_DIM ||
        args.o0_va == 0ull || args.lse0_va == 0ull ||
        args.o1_va == 0ull || args.lse1_va == 0ull ||
        args.out_o_va == 0ull) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint64_t row_off = static_cast<uint64_t>(q_h) * static_cast<uint64_t>(args.d_v);
    G_CPTR(uint16_t) o0 = reinterpret_cast<G_CPTR(uint16_t)>(args.o0_va) + row_off;
    G_CPTR(uint16_t) o1 = reinterpret_cast<G_CPTR(uint16_t)>(args.o1_va) + row_off;
    G_PTR(uint16_t) out_o = reinterpret_cast<G_PTR(uint16_t)>(args.out_o_va) + row_off;
    const float lse0 = reinterpret_cast<G_CPTR(float)>(args.lse0_va)[q_h];
    const float lse1 = reinterpret_cast<G_CPTR(float)>(args.lse1_va)[q_h];
    const bool ok0 = isfinite(lse0);
    const bool ok1 = isfinite(lse1);

    if (ok0 && ok1) {
        const float eps = fmaxf(args.eps, 1e-12f);
        const float m = fmaxf(lse0, lse1);
        const float e0 = kvo1_exp_f32(lse0 - m);
        const float e1 = kvo1_exp_f32(lse1 - m);
        const float denom = fmaxf(e0 + e1, eps);
        const float w0 = e0 / denom;
        const float w1 = e1 / denom;
        if (tid == 0u && args.out_lse_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_lse_va)[q_h] = m + logf(denom);
        }
        for (uint32_t j = tid; j < args.d_v; j += static_cast<uint32_t>(kKvO1LmMergeThreads)) {
            const float v = w0 * f16_bits_to_f32(o0[j]) + w1 * f16_bits_to_f32(o1[j]);
            out_o[j] = f32_to_f16_bits_rn(v);
        }
    } else if (ok0) {
        if (tid == 0u && args.out_lse_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_lse_va)[q_h] = lse0;
        }
        for (uint32_t j = tid; j < args.d_v; j += static_cast<uint32_t>(kKvO1LmMergeThreads)) {
            out_o[j] = o0[j];
        }
    } else if (ok1) {
        if (tid == 0u && args.out_lse_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_lse_va)[q_h] = lse1;
        }
        for (uint32_t j = tid; j < args.d_v; j += static_cast<uint32_t>(kKvO1LmMergeThreads)) {
            out_o[j] = o1[j];
        }
    } else {
        if (tid == 0u && args.out_lse_va != 0ull) {
            reinterpret_cast<G_PTR(float)>(args.out_lse_va)[q_h] = -INFINITY;
        }
        for (uint32_t j = tid; j < args.d_v; j += static_cast<uint32_t>(kKvO1LmMergeThreads)) {
            out_o[j] = 0u;
        }
    }
}

} // namespace hix2_kir
