#pragma once
// HIX2-KIR Clean-Room O(1) Constant-Memory KV-Cache Kernels (KirKvO1).
// Targets: RDNA1 (gfx1011), RDNA2 (gfx1030), RDNA3 (gfx1100) — Wave32, zero flat_*, zero v_movrel.
// Built on hix2_kir_tiles.h, hix2_kir_reduce.h, hix2_kir_math.h (pairs with hix2_kv_ring.h in Phase 2).

#include "hix2_kir_tiles.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_math.h"
#include "common/hix2_kv_o1_abi.h"

#include <float.h>

namespace hix2_kir {

inline constexpr int kKvO1SalThreads = 256;
inline constexpr int kKvO1SalWaves = kKvO1SalThreads / kWaveSize;
inline constexpr int kKvO1FwThreads = 128;
inline constexpr int kKvO1FwWaves = kKvO1FwThreads / kWaveSize;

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

} // namespace hix2_kir
