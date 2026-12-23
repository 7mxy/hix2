// HIX2-KIR: DeepSeek-V4.1 MoE Router (sqrtsoftplus + noaux_tc), Clamped SwiGLU, Accum, and BF16/F16 Dense GEMV
#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_fwht.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

__device__ __forceinline__ float ds41_exp_f32(float x) {
    return (x < -88.0f) ? 0.0f : hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float ds41_sigmoid_f32(float x) {
    return 1.0f / (1.0f + ds41_exp_f32(-x));
}

__device__ __forceinline__ float ds41_silu_f32(float x) {
    return x * ds41_sigmoid_f32(x);
}

__device__ __forceinline__ float ds41_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -12.0f) return ds41_exp_f32(x);
    return logf(1.0f + ds41_exp_f32(x));
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router(Hix2Ds41RouterArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.hidden;
    G_CPTR(uint16_t) gw = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_w_va);
    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.gate_bias_va);

    __shared__ float s_score[512];
    __shared__ float s_choice[512];
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];

    for (uint32_t e = wave; e < a.n_experts; e += 8u) {
        G_CPTR(uint16_t) wr = gw + static_cast<uint64_t>(e) * a.hidden;
        float dot = 0.0f;
        for (uint32_t k = lane; k < a.hidden; k += 32u) {
            const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
            dot = fmaf(hix2_h_bits2f(x[k]), wv, dot);
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            const float sc = (a.scoring_sqrtsoftplus != 0u)
                ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
                : ds41_sigmoid_f32(dot);
            s_score[e] = sc;
            const float bv = (bias != nullptr) ? bias[e] : 0.0f;
            s_choice[e] = sc + bv;
        }
    }
    __syncthreads();

    G_PTR(int32_t) out_eids = reinterpret_cast<G_PTR(int32_t)>(a.out_eids_va) + static_cast<uint64_t>(m) * a.top_k;
    G_PTR(float) out_w = reinterpret_cast<G_PTR(float)>(a.out_weights_va) + static_cast<uint64_t>(m) * a.top_k;

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        float bv = -__builtin_huge_valf();
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < a.n_experts; e += 256u) {
            const float cv = s_choice[e];
            if (cv > bv || (cv == bv && e < bi)) {
                bv = cv;
                bi = e;
            }
        }
        hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
        const uint32_t best = s_idx[0];
        if (tid == 0u) {
            const float w = s_score[best];
            out_eids[slot] = static_cast<int32_t>(best);
            out_w[slot] = w;
            sel_sum += w;
            s_choice[best] = -__builtin_huge_valf();
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router_p1(Hix2Ds41RouterSplitArgs a) {
    const uint32_t m = blockIdx.y;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e = blockIdx.x * 8u + wave;
    if (m >= a.m_tokens || e >= a.n_experts) return;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.hidden;
    G_CPTR(uint16_t) wr = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_w_va) + static_cast<uint64_t>(e) * a.hidden;

    float dot = 0.0f;
    const uint32_t k_vec = a.hidden & ~7u;
    for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
        const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(x + k);
        const uint4 w4 = *reinterpret_cast<G_CPTR(uint4)>(wr + k);
        const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
        const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (a.w_is_bf16 != 0u) {
                float x0, x1;
                hix2_unpack_h2_word(xp[j], x0, x1);
                dot = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), dot);
                dot = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), dot);
            } else {
                dot = hix2_dot2_u32(xp[j], wp[j], dot);
            }
        }
    }
    for (uint32_t k = k_vec + lane; k < a.hidden; k += 32u) {
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(wr[k]) : hix2_h_bits2f(wr[k]);
        dot = fmaf(hix2_h_bits2f(x[k]), wv, dot);
    }
    dot = hix2_wave_sum_f32(dot);
    if (lane == 0u) {
        const float sc = (a.scoring_sqrtsoftplus != 0u)
            ? sqrtf(fmaxf(ds41_softplus_f32(dot), 1.0e-30f))
            : ds41_sigmoid_f32(dot);
        G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(a.gate_bias_va);
        const float bv = (bias != nullptr) ? bias[e] : 0.0f;
        const uint64_t idx = static_cast<uint64_t>(m) * a.n_experts + e;
        reinterpret_cast<G_PTR(float)>(a.scores_va)[idx] = sc;
        reinterpret_cast<G_PTR(float)>(a.choices_va)[idx] = sc + bv;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_router_p2(Hix2Ds41RouterSplitArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens || a.n_experts > 512u) return;
    const uint32_t tid = threadIdx.x;

    G_CPTR(float) sc_row = reinterpret_cast<G_CPTR(float)>(a.scores_va) + static_cast<uint64_t>(m) * a.n_experts;
    G_CPTR(float) ch_row = reinterpret_cast<G_CPTR(float)>(a.choices_va) + static_cast<uint64_t>(m) * a.n_experts;
    G_PTR(int32_t) out_eids = reinterpret_cast<G_PTR(int32_t)>(a.out_eids_va) + static_cast<uint64_t>(m) * a.top_k;
    G_PTR(float) out_w = reinterpret_cast<G_PTR(float)>(a.out_weights_va) + static_cast<uint64_t>(m) * a.top_k;

    __shared__ float s_choice[512];
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    for (uint32_t e = tid; e < a.n_experts; e += 256u) {
        s_choice[e] = ch_row[e];
    }
    __syncthreads();

    float sel_sum = 0.0f;
    for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
        float bv = -__builtin_huge_valf();
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < a.n_experts; e += 256u) {
            const float cv = s_choice[e];
            if (cv > bv || (cv == bv && e < bi)) {
                bv = cv;
                bi = e;
            }
        }
        hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
        const uint32_t best = s_idx[0];
        if (tid == 0u) {
            const float w = sc_row[best];
            out_eids[slot] = static_cast<int32_t>(best);
            out_w[slot] = w;
            sel_sum += w;
            s_choice[best] = -__builtin_huge_valf();
        }
        __syncthreads();
    }
    if (tid == 0u) {
        const float mul = (a.norm_topk_prob != 0u && sel_sum > 0.0f)
            ? (a.routed_scaling_factor / sel_sum)
            : a.routed_scaling_factor;
        for (uint32_t slot = 0u; slot < a.top_k; ++slot) {
            out_w[slot] *= mul;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_clamped_swiglu(Hix2Ds41ClampedSwigluArgs a) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = a.n_rows * a.inter_dim;
    if (idx >= total) return;
    const uint32_t r = idx / a.inter_dim;
    const uint32_t c = idx % a.inter_dim;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : a.inter_dim;
    const uint32_t out_st = (a.out_stride > 0u) ? a.out_stride : a.inter_dim;

    float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(r) * in_st + c]);
    float u = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.up_va)[static_cast<uint64_t>(r) * in_st + c]);
    if (a.limit > 0.0f) {
        g = fminf(g, a.limit);
        u = fminf(fmaxf(u, -a.limit), a.limit);
    }
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(r) * out_st + c] = hix2_f2h_bits(ds41_silu_f32(g) * u);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_moe_accum(Hix2Ds41MoeAccumArgs a) {
    const uint32_t m = blockIdx.x;
    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(a.routed_va);
    G_CPTR(float) weights = reinterpret_cast<G_CPTR(float)>(a.weights_va) + static_cast<uint64_t>(m) * a.top_k;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < a.top_k; ++s) {
        const float w = weights[s];
        if (w != 0.0f) {
            const float v = hix2_h_bits2f(routed[static_cast<uint64_t>(m * a.top_k + s) * a.hidden + d]);
            acc = fmaf(w, v, acc);
        }
    }
    if (a.has_shared != 0u && a.shared_va != 0ull) {
        acc += hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.shared_va)[static_cast<uint64_t>(m) * a.hidden + d]);
    }
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d] = hix2_f2h_bits(acc);
}

__device__ __forceinline__ float ds41_bf16_gemv_step_u4(
    uint64_t x_va,
    uint32_t m_row,
    uint32_t k_cols,
    uint32_t k_off,
    const uint32_t (&wp)[4],
    bool w_is_bf16,
    float acc
) {
    const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(m_row) * k_cols + k_off);
    const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (w_is_bf16) {
            float x0, x1;
            hix2_unpack_h2_word(xp[j], x0, x1);
            acc = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), acc);
            acc = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), acc);
        } else {
            acc = hix2_dot2_u32(xp[j], wp[j], acc);
        }
    }
    return acc;
}

__device__ __forceinline__ void ds41_bf16_gemv_store(
    uint64_t out_va,
    uint32_t m_row,
    uint32_t n_rows,
    uint32_t n,
    uint32_t lane,
    bool out_f32,
    float acc
) {
    const float r = hix2_wave_sum_f32(acc);
    if (lane == 0u) {
        const uint64_t o = static_cast<uint64_t>(m_row) * n_rows + n;
        if (out_f32) reinterpret_cast<G_PTR(float)>(out_va)[o] = r;
        else reinterpret_cast<G_PTR(uint16_t)>(out_va)[o] = hix2_f2h_bits(r);
    }
}

// Grid: (ceil(n_rows/4), m_tokens, 1) when pad0==0, or (ceil(n_rows/4), 1, 1) batched over m=0..m_tokens when pad0!=0.
// Block: (128, 1, 1) -> 4 Wave32 waves, 1 row per wave.
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_dense_bf16_gemv(Hix2Ds41Bf16GemvArgs a) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + wave;
    if (n >= a.n_rows || a.m_tokens == 0u) return;

    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va) + static_cast<uint64_t>(n) * a.k_cols;
    const uint32_t k_vec = a.k_cols & ~7u;
    const bool w_bf16 = (a.w_is_bf16 != 0u);
    const bool out_f32 = (a.out_f32 != 0u);

    if (a.pad0 == 0u) {
        const uint32_t m = blockIdx.y;
        if (m >= a.m_tokens) return;
        float acc = 0.0f;
        for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w + k), 1u);
            const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
            acc = ds41_bf16_gemv_step_u4(a.x_va, m, a.k_cols, k, wp, w_bf16, acc);
        }
        G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * a.k_cols;
        for (uint32_t k = k_vec + lane; k < a.k_cols; k += 32u) {
            const float wv = w_bf16 ? hix2_bf16_bits2f(w[k]) : hix2_h_bits2f(w[k]);
            acc = fmaf(hix2_h_bits2f(x[k]), wv, acc);
        }
        ds41_bf16_gemv_store(a.out_va, m, a.n_rows, n, lane, out_f32, acc);
        return;
    }

    if (blockIdx.y != 0u) return;
    for (uint32_t m0 = 0u; m0 < a.m_tokens; m0 += 8u) {
        const uint32_t m_cnt = (a.m_tokens - m0 < 8u) ? (a.m_tokens - m0) : 8u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w + k), 1u);
            const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
            if (0u < m_cnt) acc0 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 0u, a.k_cols, k, wp, w_bf16, acc0);
            if (1u < m_cnt) acc1 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 1u, a.k_cols, k, wp, w_bf16, acc1);
            if (2u < m_cnt) acc2 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 2u, a.k_cols, k, wp, w_bf16, acc2);
            if (3u < m_cnt) acc3 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 3u, a.k_cols, k, wp, w_bf16, acc3);
            if (4u < m_cnt) acc4 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 4u, a.k_cols, k, wp, w_bf16, acc4);
            if (5u < m_cnt) acc5 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 5u, a.k_cols, k, wp, w_bf16, acc5);
            if (6u < m_cnt) acc6 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 6u, a.k_cols, k, wp, w_bf16, acc6);
            if (7u < m_cnt) acc7 = ds41_bf16_gemv_step_u4(a.x_va, m0 + 7u, a.k_cols, k, wp, w_bf16, acc7);
        }
        for (uint32_t k = k_vec + lane; k < a.k_cols; k += 32u) {
            const float wv = w_bf16 ? hix2_bf16_bits2f(w[k]) : hix2_h_bits2f(w[k]);
            G_CPTR(uint16_t) xb = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m0) * a.k_cols + k;
            if (0u < m_cnt) acc0 = fmaf(hix2_h_bits2f(xb[0u * a.k_cols]), wv, acc0);
            if (1u < m_cnt) acc1 = fmaf(hix2_h_bits2f(xb[1u * a.k_cols]), wv, acc1);
            if (2u < m_cnt) acc2 = fmaf(hix2_h_bits2f(xb[2u * a.k_cols]), wv, acc2);
            if (3u < m_cnt) acc3 = fmaf(hix2_h_bits2f(xb[3u * a.k_cols]), wv, acc3);
            if (4u < m_cnt) acc4 = fmaf(hix2_h_bits2f(xb[4u * a.k_cols]), wv, acc4);
            if (5u < m_cnt) acc5 = fmaf(hix2_h_bits2f(xb[5u * a.k_cols]), wv, acc5);
            if (6u < m_cnt) acc6 = fmaf(hix2_h_bits2f(xb[6u * a.k_cols]), wv, acc6);
            if (7u < m_cnt) acc7 = fmaf(hix2_h_bits2f(xb[7u * a.k_cols]), wv, acc7);
        }
        if (0u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 0u, a.n_rows, n, lane, out_f32, acc0);
        if (1u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 1u, a.n_rows, n, lane, out_f32, acc1);
        if (2u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 2u, a.n_rows, n, lane, out_f32, acc2);
        if (3u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 3u, a.n_rows, n, lane, out_f32, acc3);
        if (4u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 4u, a.n_rows, n, lane, out_f32, acc4);
        if (5u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 5u, a.n_rows, n, lane, out_f32, acc5);
        if (6u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 6u, a.n_rows, n, lane, out_f32, acc6);
        if (7u < m_cnt) ds41_bf16_gemv_store(a.out_va, m0 + 7u, a.n_rows, n, lane, out_f32, acc7);
    }
}

__device__ __forceinline__ bool ds41_argmax_core(
    uint64_t logits_va, uint32_t m, uint32_t m_tokens, uint32_t vocab, uint32_t tid,
    float& out_val, uint32_t& out_idx) {
    if (m >= m_tokens) return false;
    G_CPTR(float) logits = reinterpret_cast<G_CPTR(float)>(logits_va) + static_cast<uint64_t>(m) * vocab;

    float bv = -__builtin_huge_valf();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t v = tid; v < vocab; v += 256u) {
        const float lv = logits[v];
        if (lv > bv || (lv == bv && v < bi)) {
            bv = lv;
            bi = v;
        }
    }
    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
    out_val = s_val[0];
    out_idx = s_idx[0];
    return (tid == 0u);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_argmax_f32(Hix2Ds41ArgmaxArgs a) {
    float bv = 0.0f;
    uint32_t bi = 0u;
    if (ds41_argmax_core(a.logits_va, blockIdx.x, a.m_tokens, a.vocab, threadIdx.x, bv, bi)) {
        reinterpret_cast<G_PTR(uint32_t)>(a.out_ids_va)[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_argmax_pair_f32(Hix2Ds41ArgmaxPairArgs a) {
    float bv = 0.0f;
    uint32_t bi = 0u;
    if (ds41_argmax_core(a.logits_va, blockIdx.x, a.m_tokens, a.vocab, threadIdx.x, bv, bi)) {
        reinterpret_cast<G_PTR(float)>(a.out_vals_va)[blockIdx.x] = bv;
        reinterpret_cast<G_PTR(uint32_t)>(a.out_ids_va)[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_moe_bucket(Hix2Ds41MoeBucketArgs a) {
    const uint32_t tid = threadIdx.x;
    if (a.n_experts > 512u) return;
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_start[512];
    __shared__ uint32_t s_pos[512];

    G_CPTR(int32_t) eids = reinterpret_cast<G_CPTR(int32_t)>(a.eids_va);
    G_PTR(uint32_t) act_eids = reinterpret_cast<G_PTR(uint32_t)>(a.active_eids_va);
    G_PTR(uint32_t) act_offs = reinterpret_cast<G_PTR(uint32_t)>(a.active_offs_va);
    G_PTR(uint32_t) sorted_pairs = reinterpret_cast<G_PTR(uint32_t)>(a.sorted_pairs_va);

    for (uint32_t e = tid; e < a.n_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_pos[e] = 0u;
        act_offs[e * 2u + 0u] = 0u;
        act_offs[e * 2u + 1u] = 0u;
    }
    __syncthreads();

    for (uint32_t p = tid; p < a.pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        atomicAdd(&s_cnt[eid], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t off = 0u;
        uint32_t n_act = 0u;
        for (uint32_t e = 0u; e < a.n_experts; ++e) {
            const uint32_t cnt = s_cnt[e];
            if (cnt > 0u) {
                act_eids[n_act] = e;
                act_offs[n_act * 2u + 0u] = off;
                act_offs[n_act * 2u + 1u] = cnt;
                s_start[e] = off;
                off += cnt;
                n_act += 1u;
            }
        }
    }
    __syncthreads();

    for (uint32_t p = tid; p < a.pairs; p += 256u) {
        const uint32_t eid = static_cast<uint32_t>(eids[p]) % a.n_experts;
        const uint32_t slot = atomicAdd(&s_pos[eid], 1u);
        sorted_pairs[s_start[eid] + slot] = p;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_ep_filter_routes(Hix2Ds41EpFilterArgs a) {
    const uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p >= a.pairs) return;
    const int32_t raw_id = reinterpret_cast<G_CPTR(int32_t)>(a.in_eids_va)[p];
    G_PTR(uint32_t) out_eids = reinterpret_cast<G_PTR(uint32_t)>(a.out_eids_va);
    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(a.out_weights_va);
    if (raw_id < 0 || a.n_experts == 0u || a.ep_world == 0u) {
        out_eids[p] = HIX2_MOE_SKIP_EID;
        out_wts[p] = 0.0f;
        return;
    }
    const uint32_t geid = static_cast<uint32_t>(raw_id) % a.n_experts;
    if ((geid % a.ep_world) == a.ep_rank) {
        out_eids[p] = geid / a.ep_world;
        out_wts[p] = reinterpret_cast<G_CPTR(float)>(a.in_weights_va)[p];
    } else {
        out_eids[p] = HIX2_MOE_SKIP_EID;
        out_wts[p] = 0.0f;
    }
}

__device__ __forceinline__ float ds41_reduce_tok_am_256(
    float local_am,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    __syncthreads();
    local_am = hix2_wave_max_f32(local_am);
    if (lane == 0u) s_red[wave] = local_am;
    __syncthreads();
    float tok_am = 0.0f;
    #pragma unroll
    for (int wg = 0; wg < 8; ++wg) tok_am = fmaxf(tok_am, s_red[wg]);
    return tok_am;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_rmsnorm_fwht_i8(Hix2Ds41RmsNormFwhtArgs a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t hidden = a.hidden;
    const bool do_pre_mix = (a.in_is_f32 == 2u);
    const uint32_t in_stride = do_pre_mix ? (hidden * 4u) : ((a.in_stride > 0u) ? a.in_stride : hidden);
    const uint32_t tiles = hidden >> 7;

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    float pm_g[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    if (do_pre_mix && a.has_prev != 0u && a.prev_gates_va != 0ull) {
        const float4 pg = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(a.prev_gates_va) + static_cast<uint64_t>(m) * 24u);
        pm_g[0] = pg.x; pm_g[1] = pg.y; pm_g[2] = pg.z; pm_g[3] = pg.w;
    }
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) o16 = (a.out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(a.out_f16_va) + static_cast<uint64_t>(m) * hidden)
        : nullptr;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(m) * hidden;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_red[8];

    auto load_x_w = [&](uint32_t col0, float (&xv)[4], float (&wv)[4]) __attribute__((always_inline)) {
        if (do_pre_mix) {
            if (a.has_prev != 0u && a.prev_gates_va != 0ull) {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(0u) * hidden + col0);
                const float4 r1 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(1u) * hidden + col0);
                const float4 r2 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(2u) * hidden + col0);
                const float4 r3 = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(3u) * hidden + col0);
                xv[0] = fmaf(pm_g[3], r3.x, fmaf(pm_g[2], r2.x, fmaf(pm_g[1], r1.x, pm_g[0] * r0.x)));
                xv[1] = fmaf(pm_g[3], r3.y, fmaf(pm_g[2], r2.y, fmaf(pm_g[1], r1.y, pm_g[0] * r0.y)));
                xv[2] = fmaf(pm_g[3], r3.z, fmaf(pm_g[2], r2.z, fmaf(pm_g[1], r1.z, pm_g[0] * r0.z)));
                xv[3] = fmaf(pm_g[3], r3.w, fmaf(pm_g[2], r2.w, fmaf(pm_g[1], r1.w, pm_g[0] * r0.w)));
            } else {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
                xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
            }
        } else if (a.in_is_f32 != 0u) {
            const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
            xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
        } else {
            const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(x16 + col0);
            hix2_unpack_h2_word(xp.x, xv[0], xv[1]);
            hix2_unpack_h2_word(xp.y, xv[2], xv[3]);
        }
        const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
        if (a.w_is_bf16 != 0u) {
            wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
            wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
            wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
            hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
        }
    };

    if (tiles <= 40u) {
        float4 rx[5];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float xv[4], wv[4];
                load_x_w(col0, xv, wv);
                sq = fmaf(xv[0], xv[0], sq);
                sq = fmaf(xv[1], xv[1], sq);
                sq = fmaf(xv[2], xv[2], sq);
                sq = fmaf(xv[3], xv[3], sq);
                rx[slot] = make_float4(xv[0], xv[1], xv[2], xv[3]);
            }
        }
        const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + a.eps);

        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
                float wv[4];
                if (a.w_is_bf16 != 0u) {
                    wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
                    wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
                    wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
                    wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
                } else {
                    hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
                    hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
                }
                const uint16_t h0 = hix2_f2h_bits(rx[slot].x * rms_inv * wv[0]);
                const uint16_t h1 = hix2_f2h_bits(rx[slot].y * rms_inv * wv[1]);
                const uint16_t h2 = hix2_f2h_bits(rx[slot].z * rms_inv * wv[2]);
                const uint16_t h3 = hix2_f2h_bits(rx[slot].w * rms_inv * wv[3]);
                if (o16 != nullptr) {
                    *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
                }
                float f[4] = {
                    hix2_h_bits2f(h0) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
                    hix2_h_bits2f(h1) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
                    hix2_h_bits2f(h2) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
                    hix2_h_bits2f(h3) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
                };
                if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);

        #pragma unroll
        for (uint32_t slot = 0u; slot < 5u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x_w(col0, xv, wv);
        sq = fmaf(xv[0], xv[0], sq);
        sq = fmaf(xv[1], xv[1], sq);
        sq = fmaf(xv[2], xv[2], sq);
        sq = fmaf(xv[3], xv[3], sq);
    }
    const float rms_inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(hidden) + a.eps);

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x_w(col0, xv, wv);
        const uint16_t h0 = hix2_f2h_bits(xv[0] * rms_inv * wv[0]);
        const uint16_t h1 = hix2_f2h_bits(xv[1] * rms_inv * wv[1]);
        const uint16_t h2 = hix2_f2h_bits(xv[2] * rms_inv * wv[2]);
        const uint16_t h3 = hix2_f2h_bits(xv[3] * rms_inv * wv[3]);
        if (o16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        }
        float f[4] = {
            hix2_h_bits2f(h0) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
            hix2_h_bits2f(h1) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
            hix2_h_bits2f(h2) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
            hix2_h_bits2f(h3) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
        };
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[m] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x_w(col0, xv, wv);
        float f[4] = {
            hix2_round_f16_f(xv[0] * rms_inv * wv[0]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 0u),
            hix2_round_f16_f(xv[1] * rms_inv * wv[1]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 1u),
            hix2_round_f16_f(xv[2] * rms_inv * wv[2]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 2u),
            hix2_round_f16_f(xv[3] * rms_inv * wv[3]) * hix2_rademacher_sign(a.seed, a.col_off + col0 + 3u),
        };
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_clamped_swiglu_fwht_i8(Hix2Ds41ClampedSwigluFwhtArgs a) {
    const uint32_t r = blockIdx.x;
    if (r >= a.n_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t inter_dim = a.inter_dim;
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : inter_dim;
    const uint32_t tiles = inter_dim >> 7;

    G_CPTR(uint16_t) g_row = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + static_cast<uint64_t>(r) * in_st;
    G_CPTR(uint16_t) u_row = reinterpret_cast<G_CPTR(uint16_t)>(a.up_va) + static_cast<uint64_t>(r) * in_st;
    G_PTR(int8_t) out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + static_cast<uint64_t>(r) * inter_dim;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_red[8];

    auto eval_tile = [&](uint32_t col0, float (&f)[4]) __attribute__((always_inline)) {
        const uint2 gp = *reinterpret_cast<G_CPTR(uint2)>(g_row + col0);
        const uint2 up = *reinterpret_cast<G_CPTR(uint2)>(u_row + col0);
        float gv[4], uv[4];
        hix2_unpack_h2_word(gp.x, gv[0], gv[1]);
        hix2_unpack_h2_word(gp.y, gv[2], gv[3]);
        hix2_unpack_h2_word(up.x, uv[0], uv[1]);
        hix2_unpack_h2_word(up.y, uv[2], uv[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g = gv[i];
            float u = uv[i];
            if (a.limit > 0.0f) {
                g = fminf(g, a.limit);
                u = fminf(fmaxf(u, -a.limit), a.limit);
            }
            const float prod = hix2_round_f16_f(ds41_silu_f32(g) * u);
            f[i] = prod * hix2_rademacher_sign(a.seed, a.col_off + col0 + static_cast<uint32_t>(i));
        }
        if (a.rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
    };

    if (tiles <= 32u) {
        float4 rx[4];
        float local_am = 0.0f;
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                float f[4];
                eval_tile(col0, f);
                rx[slot] = make_float4(f[0], f[1], f[2], f[3]);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
            }
        }
        const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
        const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
        if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
        #pragma unroll
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            const uint32_t t = slot * 8u + wave;
            if (t < tiles) {
                const uint32_t col0 = t * 128u + lane * 4u;
                const float4 rv = rx[slot];
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(rv.x, rv.y, rv.z, rv.w, inv);
            }
        }
        return;
    }

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        eval_tile(col0, f);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = ds41_reduce_tok_am_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) out_sc[r] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += 8u) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        eval_tile(col0, f);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}
