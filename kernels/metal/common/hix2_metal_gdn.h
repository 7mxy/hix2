// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Reusable batched Gated DeltaNet (GDN) primitives for Apple Silicon.
// Houses causal depthwise conv1d (K=4) + SiLU and register-resident D=128 delta-rule
// recurrence primitives so model kernels stay thin wrappers.
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace hix2_metal {

static inline float kir_metal_gdn_h2f(uint16_t bits) {
    return float(as_type<half>(bits));
}

static inline uint16_t kir_metal_gdn_f2h(float v) {
    return as_type<uint16_t>(half(v));
}

static inline float kir_metal_gdn_silu(float x) {
    return x / (1.0f + exp2(-x * 1.4426950408889634f));
}

/// Batched causal depthwise conv1d (K=4) + SiLU across up to 4 sequences per launch.
static inline void kir_metal_gdn_conv_silu_k4_batch(
    uint64_t qkv_io_va,
    uint64_t conv_w_va,
    thread const uint64_t (&conv_state_vas)[4],
    thread const uint32_t (&tok_offs)[4],
    thread const uint32_t (&m_tokens)[4],
    uint32_t batch_count,
    uint32_t channels,
    uint32_t kernel_size,
    uint32_t update_state,
    uint3 bg,
    uint tid) {
    const uint b = bg.y;
    const uint c = bg.x * 256u + tid;
    if (b >= batch_count || c >= channels || kernel_size != 4u) return;
    const uint C = channels;
    device uint16_t* qkv = reinterpret_cast<device uint16_t*>(qkv_io_va) + uint64_t(tok_offs[b]) * C;
    const device uint16_t* cw = reinterpret_cast<const device uint16_t*>(conv_w_va) + uint64_t(c) * 4u;
    device uint16_t* st = reinterpret_cast<device uint16_t*>(conv_state_vas[b]) + uint64_t(c) * 3u;
    const float w0 = kir_metal_gdn_h2f(cw[0]);
    const float w1 = kir_metal_gdn_h2f(cw[1]);
    const float w2 = kir_metal_gdn_h2f(cw[2]);
    const float w3 = kir_metal_gdn_h2f(cw[3]);
    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    const uint mt = m_tokens[b];
    for (uint t = 0u; t < mt; ++t) {
        const uint64_t idx = uint64_t(t) * C + c;
        const uint16_t xb = qkv[idx];
        const float y = w0 * kir_metal_gdn_h2f(h0) + w1 * kir_metal_gdn_h2f(h1) +
                        w2 * kir_metal_gdn_h2f(h2) + w3 * kir_metal_gdn_h2f(xb);
        h0 = h1;
        h1 = h2;
        h2 = xb;
        qkv[idx] = kir_metal_gdn_f2h(kir_metal_gdn_silu(y));
    }
    if (update_state != 0u) {
        st[0] = h0;
        st[1] = h1;
        st[2] = h2;
    }
}

/// Batched register-resident D=128 GDN recurrence across up to 4 sequences per launch.
static inline void kir_metal_gdn_rec_reg_d128_batch(
    uint64_t qkv_va,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t a_log_va,
    uint64_t dt_bias_va,
    uint64_t y_raw_va,
    thread const uint64_t (&state_io_vas)[4],
    thread const uint32_t (&tok_offs)[4],
    thread const uint32_t (&m_tokens)[4],
    uint32_t batch_count,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t head_dim,
    uint32_t update_state,
    float eps,
    float q_scale,
    uint3 grid_dim,
    uint3 bg,
    uint tid,
    threadgroup float* s_q,
    threadgroup float* s_k,
    threadgroup float* s_red) {
    const uint b = bg.z;
    const uint hv = bg.x;
    const uint j_blk = bg.y;
    const uint n_jblk = grid_dim.y;
    if (b >= batch_count || hv >= num_v_heads || head_dim != 128u || n_jblk == 0u) return;

    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint hk = hv / (num_v_heads / num_k_heads);
    const uint k_off = num_k_heads * 128u;
    const uint v_off = 2u * k_off;
    const uint qkv_stride = v_off + num_v_heads * 128u;
    const uint y_stride = num_v_heads * 128u;
    const uint64_t toff = uint64_t(tok_offs[b]);
    const uint m_tok = m_tokens[b];

    const device uint16_t* qkv_base = reinterpret_cast<const device uint16_t*>(qkv_va) + toff * qkv_stride;
    const device uint16_t* a_base = reinterpret_cast<const device uint16_t*>(a_va) + toff * num_v_heads;
    const device uint16_t* b_base = reinterpret_cast<const device uint16_t*>(b_va) + toff * num_v_heads;
    const device float* a_log_p = reinterpret_cast<const device float*>(a_log_va);
    const device uint16_t* dt_bias_p = reinterpret_cast<const device uint16_t*>(dt_bias_va);
    device float* state_base = reinterpret_cast<device float*>(state_io_vas[b]) + uint64_t(hv) * 128u * 128u;
    device float* y_raw_base = reinterpret_cast<device float*>(y_raw_va) + toff * y_stride;

    const float neg_exp_a_log = -exp(a_log_p[hv]);
    const float dt_b = kir_metal_gdn_h2f(dt_bias_p[hv]);

    const uint total_waves = n_jblk * 4u;
    const uint j_base = j_blk * 4u + wave;
    float4 s_reg[4];
    uint n_owned = 0u;
    for (uint j = j_base; j < 128u && n_owned < 4u; j += total_waves) {
        s_reg[n_owned++] = *(reinterpret_cast<device const float4*>(state_base + uint64_t(j) * 128u) + lane);
    }

    for (uint t = 0u; t < m_tok; ++t) {
        const device uint16_t* qkv_row = qkv_base + uint64_t(t) * qkv_stride;
        const float qf = kir_metal_gdn_h2f(qkv_row[hk * 128u + tid]);
        const float kf = kir_metal_gdn_h2f(qkv_row[k_off + hk * 128u + tid]);
        const float qw = simd_sum(qf * qf);
        const float kw = simd_sum(kf * kf);
        if (lane == 0u) {
            s_red[wave] = qw;
            s_red[4u + wave] = kw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_q = rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + eps) * q_scale;
        const float inv_k = rsqrt((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float av = kir_metal_gdn_h2f(a_base[uint64_t(t) * num_v_heads + hv]);
        const float bv = kir_metal_gdn_h2f(b_base[uint64_t(t) * num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
        const float decay = exp(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + exp(-bv));

        const float4 k4 = *reinterpret_cast<const threadgroup float4*>(&s_k[lane * 4u]);
        const float4 q4 = *reinterpret_cast<const threadgroup float4*>(&s_q[lane * 4u]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const device uint16_t* v_row = qkv_row + v_off + hv * 128u;
        device float* y_row = y_raw_base + uint64_t(t) * y_stride + hv * 128u;

        for (uint r = 0u; r < n_owned; ++r) {
            const uint j = j_base + r * total_waves;
            float4 s4 = s_reg[r] * decay;
            const float v_pred = simd_sum(dot(s4, k4));
            const float delta = beta * (kir_metal_gdn_h2f(v_row[j]) - v_pred);
            s4 = fma(float4(delta), k4, s4);
            s_reg[r] = s4;
            const float yj = simd_sum(dot(s4, q4));
            if (lane == 0u) y_row[j] = yj;
        }
    }

    if (update_state != 0u) {
        for (uint r = 0u; r < n_owned; ++r) {
            const uint j = j_base + r * total_waves;
            *(reinterpret_cast<device float4*>(state_base + uint64_t(j) * 128u) + lane) = s_reg[r];
        }
    }
}

} // namespace hix2_metal
