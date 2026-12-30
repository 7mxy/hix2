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

/// Fused single-token D=128 register-resident GDN recurrence + RMSNorm + output gate +
/// optional sign_in + FWHT-128 + blk128 int8 quant (1 v-head per TG, block=512, 16 waves/head).
/// Runs strictly after conv_silu so q/k/v conv_state has zero cross-TG race, and eliminates the
/// global y_raw round-trip + gdn_norm_gate_fwht_i8 dispatch/barrier on M=1 decode (1.24x, +176 us/30L).
static inline void kir_metal_gdn_rec_norm_fwht_i8_blk128_m1(
    uint64_t qkv_va,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t a_log_va,
    uint64_t dt_bias_va,
    uint64_t state_read_va,
    uint64_t state_write_va,
    uint64_t z_va,
    uint64_t norm_w_va,
    uint64_t fitq_sign_in_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint64_t out_sum_va,
    uint32_t num_k_heads,
    uint32_t num_v_heads,
    uint32_t output_gate_silu,
    float eps,
    float q_scale,
    uint3 bg,
    uint tid,
    threadgroup float* s_q,
    threadgroup float* s_k,
    threadgroup float* s_y,
    threadgroup float* s_red) {
    const uint hv = bg.x;
    if (hv >= num_v_heads || num_k_heads == 0u || (num_v_heads % num_k_heads) != 0u) return;

    const uint wave = tid >> 5;   // 0..15 (16 waves / head)
    const uint lane = tid & 31u;  // 0..31
    const uint hk = hv / (num_v_heads / num_k_heads);
    const uint k_off = num_k_heads * 128u;
    const uint v_off = 2u * k_off;

    const device uint16_t* qkv_row = reinterpret_cast<const device uint16_t*>(qkv_va);
    const device uint16_t* a_base = reinterpret_cast<const device uint16_t*>(a_va);
    const device uint16_t* b_base = reinterpret_cast<const device uint16_t*>(b_va);
    const device float* a_log_p = reinterpret_cast<const device float*>(a_log_va);
    const device uint16_t* dt_bias_p = reinterpret_cast<const device uint16_t*>(dt_bias_va);
    const device float* state_in = reinterpret_cast<const device float*>(state_read_va) + uint64_t(hv) * 128u * 128u;
    device float* state_out = reinterpret_cast<device float*>(state_write_va) + uint64_t(hv) * 128u * 128u;
    const device uint16_t* z_base = reinterpret_cast<const device uint16_t*>(z_va);
    const device uint16_t* nw_p = reinterpret_cast<const device uint16_t*>(norm_w_va);
    const device uint32_t* sig_p = (fitq_sign_in_va != 0ull) ? reinterpret_cast<const device uint32_t*>(fitq_sign_in_va) : nullptr;
    device int8_t* out_i8_base = reinterpret_cast<device int8_t*>(out_i8_va);
    device float* out_sc = reinterpret_cast<device float*>(out_sc_va);
    device int32_t* out_sum = reinterpret_cast<device int32_t*>(out_sum_va);

    // L2-normalize q and k using waves 0..3 (q) and 4..7 (k).
    if (tid < 128u) {
        const float qf = kir_metal_gdn_h2f(qkv_row[hk * 128u + tid]);
        const float qw = simd_sum(qf * qf);
        if (lane == 0u) s_red[wave] = qw;
        s_q[tid] = qf;
    } else if (tid < 256u) {
        const float kf = kir_metal_gdn_h2f(qkv_row[k_off + hk * 128u + (tid - 128u)]);
        const float kw = simd_sum(kf * kf);
        if (lane == 0u) s_red[wave] = kw;
        s_k[tid - 128u] = kf;
    }

    const float neg_exp_a_log = -exp(a_log_p[hv]);
    const float dt_b = kir_metal_gdn_h2f(dt_bias_p[hv]);

    // Overlap state loads with s_red reduction barrier.
    float4 s_reg[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint j = wave + r * 16u;
        s_reg[r] = *(reinterpret_cast<const device float4*>(state_in + uint64_t(j) * 128u) + lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        s_q[tid] *= rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + eps) * q_scale;
    } else if (tid < 256u) {
        s_k[tid - 128u] *= rsqrt((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float av = kir_metal_gdn_h2f(a_base[hv]);
    const float bv = kir_metal_gdn_h2f(b_base[hv]);
    const float x_dt = av + dt_b;
    const float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
    const float decay = exp(neg_exp_a_log * sp);
    const float beta = 1.0f / (1.0f + exp(-bv));

    const float4 k4 = *reinterpret_cast<const threadgroup float4*>(&s_k[lane * 4u]);
    const float4 q4 = *reinterpret_cast<const threadgroup float4*>(&s_q[lane * 4u]);
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint j = wave + r * 16u;
        float4 s4 = s_reg[r] * decay;
        const float v_pred = simd_sum(dot(s4, k4));
        const float delta = beta * (kir_metal_gdn_h2f(qkv_row[v_off + hv * 128u + j]) - v_pred);
        s4 = fma(float4(delta), k4, s4);
        *(reinterpret_cast<device float4*>(state_out + uint64_t(j) * 128u) + lane) = s4;
        const float yj = simd_sum(dot(s4, q4));
        if (lane == 0u) s_y[j] = yj;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (wave == 0u) {
        const uint col0 = hv * 128u + lane * 4u;
        const float4 y4 = *reinterpret_cast<const threadgroup float4*>(&s_y[lane * 4u]);
        const float sq = simd_sum(fma(y4.x, y4.x, fma(y4.y, y4.y, fma(y4.z, y4.z, y4.w * y4.w))));
        const float inv_rms = rsqrt(sq * (1.0f / 128.0f) + eps);
        const uint2 nw_u2 = *reinterpret_cast<const device uint2*>(nw_p + lane * 4u);
        const half2 nh0 = as_type<half2>(nw_u2.x);
        const half2 nh1 = as_type<half2>(nw_u2.y);
        const uint2 z_u2 = *reinterpret_cast<const device uint2*>(z_base + col0);
        const half2 zh0 = as_type<half2>(z_u2.x);
        const half2 zh1 = as_type<half2>(z_u2.y);
        const float z0 = float(zh0.x), z1 = float(zh0.y), z2 = float(zh1.x), z3 = float(zh1.y);
        const float s0 = 1.0f / (1.0f + exp(-z0));
        const float s1 = 1.0f / (1.0f + exp(-z1));
        const float s2 = 1.0f / (1.0f + exp(-z2));
        const float s3 = 1.0f / (1.0f + exp(-z3));
        const bool use_silu = (output_gate_silu != 0u);
        float f0 = float(half((y4.x * inv_rms) * float(nh0.x) * (use_silu ? (z0 * s0) : s0)));
        float f1 = float(half((y4.y * inv_rms) * float(nh0.y) * (use_silu ? (z1 * s1) : s1)));
        float f2 = float(half((y4.z * inv_rms) * float(nh1.x) * (use_silu ? (z2 * s2) : s2)));
        float f3 = float(half((y4.w * inv_rms) * float(nh1.y) * (use_silu ? (z3 * s3) : s3)));
        if (sig_p != nullptr) {
            const uint32_t sw = sig_p[col0 >> 5];
            const uint32_t b = col0 & 31u;
            if (((sw >> (b + 0u)) & 1u) != 0u) f0 = -f0;
            if (((sw >> (b + 1u)) & 1u) != 0u) f1 = -f1;
            if (((sw >> (b + 2u)) & 1u) != 0u) f2 = -f2;
            if (((sw >> (b + 3u)) & 1u) != 0u) f3 = -f3;
        }
        float a0 = f0 + f1, a1 = f0 - f1, a2 = f2 + f3, a3 = f2 - f3;
        f0 = a0 + a2; f1 = a1 + a3; f2 = a0 - a2; f3 = a1 - a3;
        #pragma unroll
        for (uint32_t st = 1u; st < 32u; st <<= 1u) {
            const bool hi = (lane & st) != 0u;
            const float o0 = simd_shuffle_xor(f0, st); f0 = hi ? (o0 - f0) : (f0 + o0);
            const float o1 = simd_shuffle_xor(f1, st); f1 = hi ? (o1 - f1) : (f1 + o1);
            const float o2 = simd_shuffle_xor(f2, st); f2 = hi ? (o2 - f2) : (f2 + o2);
            const float o3 = simd_shuffle_xor(f3, st); f3 = hi ? (o3 - f3) : (f3 + o3);
        }
        const float fwht128_norm = 0.08838834764831845f;
        f0 *= fwht128_norm; f1 *= fwht128_norm; f2 *= fwht128_norm; f3 *= fwht128_norm;
        const float h_am = simd_max(fmax(fmax(fabs(f0), fabs(f1)), fmax(fabs(f2), fabs(f3))));
        const float inv_q = (h_am > 0.0f) ? (127.0f / h_am) : 0.0f;
        const int32_t q0 = int32_t(clamp(rint(f0 * inv_q), -127.0f, 127.0f));
        const int32_t q1 = int32_t(clamp(rint(f1 * inv_q), -127.0f, 127.0f));
        const int32_t q2 = int32_t(clamp(rint(f2 * inv_q), -127.0f, 127.0f));
        const int32_t q3 = int32_t(clamp(rint(f3 * inv_q), -127.0f, 127.0f));
        const uint32_t q4p = (uint32_t(q0) & 0xFFu) |
                             ((uint32_t(q1) & 0xFFu) << 8) |
                             ((uint32_t(q2) & 0xFFu) << 16) |
                             ((uint32_t(q3) & 0xFFu) << 24);
        *reinterpret_cast<device uint32_t*>(out_i8_base + col0) = q4p;
        const int32_t sloc = simd_sum(q0 + q1 + q2 + q3);
        if (lane == 0u) {
            out_sc[hv] = h_am * (1.0f / 127.0f);
            out_sum[hv] = sloc;
        }
    }
}

} // namespace hix2_metal
