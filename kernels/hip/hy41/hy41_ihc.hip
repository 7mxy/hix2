// HIX2-KIR: Hy4.1-Flash identity Hyper-Connections (iHC, no Sinkhorn)
// Pre-mix, post-add, and final hc_head collapse in forced FP32.
// 100% HIX2-KIR: Wave32, zero #ifdef HIX2_RDNA*, zero raw ISA, zero flat_load_/flat_store_.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

// iHC pre-mix: computes unweighted inv_rms over flat[hc_mult * hidden], projects hc_fn[2*hc_mult, flat],
// outputs pre-mixed sub_in[m, hidden] and post[m, hc_mult].
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_ihc_pre_mix(Hix2Hy41IhcArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t flat_dim = a.hc_mult * a.hidden;

    __shared__ float s_red[8];
    __shared__ float s_inv_rms;
    __shared__ float s_pre[8];

    G_CPTR(uint16_t) st = reinterpret_cast<G_CPTR(uint16_t)>(a.streams_va) + static_cast<uint64_t>(m) * flat_dim;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_f32_va);
    G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(a.base_f32_va);
    G_CPTR(float) scale = reinterpret_cast<G_CPTR(float)>(a.scale_f32_va);

    // 1. Unweighted inv_rms over flattened streams.
    float sq = 0.0f;
    for (uint32_t d = tid; d < flat_dim; d += 256u) {
        const float v = hix2_kir::f16_bits_to_f32(st[d]);
        sq = fmaf(v, v, sq);
    }
    const float w_sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        s_inv_rms = rsqrtf(tot / static_cast<float>(flat_dim) + a.rms_eps);
    }
    __syncthreads();

    // 2. One wave per mix row (2 * hc_mult <= 8).
    const float inv_rms = s_inv_rms;
    const uint32_t n_mix = 2u * a.hc_mult;
    if (wave < n_mix) {
        G_CPTR(float) fn_row = fn + static_cast<uint64_t>(wave) * flat_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < flat_dim; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(st[d]), fn_row[d], dot);
        }
        dot = hix2_kir::wave_sum_f32(dot) * inv_rms;
        if (lane == 0u) {
            if (wave < a.hc_mult) {
                s_pre[wave] = hix2_kir::sigmoid_f32(dot * scale[0] + base[wave]) + a.hc_eps;
            } else {
                const float pv = a.hc_magnitude * hix2_kir::sigmoid_f32(dot * scale[1] + base[wave]) + a.hc_eps;
                reinterpret_cast<G_PTR(float)>(a.post_f32_va)[static_cast<uint64_t>(m) * a.hc_mult + (wave - a.hc_mult)] = pv;
            }
        }
    }
    __syncthreads();

    // 3. Weighted stream sum -> out[m, hidden].
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < a.hc_mult; ++c) {
            acc = fmaf(s_pre[c], hix2_kir::f16_bits_to_f32(st[static_cast<uint64_t>(c) * a.hidden + d]), acc);
        }
        out[d] = hix2_kir::f32_to_f16_bits_rn(acc);
    }
}

// iHC post-add: streams[m, c, d] = post[m, c] * sub_out[m, d] + streams[m, c, d]
// Grid: ((hidden + 255) / 256, m_tokens, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_ihc_post_add(Hix2Hy41IhcArgs a) {
    const uint32_t d = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    if (d >= a.hidden || m >= a.m_tokens) return;

    const float sub_v = hix2_kir::f16_bits_to_f32(
        reinterpret_cast<G_CPTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d]);
    G_CPTR(float) post = reinterpret_cast<G_CPTR(float)>(a.post_f32_va) + static_cast<uint64_t>(m) * a.hc_mult;
    G_PTR(uint16_t) st = reinterpret_cast<G_PTR(uint16_t)>(a.streams_va) +
        static_cast<uint64_t>(m) * a.hc_mult * a.hidden;

    for (uint32_t c = 0u; c < a.hc_mult; ++c) {
        const uint64_t idx = static_cast<uint64_t>(c) * a.hidden + d;
        const float res = hix2_kir::f16_bits_to_f32(st[idx]);
        st[idx] = hix2_kir::f32_to_f16_bits_rn(fmaf(post[c], sub_v, res));
    }
}

// Final hc_head collapse: pre = sigmoid(mixes * scale[0] + base) + hc_eps, out = sum_c pre[c] * streams[c].
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void hix2_hy41_ihc_head_collapse(Hix2Hy41IhcArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t flat_dim = a.hc_mult * a.hidden;

    __shared__ float s_red[8];
    __shared__ float s_inv_rms;
    __shared__ float s_pre[8];

    G_CPTR(uint16_t) st = reinterpret_cast<G_CPTR(uint16_t)>(a.streams_va) + static_cast<uint64_t>(m) * flat_dim;
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(a.fn_f32_va);
    G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(a.base_f32_va);
    const float sc0 = reinterpret_cast<G_CPTR(float)>(a.scale_f32_va)[0];

    float sq = 0.0f;
    for (uint32_t d = tid; d < flat_dim; d += 256u) {
        const float v = hix2_kir::f16_bits_to_f32(st[d]);
        sq = fmaf(v, v, sq);
    }
    const float w_sq = hix2_kir::wave_sum_f32(sq);
    if (lane == 0u) s_red[wave] = w_sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_red[w];
        s_inv_rms = rsqrtf(tot / static_cast<float>(flat_dim) + a.rms_eps);
    }
    __syncthreads();

    if (wave < a.hc_mult) {
        G_CPTR(float) fn_row = fn + static_cast<uint64_t>(wave) * flat_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < flat_dim; d += 32u) {
            dot = fmaf(hix2_kir::f16_bits_to_f32(st[d]), fn_row[d], dot);
        }
        dot = hix2_kir::wave_sum_f32(dot) * s_inv_rms;
        if (lane == 0u) s_pre[wave] = hix2_kir::sigmoid_f32(dot * sc0 + base[wave]) + a.hc_eps;
    }
    __syncthreads();

    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * a.hidden;
    for (uint32_t d = tid; d < a.hidden; d += 256u) {
        float acc = 0.0f;
        for (uint32_t c = 0u; c < a.hc_mult; ++c) {
            acc = fmaf(s_pre[c], hix2_kir::f16_bits_to_f32(st[static_cast<uint64_t>(c) * a.hidden + d]), acc);
        }
        out[d] = hix2_kir::f32_to_f16_bits_rn(acc);
    }
}
