#pragma once
// HIX2-KIR Wave32 DeepSeek-V4.1 fused post-premix gate finalization + RMSNorm.
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch
// #ifdefs, zero scratch, preserving each operation's original reduction order.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

#include <stdint.h>

namespace hix2_kir {

// Preserve the original lane assignment, FMA order and Wave32 reduction.
// The same row must normalize identically regardless of alignment or stride.
__device__ __forceinline__ void ds41_rmsnorm(const Hix2Ds41RmsNormArgs& a) {
    const uint32_t m = hix2_readfirst_u32(blockIdx.x);
    if (m >= a.m_tokens) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t h_len = a.hidden;
    const uint32_t in_stride = (a.in_stride > 0u) ? a.in_stride : h_len;
    const uint32_t out_stride = (a.out_stride > 0u) ? a.out_stride : h_len;
    __shared__ float s_red[9];

    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(a.x_va) + static_cast<uint64_t>(m) * in_stride;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) o16 = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + static_cast<uint64_t>(m) * out_stride;
    G_PTR(float) o32 = reinterpret_cast<G_PTR(float)>(a.out_va) + static_cast<uint64_t>(m) * out_stride;

    // Cache the small KV and query rows through the reduction. Each wave
    // reads consecutive elements. In-place output starts after block_sum.
    if (h_len <= 2048u && (h_len & 255u) == 0u) {
        float values[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t h = tid + 256u * k;
            if (h < h_len) {
                const float v = a.in_is_f32 ? x32[h] : hix2_h_bits2f(x16[h]);
                values[k] = v;
                sq = fmaf(v, v, sq);
            }
        }
        const float inv = rsqrtf(block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(h_len) + a.eps);
        #pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t h = tid + 256u * k;
            if (h < h_len) {
                const float scale = a.w_is_bf16 ? hix2_bf16_bits2f(w[h]) : hix2_h_bits2f(w[h]);
                const float y = values[k] * inv * scale;
                if (a.out_is_f32) o32[h] = y;
                else o16[h] = hix2_f2h_bits(y);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = tid; h < h_len; h += 256u) {
        const float v = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(h_len) + a.eps);

    for (uint32_t h = tid; h < h_len; h += 256u) {
        const float xv = (a.in_is_f32 != 0u) ? x32[h] : hix2_h_bits2f(x16[h]);
        const float wv = (a.w_is_bf16 != 0u) ? hix2_bf16_bits2f(w[h]) : hix2_h_bits2f(w[h]);
        const float y = xv * inv * wv;
        if (a.out_is_f32 != 0u) o32[h] = y;
        else o16[h] = hix2_f2h_bits(y);
    }
}

struct Ds41GateNorm {
    Hix2Ds41MhcGatesSplitArgs gates;
    Hix2Ds41RmsNormArgs norm;
};
static_assert(sizeof(Ds41GateNorm) == 136, "Ds41GateNorm ABI");

// Shared single-pass vectorized fp16 H=5120 RMSNorm: caches uint2[5] (10 VGPRs) to halve DRAM reads.
__device__ __forceinline__ void ds41_rmsnorm_f16_5120(
    const Hix2Ds41RmsNormArgs& a,
    uint32_t m,
    uint32_t tid,
    float* scratch) {
    const uint32_t in_st = (a.in_stride > 0u) ? a.in_stride : 5120u;
    const uint32_t out_st = (a.out_stride > 0u) ? a.out_stride : 5120u;
    G_CPTR(uint2) x4 = reinterpret_cast<G_CPTR(uint2)>(a.x_va) + static_cast<uint64_t>(m) * (in_st >> 2);
    G_CPTR(uint2) w4 = reinterpret_cast<G_CPTR(uint2)>(a.w_va);
    G_PTR(uint2) y4 = reinterpret_cast<G_PTR(uint2)>(a.out_va) + static_cast<uint64_t>(m) * (out_st >> 2);
    uint2 raw[5];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint2 v = x4[k * 256u + tid];
        raw[k] = v;
        float a0, a1, a2, a3;
        unpack_h2_word(v.x, a0, a1);
        unpack_h2_word(v.y, a2, a3);
        sq = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sq))));
    }
    const float inv = rsqrtf(block_sum_f32<256>(sq, tid, scratch) / 5120.0f + a.eps);
    #pragma unroll
    for (uint32_t k = 0u; k < 5u; ++k) {
        const uint32_t dv = k * 256u + tid;
        const uint2 wp = w4[dv];
        float x0, x1, x2, x3, w0, w1, w2, w3;
        unpack_h2_word(raw[k].x, x0, x1);
        unpack_h2_word(raw[k].y, x2, x3);
        if (a.w_is_bf16 != 0u) {
            w0 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x));
            w1 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            w2 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y));
            w3 = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            unpack_h2_word(wp.x, w0, w1);
            unpack_h2_word(wp.y, w2, w3);
        }
        y4[dv] = make_uint2(
            pack_h2_bits_rn(x0 * inv * w0, x1 * inv * w1),
            pack_h2_bits_rn(x2 * inv * w2, x3 * inv * w3));
    }
}

// Separate workgroups retain each operation's original reduction order.
// Specialized for 64 pre-mix chunks and 5120 hidden features.
template <typename FinishGatesFn>
__device__ __forceinline__ void ds41_gate_norm(
    const Ds41GateNorm& args,
    FinishGatesFn finish_gates) {
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= args.norm.m_tokens) return;
    if (blockIdx.y == 0u) {
        if (tid >= 32u) return;
        const auto& g = args.gates;
        G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(g.part_va) + m * 1600u;
        float tot = 0.0f;
        if (tid < 25u) {
            float sums[4] = {};
            #pragma unroll 1
            for (uint32_t i = 0; i < 64u; i += 4u) {
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    sums[j] += part[(i + j) * 25u + tid];
            }
            tot = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        }
        const float sq = __shfl(tot, 24, 32);
        finish_gates(tid, tot, rsqrtf(sq / 20480.0f + g.rms_eps),
            reinterpret_cast<G_CPTR(float)>(g.base_va), reinterpret_cast<G_CPTR(float)>(g.scale_va),
            g.sinkhorn_iters, g.hc_eps, reinterpret_cast<G_PTR(float)>(g.out_gates_va) + m * 24u);
        return;
    }
    const auto& a = args.norm;
    __shared__ float scratch[9];
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(a.w_va);
    G_PTR(uint16_t) y = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + m * 5120u;
    if (a.in_is_f32 == 0u && a.out_is_f32 == 0u &&
        ((a.in_stride & 3u) == 0u) && ((a.out_stride & 3u) == 0u) &&
        ((a.x_va & 7ull) == 0ull) && ((a.w_va & 7ull) == 0ull) && ((a.out_va & 7ull) == 0ull)) {
        ds41_rmsnorm_f16_5120(a, m, tid, scratch);
        return;
    }
    const auto read_x = [&](uint32_t h) {
        const uint32_t i = m * 5120u + h;
        return a.in_is_f32 ? reinterpret_cast<G_CPTR(float)>(a.x_va)[i]
                           : hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va)[i]);
    };
    float sq = 0.0f;
    #pragma unroll 4
    for (uint32_t h = tid; h < 5120u; h += 256u) {
        const float v = read_x(h);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_f32<256>(sq, tid, scratch) / 5120.0f + a.eps);
    #pragma unroll 4
    for (uint32_t h = tid; h < 5120u; h += 256u) {
        const float scale = a.w_is_bf16 ? hix2_bf16_bits2f(w[h]) : hix2_h_bits2f(w[h]);
        y[h] = hix2_f2h_bits(read_x(h) * inv * scale);
    }
}

} // namespace hix2_kir
