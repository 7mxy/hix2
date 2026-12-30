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

struct Ds41GateNorm {
    Hix2Ds41MhcGatesSplitArgs gates;
    Hix2Ds41RmsNormArgs norm;
};
static_assert(sizeof(Ds41GateNorm) == 136, "Ds41GateNorm ABI");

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
