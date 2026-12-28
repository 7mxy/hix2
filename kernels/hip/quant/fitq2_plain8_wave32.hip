// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#include "../../../abi/common/hix2_quant_abi.h"
#include "hix2_kir_fitq2.h"

// Plain8 rows are contiguous in K. Keep the existing eight-lane sum order
// but give a group of eight lanes only two channels instead of eight.
// A weight vector feeds four verifier rows before the next K block.
namespace hix2_kir {
__device__ __forceinline__ void fitq2_plain8_wave32(const Hix2FitqGemvA8Args& args) {
    G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    const uint32_t n = d->r_total;
    const uint32_t k = d->k_cols;
    const uint32_t first_row = blockIdx.y * 4u;
    if (args.router_ids_va || args.m_tokens < 4u || args.m_tokens > 8u ||
        args.m_tokens <= first_row || d->code != HIX2_FITQ_CODE_V2_PLAIN8 ||
        (k & 127u) || (n & 31u) || blockIdx.x >= n / 32u || args.out_stride < n) return;
    const uint32_t lane = threadIdx.x & 7u;
    const uint32_t c = blockIdx.x * 32u + (threadIdx.x >> 3);
    const uint32_t nt = k >> 4;
    const uint32_t nb = k >> 7;
    G_CPTR(uint4) w = reinterpret_cast<G_CPTR(uint4)>(d->qdata_va) + c * nt;
    G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + first_row * nt;
    G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + first_row * nb;
    float sums[2][4] = {};
    #pragma unroll 2
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t t = b * 8u + lane;
        #pragma unroll
        for (uint32_t ch = 0; ch < 2; ++ch) {
            const uint4 q = w[ch * 16u * nt + t];
            const uint32_t v[4] = {q.x ^ 0x80808080u, q.y ^ 0x80808080u, q.z ^ 0x80808080u, q.w ^ 0x80808080u};
            #pragma unroll
            for (uint32_t m = 0; m < 4; ++m) {
                if (first_row + m < args.m_tokens)
                    sums[ch][m] += static_cast<float>(fitq_dot16_u4(v, x[m * nt + t])) * scales[m * nb + b];
            }
        }
    }
    #pragma unroll
    for (uint32_t ch = 0; ch < 2; ++ch) {
        const uint32_t col = c + ch * 16u;
        const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
        #pragma unroll
        for (uint32_t m = 0; m < 4; ++m) {
            float a = sums[ch][m];
            a += hix2_shfl_xor_f32<4>(a);
            a += hix2_shfl_xor_f32<2>(a);
            a += hix2_shfl_xor_f32<1>(a);
            if (lane == m && first_row + m < args.m_tokens)
                fitq_store_elem(args.out_va, static_cast<uint64_t>(first_row + m) * args.out_stride + col,
                                args.out_f32, a * scale);
        }
    }
}
} // namespace hix2_kir

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_plain8_wave32(Hix2FitqGemvA8Args args) {
    hix2_kir::fitq2_plain8_wave32(args);
}
