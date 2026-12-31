#pragma once
// HIX2-KIR Wave32 DeepSeek-V4.1 narrow INT8 indexer scorer (short dense verify).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch
// #ifdefs, zero scratch. One lane owns a key and reuses it across every active
// query, matching BM64 integer dots and FP32 head FMA order.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_mma.h"

#include <stdint.h>

namespace hix2_kir {

// Grid (ceil(kv_len/256), 1, 1), block (256, 1, 1). No candidate mask.
__device__ __forceinline__ void ds41_indexer_score_i8_narrow(const Hix2Ds41IndexerScoreI8Args& a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t key = blockIdx.x * 256u + tid;
    const bool live = key < a.kv_len;
    alignas(16) __shared__ uint4 query[32][8];
    __shared__ float weights[32];
    uint4 packed[8];
    G_CPTR(uint4) keys = reinterpret_cast<G_CPTR(uint4)>(a.k_i8_va);
    const float scale = live ? reinterpret_cast<G_CPTR(float)>(a.k_sc_va)[key] : 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (live) packed[i] = keys[static_cast<uint64_t>(key) * 8u + i];
        else packed[i] = make_uint4(0, 0, 0, 0);
    }
    for (uint32_t m = 0; m < a.m_tokens; ++m) {
        const uint4 q = reinterpret_cast<G_CPTR(uint4)>(a.q_i8_va)[m * 256u + tid];
        float w = 0.0f;
        if (tid < 32u) {
            const uint32_t off = m * 32u + tid;
            w = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.weights_va)[off]) *
                a.weight_scale * reinterpret_cast<G_CPTR(float)>(a.q_sc_va)[off];
        }
        if (m != 0u) hix2_kir::kir_lds_barrier();
        query[tid >> 3][tid & 7u] = q;
        if (tid < 32u) weights[tid] = w;
        hix2_kir::kir_lds_barrier();
        float sum = 0.0f;
        #pragma unroll 1
        for (int h = 0; h < 32; ++h) {
            int32_t dot = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 v = query[h][i];
                const uint4 k = packed[i];
                dot = kir_dot4_i8(static_cast<int32_t>(k.x), static_cast<int32_t>(v.x), dot);
                dot = kir_dot4_i8(static_cast<int32_t>(k.y), static_cast<int32_t>(v.y), dot);
                dot = kir_dot4_i8(static_cast<int32_t>(k.z), static_cast<int32_t>(v.z), dot);
                dot = kir_dot4_i8(static_cast<int32_t>(k.w), static_cast<int32_t>(v.w), dot);
            }
            sum = fmaf(static_cast<float>(dot > 0 ? dot : 0), weights[h], sum);
        }
        const uint32_t limit = a.ratio ? (a.start_pos + m + 1u) / a.ratio : a.kv_len;
        if (live) {
            reinterpret_cast<G_PTR(float)>(a.out_scores_va)[static_cast<uint64_t>(m) * a.max_kv_stride + key] =
                key < limit ? sum * scale : -__builtin_huge_valf();
        }
    }
}

} // namespace hix2_kir
