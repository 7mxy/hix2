// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#include "../../../abi/common/hix2_quant_abi.h"
#include "hix2_kir_fitq2.h"

// One CTA covers 32 output channels. Process at most four rows at once,
// including the second half of an eight-entry group when present.
namespace hix2_kir {
__device__ __forceinline__ Fitq2LoWords fitq2_next_lo(
    G_CPTR(uint32_t) tile, uint32_t r, const Fitq2V4Dyn& dyn) {
    const uint32_t wc = dyn.wc();
    Fitq2LoWords words = {};
    if (r < wc) words.coarse0 = fitq2_load_u32_slc_ex<false, false>(tile + r, 0u);
    if (r + 16u < wc) words.coarse1 = fitq2_load_u32_slc_ex<false, false>(tile + 16u + r, 0u);
    if (dyn.fbits() == 2u || (dyn.fbits() == 1u && r < 8u))
        words.fine = fitq2_load_u32_slc_ex<false, false>(tile + wc + r, 0u);
    return words;
}

__device__ __forceinline__ void fitq2_v4_lo_grouped_wave32(const Hix2FitqGemvA8GroupedArgs& args) {
    constexpr uint32_t id = kFitq2V4LoId;
    __shared__ int32_t dots[4][4][32];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = blockIdx.x * 32u + lane;
    const uint32_t count = hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_uniq_va));
    for (uint32_t g = blockIdx.y; g < count; g += gridDim.y) {
        G_CPTR(Hix2MoeUniqueGroup) group = reinterpret_cast<G_CPTR(Hix2MoeUniqueGroup)>(args.groups_va) + g;
        const uint32_t eid = hix2_readfirst_u32(group->eid);
        const uint32_t entries = hix2_readfirst_u32(group->count);
        if (static_cast<int32_t>(eid) < 0 || !entries || entries > 8u) continue;
        G_CPTR(Hix2FitqDesc) d = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va) + eid;
        const uint32_t code = hix2_readfirst_u32(d->code);
        if (!fitq2_matches_code<id>(code)) continue;
        const uint32_t n = d->r_total;
        const uint32_t k = d->k_cols;
        if (blockIdx.x * 32u >= n) continue;
        const uint32_t tiles = k >> 4u;
        const uint32_t nk = (k + 127u) >> 7u;
        const uint32_t r = lane & 15u;
        const uint32_t half = lane & 16u;
        const Fitq2V4Dyn dyn = fitq2_make_v4_dyn<id>(code);
        const Fitq2LanePlan plan = fitq2_make_lane_plan_v4(r, half, dyn);
        const float unit = fitq2_desc_unit<id>(d);
        G_CPTR(uint32_t) weights = reinterpret_cast<G_CPTR(uint32_t)>(d->qdata_va);
        G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va);
        for (uint32_t part = 0; 4u * part < entries; ++part) {
            const uint32_t remaining = entries - 4u * part;
            const uint32_t rows = remaining < 4u ? remaining : 4u;
            const uint32_t op = hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->out_pid)[part]);
            const uint32_t xr = args.x_is_pid ? op : hix2_readfirst_u32(reinterpret_cast<G_CPTR(uint32_t)>(group->xrow)[part]);
            const uint32_t first = ((xr >> (8u * wave)) & 255u) * nk;
            float acc = 0.0f;
            // Assign a wave per K block. Exchange integer dots, then accumulate
            // each output row in the original, strictly increasing K-block order.
            for (uint32_t start = 0; start < nk; start += 4u) {
                const uint32_t begin = (start + wave) * 8u;
                int32_t sum[4] = {};
                // Prime one tile per live wave. Keep the last iteration
                // inside this K block, including a partial final wave.
                const uint32_t end = begin + 8u < tiles ? begin + 8u : tiles;
                if (col < n && begin < end) {
                    const uint64_t stride = static_cast<uint64_t>(n >> 4u) * dyn.w();
                    G_CPTR(uint32_t) ptr = weights + begin * stride + (col >> 4u) * dyn.w();
                    Fitq2LoWords next = fitq2_next_lo(ptr, r, dyn);
                    #pragma unroll 1
                    for (uint32_t kt = begin; kt < end; ++kt) {
                        const uint4 x0 = x[(xr & 255u) * tiles + kt];
                        const Fitq2LoWords current = next;
                        if (kt + 1u < end) {
                            ptr += stride;
                            next = fitq2_next_lo(ptr, r, dyn);
                        }
                        uint32_t q[4];
                        fitq2_decode_tile_row_v4<id, false, false, true, true>(
                            weights, col >> 4u, n >> 4u, kt, r, half, plan, dyn, 0u, q, current);
                        sum[0] += fitq_dot16_u4(q, x0);
                    #pragma unroll
                        for (uint32_t m = 1; m < 4u; ++m) {
                            if (m < rows) {
                                const uint32_t row = (xr >> (8u * m)) & 255u;
                                sum[m] += fitq_dot16_u4(q, x[row * tiles + kt]);
                            }
                        }
                    }
                }
                __syncthreads();
            #pragma unroll
                for (uint32_t m = 0; m < 4u; ++m)
                    dots[m][wave][lane] = sum[m];
                __syncthreads();
                if (wave < rows) {
                #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        if (start + i < nk) {
                            const uint32_t j = first + start + i;
                            acc += fitq2_blk_contrib<id>(dots[wave][i][lane], unit,
                                reinterpret_cast<G_CPTR(float)>(args.x_sc_va)[j],
                                reinterpret_cast<G_CPTR(int32_t)>(args.x_sum_va)[j], dyn.kShiftC);
                        }
                    }
                }
            }
            if (wave < rows && col < n) {
                const uint32_t row = (op >> (8u * wave)) & 255u;
                const float scale = reinterpret_cast<G_CPTR(float)>(d->eff_scale_va)[col];
                fitq_store_elem(args.out_va, static_cast<uint64_t>(row) * args.out_stride + col, args.out_f32, acc * scale);
            }
        }
    }
}
} // namespace hix2_kir

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_v4_lo_grouped_wave32(Hix2FitqGemvA8GroupedArgs args) {
    hix2_kir::fitq2_v4_lo_grouped_wave32(args);
}
