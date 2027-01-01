// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 MoE utility ops for Inkling-2.
// Mirrors kernels/hip/inkling2/inkling2_moe_ops.hip using [[buffer(0)]] ABI structs:
// - hix2_moe_router_topk8_f32
// - hix2_softcapped_swiglu_f16
// - hix2_build_moe_unique_groups

#include "hix2_metal_common.h"
#include "hix2_metal_moe_sort.h"
#include "hix2_metal_reduce.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

struct Hix2MoeRouterTopk8Args {
    uint64_t x_va;
    uint64_t w_router_va;
    uint64_t bias_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    float route_scale;
    uint32_t pad;
};

struct Hix2SoftcappedSwigluArgs {
    uint64_t gate_up_va;
    uint64_t out_va;
    uint32_t n_rows;
    uint32_t inter_size;
    float gate_cap;
    float up_cap;
};

struct Hix2BuildMoeUniqueGroupsArgs {
    uint64_t router_ids_va;
    uint64_t groups_out_va;
    uint64_t num_uniq_out_va;
    uint32_t m_batch;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t max_groups;
};

kernel void hix2_moe_router_topk8_f32(
    constant Hix2MoeRouterTopk8Args& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t ne = a.num_experts;
    const uint32_t top_k = a.top_k;
    const uint32_t H = a.hidden_size;
    if (t >= a.m_tokens || ne == 0u || ne > 256u || top_k == 0u || top_k > ne) return;

    threadgroup uint16_t lds_x[4096];
    threadgroup float lds_scores[256];
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    device const uint16_t* x_row = reinterpret_cast<device const uint16_t*>(a.x_va) + uint64_t(t) * H;
    const bool use_tg = (H <= 4096u);

    if (use_tg) {
        if ((H & 7u) == 0u && ((reinterpret_cast<uint64_t>(x_row)) & 15ull) == 0ull) {
            device const uint4* x4 = reinterpret_cast<device const uint4*>(x_row);
            threadgroup uint4* lx4 = reinterpret_cast<threadgroup uint4*>(lds_x);
            for (uint32_t i = tid; i < (H >> 3); i += 128u) lx4[i] = x4[i];
        } else {
            for (uint32_t h = tid; h < H; h += 128u) lds_x[h] = x_row[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool can_w4 = ((H & 3u) == 0u) && ((a.w_router_va & 15ull) == 0ull);
    for (uint32_t e = wave; e < ne; e += 4u) {
        float dot = 0.0f;
        if (can_w4) {
            device const float4* w4 = reinterpret_cast<device const float4*>(
                reinterpret_cast<device const float*>(a.w_router_va) + uint64_t(e) * H);
            for (uint32_t h4 = lane; h4 < (H >> 2); h4 += 32u) {
                const float4 wv = w4[h4];
                float x0, x1, x2, x3;
                if (use_tg) {
                    const uint2 xv = reinterpret_cast<threadgroup const uint2*>(lds_x)[h4];
                    hix2_unpack_h2_word(xv.x, x0, x1);
                    hix2_unpack_h2_word(xv.y, x2, x3);
                } else {
                    const uint32_t h = h4 * 4u;
                    x0 = hix2_h_bits2f(x_row[h + 0u]);
                    x1 = hix2_h_bits2f(x_row[h + 1u]);
                    x2 = hix2_h_bits2f(x_row[h + 2u]);
                    x3 = hix2_h_bits2f(x_row[h + 3u]);
                }
                dot += x0 * wv.x + x1 * wv.y + x2 * wv.z + x3 * wv.w;
            }
        } else {
            device const float* wr = reinterpret_cast<device const float*>(a.w_router_va) + uint64_t(e) * H;
            for (uint32_t h = lane; h < H; h += 32u) {
                const float xv = use_tg ? hix2_h_bits2f(lds_x[h]) : hix2_h_bits2f(x_row[h]);
                dot += xv * wr[h];
            }
        }
        dot = hix2_metal::kir_metal_wave_sum_f32(dot);
        if (lane == 0u) lds_scores[e] = 1.0f / (1.0f + exp(-dot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wave 0 exact register top-k with bias selection and route_scale normalization.
    if (wave == 0u) {
        device const float* bias = reinterpret_cast<device const float*>(a.bias_va);
        device uint32_t* out_ids = reinterpret_cast<device uint32_t*>(a.out_ids_va) + uint64_t(t) * top_k;
        device float* out_wts = reinterpret_cast<device float*>(a.out_weights_va) + uint64_t(t) * top_k;

        float raw[8];
        float sel[8];
        uint32_t mask = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = i * 32u + lane;
            if (e < ne) {
                raw[i] = lds_scores[e];
                sel[i] = raw[i] + ((bias != nullptr) ? bias[e] : 0.0f);
                mask |= (1u << i);
            } else {
                raw[i] = 0.0f;
                sel[i] = -INFINITY;
            }
        }

        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float best_s = -INFINITY;
            uint32_t best_e = 0xFFFFFFFFu;
            for (uint32_t i = 0u; i < 8u; ++i) {
                if ((mask & (1u << i)) != 0u) {
                    const uint32_t e = i * 32u + lane;
                    if (sel[i] > best_s || (sel[i] == best_s && e < best_e)) {
                        best_s = sel[i];
                        best_e = e;
                    }
                }
            }
            for (uint32_t off = 16u; off > 0u; off >>= 1) {
                const float os = simd_shuffle_xor(best_s, ushort(off));
                const uint32_t oe = simd_shuffle_xor(best_e, ushort(off));
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            float picked_raw = 0.0f;
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t e = i * 32u + lane;
                if (e == best_e) {
                    picked_raw = raw[i];
                    mask &= ~(1u << i);
                }
            }
            picked_raw = simd_sum(picked_raw);
            if (lane == 0u) {
                out_ids[k] = best_e;
                out_wts[k] = picked_raw;
                w_sum += picked_raw;
            }
        }
        if (lane == 0u) {
            const float scale = (w_sum > 0.0f) ? (a.route_scale / w_sum) : 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) out_wts[k] *= scale;
        }
    }
}

kernel void hix2_softcapped_swiglu_f16(
    constant Hix2SoftcappedSwigluArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint64_t idx = uint64_t(tg_id.x) * 256u + uint64_t(tid);
    const uint64_t total = uint64_t(a.n_rows) * a.inter_size;
    if (idx >= total) return;
    const uint64_t row = idx / a.inter_size;
    const uint64_t col = idx - row * a.inter_size;
    device const uint16_t* gu = reinterpret_cast<device const uint16_t*>(a.gate_up_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const float g = hix2_h_bits2f(gu[row * (2u * a.inter_size) + col]);
    const float u = hix2_h_bits2f(gu[row * (2u * a.inter_size) + a.inter_size + col]);
    const float y = (tanh(g / a.gate_cap) * a.gate_cap) * (1.0f / (1.0f + exp(-g))) * (tanh(u / a.up_cap) * a.up_cap);
    out[idx] = hix2_f2h_bits(y);
}

kernel void hix2_build_moe_unique_groups(
    constant Hix2BuildMoeUniqueGroupsArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint32_t kThreads = 256u;
    constexpr uint32_t kWaves = 8u;
    threadgroup uint32_t lds_rids[kThreads];
    threadgroup uint32_t lds_wave_totals[kWaves];

    device const uint32_t* rids = reinterpret_cast<device const uint32_t*>(a.router_ids_va);
    device Hix2MoeUniqueGroup* dst = reinterpret_cast<device Hix2MoeUniqueGroup*>(a.groups_out_va);
    device uint32_t* num_uniq = reinterpret_cast<device uint32_t*>(a.num_uniq_out_va);

    const uint32_t pairs = a.m_batch * a.top_k;
    if (pairs == 0u || pairs > kThreads || a.top_k == 0u || a.expert_mod == 0u || a.expert_mod > kThreads || a.max_groups == 0u) {
        if (tid == 0u) *num_uniq = 0u;
        return;
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid < pairs) {
        const uint32_t raw_rid = rids[tid];
        lds_rids[tid] = (raw_rid == HIX2_MOE_SKIP_EID) ? 0xFFFFFFFFu : (raw_rid % a.expert_mod);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t my_hits = 0u;
    if (tid < a.expert_mod) {
        for (uint32_t p = 0u; p < pairs; ++p) {
            if (lds_rids[p] == tid) my_hits += 1u;
        }
    }
    const uint32_t my_groups = (my_hits + 7u) >> 3;

    uint32_t wave_inc = simd_prefix_inclusive_sum(my_groups);
    if (lane == 31u) lds_wave_totals[wave] = wave_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t wave_excl = 0u;
    uint32_t total_groups = 0u;
    for (uint32_t w = 0u; w < kWaves; ++w) {
        const uint32_t wt = lds_wave_totals[w];
        if (w < wave) wave_excl += wt;
        total_groups += wt;
    }
    const uint32_t my_base = wave_excl + wave_inc - my_groups;

    if (tid < a.expert_mod && my_groups > 0u) {
        uint8_t cur_xr[8];
        uint8_t cur_op[8];
        uint32_t cnt = 0u;
        uint32_t gi = my_base;
        for (uint32_t p = 0u; p < pairs; ++p) {
            if (lds_rids[p] != tid) continue;
            cur_xr[cnt] = uint8_t(p / a.top_k);
            cur_op[cnt] = uint8_t(p);
            cnt += 1u;
            if (cnt == 8u) {
                if (gi < a.max_groups) {
                    Hix2MoeUniqueGroup g;
                    g.eid = tid;
                    g.count = 8u;
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        g.xrow[i] = cur_xr[i];
                        g.out_pid[i] = cur_op[i];
                    }
                    dst[gi] = g;
                }
                gi += 1u;
                cnt = 0u;
            }
        }
        if (cnt > 0u && gi < a.max_groups) {
            Hix2MoeUniqueGroup g;
            g.eid = tid;
            g.count = cnt;
            for (uint32_t i = 0u; i < 8u; ++i) {
                g.xrow[i] = (i < cnt) ? cur_xr[i] : 0u;
                g.out_pid[i] = (i < cnt) ? cur_op[i] : 0u;
            }
            dst[gi] = g;
        }
    }
    if (tid == 0u) *num_uniq = (total_groups < a.max_groups) ? total_groups : a.max_groups;
}

kernel void hix2_inkling2_moe_sort_tiles_1cta(
    constant Hix2MoeSortTilesArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t w_buf[8 * 512];
    threadgroup uint32_t s_wave_e[8];
    threadgroup uint32_t s_wave_t[8];
    hix2_metal_moe_sort_tiles_1cta_impl(args, bg.x, tid, w_buf, s_wave_e, s_wave_t);
}
