// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Portable SIMD32 MoE tile-sorting & small-M unique grouping.
// Model-agnostic Metal 4 counterpart of `kernels/hip/common/hix2_moe_sort.h`
// and `hix2_qwen4_moe_group_small_m`. Reuses ABI structs directly from
// `abi/common/hix2_quant_abi.h` via `hix2_metal_common.h`.
#pragma once

#include "hix2_metal_common.h"

#ifndef HIX2_MOE_SKIP_EID
#define HIX2_MOE_SKIP_EID 0xFFFFFFFFu
#endif

static inline uint32_t hix2_metal_simd_ballot_u32(bool pred) {
    return uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(pred)));
}

template <uint32_t Mask>
static inline uint32_t hix2_metal_moe_bitonic_step(uint32_t key, uint32_t lane, bool dir) {
    const uint32_t peer = simd_shuffle_xor(key, ushort(Mask));
    const bool hi_lane = (lane & Mask) != 0u;
    const bool take_max = (hi_lane != dir);
    return take_max ? ((key > peer) ? key : peer) : ((key < peer) ? key : peer);
}

static inline uint32_t hix2_metal_moe_bitonic_sort32(uint32_t key, uint32_t lane) {
    key = hix2_metal_moe_bitonic_step<1u>(key, lane, (lane & 2u) != 0u);
    {
        const bool d = (lane & 4u) != 0u;
        key = hix2_metal_moe_bitonic_step<2u>(key, lane, d);
        key = hix2_metal_moe_bitonic_step<1u>(key, lane, d);
    }
    {
        const bool d = (lane & 8u) != 0u;
        key = hix2_metal_moe_bitonic_step<4u>(key, lane, d);
        key = hix2_metal_moe_bitonic_step<2u>(key, lane, d);
        key = hix2_metal_moe_bitonic_step<1u>(key, lane, d);
    }
    {
        const bool d = (lane & 16u) != 0u;
        key = hix2_metal_moe_bitonic_step<8u>(key, lane, d);
        key = hix2_metal_moe_bitonic_step<4u>(key, lane, d);
        key = hix2_metal_moe_bitonic_step<2u>(key, lane, d);
        key = hix2_metal_moe_bitonic_step<1u>(key, lane, d);
    }
    key = hix2_metal_moe_bitonic_step<16u>(key, lane, false);
    key = hix2_metal_moe_bitonic_step<8u>(key, lane, false);
    key = hix2_metal_moe_bitonic_step<4u>(key, lane, false);
    key = hix2_metal_moe_bitonic_step<2u>(key, lane, false);
    key = hix2_metal_moe_bitonic_step<1u>(key, lane, false);
    return key;
}

static inline void hix2_metal_moe_run_info(
    uint32_t key,
    uint32_t lane,
    thread uint32_t& my_eid,
    thread uint32_t& run_start,
    thread uint32_t& rank_in_run,
    thread uint32_t& run_len,
    thread bool& is_head,
    thread bool& is_tail) {
    my_eid = key >> 5;
    const uint32_t prev_lane = (lane - 1u) & 31u;
    const uint32_t prev_eid = simd_shuffle(my_eid, ushort(prev_lane));
    is_head = (lane == 0u) || (my_eid != prev_eid);
    const uint32_t head_mask = hix2_metal_simd_ballot_u32(is_head);
    const uint32_t incl = 0xFFFFFFFFu >> (31u - lane);
    const uint32_t heads_le = head_mask & incl;
    run_start = 31u - clz(heads_le);
    const uint32_t heads_gt = head_mask & ~incl;
    const uint32_t next_start = (heads_gt != 0u) ? ctz(heads_gt) : 32u;
    rank_in_run = lane - run_start;
    run_len = next_start - run_start;
    is_tail = (lane + 1u == next_start);
}

static inline uint32_t hix2_metal_moe_num_tiles(uint32_t cnt, uint32_t bm) {
    if (bm == 64u) return (cnt + 63u) >> 6;
    if (bm == 32u) return (cnt + 31u) >> 5;
    if (bm == 16u) return (cnt + 15u) >> 4;
    return (cnt + bm - 1u) / bm;
}

static inline void hix2_metal_moe_wave_scan2(
    uint32_t lane,
    thread uint32_t& ve,
    thread uint32_t& vt) {
    #pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
        const uint32_t src_lane = (lane - d) & 31u;
        const uint32_t p_ve = simd_shuffle(ve, ushort(src_lane));
        const uint32_t p_vt = simd_shuffle(vt, ushort(src_lane));
        if (lane >= d) {
            ve += p_ve;
            vt += p_vt;
        }
    }
}

static inline void hix2_metal_moe_1cta_scan(
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    uint32_t emod,
    uint32_t bm,
    uint32_t pairs,
    threadgroup uint32_t* w_buf,
    threadgroup uint32_t* s_wave_e,
    threadgroup uint32_t* s_wave_t,
    device Hix2MoeCtaInfo* cta_info,
    device uint32_t* num_ctas_ptr) {
    uint32_t run_e = 0u;
    uint32_t run_t = 0u;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t base_e = pass * 256u;
        if (base_e < emod) {
            const uint32_t e = base_e + tid;
            uint32_t ve0 = 0u;
            if (e < emod) {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    ve0 += w_buf[w * emod + e];
                }
            }
            const uint32_t vt0 = (e < emod) ? hix2_metal_moe_num_tiles(ve0, bm) : 0u;
            uint32_t ve = ve0;
            uint32_t vt = vt0;
            hix2_metal_moe_wave_scan2(lane, ve, vt);
            if (lane == 31u) {
                s_wave_e[wave] = ve;
                s_wave_t[wave] = vt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t w_off_e = 0u;
            uint32_t w_off_t = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wave) {
                    w_off_e += s_wave_e[w];
                    w_off_t += s_wave_t[w];
                }
            }
            const uint32_t excl_e = run_e + w_off_e + ve - ve0;
            const uint32_t excl_t = run_t + w_off_t + vt - vt0;
            if (e < emod) {
                uint32_t cur = excl_e;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t wc = w_buf[w * emod + e];
                    w_buf[w * emod + e] = cur;
                    cur += wc;
                }
                for (uint32_t t = 0u; t < vt0; ++t) {
                    const uint32_t rem = ve0 - t * bm;
                    cta_info[excl_t + t].eid = int32_t(e);
                    cta_info[excl_t + t].start = int32_t(excl_e + t * bm);
                    cta_info[excl_t + t].count = int32_t((rem < bm) ? rem : bm);
                    cta_info[excl_t + t].pad = 0;
                }
            }
            uint32_t pass_e = 0u;
            uint32_t pass_t = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                pass_e += s_wave_e[w];
                pass_t += s_wave_t[w];
            }
            run_e += pass_e;
            run_t += pass_t;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid == 0u && num_ctas_ptr != nullptr) {
        num_ctas_ptr[0] = run_t;
        num_ctas_ptr[1] = pairs;
    }
}

/// 1-CTA bitonic sort + tile descriptor builder for `expert_mod <= 512`.
/// Caller provides `w_buf[8 * 512]`, `s_wave_e[8]`, `s_wave_t[8]` and launches 256 threads.
static inline void hix2_metal_moe_sort_tiles_1cta_impl(
    constant Hix2MoeSortTilesArgs& args,
    uint32_t bg_x,
    uint32_t tid,
    threadgroup uint32_t* w_buf,
    threadgroup uint32_t* s_wave_e,
    threadgroup uint32_t* s_wave_t) {
    if (bg_x != 0u) return;
    const uint32_t pairs = args.m_tokens * args.top_k;
    const uint32_t emod = args.expert_mod;
    if (emod == 0u || emod > 512u) return;
    const uint32_t bm = (args.tile_bm != 0u) ? args.tile_bm : 32u;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    device const uint32_t* rids = reinterpret_cast<device const uint32_t*>(args.router_ids_va);
    device int32_t* sorted_ids = reinterpret_cast<device int32_t*>(args.sorted_ids_va);
    device Hix2MoeCtaInfo* cta_info = reinterpret_cast<device Hix2MoeCtaInfo*>(args.cta_info_va);
    device uint32_t* num_ctas_ptr = reinterpret_cast<device uint32_t*>(args.num_ctas_va);

    const uint32_t total_wb = 8u * emod;
    for (uint32_t i = tid; i < total_wb; i += 256u) {
        w_buf[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pairs <= 256u) {
        const uint32_t p_chunk = wave * 32u;
        const uint32_t p = p_chunk + lane;
        const uint32_t raw_rid = (p < pairs) ? rids[p] : emod;
        const uint32_t eid = (p < pairs && raw_rid != HIX2_MOE_SKIP_EID) ? (raw_rid % emod) : emod;
        const uint32_t key = hix2_metal_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_metal_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);
        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] = run_len;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        hix2_metal_moe_1cta_scan(tid, wave, lane, emod, bm, pairs, w_buf, s_wave_e, s_wave_t, cta_info, num_ctas_ptr);

        if (my_eid < emod) {
            const uint32_t base_w = w_buf[wave * emod + my_eid];
            sorted_ids[base_w + rank_in_run] = int32_t(p_chunk + (key & 31u));
        }
        return;
    }

    const uint32_t per_wave = (((pairs + 7u) >> 3) + 31u) & ~31u;
    const uint32_t p_lo = wave * per_wave;
    const uint32_t p_hi = ((p_lo + per_wave) < pairs) ? (p_lo + per_wave) : pairs;

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 32u) {
        const uint32_t p = p_base + lane;
        const uint32_t raw_rid = (p < p_hi) ? rids[p] : emod;
        const uint32_t eid = (p < p_hi && raw_rid != HIX2_MOE_SKIP_EID) ? (raw_rid % emod) : emod;
        const uint32_t key = hix2_metal_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_metal_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);
        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] += run_len;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    hix2_metal_moe_1cta_scan(tid, wave, lane, emod, bm, pairs, w_buf, s_wave_e, s_wave_t, cta_info, num_ctas_ptr);

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 32u) {
        const uint32_t p = p_base + lane;
        const uint32_t raw_rid = (p < p_hi) ? rids[p] : emod;
        const uint32_t eid = (p < p_hi && raw_rid != HIX2_MOE_SKIP_EID) ? (raw_rid % emod) : emod;
        const uint32_t key = hix2_metal_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_metal_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);
        uint32_t head_base = 0u;
        if (is_head && my_eid < emod) {
            head_base = w_buf[wave * emod + my_eid];
        }
        const uint32_t base_w = simd_shuffle(head_base, ushort(run_start));
        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] = base_w + run_len;
        }
        if (my_eid < emod) {
            sorted_ids[base_w + rank_in_run] = int32_t(p_base + (key & 31u));
        }
    }
}

/// Small-M unique-expert grouper (`pairs <= 128`, group size 4/6/8 via `pad & 0xFF`).
/// Caller provides `s_groups[128]` and `s_keys[128]` and launches >= 32 threads (1+ SIMDgroups).
static inline void hix2_metal_moe_group_small_m_impl(
    uint64_t router_ids_va,
    uint64_t groups_va,
    uint64_t num_uniq_va,
    uint32_t raw_pairs,
    uint32_t top_k,
    uint32_t emod,
    uint32_t pad,
    uint32_t bg_x,
    uint32_t tg_threads,
    uint32_t tid,
    threadgroup Hix2MoeUniqueGroup* s_groups,
    threadgroup uint32_t* s_keys) {
    if (bg_x != 0u || emod == 0u) return;

    const uint32_t lane = tid & 31u;
    const uint32_t pairs = (raw_pairs <= 128u) ? raw_pairs : 128u;
    const uint32_t mode = pad & 0xFFu;
    const uint32_t ep_w = (pad >> 8) & 0xFFu;
    const uint32_t ep_r = (pad >> 16) & 0xFFu;
    const bool is_ep = (ep_w > 1u);
    const uint32_t max_cnt = (mode == 1u) ? 4u : ((mode == 2u) ? 6u : 8u);

    if (tid < 32u) {
        device const uint32_t* rids = reinterpret_cast<device const uint32_t*>(router_ids_va);
        const uint32_t n_padded = (pairs <= 32u) ? 32u : ((pairs <= 64u) ? 64u : 128u);
        auto load_key = [&](uint32_t p) -> uint32_t {
            if (p >= pairs) return 0xFFFFFFFFu;
            const uint32_t raw_rid = rids[p];
            if (raw_rid == HIX2_MOE_SKIP_EID) return 0xFFFFFFFFu;
            const uint32_t geid = raw_rid % emod;
            if (is_ep && ((geid % ep_w) != ep_r)) return 0xFFFFFFFFu;
            const uint32_t eid = is_ep ? (geid / ep_w) : geid;
            return (eid << 8) | p;
        };

        if (n_padded == 32u) {
            s_keys[lane] = hix2_metal_moe_bitonic_sort32(load_key(lane), lane);
        } else {
            const uint32_t n_blks = n_padded >> 5;
            for (uint32_t b = 0u; b < n_blks; ++b) {
                const uint32_t kb = hix2_metal_moe_bitonic_sort32(load_key(b * 32u + lane), lane);
                const uint32_t dst_l = ((b & 1u) != 0u) ? (31u - lane) : lane;
                s_keys[b * 32u + dst_l] = kb;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t size = 64u; size <= n_padded; size <<= 1) {
                for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
                    for (uint32_t idx_base = 0u; idx_base < (n_padded >> 1); idx_base += 32u) {
                        const uint32_t j = idx_base + lane;
                        const uint32_t lo = j & (stride - 1u);
                        const uint32_t i = ((j - lo) << 1) | lo;
                        const uint32_t ixj = i | stride;
                        const bool asc = ((i & size) == 0u);
                        const uint32_t a = s_keys[i];
                        const uint32_t b = s_keys[ixj];
                        if ((a > b) == asc) {
                            s_keys[i] = b;
                            s_keys[ixj] = a;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t n_uniq = 0u;
        uint32_t prev_tail_eid = 0xFFFFFFu;
        uint32_t prev_tail_run = 0u;
        for (uint32_t base = 0u; base < n_padded; base += 32u) {
            const uint32_t k = s_keys[base + lane];
            if (simd_broadcast_first(k) == 0xFFFFFFFFu) break;
            const bool valid = (k != 0xFFFFFFFFu);
            const uint32_t my_eid = k >> 8;
            const uint32_t prev_lane = (lane - 1u) & 31u;
            const uint32_t prev_eid_sh = simd_shuffle(my_eid, ushort(prev_lane));
            const bool is_head = (lane == 0u) || (my_eid != prev_eid_sh);
            const uint32_t head_mask = hix2_metal_simd_ballot_u32(is_head);
            const uint32_t incl = 0xFFFFFFFFu >> (31u - lane);
            const uint32_t heads_le = head_mask & incl;
            const uint32_t run_start = 31u - clz(heads_le);
            const uint32_t rank_in_run = lane - run_start;
            const bool same_as_prev = valid && (my_eid == prev_tail_eid) && (prev_tail_eid != 0xFFFFFFu) && (run_start == 0u);
            const uint32_t global_rank = same_as_prev ? (prev_tail_run + rank_in_run) : rank_in_run;
            const uint32_t sub_grp = (mode == 1u) ? (global_rank >> 2) : ((mode == 2u) ? (global_rank / 6u) : (global_rank >> 3));
            const uint32_t sub_pos = global_rank - sub_grp * max_cnt;
            const bool starts_new_group = valid && (sub_pos == 0u);
            const uint32_t start_mask = hix2_metal_simd_ballot_u32(starts_new_group);
            const uint32_t g_idx = ((start_mask & incl) != 0u)
                ? (n_uniq + popcount(start_mask & incl) - 1u)
                : (n_uniq - 1u);
            const uint32_t next_starts = simd_shuffle_down(starts_new_group ? 1u : 0u, ushort(1));
            const uint32_t next_valid = simd_shuffle_down(valid ? 1u : 0u, ushort(1));
            const bool is_grp_end = valid && ((lane == 31u) || (next_valid == 0u) || (next_starts != 0u));

            if (starts_new_group) {
                Hix2MoeUniqueGroup z;
                z.eid = my_eid;
                z.count = 0u;
                #pragma unroll
                for (uint32_t q = 0u; q < 8u; ++q) {
                    z.xrow[q] = 0u;
                    z.out_pid[q] = 0u;
                }
                s_groups[g_idx] = z;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (valid) {
                const uint32_t p = k & 0xFFu;
                const uint8_t xr = uint8_t((top_k > 1u) ? (p / top_k) : p);
                s_groups[g_idx].xrow[sub_pos] = xr;
                s_groups[g_idx].out_pid[sub_pos] = uint8_t(p);
            }
            if (is_grp_end) {
                s_groups[g_idx].count = sub_pos + 1u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            n_uniq += popcount(start_mask);
            const uint32_t tail_valid = simd_shuffle(valid ? 1u : 0u, ushort(31));
            if (tail_valid == 0u) break;
            prev_tail_eid = simd_shuffle(my_eid, ushort(31));
            prev_tail_run = simd_shuffle(global_rank + 1u, ushort(31));
        }

        if (lane == 0u) {
            *reinterpret_cast<device uint32_t*>(num_uniq_va) = n_uniq;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const uint32_t nu = *reinterpret_cast<device const uint32_t*>(num_uniq_va);
    for (uint32_t g = tid; g < nu; g += tg_threads) {
        reinterpret_cast<device Hix2MoeUniqueGroup*>(groups_va)[g] = s_groups[g];
    }
}
