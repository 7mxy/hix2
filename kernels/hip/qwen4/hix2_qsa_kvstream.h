#pragma once

#include "hix2_abi.h"
#include "hix2_kv_ring.h"

namespace {

template <int kThreads, int kClaimCap>
using Hix2QsaKvResolveSmem = Hix2KvResolveSmem<kThreads, kClaimCap>;

// Deterministic Radiance / vllm-rdna 7-step CLOCK resolve.
// Contract matches serial CLOCK reference bit-for-bit across Pass A (identity),
// Pass B (parallel free scan), Pass C (parallel CLOCK sweep halving heat).
template <int kThreads, int kClaimCap, bool SingleItem = false, bool SingleToken = false>
__device__ __forceinline__ void hix2_qsa_kv_resolve_items_core(
    G_CPTR(Hix2Qwen4QsaKvResolveItem) items,
    uint32_t n_items,
    Hix2Qwen4QsaKvResolveItem single_item,
    G_PTR(int32_t) res,
    G_PTR(int32_t) slot_block,
    G_PTR(int32_t) slot_state,
    G_PTR(int32_t) ctl,
    G_PTR(int32_t) miss_block,
    G_PTR(int32_t) miss_slot,
    uint32_t n_blocks,
    uint32_t n_slots,
    uint32_t compress_ratio,
    uint32_t block_size,
    uint32_t max_sel_blocks,
    Hix2QsaKvResolveSmem<kThreads, kClaimCap>& sm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blocks = static_cast<int>(n_blocks);
    const int slots = static_cast<int>(n_slots);
    const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
    const uint32_t bs = (block_size > 0u) ? block_size : 16u;
    const bool r_pow2 = ((R & (R - 1u)) == 0u);
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const bool bs_pow2 = ((bs & (bs - 1u)) == 0u);
    const uint32_t bs_shift = bs_pow2 ? static_cast<uint32_t>(__builtin_ctz(bs)) : 0u;

    if (blocks <= 0 || slots <= 0 || n_items == 0u) {
        if (tid == 0) ctl[2] = 0;
        return;
    }

    if (tid == 0) {
        const int ep = ctl[0] + 1;
        const int h = ctl[1];
        sm.s_epoch = ep;
        sm.s_hand = (h >= 0 && h < slots) ? h : 0;
        sm.s_lookups = 0;
        sm.s_claims = 0;
        sm.s_hits = 0;
        sm.s_distinct = 0;
        sm.s_placed = 0;
        sm.s_overflow = 0;
        sm.s_free = 0;
        ctl[2] = 0;
    }
    __syncthreads();
    const int epoch = sm.s_epoch;

    int lookups = 0;
    int hits = 0;
    const uint32_t item_count = SingleItem ? 1u : n_items;
    for (uint32_t bi = 0u; bi < item_count; ++bi) {
        Hix2Qwen4QsaKvResolveItem it;
        if constexpr (SingleItem) {
            it = single_item;
        } else {
            it = items[bi];
        }
        if (it.m_tokens == 0u || it.block_table_va == 0ull) continue;
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(it.block_table_va);
        if (it.use_sparse != 0u && it.sel_blocks_va != 0ull && it.sel_counts_va != 0ull) {
            G_CPTR(uint32_t) sb_base = reinterpret_cast<G_CPTR(uint32_t)>(it.sel_blocks_va);
            G_CPTR(uint32_t) sc_ptr = reinterpret_cast<G_CPTR(uint32_t)>(it.sel_counts_va);
            if constexpr (SingleToken) {
                constexpr uint32_t t = 0u;
                uint32_t n_sel = sc_ptr[t];
                if (n_sel > max_sel_blocks) n_sel = max_sel_blocks;
                G_CPTR(uint32_t) sb = sb_base;
                for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_sel; idx += static_cast<uint32_t>(kThreads)) {
                    const uint32_t cb = sb[idx];
                    const uint32_t lb = bs_pow2 ? ((cb * R) >> bs_shift) : ((cb * R) / bs);
                    if (idx > 0u) {
                        const uint32_t prev_cb = sb[idx - 1u];
                        const uint32_t prev_lb = bs_pow2 ? ((prev_cb * R) >> bs_shift) : ((prev_cb * R) / bs);
                        if (lb == prev_lb) continue;
                    }
                    const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                    hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                }
                const uint32_t p = it.pos_start;
                const uint32_t seq_t = p + 1u;
                const uint32_t tail_start = (r_pow2 ? (seq_t >> r_shift) : (seq_t / R)) * R;
                if (tail_start < seq_t) {
                    const uint32_t tlb0 = bs_pow2 ? (tail_start >> bs_shift) : (tail_start / bs);
                    const uint32_t tlb1 = bs_pow2 ? ((seq_t - 1u) >> bs_shift) : ((seq_t - 1u) / bs);
                    for (uint32_t lb = tlb0 + static_cast<uint32_t>(tid); lb <= tlb1; lb += static_cast<uint32_t>(kThreads)) {
                        const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                        hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                    }
                }
            } else {
                for (uint32_t t = 0u; t < it.m_tokens; ++t) {
                    uint32_t n_sel = sc_ptr[t];
                    if (n_sel > max_sel_blocks) n_sel = max_sel_blocks;
                    G_CPTR(uint32_t) sb = sb_base + static_cast<uint64_t>(t) * max_sel_blocks;
                    for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_sel; idx += static_cast<uint32_t>(kThreads)) {
                        const uint32_t cb = sb[idx];
                        const uint32_t lb = bs_pow2 ? ((cb * R) >> bs_shift) : ((cb * R) / bs);
                        if (idx > 0u) {
                            const uint32_t prev_cb = sb[idx - 1u];
                            const uint32_t prev_lb = bs_pow2 ? ((prev_cb * R) >> bs_shift) : ((prev_cb * R) / bs);
                            if (lb == prev_lb) continue;
                        }
                        const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                        hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                    }
                    const uint32_t p = it.pos_start + t;
                    const uint32_t seq_t = p + 1u;
                    const uint32_t tail_start = (r_pow2 ? (seq_t >> r_shift) : (seq_t / R)) * R;
                    if (tail_start < seq_t) {
                        const uint32_t tlb0 = bs_pow2 ? (tail_start >> bs_shift) : (tail_start / bs);
                        const uint32_t tlb1 = bs_pow2 ? ((seq_t - 1u) >> bs_shift) : ((seq_t - 1u) / bs);
                        for (uint32_t lb = tlb0 + static_cast<uint32_t>(tid); lb <= tlb1; lb += static_cast<uint32_t>(kThreads)) {
                            const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                            hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                        }
                    }
                }
            }
        } else {
            const uint32_t max_pos = it.pos_start + it.m_tokens;
            const uint32_t n_lb = bs_pow2 ? ((max_pos + bs - 1u) >> bs_shift) : ((max_pos + bs - 1u) / bs);
            for (uint32_t lb = static_cast<uint32_t>(tid); lb < n_lb; lb += static_cast<uint32_t>(kThreads)) {
                const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
            }
        }
    }

    hix2_kv_clock_finish_claims<kThreads, kClaimCap, SingleToken>(
        res,
        slot_block,
        slot_state,
        ctl,
        miss_block,
        miss_slot,
        blocks,
        slots,
        epoch,
        lookups,
        hits,
        sm);
}

template <int kThreads, int kUnroll = 4>
__device__ __forceinline__ void hix2_qsa_kv_copy_misses_grid(
    uint32_t cta_id,
    uint32_t num_ctas,
    uint32_t tid,
    uint64_t ctl_va,
    uint64_t miss_block_va,
    uint64_t miss_slot_va,
    uint64_t host_mirror_va,
    uint64_t vram_ring_va,
    uint32_t block_bytes,
    uint32_t n_blocks,
    uint32_t n_slots) {
    hix2_kv_copy_misses_grid<kThreads, kUnroll>(
        cta_id,
        num_ctas,
        tid,
        ctl_va,
        miss_block_va,
        miss_slot_va,
        host_mirror_va,
        vram_ring_va,
        block_bytes,
        n_blocks,
        n_slots);
}

} // namespace
