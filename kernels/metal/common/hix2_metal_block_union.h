// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Reusable masked block-union atomic hash-table primitive.
// Packs each unique block ID together with a per-query membership bitmask:
//   entry = (blk_id << GroupSize) | mask
// Empty sentinel is 0xFFFFFFFFu; maximum representable block ID is
// ((1u << (32 - GroupSize)) - 1u) - 1u (reserved sentinel guard).
#pragma once

#include <metal_stdlib>

namespace hix2_metal {

template <uint32_t GroupSize, uint32_t HashCap, uint32_t BlockThreads>
static inline void kir_metal_block_union_masked(
    const device uint32_t* sel_blocks_base,
    const device uint32_t* sel_counts_base,
    device uint32_t* union_out,
    device uint32_t* union_count_out,
    uint32_t t0,
    uint32_t m_tokens,
    uint32_t max_sel,
    uint32_t max_union,
    uint32_t tid,
    threadgroup metal::atomic_uint* ht,
    threadgroup metal::atomic_uint& out_cnt) {
    static_assert(GroupSize >= 2u && GroupSize <= 8u, "GroupSize must be in [2, 8]");
    static_assert((HashCap & (HashCap - 1u)) == 0u && HashCap >= 64u, "HashCap must be a power of two >= 64");
    static_assert(BlockThreads > 0u, "BlockThreads must be positive");

    constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    constexpr uint32_t kHashMask = HashCap - 1u;
    constexpr uint32_t kShift = 32u - __builtin_ctz(HashCap);
    constexpr uint32_t kMaxBlk = (1u << (32u - GroupSize)) - 1u;

    for (uint32_t i = tid; i < HashCap; i += BlockThreads) {
        metal::atomic_store_explicit(&ht[i], kEmpty, metal::memory_order_relaxed);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    const uint32_t g_cnt = metal::min(GroupSize, m_tokens - t0);
    for (uint32_t g = 0u; g < g_cnt; ++g) {
        const uint32_t n_sel = metal::min(sel_counts_base[t0 + g], max_sel);
        const device uint32_t* sb = sel_blocks_base + uint64_t(t0 + g) * max_sel;
        const uint32_t bit = 1u << g;
        for (uint32_t k = tid; k < n_sel; k += BlockThreads) {
            const uint32_t blk = sb[k];
            if (blk >= kMaxBlk) continue;
            const uint32_t slot = (blk * 2654435761u) >> kShift;
            for (uint32_t probe = 0u; probe < HashCap; ++probe) {
                const uint32_t s = (slot + probe) & kHashMask;
                uint32_t cur = metal::atomic_load_explicit(&ht[s], metal::memory_order_relaxed);
                if (cur == kEmpty) {
                    bool inserted = false;
                    while (cur == kEmpty) {
                        uint32_t expected = kEmpty;
                        if (metal::atomic_compare_exchange_weak_explicit(
                                &ht[s], &expected, (blk << GroupSize) | bit,
                                metal::memory_order_relaxed, metal::memory_order_relaxed)) {
                            inserted = true;
                            break;
                        }
                        cur = expected;
                    }
                    if (inserted) break;
                }
                if ((cur >> GroupSize) == blk) {
                    metal::atomic_fetch_or_explicit(&ht[s], bit, metal::memory_order_relaxed);
                    break;
                }
            }
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    if (tid == 0u) metal::atomic_store_explicit(&out_cnt, 0u, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint32_t i = tid; i < HashCap; i += BlockThreads) {
        const uint32_t v = metal::atomic_load_explicit(&ht[i], metal::memory_order_relaxed);
        if (v != kEmpty) {
            const uint32_t idx = metal::atomic_fetch_add_explicit(&out_cnt, 1u, metal::memory_order_relaxed);
            if (idx < max_union) union_out[idx] = v;
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid == 0u) {
        *union_count_out = metal::min(metal::atomic_load_explicit(&out_cnt, metal::memory_order_relaxed), max_union);
    }
}

}  // namespace hix2_metal
