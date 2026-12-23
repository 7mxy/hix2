#ifndef HIX2_DSV41_KVSTREAM_ABI_H
#define HIX2_DSV41_KVSTREAM_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * DeepSeek-V4.1 MLA-KVStream ABI (B=1 compressed latent rows).
 *
 * Geometry (owner count, per-owner compression ratios, row_bytes = head_dim * elem_bytes,
 * n_rows, n_slots, and launch grid sizing from HIX2-KIR ArchSpec) is passed dynamically
 * at runtime rather than baked into the ABI. Each KV owner maintains its own pinned
 * host mirror (.host_gpu_cached) and VRAM CLOCK ring (.device_cached).
 *
 * `ctl` (int32_t[HIX2_DS41_MLA_KV_CTL_LEN]) matches kernels/hip/common/hix2_kv_ring.h:
 *   [0] epoch   [1] hand     [2] placed   [3] overflow
 *   [4] lookups [5] hits     [6] misses   [7] max_working_set
 *   [8] total_placed         [9..15] reserved
 */

#define HIX2_DS41_MLA_KV_CTL_LEN     16u
#define HIX2_DS41_MLA_KV_INVALID_ROW (-1)

struct Hix2Ds41MlaKvResolveItem {
    uint64_t selected_va;     /* int32_t[m_tokens, selected_stride] or 0 (dense range) */
    uint64_t row_map_va;      /* optional uint32_t[n_logical_rows] -> host row id, or 0 for identity B=1 */
    uint64_t pos_ptr_va;      /* optional uint32_t* dynamic start_pos for graph replay, or 0 */
    uint32_t pos_start;       /* start token position when pos_ptr_va == 0 */
    uint32_t m_tokens;        /* query tokens in this item */
    uint32_t ratio;           /* owner compression ratio (0 => dense fixed count) */
    uint32_t selected_k;      /* max selected entries per token (from ModelConfig.indexer_budget) */
    uint32_t selected_stride; /* stride in int32_t between token rows in selected_va */
    uint32_t base_row;        /* additive host row offset in identity mode */
    uint32_t use_sparse;      /* 1 => probe selected_va; 0 => probe dense range */
    uint32_t pad0;
};

struct Hix2Ds41MlaKvResolveArgs {
    uint64_t items_va;       /* Hix2Ds41MlaKvResolveItem[n_items] */
    uint64_t res_va;         /* int32_t[n_rows] host-row -> ring-slot (-1 absent, -2 claimed) */
    uint64_t slot_block_va;  /* int32_t[n_slots] ring-slot -> host-row (-1 free) */
    uint64_t slot_state_va;  /* int32_t[n_slots * 2] {epoch, heat} */
    uint64_t ctl_va;         /* int32_t[HIX2_DS41_MLA_KV_CTL_LEN] control & stats vector */
    uint64_t miss_row_va;    /* int32_t[pow2Ceil(n_slots)] sorted miss host rows */
    uint64_t miss_slot_va;   /* int32_t[n_slots] assigned ring slots */
    uint32_t n_items;        /* active items (runtime batch count) */
    uint32_t n_rows;         /* owner host capacity in B=1 rows */
    uint32_t n_slots;        /* owner VRAM ring capacity in B=1 rows */
    uint32_t pad0;
};

struct Hix2Ds41MlaKvCopyMissesArgs {
    uint64_t ctl_va;         /* int32_t[HIX2_DS41_MLA_KV_CTL_LEN], reads ctl[2] = placed */
    uint64_t miss_row_va;    /* int32_t[placed] source host row ids */
    uint64_t miss_slot_va;   /* int32_t[placed] destination VRAM ring slot ids */
    uint64_t host_mirror_va; /* byte[n_rows * row_bytes] (.host_gpu_cached) */
    uint64_t vram_ring_va;   /* byte[n_slots * row_bytes] (.device_cached) */
    uint32_t row_bytes;      /* head_dim * elem_bytes (must be > 0 and multiple of 16) */
    uint32_t n_rows;         /* owner host capacity in B=1 rows */
    uint32_t n_slots;        /* owner VRAM ring capacity in B=1 rows */
    uint32_t pad0;
};

#ifdef __cplusplus
}
#endif

#if !defined(__METAL_VERSION__) && defined(__cplusplus)
static_assert(sizeof(struct Hix2Ds41MlaKvResolveItem) == 56, "Hix2Ds41MlaKvResolveItem size");
static_assert(sizeof(struct Hix2Ds41MlaKvResolveArgs) == 72, "Hix2Ds41MlaKvResolveArgs size");
static_assert(sizeof(struct Hix2Ds41MlaKvCopyMissesArgs) == 56, "Hix2Ds41MlaKvCopyMissesArgs size");
#endif

#endif /* HIX2_DSV41_KVSTREAM_ABI_H */
