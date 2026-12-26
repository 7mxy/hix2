// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#ifndef HIX2_EXLR8_ABI_H
#define HIX2_EXLR8_ABI_H

/*
 * Shared ABI for EXLR8 v5 Runtime Wave32 HIP + Apple Metal 4/NAX Kernels.
 * Normative host loader & reference codecs: src/loader/exlr8.zig.
 * Targets: RDNA1 (gfx1011), RDNA2 (gfx1030), RDNA3 (gfx1100), Apple Metal 4/NAX.
 *
 * Math contract:
 *   - 16x16 cyclic bit-ring tiles (tile_bytes = k_x4 * 8, tile_words = k_x4 * 2 u32 LE).
 *   - 5 normative codebooks: mcg (0), mul1 (1), pmcgx (2), pmul1x (3), q7x (4).
 *   - Effective weight:
 *       W[r, c] = w_cb[r, c] * tile_scale[r/16, c/16] * col_scale[c]
 *                 * row_scale[r] * scalar_scale
 *     Optional null pointers default to 1.0f.
 *   - Input activation transform: when HIX2_EXLR8_FLAG_APPLY_FWHT_IN is set,
 *     each contiguous 128-column block of X[m, :] undergoes normalized Sylvester
 *     H128 FWHT (1/sqrt(128)) before dot-product with W. Any trailing <128 cols
 *     remain untransformed.
 *   - qheal sparse/low-rank overlay:
 *       sparse entries are strictly ascending unique (row, col) with finite value.
 *       low-rank delta is lora_alpha * (B[n_rows, rank] @ A[rank, k_cols]).
 *       In weight mode (x_va == 0):
 *         additive (default): W[r, c] += lora_delta[r, c] + sparse[r, c]
 *         replace (QHEAL_REPLACE): sparse[r, c] replaces W[r, c] when present
 *                                  (non-sparse entries still receive lora_delta).
 *       In output mode (x_va != 0, hix2_exlr8_qheal_apply additive only):
 *         Y[m, r] += sum_{e.row==r} e.value * X_eff[m, e.col]
 *                  + lora_alpha * sum_p B[r, p] * (sum_k A[p, k] * X_eff[m, k]).
 *       Fused GEMV/GEMM (overlay_va != 0) supports both additive and QHEAL_REPLACE.
 */

#ifndef __METAL_VERSION__
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#endif

#define HIX2_EXLR8_ABI_VERSION              5u
#define HIX2_EXLR8_TILE_DIM                 16u
#define HIX2_EXLR8_TILE_ELEMS               256u
#define HIX2_EXLR8_BLOCK_ELEMS              128u

/* Codebook IDs (match CodebookKind in src/loader/exlr8.zig). */
#define HIX2_EXLR8_CB_MCG                   0u
#define HIX2_EXLR8_CB_MUL1                  1u
#define HIX2_EXLR8_CB_PMCGX                 2u
#define HIX2_EXLR8_CB_PMUL1X                3u
#define HIX2_EXLR8_CB_Q7X                   4u

/* Tile layout modes. */
#define HIX2_EXLR8_LAYOUT_ROW_MAJOR_TILES   0u /* tile_idx = rt * n_kt + kt */
#define HIX2_EXLR8_LAYOUT_INPUT_MAJOR_TILES 1u /* tile_idx = kt * n_rt + rt */

/* Descriptor & launch flags. */
#define HIX2_EXLR8_FLAG_F16_MODE            (1u << 0) /* 0 => E4M3FN rounding; 1 => F16 raw */
#define HIX2_EXLR8_FLAG_OUT_F32             (1u << 1) /* output buffer is f32 instead of f16 */
#define HIX2_EXLR8_FLAG_USE_SLC             (1u << 2) /* NON_TEMPORAL streaming load policy */
#define HIX2_EXLR8_FLAG_APPLY_FWHT_IN       (1u << 3) /* apply H128 Sylvester FWHT to X blocks */
#define HIX2_EXLR8_FLAG_APPLY_FWHT_OUT      (1u << 4) /* reserved for output H128 unrotation */
#define HIX2_EXLR8_FLAG_QHEAL_REPLACE       (1u << 5) /* sparse qheal replaces W[r, c] */
#define HIX2_EXLR8_FLAG_QHEAL_F16           (1u << 6) /* low-rank A/B buffers hold f16 bits */
#define HIX2_EXLR8_FLAG_QHEAL_ADD_MODE      (1u << 7) /* overlay apply adds into dst (default) */
#define HIX2_EXLR8_FLAG_X_F32               (1u << 8) /* input X buffer is f32 instead of f16 */

/* Normative codebook constants (match src/loader/exlr8.zig). */
#define HIX2_EXLR8_C_MUL1_BITS              0x1EEEu
#define HIX2_EXLR8_D_MUL1_BITS              0xC931u
#define HIX2_EXLR8_MCG_MUL                  0xCBAC1FEDu
#define HIX2_EXLR8_MCG_MASK                 0x8FFF8FFFu
#define HIX2_EXLR8_MCG_XOR                  0x3B603B60u
#define HIX2_EXLR8_MUL1_MUL                 0x83DCD12Du
#define HIX2_EXLR8_PMCGX_MUL2               0xBCA14C51u
#define HIX2_EXLR8_PMUL1X_MUL1              0x13755EC1u
#define HIX2_EXLR8_PMUL1X_MUL2              0xF8D9B559u

struct Hix2Exlr8SparseEntry {
    uint32_t row;
    uint32_t col;
    float    value;
    uint32_t pad;
};

struct Hix2Exlr8QhealOverlayDesc {
    uint64_t sparse_va;    /* optional const Hix2Exlr8SparseEntry[sparse_count] */
    uint64_t lora_a_va;    /* optional const f32/f16[lora_rank, k_cols] */
    uint64_t lora_b_va;    /* optional const f32/f16[n_rows, lora_rank] */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t sparse_count;
    uint32_t lora_rank;
    float    lora_alpha;
    uint32_t flags;        /* HIX2_EXLR8_FLAG_QHEAL_* */
    uint64_t pad0;
    uint64_t pad1;
};

struct Hix2Exlr8Desc {
    uint64_t tiles_va;      /* packed 16x16 tiles, k_x4 * 8 bytes each */
    uint64_t row_scale_va;  /* optional const uint16_t(f16)[n_rows] */
    uint64_t col_scale_va;  /* optional const uint16_t(f16)[k_cols] */
    uint64_t tile_scale_va; /* optional const uint16_t(f16)[n_rt * n_kt] */
    uint32_t n_rows;        /* multiple of 16 */
    uint32_t k_cols;        /* multiple of 16 */
    uint32_t codebook;      /* HIX2_EXLR8_CB_* */
    uint32_t k_x4;          /* width * 4 */
    uint32_t layout;        /* HIX2_EXLR8_LAYOUT_* */
    uint32_t flags;         /* HIX2_EXLR8_FLAG_* */
    float    scalar_scale;  /* global tensor multiplier */
    uint32_t pad0;
};

struct Hix2Exlr8DequantArgs {
    uint64_t desc_va;    /* const Hix2Exlr8Desc* */
    uint64_t out_va;     /* f16 or f32 [n_rows, out_stride] */
    uint32_t out_stride; /* 0 => k_cols */
    uint32_t flags;      /* OR'd with desc.flags */
    uint64_t pad0;
};

struct Hix2Exlr8MatmulArgs {
    uint64_t desc_va;    /* const Hix2Exlr8Desc* */
    uint64_t x_va;       /* f16 or f32 [m_tokens, x_stride] */
    uint64_t out_va;     /* f16 or f32 [m_tokens, out_stride] */
    uint64_t overlay_va; /* optional const Hix2Exlr8QhealOverlayDesc* */
    uint32_t m_tokens;
    uint32_t x_stride;   /* 0 => k_cols */
    uint32_t out_stride; /* 0 => n_rows */
    uint32_t flags;      /* OR'd with desc.flags */
    uint32_t split_k;    /* reserved (1 default) */
    uint32_t pad0;
    uint64_t pad1;
};

struct Hix2Exlr8QhealApplyArgs {
    uint64_t overlay_va; /* const Hix2Exlr8QhealOverlayDesc* */
    uint64_t x_va;       /* 0 => weight mode W[n_rows, dst_stride]; else output mode Y[m_tokens, dst_stride] */
    uint64_t dst_va;     /* f16 or f32 destination (in-place update) */
    uint32_t m_tokens;   /* ignored when x_va == 0 */
    uint32_t x_stride;   /* 0 => k_cols */
    uint32_t dst_stride; /* 0 => (x_va == 0 ? k_cols : n_rows) */
    uint32_t flags;      /* HIX2_EXLR8_FLAG_* */
    uint64_t pad0;
    uint64_t pad1;
    uint64_t pad2;
};

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(sizeof(struct Hix2Exlr8SparseEntry) == 16, "Hix2Exlr8SparseEntry must be 16 bytes");
static_assert(sizeof(struct Hix2Exlr8QhealOverlayDesc) == 64, "Hix2Exlr8QhealOverlayDesc must be 64 bytes");
static_assert(sizeof(struct Hix2Exlr8Desc) == 64, "Hix2Exlr8Desc must be 64 bytes");
static_assert(sizeof(struct Hix2Exlr8DequantArgs) == 32, "Hix2Exlr8DequantArgs must be 32 bytes");
static_assert(sizeof(struct Hix2Exlr8MatmulArgs) == 64, "Hix2Exlr8MatmulArgs must be 64 bytes");
static_assert(sizeof(struct Hix2Exlr8QhealApplyArgs) == 64, "Hix2Exlr8QhealApplyArgs must be 64 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct Hix2Exlr8SparseEntry) == 16, "Hix2Exlr8SparseEntry must be 16 bytes");
_Static_assert(sizeof(struct Hix2Exlr8QhealOverlayDesc) == 64, "Hix2Exlr8QhealOverlayDesc must be 64 bytes");
_Static_assert(sizeof(struct Hix2Exlr8Desc) == 64, "Hix2Exlr8Desc must be 64 bytes");
_Static_assert(sizeof(struct Hix2Exlr8DequantArgs) == 32, "Hix2Exlr8DequantArgs must be 32 bytes");
_Static_assert(sizeof(struct Hix2Exlr8MatmulArgs) == 64, "Hix2Exlr8MatmulArgs must be 64 bytes");
_Static_assert(sizeof(struct Hix2Exlr8QhealApplyArgs) == 64, "Hix2Exlr8QhealApplyArgs must be 64 bytes");
#endif

#ifdef __cplusplus
}
#endif
#endif /* !__METAL_VERSION__ */

#endif /* HIX2_EXLR8_ABI_H */
