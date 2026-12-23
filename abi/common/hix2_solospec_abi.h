#ifndef HIX2_SOLOSPEC_ABI_H
#define HIX2_SOLOSPEC_ABI_H

/*
 * ABI definitions for NVIDIA SoloSpec speculative decoding kernels (HIX2-KIR).
 * Method & adapter specification credited to NVIDIA Research (NVlabs/SoloSpec).
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SOLOSPEC_MAX_BLOCK 32u
#define HIX2_SOLOSPEC_CARRY_TOPK 8u
#define HIX2_SOLOSPEC_CARRY_PARTS 64u

struct Hix2SoloSpecSoftEmbedArgs {
    uint64_t ids_va;        /* [m_tokens, 8] uint32_t token IDs */
    uint64_t wts_va;        /* [m_tokens, 8] float weights */
    uint64_t row_data_va;   /* int8 embedding rows [V, H] or f16 table if embed_is_f16 != 0 */
    uint64_t row_scale_va;  /* f16 row scales [V] (ignored if embed_is_f16 != 0) */
    uint64_t out_f16_va;    /* [m_tokens, H] uint16_t FP16 output */
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t topk;          /* active weights/ids per row (1..8) */
    uint32_t embed_is_f16;  /* 0 = int8+f16_scale (qwen4), 1 = dense f16 */
    uint32_t pad;
};

struct Hix2SoloSpecLoraDownArgs {
    uint64_t x_va;          /* [m_tokens, x_stride] uint16_t FP16 */
    uint64_t lora_a_va;     /* [rank, in_dim] uint16_t FP16 */
    uint64_t out_mid_va;    /* [m_tokens, rank] uint16_t FP16 */
    uint32_t m_tokens;
    uint32_t row_start;     /* inclusive lower bound of LoRA-active rows [row_start, row_end) */
    uint32_t in_dim;
    uint32_t rank;
    uint32_t x_stride;      /* element stride between token rows in x_va */
    uint32_t row_end;       /* 0 = m_tokens, else exclusive upper bound of LoRA-active rows */
};

struct Hix2SoloSpecLoraUpAddArgs {
    uint64_t mid_va;        /* [m_tokens, rank] uint16_t FP16 */
    uint64_t lora_b_va;     /* [out_dim, rank] uint16_t FP16 */
    uint64_t y_va;          /* [m_tokens, y_stride] uint16_t FP16 (in-place +=) */
    uint32_t m_tokens;
    uint32_t row_start;     /* inclusive lower bound of LoRA-active rows [row_start, row_end) */
    uint32_t out_dim;
    uint32_t rank;
    uint32_t y_stride;      /* element stride between token rows in y_va */
    uint32_t y_row_off;     /* element offset into each token row of y_va */
    float scale;            /* lora_alpha / r */
    uint32_t row_end;       /* 0 = m_tokens, else exclusive upper bound of LoRA-active rows */
};

struct Hix2SoloSpecCarryPartArgs {
    uint64_t logits_va;     /* [m_tokens, vocab_size] float */
    uint64_t part_vals_va;  /* [m_tokens, n_parts, topk] float */
    uint64_t part_ids_va;   /* [m_tokens, n_parts, topk] uint32_t */
    uint32_t m_tokens;
    uint32_t vocab_size;
    uint32_t num_parts;
    uint32_t topk;          /* <= 8 */
    uint32_t mask_token_id; /* suppressed with -1e30 (UINT32_MAX to disable) */
    float softcap;          /* 0.0 = disabled */
};

struct Hix2SoloSpecCarryFinalArgs {
    uint64_t part_vals_va;  /* [m_tokens, num_parts, topk] float */
    uint64_t part_ids_va;   /* [m_tokens, num_parts, topk] uint32_t */
    uint64_t out_argmax_va; /* [m_tokens] uint32_t (may be 0) */
    uint64_t out_ids_va;    /* [m_tokens, 8] uint32_t (may be 0) */
    uint64_t out_wts_va;    /* [m_tokens, 8] float (may be 0) */
    uint32_t m_tokens;
    uint32_t num_parts;
    uint32_t topk;          /* <= 8 */
    uint32_t pad;
};

struct Hix2SoloSpecCarryTpMergeArgs {
    uint64_t p2p_state_va;  /* Hix2P2pState for this rank */
    uint64_t part_vals_va;  /* [m_tokens, num_parts, topk] float */
    uint64_t part_ids_va;   /* [m_tokens, num_parts, topk] uint32_t (rank-local IDs) */
    uint64_t out_argmax_va; /* [m_tokens] uint32_t (may be 0) */
    uint64_t out_ids_va;    /* [m_tokens, 8] uint32_t (may be 0) */
    uint64_t out_wts_va;    /* [m_tokens, 8] float (may be 0) */
    uint32_t m_tokens;
    uint32_t num_parts;
    uint32_t topk;          /* <= 8 */
    uint32_t vocab_offset;  /* rank's global vocab start */
    uint32_t n_blocks;      /* launch gridDim.x (1 for single-CTA P2P merge) */
    uint32_t pad;
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2SoloSpecSoftEmbedArgs) == 64, "Hix2SoloSpecSoftEmbedArgs size");
static_assert(sizeof(struct Hix2SoloSpecLoraDownArgs) == 48, "Hix2SoloSpecLoraDownArgs size");
static_assert(sizeof(struct Hix2SoloSpecLoraUpAddArgs) == 56, "Hix2SoloSpecLoraUpAddArgs size");
static_assert(sizeof(struct Hix2SoloSpecCarryPartArgs) == 48, "Hix2SoloSpecCarryPartArgs size");
static_assert(sizeof(struct Hix2SoloSpecCarryFinalArgs) == 56, "Hix2SoloSpecCarryFinalArgs size");
static_assert(sizeof(struct Hix2SoloSpecCarryTpMergeArgs) == 72, "Hix2SoloSpecCarryTpMergeArgs size");
#endif

#endif /* HIX2_SOLOSPEC_ABI_H */
