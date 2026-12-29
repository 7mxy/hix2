#ifndef HIX2_SOLOSPEC_ABI_H
#define HIX2_SOLOSPEC_ABI_H

/*
 * ABI definitions for NVIDIA SoloSpec speculative decoding kernels (HIX2-KIR).
 * Method & adapter specification credited to NVIDIA Research (NVlabs/SoloSpec).
 */

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SOLOSPEC_MAX_BLOCK 32u
#define HIX2_SOLOSPEC_CARRY_TOPK 8u
#define HIX2_SOLOSPEC_CARRY_PARTS 64u
#define HIX2_SOLOSPEC_MAX_TREE_NODES 32u
#define HIX2_SOLOSPEC_MAX_ROUTER_EXPERTS 512u
#define HIX2_SOLOSPEC_MAX_LITETREE_K 32u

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

struct Hix2SoloSpecSharedRouterArgs {
    uint64_t logits_va;      /* [m_tokens, num_experts] float */
    uint64_t row_weights_va; /* [m_tokens] float (may be 0 -> default schedule) */
    uint64_t out_ids_va;     /* [m_tokens, top_k] uint32_t */
    uint64_t out_weights_va; /* [m_tokens, top_k] float */
    uint32_t m_tokens;
    uint32_t num_experts;    /* <= 512 */
    uint32_t top_k;          /* <= 16 */
    uint32_t norm_topk_prob; /* bit 0 = renormalize */
    uint64_t pad0;
    uint64_t pad1;
};

struct Hix2SoloSpecLiteTreeCandPartArgs {
    uint64_t logits_va;      /* [block_w, vocab_size] float (rows 1..m_draft) */
    uint64_t part_vals_va;   /* [m_draft, num_parts, k_cand] float */
    uint64_t part_ids_va;    /* [m_draft, num_parts, k_cand] uint32_t */
    uint64_t part_ml_va;     /* [m_draft, num_parts, 2] float (max, sum_exp) */
    uint32_t m_draft;
    uint32_t vocab_size;
    uint32_t num_parts;
    uint32_t k_cand;         /* <= 32 */
    uint32_t mask_token_id;  /* suppressed to -1e4 (UINT32_MAX to disable) */
    float softcap;           /* 0.0 = disabled */
};

struct Hix2SoloSpecLiteTreeCandFinalArgs {
    uint64_t part_vals_va;   /* [m_draft, num_parts, k_cand] float */
    uint64_t part_ids_va;    /* [m_draft, num_parts, k_cand] uint32_t */
    uint64_t part_ml_va;     /* [m_draft, num_parts, 2] float */
    uint64_t out_ids_va;     /* [m_draft, k_cand] uint32_t */
    uint64_t out_lp_va;      /* [m_draft, k_cand] float (log_softmax) */
    uint32_t m_draft;
    uint32_t num_parts;
    uint32_t k_cand;         /* <= 32 */
    uint32_t pad;
};

struct Hix2SoloSpecLiteTreeProjArgs {
    uint64_t embed_data_va;  /* int8 rows [V, d_embed] or dense f16 if embed_is_f16 != 0 */
    uint64_t embed_scale_va; /* f16 row scales [V] */
    uint64_t hidden_va;      /* [block_w, d_h] uint16_t FP16 (rows 1..depth) */
    uint64_t cand_ids_va;    /* [depth, k_cand] uint32_t */
    uint64_t wu_va;          /* [r_dim, d_embed] float */
    uint64_t wv_va;          /* [r_dim, d_embed] float */
    uint64_t w_unary_va;     /* [d_embed] float */
    uint64_t wh_va;          /* [m_h, d_h] float */
    uint64_t out_u_va;       /* [depth * k_cand + 1, r_dim] float (LayerNormed) */
    uint64_t out_v_va;       /* [depth * k_cand, r_dim] float */
    uint64_t out_unary_va;   /* [depth * k_cand] float */
    uint64_t out_hfeat_va;   /* [depth, m_h] float */
    uint32_t root_id;
    uint32_t depth;
    uint32_t k_cand;
    uint32_t d_embed;
    uint32_t d_h;
    uint32_t r_dim;
    uint32_t m_h;
    uint32_t embed_is_f16;
    uint32_t vocab_size;
    uint32_t pad;
};

struct Hix2SoloSpecLiteTreeScoreArgs {
    uint64_t u_va;           /* [depth * k_cand + 1, r_dim] float */
    uint64_t v_va;           /* [depth * k_cand, r_dim] float */
    uint64_t unary_va;       /* [depth * k_cand] float */
    uint64_t hfeat_va;       /* [depth, m_h] float */
    uint64_t pos_emb_va;     /* [max_depth, m_h] float */
    uint64_t cand_lp_va;     /* [depth, k_cand] float */
    uint64_t mlp0_w_va;      /* [hid_dim, 2 + 2 * m_h] float */
    uint64_t mlp0_b_va;      /* [hid_dim] float */
    uint64_t mlp2_w_va;      /* [hid_dim] float */
    uint64_t mlp2_b_va;      /* [1] float */
    uint64_t scale_lp_va;    /* [1] float */
    uint64_t scale_bi_va;    /* [1] float */
    uint64_t out_scores_va;  /* [depth, k_cand + 1, k_cand] float (log_softmax) */
    uint32_t depth;
    uint32_t k_cand;
    uint32_t r_dim;
    uint32_t m_h;
    uint32_t hid_dim;
    uint32_t pad;
};

struct Hix2Qwen4QsaAttnTreeArgs {
    uint64_t q_va;
    uint64_t gate_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t out_va;
    uint64_t tree_mask_va;   /* [m_tokens] uint64_t intra-block ancestor mask (bit j => node j visible) */
    uint64_t kv_res_va;
    uint32_t m_tokens;       /* <= 32 */
    uint32_t pos_start;      /* prefix KV length before tree nodes */
    uint32_t seq_len_total;  /* pos_start + m_tokens */
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    float attn_scale;
    uint32_t kv_mode;        /* 0 = FP16, 1 = INT8_PER32 */
    uint64_t pad;
};

#ifdef __cplusplus
}
#endif

#ifndef __METAL_VERSION__
#if defined(__cplusplus)
#define HIX2_SOLOSPEC_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define HIX2_SOLOSPEC_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define HIX2_SOLOSPEC_STATIC_ASSERT(cond, msg)
#endif

HIX2_SOLOSPEC_STATIC_ASSERT(HIX2_SOLOSPEC_MAX_BLOCK == 32u, "HIX2_SOLOSPEC_MAX_BLOCK must be 32");
HIX2_SOLOSPEC_STATIC_ASSERT(HIX2_SOLOSPEC_CARRY_TOPK == 8u, "HIX2_SOLOSPEC_CARRY_TOPK must be 8");
HIX2_SOLOSPEC_STATIC_ASSERT(HIX2_SOLOSPEC_CARRY_PARTS == 64u, "HIX2_SOLOSPEC_CARRY_PARTS must be 64");
HIX2_SOLOSPEC_STATIC_ASSERT(HIX2_SOLOSPEC_MAX_TREE_NODES == 32u, "HIX2_SOLOSPEC_MAX_TREE_NODES must be 32");
HIX2_SOLOSPEC_STATIC_ASSERT(HIX2_SOLOSPEC_MAX_ROUTER_EXPERTS == 512u, "HIX2_SOLOSPEC_MAX_ROUTER_EXPERTS must be 512");
HIX2_SOLOSPEC_STATIC_ASSERT(HIX2_SOLOSPEC_MAX_LITETREE_K == 32u, "HIX2_SOLOSPEC_MAX_LITETREE_K must be 32");

HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecSoftEmbedArgs) == 64, "Hix2SoloSpecSoftEmbedArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecLoraDownArgs) == 48, "Hix2SoloSpecLoraDownArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecLoraUpAddArgs) == 56, "Hix2SoloSpecLoraUpAddArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecCarryPartArgs) == 48, "Hix2SoloSpecCarryPartArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecCarryFinalArgs) == 56, "Hix2SoloSpecCarryFinalArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecCarryTpMergeArgs) == 72, "Hix2SoloSpecCarryTpMergeArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecSharedRouterArgs) == 64, "Hix2SoloSpecSharedRouterArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecLiteTreeCandPartArgs) == 56, "Hix2SoloSpecLiteTreeCandPartArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecLiteTreeCandFinalArgs) == 56, "Hix2SoloSpecLiteTreeCandFinalArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecLiteTreeProjArgs) == 136, "Hix2SoloSpecLiteTreeProjArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2SoloSpecLiteTreeScoreArgs) == 128, "Hix2SoloSpecLiteTreeScoreArgs size");
HIX2_SOLOSPEC_STATIC_ASSERT(sizeof(struct Hix2Qwen4QsaAttnTreeArgs) == 128, "Hix2Qwen4QsaAttnTreeArgs size");
#undef HIX2_SOLOSPEC_STATIC_ASSERT
#endif /* !__METAL_VERSION__ */

#endif /* HIX2_SOLOSPEC_ABI_H */
