#ifndef HIX2_SPEC_ABI_H
#define HIX2_SPEC_ABI_H

/*
 * First-class HIX2-KIR Speculative Decoding ABI (zero-sync GPU verify & rollback).
 * Shared across C, C++/HIP (Wave32 RDNA1-3), Apple Metal (SIMDgroup-32), and Zig.
 *
 * Eliminates per-step 4-16 MiB D2H logit transfers by writing a single 16-byte
 * Hix2SpecVerifyDecision directly into pinned/VRAM memory and letting the
 * rollback copy kernel consume commit_bank_idx directly from VRAM inside the
 * same AQL graph / Metal command buffer.
 */

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SPEC_MAX_BLOCK_M        64u
#define HIX2_SPEC_MAX_ROLLBACK_DESCS 16u
#define HIX2_SPEC_DECISION_BYTES     16u
#define HIX2_SPEC_MASK_TOKEN_NONE    0xFFFFFFFFu
#define HIX2_SPEC_MAX_SPARSE_CAND    64u

/* Flags for Hix2SpecVerifyDesc.flags */
#define HIX2_SPEC_FLAG_STOCHASTIC      (1u << 0) /* 0 = greedy, 1 = lossless rejection sampling */
#define HIX2_SPEC_FLAG_DRAFT_IS_F16    (1u << 1) /* draft_logits_va holds uint16_t FP16 (else float) */
#define HIX2_SPEC_FLAG_DRAFT_SPARSE    (1u << 2) /* draft uses cand_ids + scores [K, cand_k] (cand_k <= 64) */
#define HIX2_SPEC_FLAG_TARGET_IS_F16   (1u << 3) /* target_logits_va holds uint16_t FP16 (else float) */
#define HIX2_SPEC_FLAG_TREE_MASK       (1u << 4) /* block_mask_va holds Hix2SpecBlockMaskDesc tree */
#define HIX2_SPEC_FLAG_READ_DRAFT_VRAM (1u << 5) /* draft_tokens_va holds GPU-written draft token ids */
#define HIX2_SPEC_FLAG_WRITE_BANK_IDX  (1u << 6) /* compute commit_bank_idx from base_bank & num_banks */
#define HIX2_SPEC_FLAG_HAS_MASK_TOKEN  (1u << 7) /* suppress mask_token_id in draft logits after softcap */
#define HIX2_SPEC_FLAG_DRAFT_HOT_IDS   (1u << 8) /* draft_cand_ids_va holds global vocab ids [draft_vocab_size] */

/* Status bits for Hix2SpecVerifyDecision.flags[15:0] */
#define HIX2_SPEC_DEC_OK               (1u << 0)
#define HIX2_SPEC_DEC_TREE_MODE        (1u << 1)
#define HIX2_SPEC_DEC_STOCHASTIC       (1u << 2)
#define HIX2_SPEC_DEC_ALL_ACCEPTED     (1u << 3)
#define HIX2_SPEC_DEC_FALLBACK_ARGMAX  (1u << 4) /* zero-mass residual/dist fell back cleanly */
#define HIX2_SPEC_DEC_INVALID_INPUT    (1u << 5) /* invalid descriptor (vocab==0 or null ptr or m>64) */

#define HIX2_SPEC_DEC_LAST_NODE_SHIFT  16u
#define HIX2_SPEC_DEC_LAST_NODE_MASK   0xFFu
#define HIX2_SPEC_DEC_ACTIVE_K_SHIFT   24u
#define HIX2_SPEC_DEC_ACTIVE_K_MASK    0xFFu

/* Bits for Hix2SpecBlockMaskDesc.mode_flags */
#define HIX2_SPEC_MASK_FLAG_TREE       (1u << 0) /* intra_mask encodes branching causal tree */
#define HIX2_SPEC_MASK_FLAG_BANK_NODE  (1u << 1) /* commit bank delta uses last_node_idx instead of n_accepted */

/* State domain tags for Hix2SpecRollbackEntry.kind */
#define HIX2_SPEC_STATE_KV             0u
#define HIX2_SPEC_STATE_GDN            1u
#define HIX2_SPEC_STATE_GDP            2u
#define HIX2_SPEC_STATE_CONV           3u
#define HIX2_SPEC_STATE_PLE            4u
#define HIX2_SPEC_STATE_RING           5u
#define HIX2_SPEC_STATE_GENERIC        6u

/* Flags for Hix2SpecRollbackEntry.flags */
#define HIX2_SPEC_RB_ENTRY_ALLOW_SAME  (1u << 0) /* allow live_va == bank_base_va (skip when equal) */

/* Copy direction for Hix2SpecRollbackDesc.mode */
#define HIX2_SPEC_ROLLBACK_RESTORE     0u /* banks[selected_bank] -> live_va */
#define HIX2_SPEC_ROLLBACK_COMMIT      1u /* live_va -> banks[selected_bank] */

/*
 * Pinned 16-byte GPU verify decision output (replaces 4-16 MiB/step logit D2H).
 * flags[15:0]  = HIX2_SPEC_DEC_*
 * flags[23:16] = last_node_idx (0..63; equals n_accepted on linear chains)
 * flags[31:24] = active_k echo (0..63)
 */
struct Hix2SpecVerifyDecision {
    uint32_t n_accepted;
    uint32_t bonus_or_fix_tok;
    uint32_t commit_bank_idx;
    uint32_t flags;
}; /* 16 bytes */

/*
 * Causal tree / block attention mask descriptor for speculative verify (m <= 64).
 * Row r bit c == 1 iff token r attends to token c (row 0 is anchor root).
 */
struct Hix2SpecBlockMaskDesc {
    uint64_t intra_mask[HIX2_SPEC_MAX_BLOCK_M];
    uint32_t m_tokens;
    uint32_t depth_max;
    uint32_t mode_flags;
    uint32_t pad;
}; /* 528 bytes */

/*
 * Full descriptor for HIX2-KIR greedy & stochastic GPU verify kernels.
 * All graph-mutable fields sit at fixed aligned offsets for AQL PatchKind updates:
 *   block_mask_va  @ offset 32 (.spec_block_mask_va_u64)
 *   seed           @ offset 48 (.spec_seed_u64)
 *   active_k       @ offset 64 (.spec_active_k_u32)
 *   anchor_tok     @ offset 72 (.spec_anchor_tok_u32)
 *   base_bank      @ offset 76 (.spec_bank_idx_u32)
 */
struct Hix2SpecVerifyDesc {
    uint64_t target_logits_va;  /* [m_tokens, vocab_size] f32 (or f16 if TARGET_IS_F16) */
    uint64_t draft_logits_va;   /* dense [m-1, draft_vocab] or sparse [m-1, cand_k] scores */
    uint64_t draft_tokens_va;   /* [m-1] uint32_t draft token ids (or tree nodes 1..m-1) */
    uint64_t draft_cand_ids_va; /* sparse [m-1, cand_k] or hot_ids [draft_vocab] uint32_t ids */
    uint64_t block_mask_va;     /* optional Hix2SpecBlockMaskDesc* (0 = linear chain) */
    uint64_t out_decision_va;   /* 16-byte Hix2SpecVerifyDecision* (16B aligned) */
    uint64_t seed;              /* 64-bit Philox-4x32-10 seed */
    uint32_t vocab_size;        /* target vocabulary size V */
    uint32_t draft_vocab_size;  /* dense draft vocab (0 => vocab_size) or cand_k/hot_count */
    uint32_t active_k;          /* linear: K (m = K+1); tree: max depth / active draft count */
    uint32_t max_k;             /* allocated capacity (<= HIX2_SPEC_MAX_BLOCK_M - 1) */
    uint32_t anchor_tok;        /* anchor token id (graph-patchable metadata) */
    uint32_t base_bank;         /* circular rollback base bank index */
    uint32_t num_banks;         /* circular bank count (0 => no modulo wrap) */
    uint32_t flags;             /* HIX2_SPEC_FLAG_* */
    uint32_t top_k;             /* 0 = disabled, 1 = greedy, >1 = top-k filter */
    uint32_t mask_token_id;     /* draft token suppressed when HAS_MASK_TOKEN is set */
    float softcap;              /* 0.0 = disabled; else tanh(v/softcap)*softcap */
    float temperature;          /* <= 0.0 => greedy */
    float top_p;                /* (0, 1) => nucleus filter */
    uint32_t pad;
}; /* 112 bytes */

/*
 * Single state-bank copy entry for KV/GDN/GDP/conv/PLE/ring commit or restore.
 */
struct Hix2SpecRollbackEntry {
    uint64_t live_va;
    uint64_t bank_base_va;
    uint64_t bank_stride;
    uint64_t nbytes;
    uint32_t kind;
    uint32_t flags;
}; /* 40 bytes */

/*
 * Descriptor-driven rollback/commit command reading commit_bank_idx directly from VRAM.
 *   fallback_bank  @ offset 24 (.spec_bank_idx_u32)
 */
struct Hix2SpecRollbackDesc {
    uint64_t entries_va;    /* Hix2SpecRollbackEntry[num_entries] */
    uint64_t decision_va;   /* optional Hix2SpecVerifyDecision* (0 => use fallback_bank) */
    uint32_t num_entries;   /* <= HIX2_SPEC_MAX_ROLLBACK_DESCS (or dynamic) */
    uint32_t num_banks;     /* > 0 wraps selected bank modulo num_banks */
    uint32_t fallback_bank; /* used when decision_va == 0 */
    uint32_t mode;          /* HIX2_SPEC_ROLLBACK_RESTORE (0) or COMMIT (1) */
    uint32_t active_mask;   /* 0 => all entries enabled; else bitmask for entries 0..31 */
    uint32_t pad;
}; /* 40 bytes */

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2SpecVerifyDecision) == 16, "Hix2SpecVerifyDecision must be 16 bytes");
static_assert(sizeof(struct Hix2SpecBlockMaskDesc) == 528, "Hix2SpecBlockMaskDesc must be 528 bytes");
static_assert(sizeof(struct Hix2SpecVerifyDesc) == 112, "Hix2SpecVerifyDesc must be 112 bytes");
static_assert(sizeof(struct Hix2SpecRollbackEntry) == 40, "Hix2SpecRollbackEntry must be 40 bytes");
static_assert(sizeof(struct Hix2SpecRollbackDesc) == 40, "Hix2SpecRollbackDesc must be 40 bytes");
#endif

#endif /* HIX2_SPEC_ABI_H */
