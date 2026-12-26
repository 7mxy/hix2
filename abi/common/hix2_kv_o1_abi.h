#ifndef HIX2_KV_O1_ABI_H
#define HIX2_KV_O1_ABI_H

/*
 * Shared ABI for HIX2 Clean-Room O(1) Constant-Memory KV-Cache (KirKvO1).
 * Apache-2.0 clean-room implementation from open literature:
 *   - Complementary Learning Systems two-tier memory
 *   - Delta-rule associative fast weights with trust-region update clipping
 *   - Shannon surprisal + top-2 margin intrinsic salience scoring
 *   - Compact 128-byte Bloom n-gram fingerprint & fail-closed spill guard
 */

#ifndef __METAL_VERSION__
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#endif

#define HIX2_KVO1_VERSION        1u
#define HIX2_KVO1_BLOOM_BYTES    128u
#define HIX2_KVO1_MAX_HEAD_DIM   256u
#define HIX2_KVO1_MAX_TOPK       64u
#define HIX2_KVO1_TOPK_INVALID   0xFFFFFFFFu /* unused slot sentinel in out_indices_va */
#define HIX2_KVO1_SNAPSHOT_MAGIC 0x314F564B58494831ULL /* "1HIXKVO1" LE */

#define HIX2_KVO1_LM_MODE_FULL_INT8    0u
#define HIX2_KVO1_LM_MODE_SKETCH_CALIB 1u

#define HIX2_KVO1_LM_FLAG_QUEST_RANGE  (1u << 0)
#define HIX2_KVO1_LM_FLAG_CALIB_PROJ   (1u << 1)
#define HIX2_KVO1_LM_FLAG_HEAD_SUM     (1u << 2)

#ifndef HIX2_KV_MODE_FP16
#define HIX2_KV_MODE_FP16       0u
#endif
#ifndef HIX2_KV_MODE_INT8_PER32
#define HIX2_KV_MODE_INT8_PER32 1u
#endif
#ifndef HIX2_KV_MODE_INT8_PLANAR_SYM
#define HIX2_KV_MODE_INT8_PLANAR_SYM 2u
#endif

#define HIX2_KVO1_SAL_FLAG_EXT_BOOST     (1u << 0)
#define HIX2_KVO1_SAL_FLAG_READ_ONLY_EMA (1u << 1)

/*
 * Single-pass salience scoring arguments (Wave32 + Metal).
 * Reads next-token logits [n_rows, vocab_size] (f32) and computes:
 *   surprisal        = max(0, logsumexp(z) - z[y_t])
 *   excess_surprisal = max(0, surprisal - H_ema)
 *   margin           = max(0, z_(1) - z_(2))
 *   salience         = w_surprisal * excess_surprisal
 *                    + w_fork * (1 / (1 + margin))
 *                    + w_ext * ext_boost
 * Note: h_ema_va[0] is updated only when n_rows == 1 and READ_ONLY_EMA is unset.
 * Layout size is fixed at 104 bytes.
 */
struct Hix2KvO1SalienceArgs {
    uint64_t logits_va;        /* [n_rows, logits_stride] f32 */
    uint64_t target_ids_va;    /* optional [n_rows] u32 (0 => use argmax token) */
    uint64_t h_ema_va;         /* optional [1] f32 baseline surprisal EMA */
    uint64_t ext_boost_va;     /* optional [n_rows] f32 external indexer boost */
    uint64_t out_salience_va;  /* [n_rows] f32 */
    uint64_t out_surprisal_va; /* optional [n_rows] f32 */
    uint64_t out_margin_va;    /* optional [n_rows] f32 */
    uint64_t out_top1_id_va;   /* optional [n_rows] u32 */
    uint32_t n_rows;
    uint32_t vocab_size;
    uint32_t logits_stride;
    uint32_t flags;
    float    w_surprisal;
    float    w_fork;
    float    w_ext;
    float    ema_alpha;
    float    eps;
    uint32_t pad0;
};

/*
 * Trust-region fast-weight delta-rule update arguments (FP16 K/V I/O, FP32 S/z master).
 * Per KV head h:
 *   phi = L2_normalize(elu(k) + 1)
 *   pred = gamma * (S[h]^T phi)
 *   err = v - pred
 *   eta_eff = (eta * ||err||_2 > trust_max_norm) ? (trust_max_norm / max(||err||_2, eps)) : eta
 *   S[h] <- gamma * S[h] + eta_eff * phi * err^T
 *   z_dot = phi^T (gamma * z[h])
 *   z[h] <- gamma * z[h] + min(eta_eff, 1.0) * (1 - z_dot) * phi
 *   err_ratio[t, h] = ||err||_2 / max(||v||_2, eps)
 * Layout size is fixed at 80 bytes.
 */
struct Hix2KvO1FwDeltaArgs {
    uint64_t k_va;           /* [n_tokens, n_kv_heads, d_k] f16 */
    uint64_t v_va;           /* [n_tokens, n_kv_heads, d_v] f16 */
    uint64_t state_s_va;     /* [n_kv_heads, d_k, d_v] f32 */
    uint64_t norm_z_va;      /* [n_kv_heads, d_k] f32 */
    uint64_t err_ratio_va;   /* optional [n_tokens, n_kv_heads] f32 */
    uint32_t n_tokens;
    uint32_t n_kv_heads;
    uint32_t d_k;            /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    uint32_t d_v;            /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    float    gamma;
    float    eta;
    float    trust_max_norm;
    float    eps;
    uint32_t flags;
    uint32_t pad0;
};

/*
 * Fast-weight retrieval and confidence-calibrated fusion with Tier 0 exact attention.
 * Per query head q_h (mapped to kv_h = q_h / (n_q_heads / n_kv_heads)):
 *   phi = L2_normalize(elu(q) + 1)
 *   z_dot = max(0, z[kv_h]^T phi)
 *   o_fw = (S[kv_h]^T phi) / (z_dot + eps)
 *   alpha_exact = sigmoid(gate_logit_h)
 *   fw_conf = z_dot / (z_dot + eps)
 *   w_fw = (1 - alpha_exact) * fw_conf
 *   o_fused = (alpha_exact * o_exact + w_fw * o_fw) / (alpha_exact + w_fw)
 * Layout size is fixed at 80 bytes.
 */
struct Hix2KvO1FwQueryFuseArgs {
    uint64_t q_va;         /* [n_q_heads, d_k] f16 */
    uint64_t state_s_va;   /* [n_kv_heads, d_k, d_v] f32 */
    uint64_t norm_z_va;    /* [n_kv_heads, d_k] f32 */
    uint64_t exact_out_va; /* [n_q_heads, d_v] f16 */
    uint64_t fused_out_va; /* [n_q_heads, d_v] f16 */
    uint64_t gate_va;      /* optional [n_q_heads] f32 logit bias (0 => gate_logit) */
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t d_k;          /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    uint32_t d_v;          /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    float    gate_logit;
    float    eps;
    uint32_t flags;
    uint32_t pad0;
};

/*
 * Trust-region fast-weight delta-rule update reading directly from a paged KV pool block.
 * Supports:
 *   - HIX2_KV_MODE_FP16 (0): f16[h, t, d]
 *   - HIX2_KV_MODE_INT8_PER32 (1): packed group-32 i8 + f16 scale/zero (Glimmer layout, e.g. 144 B/head for d=128)
 *   - HIX2_KV_MODE_INT8_PLANAR_SYM (2): planar symmetric group-32 i8[pool_recs, d] + f16[pool_recs, d/32]
 *     (Mistral-5 DSA layout, e.g. 17*d bytes/block for block_size=16, zero-point=0)
 * When v_pool_va == 0, K and V are interleaved as [K_block | V_block] inside kv_pool_va.
 * When v_pool_va != 0, K is read from kv_pool_va and V from v_pool_va as separate per-block pools.
 * Reads slots [0..n_tokens-1] of physical block `block_idx` for each KV head h and writes
 * err_ratio[t, h] with zero host KV copy and zero extra scratch.
 * Layout size is fixed at 88 bytes.
 */
struct Hix2KvO1FwDeltaKvBlockArgs {
    uint64_t kv_pool_va;     /* paged K (or interleaved [K|V]) pool base VA for this layer */
    uint64_t state_s_va;     /* [n_kv_heads, d_k, d_v] f32 */
    uint64_t norm_z_va;      /* [n_kv_heads, d_k] f32 */
    uint64_t err_ratio_va;   /* optional [n_tokens, n_kv_heads] f32 */
    uint64_t v_pool_va;      /* optional separate V pool VA (0 => interleaved [K|V] in kv_pool_va) */
    uint32_t block_idx;      /* physical block index in pool(s) */
    uint32_t n_tokens;       /* 1..block_size (typically 1..16) */
    uint32_t block_size;     /* paged KV block size (16) */
    uint32_t n_kv_heads;
    uint32_t d_k;            /* 1..HIX2_KVO1_MAX_HEAD_DIM (mult of 32 for INT8 modes) */
    uint32_t d_v;            /* 1..HIX2_KVO1_MAX_HEAD_DIM (mult of 32 for INT8 modes) */
    uint32_t kv_mode;        /* HIX2_KV_MODE_FP16 (0), INT8_PER32 (1), or INT8_PLANAR_SYM (2) */
    float    gamma;
    float    eta;
    float    trust_max_norm;
    float    eps;
    uint32_t flags;
};

/*
 * Tier-1 Landmark Update arguments: builds a block's symmetric INT8 mean-key
 * (and optional Quest half-range) landmark directly from a paged KV pool block.
 * d_v == 0 => separate K pool; d_v > 0 => interleaved [K|V] pool with V head dim d_v.
 * Layout size is fixed at 96 bytes.
 */
struct Hix2KvO1LandmarkUpdateArgs {
    uint64_t k_pool_va;         /* paged K (or interleaved [K|V]) pool base VA */
    uint64_t proj_va;           /* optional [d_k, d_lm] f32 projection for SKETCH_CALIB */
    uint64_t lm_data_va;        /* [n_lm_blocks, n_kv_heads, d_lm] i8 mean-key landmarks */
    uint64_t lm_scale_va;       /* [n_lm_blocks, n_kv_heads] f16 (u16) symmetric scales */
    uint64_t lm_range_data_va;  /* optional [n_lm_blocks, n_kv_heads, d_lm] i8 half-range */
    uint64_t lm_range_scale_va; /* optional [n_lm_blocks, n_kv_heads] f16 (u16) range scales */
    uint32_t block_idx;         /* physical block index in k_pool_va */
    uint32_t lm_slot_idx;       /* destination slot index in landmark arrays */
    uint32_t n_tokens;          /* 1..block_size */
    uint32_t block_size;        /* paged KV block size (16) */
    uint32_t n_kv_heads;
    uint32_t d_k;               /* 1..HIX2_KVO1_MAX_HEAD_DIM (mult of 32 for INT8 KV) */
    uint32_t d_lm;              /* 4..HIX2_KVO1_MAX_HEAD_DIM (mult of 4) */
    uint32_t d_v;               /* 0 => separate K pool; >0 => interleaved [K|V] */
    uint32_t kv_mode;           /* HIX2_KV_MODE_FP16/INT8_PER32/INT8_PLANAR_SYM */
    uint32_t lm_mode;           /* HIX2_KVO1_LM_MODE_FULL_INT8 or SKETCH_CALIB */
    uint32_t flags;             /* HIX2_KVO1_LM_FLAG_* */
    float    eps;
};

/*
 * Tier-1 Landmark Scoring arguments: scores all n_blocks landmarks via portable
 * Wave32 sdot4 (kir_dot4_i8), optionally adding the Quest upper-bound term
 * |q_i| * half_range_i when HIX2_KVO1_LM_FLAG_QUEST_RANGE is set.
 * Layout size is fixed at 72 bytes.
 */
struct Hix2KvO1LandmarkScoreArgs {
    uint64_t q_i8_va;           /* [n_kv_heads, d_lm] i8 quantized query */
    uint64_t q_scale_va;        /* optional [n_kv_heads] f32 query scale (0 => 1.0f) */
    uint64_t lm_data_va;        /* [n_blocks, n_kv_heads, d_lm] i8 mean-key landmarks */
    uint64_t lm_scale_va;       /* [n_blocks, n_kv_heads] f16 (u16) symmetric scales */
    uint64_t lm_range_data_va;  /* optional [n_blocks, n_kv_heads, d_lm] i8 half-range */
    uint64_t lm_range_scale_va; /* optional [n_blocks, n_kv_heads] f16 (u16) range scales */
    uint64_t out_scores_va;     /* [n_blocks] f32 aggregated block scores */
    uint32_t n_blocks;
    uint32_t n_kv_heads;
    uint32_t d_lm;              /* 4..HIX2_KVO1_MAX_HEAD_DIM (mult of 4) */
    uint32_t flags;             /* HIX2_KVO1_LM_FLAG_* */
};

/*
 * Tier-1 Deterministic Top-K Selection arguments (score desc, index asc).
 * Unused trailing slots (when fewer than k_select blocks pass min_score or
 * n_blocks < k_select) are filled with HIX2_KVO1_TOPK_INVALID (0xFFFFFFFFu)
 * and -INFINITY in out_scores_va (when non-null).
 * Layout size is fixed at 40 bytes.
 */
struct Hix2KvO1LandmarkTopkArgs {
    uint64_t scores_va;         /* [n_blocks] f32 input scores */
    uint64_t out_indices_va;    /* [k_select] u32 selected block indices (0xFFFFFFFFu = unused) */
    uint64_t out_scores_va;     /* optional [k_select] f32 selected scores (-INFINITY = unused) */
    uint32_t n_blocks;
    uint32_t k_select;          /* 1..HIX2_KVO1_MAX_TOPK */
    uint32_t flags;
    float    min_score;         /* lower threshold (-INFINITY disables) */
};

/*
 * Tier-1 Online-Softmax Attention Merge arguments: combines Tier-0 (o0, lse0)
 * and Tier-1 recalled (o1, lse1) exact attention outputs via natural-log LSE.
 * Layout size is fixed at 64 bytes.
 */
struct Hix2KvO1LandmarkMergeArgs {
    uint64_t o0_va;             /* [n_q_heads, d_v] f16 Tier-0 attention output */
    uint64_t lse0_va;           /* [n_q_heads] f32 Tier-0 natural-log LSE */
    uint64_t o1_va;             /* [n_q_heads, d_v] f16 Tier-1 recalled output */
    uint64_t lse1_va;           /* [n_q_heads] f32 Tier-1 natural-log LSE */
    uint64_t out_o_va;          /* [n_q_heads, d_v] f16 merged output */
    uint64_t out_lse_va;        /* optional [n_q_heads] f32 merged natural-log LSE */
    uint32_t n_q_heads;
    uint32_t d_v;               /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    float    eps;
    uint32_t flags;
};

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(sizeof(struct Hix2KvO1SalienceArgs) == 104, "Hix2KvO1SalienceArgs must be 104 bytes");
static_assert(sizeof(struct Hix2KvO1FwDeltaArgs) == 80, "Hix2KvO1FwDeltaArgs must be 80 bytes");
static_assert(sizeof(struct Hix2KvO1FwQueryFuseArgs) == 80, "Hix2KvO1FwQueryFuseArgs must be 80 bytes");
static_assert(sizeof(struct Hix2KvO1FwDeltaKvBlockArgs) == 88, "Hix2KvO1FwDeltaKvBlockArgs must be 88 bytes");
static_assert(sizeof(struct Hix2KvO1LandmarkUpdateArgs) == 96, "Hix2KvO1LandmarkUpdateArgs must be 96 bytes");
static_assert(sizeof(struct Hix2KvO1LandmarkScoreArgs) == 72, "Hix2KvO1LandmarkScoreArgs must be 72 bytes");
static_assert(sizeof(struct Hix2KvO1LandmarkTopkArgs) == 40, "Hix2KvO1LandmarkTopkArgs must be 40 bytes");
static_assert(sizeof(struct Hix2KvO1LandmarkMergeArgs) == 64, "Hix2KvO1LandmarkMergeArgs must be 64 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct Hix2KvO1SalienceArgs) == 104, "Hix2KvO1SalienceArgs must be 104 bytes");
_Static_assert(sizeof(struct Hix2KvO1FwDeltaArgs) == 80, "Hix2KvO1FwDeltaArgs must be 80 bytes");
_Static_assert(sizeof(struct Hix2KvO1FwQueryFuseArgs) == 80, "Hix2KvO1FwQueryFuseArgs must be 80 bytes");
_Static_assert(sizeof(struct Hix2KvO1FwDeltaKvBlockArgs) == 88, "Hix2KvO1FwDeltaKvBlockArgs must be 88 bytes");
_Static_assert(sizeof(struct Hix2KvO1LandmarkUpdateArgs) == 96, "Hix2KvO1LandmarkUpdateArgs must be 96 bytes");
_Static_assert(sizeof(struct Hix2KvO1LandmarkScoreArgs) == 72, "Hix2KvO1LandmarkScoreArgs must be 72 bytes");
_Static_assert(sizeof(struct Hix2KvO1LandmarkTopkArgs) == 40, "Hix2KvO1LandmarkTopkArgs must be 40 bytes");
_Static_assert(sizeof(struct Hix2KvO1LandmarkMergeArgs) == 64, "Hix2KvO1LandmarkMergeArgs must be 64 bytes");
#endif

#ifdef __cplusplus
}
#endif
#endif /* !__METAL_VERSION__ */

#endif /* HIX2_KV_O1_ABI_H */
