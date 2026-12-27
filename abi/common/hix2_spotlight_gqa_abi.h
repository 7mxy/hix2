#ifndef HIX2_SPOTLIGHT_GQA_ABI_H
#define HIX2_SPOTLIGHT_GQA_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* KV quantization modes matching Hix2KvMode / KvPager.KvCacheMode. */
#define HIX2_SPOTLIGHT_GQA_KV_MODE_FP16           0u
#define HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PER32     1u
#define HIX2_SPOTLIGHT_GQA_KV_MODE_INT8_PLANAR_SYM 2u

/* Cross-model paged KV pool layouts for GQA Spotlight scoring:
 *   TOKEN_MAJOR:      ((phys_blk * block_size + slot) * num_kv_heads + kvh) * 2 + 0
 *                     (KvPager default: Inkling-2, dense Mistral-5)
 *   BLOCK_HEAD_MAJOR: (phys_blk * 2 * num_kv_heads + kvh) * block_size + slot
 *                     (Qwen4 QSA, Muse-Glimmer-1.5)
 *   FLAT_SLOT_K:      (phys_blk * block_size + slot) * num_kv_heads + kvh
 *                     (LFM3 K-only paged cache)
 *   PLANAR_SPLIT:     Split K/V planes with planar per-block storage
 *                     (Mistral-5 DSA MQA FP16 / INT8_PLANAR_SYM; when kv_res_va != 0,
 *                     interleaved [K, V] block pairs in VRAM ring or host pool).
 */
#define HIX2_SPOTLIGHT_GQA_KV_TOKEN_MAJOR      0u
#define HIX2_SPOTLIGHT_GQA_KV_BLOCK_HEAD_MAJOR 1u
#define HIX2_SPOTLIGHT_GQA_KV_FLAT_SLOT_K      2u
#define HIX2_SPOTLIGHT_GQA_KV_PLANAR_SPLIT     3u

#define HIX2_SPOTLIGHT_GQA_INVALID_BLOCK 0xFFFFFFFFu

/* Shared Wave32 GQA Spotlight arguments (168 bytes, 8-byte aligned).
 *
 * Used by:
 *   - hix2_spotlight_gqa_lse_f16:   grid=(q_m, num_q_heads, 1), block=(32, 1, 1)
 *   - hix2_spotlight_gqa_accum_f16: grid=(ctx_len, head_weights_va != 0 ? 1 : num_q_heads, 1), block=(32, 1, 1)
 *
 * Supports head_dim in {64, 128, 256}, arbitrary G = num_q_heads / num_kv_heads,
 * FP16, INT8_PER32, and INT8_PLANAR_SYM (with PLANAR_SPLIT) KV, optional
 * sliding window ring, optional host-offload residency indirection, optional
 * per-head temperature scaling, and optional Inkling-2-style Q scale / L2 clip
 * / log-length scaling (all zero/null for standard GQA models such as
 * Muse-Glimmer-1.5, Mistral-5, and LFM3).
 */
struct Hix2SpotlightGqaArgs {
    uint64_t q_va;              /* [q_m, num_q_heads, head_dim] FP16 */
    uint64_t q_scale_va;        /* optional [num_q_heads, head_dim] FP32 (0 = unit) */
    uint64_t kv_pool_va;        /* device paged KV pool base */
    uint64_t kv_host_pool_va;   /* optional host-offload KV pool base (0 = none) */
    uint64_t kv_res_va;         /* optional int32_t residency table (0 = all resident) */
    uint64_t block_table_va;    /* optional uint32_t/int32_t block table (0 = identity) */
    uint64_t lse_l2_va;         /* [q_m, num_q_heads] FP32 base-2 log-sum-exp */
    uint64_t head_weights_va;   /* optional [num_q_heads] FP32 (0 = per-head output) */
    uint64_t head_inv_temps_va; /* optional [num_q_heads] FP32 inv softmax temps (0 = 1.0) */
    uint64_t sinks_va;          /* optional [q_m, num_q_heads] FP32 attention sink logits (0 = none) */
    uint64_t out_scores_va;     /* [ctx_len] if weighted else [num_q_heads, ctx_len] FP32 (+=) */
    uint64_t topk_ids_va;       /* optional [q_m, topk] int32_t sparse selected key positions (0 = dense) */
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;          /* 64, 128, or 256 */
    uint32_t block_size;        /* tokens per physical KV block (> 0) */
    uint32_t kv_mode;           /* HIX2_SPOTLIGHT_GQA_KV_MODE_* */
    uint32_t kv_layout;         /* HIX2_SPOTLIGHT_GQA_KV_* */
    uint32_t window;            /* 0 = full causal, > 0 = sliding window ring */
    uint32_t q_m;               /* number of query tokens in this launch */
    uint32_t q_pos_start;       /* sequence position of query token 0 */
    uint32_t ctx_start;         /* first context token position to score */
    uint32_t ctx_len;           /* number of context tokens to score */
    uint32_t kv_res_count;      /* length of kv_res_va (0 = unchecked) */
    float    attn_scale;        /* 0.0f => 1.0f / sqrtf((float)head_dim) */
    float    qk_clip;           /* 0.0f => disabled; > 0 => clip Q L2 norm */
    float    q_log_alpha;       /* 0.0f => disabled; > 0 => log-length Q scaling */
    float    q_log_n_floor;     /* floor position for log-length scaling */
    float    inv_q_total;       /* 1.0f / total_probe_tokens */
    uint32_t topk;              /* int32_t entries per query row when topk_ids_va != 0 */
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2SpotlightGqaArgs) == 168, "Hix2SpotlightGqaArgs size mismatch");
#endif

#endif /* HIX2_SPOTLIGHT_GQA_ABI_H */
