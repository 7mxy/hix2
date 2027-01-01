#ifndef HIX2_GLIMMER_ABI_H
#define HIX2_GLIMMER_ABI_H

#include <stdint.h>
#include "../common/hix2_quant_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_GLIMMER_KV_BLOCK_SIZE HIX2_KV_BLOCK_SIZE
#define HIX2_GLIMMER_MAX_BATCH     8u

struct Hix2GlimmerRmsNormArgs {
    uint64_t x_va;     /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t w_va;     /* float[hidden] effective scale (1+w pre-baked if centered), or 0 */
    uint64_t resid_va; /* uint16_t(f16)[m_tokens, hidden], or 0 (adds resid in f32 -> f16 out) */
    uint64_t out_va;   /* uint16_t(f16)[m_tokens, hidden] (may alias resid_va) */
    uint32_t m_tokens;
    uint32_t hidden;
    float eps;
    uint32_t pad;
};

struct Hix2GlimmerPostAddRmsNormArgs {
    uint64_t x_va;        /* uint16_t(f16)[m_tokens, hidden] (projection output before post-norm) */
    uint64_t w_post_va;   /* float[hidden] */
    uint64_t resid_va;    /* uint16_t(f16)[m_tokens, hidden] updated in place: resid += rmsnorm(x)*w_post */
    uint64_t w_next_va;   /* float[hidden] */
    uint64_t out_next_va; /* uint16_t(f16)[m_tokens, hidden] rmsnorm(resid_new)*w_next */
    uint32_t m_tokens;
    uint32_t hidden;
    float eps_post;
    float eps_next;
};

struct Hix2GlimmerQkPrepArgs {
    uint64_t q_va;           /* uint16_t(f16)[m_tokens, num_q_heads * head_dim] */
    uint64_t k_va;           /* uint16_t(f16)[m_tokens, num_kv_heads * head_dim] */
    uint64_t v_va;           /* uint16_t(f16)[m_tokens, num_kv_heads * head_dim] */
    uint64_t q_norm_w_va;    /* float[head_dim], or 0 for weightless rmsnorm */
    uint64_t k_norm_w_va;    /* float[head_dim], or 0 for weightless rmsnorm */
    uint64_t q_out_va;       /* uint16_t(f16)[m_tokens, num_q_heads * head_dim] */
    uint64_t kv_pool_va;     /* paged KV pool for this layer */
    uint64_t block_table_va; /* u32[] single-seq block table when batch_bt_va == 0 */
    uint64_t batch_bt_va;    /* u64[m_tokens] per-token block_table_va, or 0 */
    uint64_t batch_pos_va;   /* u32[m_tokens] per-token seq pos, or 0 */
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window_size;    /* 0 = global full-attn, >0 = sliding ring mask (pos & (window-1)) */
    uint32_t block_size;     /* 16 */
    uint32_t kv_mode;        /* 0 = FP16, 1 = INT8_PER32 */
    float rope_theta;        /* 0.0f = NoPE (global), >0 = NeoX half-split RoPE */
    float eps;
    float q_scale;           /* 3.87f (or 1.0f if already folded into q_norm_w_va) */
    uint32_t kv_ring_slots;  /* 0 = use window_size; >0 = ring capacity (>= window_size + max_chunk) */
};

struct Hix2GlimmerAttnArgs {
    uint64_t q_va;           /* uint16_t(f16)[m_tokens, n_q * head_dim] */
    uint64_t kv_pool_va;     /* paged KV pool for this layer */
    uint64_t gate_va;        /* uint16_t(f16)[m_tokens, n_q * head_dim], or 0 */
    uint64_t out_va;         /* uint16_t(f16)[m_tokens, n_q * head_dim] */
    uint64_t block_table_va; /* u32[] single-seq block table when batch_bt_va == 0 */
    uint64_t partial_va;     /* float[m_tokens, n_q, n_splits, head_dim + 2] */
    uint64_t batch_bt_va;    /* u64[m_tokens] per-token block_table_va, or 0 */
    uint64_t batch_pos_va;   /* u32[m_tokens] per-token seq pos, or 0 */
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t window;         /* 0 = full causal */
    uint32_t m_tokens;
    uint32_t n_splits;
    uint32_t kv_mode;        /* 0 = FP16, 1 = INT8_PER32 */
    uint32_t kv_ring_slots;  /* 0 = use window; >0 = ring capacity (>= window + max_chunk) */
};

struct Hix2GlimmerQkPrepOnePassArgs {
    struct Hix2GlimmerQkPrepArgs base;
    uint64_t rope_pos_va;    /* u32[m_tokens] logical RoPE pos (KV still written at pos_start + t) */
    uint64_t pad;
};

struct Hix2GlimmerAttnMaskedArgs {
    struct Hix2GlimmerAttnArgs base;
    uint64_t intra_mask_va;  /* uint64_t[m_tokens] bit j=1 => row i attends to slot start_pos + j */
    uint64_t rope_pos_va;    /* u32[m_tokens] logical RoPE/SWA pos for query row t, or 0 */
};

struct Hix2GlimmerSwigluArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_va;
    uint64_t n;
};

struct Hix2GlimmerLogitScaleSoftcapArgs {
    uint64_t logits_va; /* float[n_elems] modified in-place */
    uint64_t n_elems;
    float output_multiplier;
    float softcap;
};

struct Hix2GlimmerEmbedGatherArgs {
    uint64_t emb_va;  /* uint16_t(f16)[vocab_size, hidden] */
    uint64_t ids_va;  /* uint32_t[m_tokens] */
    uint64_t out_va;  /* uint16_t(f16)[m_tokens, hidden] */
    uint32_t vocab_size;
    uint32_t hidden;
    uint32_t m_tokens;
    uint32_t pad;
};

struct Hix2GlimmerRmsNormQuantArgs {
    uint64_t x_va;        /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t w_va;        /* float[hidden] effective scale, or 0 */
    uint64_t out_i8_va;   /* int8_t[m_tokens, hidden] */
    uint64_t out_sc_va;   /* float[m_tokens] */
    uint64_t out_gsum_va; /* float[m_tokens, hidden/256] */
    uint32_t m_tokens;
    uint32_t hidden;      /* multiple of 256 */
    float eps;
    uint32_t pad;
};

struct Hix2GlimmerPostAddRmsNormQuantArgs {
    uint64_t x_va;        /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t w_post_va;   /* float[hidden] */
    uint64_t resid_va;    /* uint16_t(f16)[m_tokens, hidden] updated in place */
    uint64_t w_next_va;   /* float[hidden] */
    uint64_t out_i8_va;   /* int8_t[m_tokens, hidden] */
    uint64_t out_sc_va;   /* float[m_tokens] */
    uint64_t out_gsum_va; /* float[m_tokens, hidden/256] */
    uint32_t m_tokens;
    uint32_t hidden;      /* multiple of 256 */
    float eps_post;
    float eps_next;
};

struct Hix2GlimmerSwigluQuantArgs {
    uint64_t gate_va;     /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t up_va;       /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t out_i8_va;   /* int8_t[m_tokens, hidden] */
    uint64_t out_sc_va;   /* float[m_tokens] */
    uint64_t out_gsum_va; /* float[m_tokens, hidden/256] */
    uint32_t m_tokens;
    uint32_t hidden;      /* multiple of 256 */
};

struct Hix2GlimmerSwigluFwhtArgs {
    uint64_t gate_va;     /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t up_va;       /* uint16_t(f16)[m_tokens, hidden] */
    uint64_t out_i8_va;   /* int8_t[m_tokens, hidden] */
    uint64_t out_sc_va;   /* float[m_tokens] */
    uint64_t out_raw_va;  /* optional f16[m_tokens, hidden] (only outlier cols written) */
    uint64_t out_idx_va;  /* optional uint16_t[k_out] */
    uint32_t m_tokens;
    uint32_t hidden;      /* multiple of 128 */
    uint32_t k_out;       /* <= 8 */
    uint32_t seed;        /* Rademacher col seed */
    uint32_t col_off;     /* global column offset for K-sharded TP */
    uint32_t pad;
};

struct Hix2GlimmerPackAuxArgs {
    uint64_t src_vas[8];  /* per-aux-layer f16[count, hidden] */
    uint64_t dst_va;      /* f16[count, num_aux * hidden] */
    uint32_t count;
    uint32_t num_aux;
    uint32_t hidden;      /* even */
    uint32_t pad;
};

/* ---- HI2-KV Rotated KV-Cache Wrapper Args (PR 6a: zero-break base embedding) ---- */

struct Hix2GlimmerQkPrepRkvArgs {
    struct Hix2GlimmerQkPrepArgs base;
    uint64_t side_slot_va;   /* single-seq side-slot base when batch_side_va == 0 */
    uint64_t batch_side_va;  /* u64[m_tokens] per-token side-slot base, or 0 */
    uint32_t side_sink_rows; /* 4 on global layers, 0 on SWA layers */
    uint32_t side_win_cap;   /* 32 recent exact-FP16 rolling window slots */
    uint64_t rope_pos_va;    /* optional separate RoPE pos, or 0 */
};

struct Hix2GlimmerAttnRkvArgs {
    struct Hix2GlimmerAttnArgs base;
    uint64_t side_slot_va;   /* single-seq side-slot base when batch_side_va == 0 */
    uint64_t batch_side_va;  /* u64[m_tokens] per-token side-slot base, or 0 */
    uint32_t side_sink_rows; /* 4 on global layers, 0 on SWA layers */
    uint32_t side_win_cap;   /* 32 recent exact-FP16 rolling window slots */
    uint32_t gqa_per_kv;     /* n_q / n_kv */
    uint32_t q_ctas_per_kv;  /* (gqa_per_kv + 7) / 8 */
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2GlimmerRmsNormArgs) == 48, "Hix2GlimmerRmsNormArgs size");
static_assert(sizeof(struct Hix2GlimmerPostAddRmsNormArgs) == 56, "Hix2GlimmerPostAddRmsNormArgs size");
static_assert(sizeof(struct Hix2GlimmerQkPrepArgs) == 128, "Hix2GlimmerQkPrepArgs size");
static_assert(sizeof(struct Hix2GlimmerQkPrepOnePassArgs) == 144, "Hix2GlimmerQkPrepOnePassArgs size");
static_assert(sizeof(struct Hix2GlimmerAttnArgs) == 104, "Hix2GlimmerAttnArgs size");
static_assert(sizeof(struct Hix2GlimmerAttnMaskedArgs) == 120, "Hix2GlimmerAttnMaskedArgs size");
static_assert(sizeof(struct Hix2GlimmerSwigluArgs) == 32, "Hix2GlimmerSwigluArgs size");
static_assert(sizeof(struct Hix2GlimmerLogitScaleSoftcapArgs) == 24, "Hix2GlimmerLogitScaleSoftcapArgs size");
static_assert(sizeof(struct Hix2GlimmerEmbedGatherArgs) == 40, "Hix2GlimmerEmbedGatherArgs size");
static_assert(sizeof(struct Hix2GlimmerRmsNormQuantArgs) == 56, "Hix2GlimmerRmsNormQuantArgs size");
static_assert(sizeof(struct Hix2GlimmerPostAddRmsNormQuantArgs) == 72, "Hix2GlimmerPostAddRmsNormQuantArgs size");
static_assert(sizeof(struct Hix2GlimmerSwigluQuantArgs) == 48, "Hix2GlimmerSwigluQuantArgs size");
static_assert(sizeof(struct Hix2GlimmerPackAuxArgs) == 88, "Hix2GlimmerPackAuxArgs size");
static_assert(sizeof(struct Hix2GlimmerQkPrepRkvArgs) == 160, "Hix2GlimmerQkPrepRkvArgs size");
static_assert(sizeof(struct Hix2GlimmerAttnRkvArgs) == 136, "Hix2GlimmerAttnRkvArgs size");
#endif

#endif /* HIX2_GLIMMER_ABI_H */
