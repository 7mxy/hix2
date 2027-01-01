#ifndef HIX2_DEEPSEEK41_ABI_H
#define HIX2_DEEPSEEK41_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* DeepSeek-V4.1-Flash (Sparse MLA + Delayed mHC + Clamped MoE + Engram) ABI */

struct Hix2Ds41Fitq2DecodePage {
    uint64_t va;
    uint32_t bytes;
    uint32_t pad;
};

struct Hix2Ds41Fitq2PartitionArgs {
    uint64_t routes_va;
    uint64_t pages_va;
    uint64_t resident_va;
    uint64_t cold_va;
    uint32_t pairs;
    uint32_t experts;
};

struct Hix2Ds41Fitq2DecodeStageArgs {
    uint64_t routes_va;
    uint64_t pages_va;
    uint64_t source_w13_va;
    uint64_t source_w2_va;
    uint64_t staged_w13_va;
    uint64_t staged_w2_va;
    uint64_t scratch_va;
    uint64_t copy_list_va;
    uint32_t experts;
    uint32_t pairs;
    uint32_t stage_slots;
    uint32_t slot_bytes;
};

enum {
    HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS = 24,
    HIX2_DS41_FITQ2_STAGE_MAX_SLOTS = 32,
    HIX2_DS41_FITQ2_STAGE_MAX_PAIRS = 128,
    HIX2_DS41_FITQ2_STAGE_PROFILE_FLAG = 256,
    HIX2_DS41_FITQ2_KV_LOAN_CONTEXTS = 4,
    HIX2_DS41_FITQ2_KV_LOAN_PER_CONTEXT = 8,
    HIX2_DS41_FITQ2_KV_LOAN_SLOTS = HIX2_DS41_FITQ2_KV_LOAN_CONTEXTS * HIX2_DS41_FITQ2_KV_LOAN_PER_CONTEXT,
    HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX = 1 + HIX2_DS41_FITQ2_STAGE_MAX_SLOTS + HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + HIX2_DS41_FITQ2_KV_LOAN_SLOTS,
    HIX2_DS41_FITQ2_STAGE_PROFILE_WORDS = 96
};

struct Hix2Ds41Fitq2DecodeLoanArgs {
    struct Hix2Ds41Fitq2DecodeStageArgs stage;
    uint64_t tags_va;
    uint64_t generation;
    uint32_t hot_ids[HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS];
    uint32_t slot_base;
    uint32_t control; /* minimum transient uses, stage switches and copy width */
    uint32_t hot_slots;
};

/* Extra adaptive pages in KV contexts that no conversation is using.
 * Each context owns the same slot numbers for its whole life, so lending or
 * reclaiming one never moves another one's pages. */
struct Hix2Ds41Fitq2KvLoanArgs {
    struct Hix2Ds41Fitq2DecodeLoanArgs loan;
    uint64_t kv_tags_va;                                        /* uint64_t[KV_LOAN_SLOTS] for this layer */
    uint64_t kv_va[HIX2_DS41_FITQ2_KV_LOAN_CONTEXTS];           /* this layer's first page, 0 when not lent */
    uint64_t kv_generation[HIX2_DS41_FITQ2_KV_LOAN_CONTEXTS];   /* changes each time a context is lent */
    uint8_t kv_pages[HIX2_DS41_FITQ2_KV_LOAN_CONTEXTS];         /* per-context pages of this layer */
    uint32_t pad0;
};

struct Hix2Ds41ZeroArgs {
    uint64_t dst_va;
    uint64_t vectors; /* 16-byte units */
};

struct Hix2Ds41EmbedArgs {
    uint64_t ids_va;       /* uint32_t[m_tokens] */
    uint64_t embed_va;     /* uint16_t[vocab, hidden] (f16 or bf16) */
    uint64_t out_va;       /* uint16_t/float[m_tokens, stream_count, hidden] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t stream_count; /* 1 or 4 (broadcasts token embedding to all streams) */
    uint32_t embed_is_bf16;
    uint32_t out_is_f32;
    uint32_t pad0;
};

struct Hix2Ds41RmsNormArgs {
    uint64_t x_va;
    uint64_t w_va;         /* uint16_t[hidden] (f16 or bf16) */
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t in_stride;    /* 0 => hidden */
    uint32_t out_stride;   /* 0 => hidden */
    uint32_t w_is_bf16;
    uint32_t in_is_f32;
    uint32_t out_is_f32;
    float eps;
};

struct Hix2Ds41MhcGatesArgs {
    uint64_t res_va;       /* f16 or f32[m_tokens, 4, hidden] */
    uint64_t fn_va;        /* float[24, 4 * hidden] */
    uint64_t base_va;      /* float[24] */
    uint64_t scale_va;     /* float[3] */
    uint64_t out_gates_va; /* float[m_tokens, 24]: [pre(4), post(4), comb(16)] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t sinkhorn_iters;
    uint32_t res_is_f32;
    float hc_eps;
    float rms_eps;
};

struct Hix2Ds41MhcPreMixArgs {
    uint64_t res_va;        /* f16 or f32[m_tokens, 4, hidden] */
    uint64_t prev_gates_va; /* float[m_tokens, 24] or 0 (uses stream 0) */
    uint64_t out_va;        /* f16 or f32[m_tokens, hidden] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t has_prev;
    uint32_t io_flags;      /* bit0: res_is_f32, bit1: out_is_f32 */
};

struct Hix2Ds41MhcCombineArgs {
    uint64_t res_va;   /* f16 or f32[m_tokens, 4, hidden] updated in-place */
    uint64_t delta_va; /* uint16_t[m_tokens, hidden] (f16) */
    uint64_t gates_va; /* float[m_tokens, 24] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t res_is_f32;
    uint32_t pad0;
};

struct Hix2Ds41MhcCollapseArgs {
    uint64_t res_va;        /* f16 or f32[m_tokens, 4, hidden] */
    uint64_t prev_gates_va; /* float[m_tokens, 24] or 0 */
    uint64_t norm_w_va;     /* uint16_t[hidden] (f16 or bf16) or 0 */
    uint64_t out_va;        /* uint16_t[m_tokens, hidden] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t has_prev;
    uint32_t w_is_bf16;
    float rms_eps;
    uint32_t res_is_f32;
};

struct Hix2Ds41MhcCombineCollapseArgs {
    uint64_t res_va;    /* f32[m_tokens, 4, hidden] updated in-place */
    uint64_t delta_va;  /* uint16_t[m_tokens, hidden] (f16) */
    uint64_t gates_va;  /* float[m_tokens, 24] */
    uint64_t norm_w_va; /* uint16_t[hidden] (f16 or bf16) */
    uint64_t out_va;    /* uint16_t[m_tokens, hidden] (f16) */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t w_is_bf16;
    uint32_t res_is_f32;
    float rms_eps;
    uint32_t pad0;
};

struct Hix2Ds41RopeArgs {
    uint64_t x_va;         /* uint16_t[m_tokens, n_heads, head_dim] in-place */
    uint32_t m_tokens;
    uint32_t n_heads;
    uint32_t head_dim;     /* e.g. 512 or 128; rotates last rope_dim elements */
    uint32_t rope_dim;     /* 64 */
    uint32_t start_pos;
    uint32_t pos_stride;   /* 1 for sequential prefill, 0 for single pos */
    uint32_t inverse;      /* 0 = forward, 1 = inverse */
    uint32_t compressed;   /* 0 = raw theta, 1 = YARN compressed */
    uint32_t orig_max_pos; /* 65536 when compressed */
    float theta;           /* 10000 or 160000 */
    float factor;          /* 16.0 */
    float beta_fast;       /* 32.0 */
    float beta_slow;       /* 1.0 */
    uint32_t pad0;
};

struct Hix2Ds41KvWindowStoreArgs {
    uint64_t kv_va;        /* uint16_t[m_tokens, hidden] */
    uint64_t window_va;    /* uint16_t[window_cap, hidden] */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t hidden;       /* 512 */
    uint32_t window_cap;   /* 128 */
};

struct Hix2Ds41CompressPoolArgs {
    uint64_t kv_pairs_va;   /* uint16_t[n_pairs, 2, hidden] */
    uint64_t gate_pairs_va; /* uint16_t[n_pairs, 2, hidden] */
    uint64_t out_va;        /* uint16_t[n_pairs, hidden] */
    uint32_t n_pairs;
    uint32_t hidden;        /* 512 */
};

struct Hix2Ds41IndexerScoreArgs {
    uint64_t q_idx_va;     /* uint16_t[m_tokens, n_heads, head_dim] */
    uint64_t weights_va;   /* uint16_t[m_tokens, n_heads] (f16) */
    uint64_t k_idx_va;     /* uint16_t[kv_len, head_dim] */
    uint64_t cand_mask_va; /* uint8_t[m_tokens, kv_len] or 0 */
    uint64_t out_scores_va;/* float[m_tokens, max_kv_stride] */
    uint32_t m_tokens;
    uint32_t kv_len;       /* causal rows visible to query t (if per_tok==0: kv_len) */
    uint32_t max_kv_stride;
    uint32_t n_heads;      /* 32 */
    uint32_t head_dim;     /* 128 */
    uint32_t use_cand_mask;
    uint32_t start_pos;    /* query global pos for causal masking when ratio > 0 */
    uint32_t ratio;        /* compress_ratio (0 => fixed kv_len) */
    float weight_scale;    /* 1 / sqrt(head_dim * n_heads) = 1/64 */
    uint32_t pad0;
};

struct Hix2Ds41IndexerTopkArgs {
    uint64_t scores_va;      /* float[m_tokens, score_stride] */
    uint64_t out_indices_va; /* int32_t[m_tokens, topk] */
    uint64_t out_cand_va;    /* uint8_t[m_tokens, score_stride] or 0 (written if candidate_blocks > 0) */
    uint32_t m_tokens;
    uint32_t score_stride;
    uint32_t start_pos;
    uint32_t ratio;
    uint32_t fixed_kv_len;   /* used if ratio == 0 */
    uint32_t topk;           /* 512 */
    uint32_t candidate_blocks; /* 2048 if candidate layer, else 0 */
    uint32_t block_size;     /* 8 */
};

struct Hix2Ds41SparseMlaArgs {
    uint64_t q_va;          /* uint16_t[m_tokens, n_heads, head_dim] */
    uint64_t window_va;     /* uint16_t[window_cap, head_dim] (decode) or [m_tokens?, ...] */
    uint64_t recent_kv_va;  /* uint16_t[prefill_kv_len, head_dim] when prefill_kv_len > 0 */
    uint64_t main_kv_va;    /* uint16_t[main_kv_stride, head_dim] or 0 */
    uint64_t selected_va;   /* int32_t[m_tokens, selected_stride] or 0 */
    uint64_t sink_va;       /* float[n_heads] */
    uint64_t out_va;        /* uint16_t[m_tokens, n_heads, head_dim] */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t n_heads;       /* 64 */
    uint32_t head_dim;      /* 512 */
    uint32_t window_cap;    /* 128 */
    uint32_t ratio;         /* compress_ratio (0 => SWA only) */
    uint32_t selected_k;    /* <= index_topk (512) */
    uint32_t selected_stride;
    uint32_t prefill_kv_len;/* 0 => use window_va ring; >0 => recent window in ring + recent_kv_va */
    float scale;            /* 1 / sqrt(head_dim) */
};

struct Hix2Ds41RouterArgs {
    uint64_t x_va;          /* uint16_t[m_tokens, hidden] */
    uint64_t gate_w_va;     /* uint16_t[n_experts, hidden] (f16 or bf16) */
    uint64_t gate_bias_va;  /* float[n_experts] or 0 */
    uint64_t out_eids_va;   /* int32_t[m_tokens, top_k] */
    uint64_t out_weights_va;/* float[m_tokens, top_k] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t n_experts;     /* 384 */
    uint32_t top_k;         /* 6 */
    uint32_t w_is_bf16;
    uint32_t scoring_sqrtsoftplus;
    uint32_t norm_topk_prob;
    float routed_scaling_factor;
};

struct Hix2Ds41ClampedSwigluArgs {
    uint64_t gate_va;    /* uint16_t[n_rows, in_stride] */
    uint64_t up_va;      /* uint16_t[n_rows, in_stride] */
    uint64_t out_va;     /* uint16_t[n_rows, out_stride] */
    uint32_t n_rows;
    uint32_t inter_dim;  /* 2304 */
    uint32_t in_stride;  /* 0 => inter_dim */
    uint32_t out_stride; /* 0 => inter_dim */
    float limit;         /* 10.0 */
    uint32_t pad0;
};

struct Hix2Ds41MoeAccumArgs {
    uint64_t routed_va;  /* uint16_t[m_tokens * top_k, hidden] */
    uint64_t shared_va;  /* uint16_t[m_tokens, hidden] or 0 */
    uint64_t weights_va; /* float[m_tokens, top_k] */
    uint64_t out_va;     /* uint16_t[m_tokens, hidden] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t top_k;      /* 6 */
    uint32_t has_shared;
};

struct Hix2Ds41MoeAccumP2pArgs {
    uint64_t routed_va;    /* uint16_t[m_tokens * top_k, hidden] */
    uint64_t shared_va;    /* uint16_t[m_tokens, hidden] or 0 */
    uint64_t weights_va;   /* float[m_tokens, top_k] */
    uint64_t p2p_state_va; /* Hix2P2pState* */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t has_shared;
    uint32_t topo_pad;     /* [7:4]=group_size */
    uint32_t pad0;
    uint64_t pad1;
};

struct Hix2Ds41Int8QuantizeArgs {
    uint64_t src_f16_va; /* uint16_t[n_rows, dim] */
    uint64_t dst_i8_va;  /* int8_t[n_rows, dim] */
    uint64_t dst_sc_va;  /* uint16_t[n_rows, dim / gs] or float */
    uint32_t n_rows;
    uint32_t dim;
    uint32_t group_size; /* e.g. 512 or 32 */
    uint32_t pad0;
};

struct Hix2Ds41CopyRowsArgs {
    uint64_t src_va; /* uint16_t */
    uint64_t dst_va; /* uint16_t */
    uint32_t n_elems;
    uint32_t pad0;
};

struct Hix2Ds41ArgmaxArgs {
    uint64_t logits_va; /* float[m_tokens, vocab] */
    uint64_t out_ids_va;/* uint32_t[m_tokens] */
    uint32_t m_tokens;
    uint32_t vocab;
};

struct Hix2Ds41ArgmaxPairArgs {
    uint64_t logits_va;   /* float[m_tokens, vocab] */
    uint64_t out_vals_va; /* float[m_tokens] */
    uint64_t out_ids_va;  /* uint32_t[m_tokens] */
    uint32_t m_tokens;
    uint32_t vocab;
};

struct Hix2Ds41MoeBucketArgs {
    uint64_t eids_va;         /* int32_t[pairs] */
    uint64_t active_eids_va;  /* uint32_t[n_experts] */
    uint64_t active_offs_va;  /* uint32_t[n_experts * 2] (start, len) */
    uint64_t sorted_pairs_va; /* uint32_t[pairs] */
    uint32_t pairs;
    uint32_t n_experts;
};

struct Hix2Ds41StridedCopy2dArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t m_tokens;
    uint32_t width;
    uint32_t src_stride;
    uint32_t dst_stride;
};

struct Hix2Ds41MhcGatesSplitArgs {
    uint64_t res_va;       /* f16 or f32[m_tokens, 4, hidden] */
    uint64_t fn_va;        /* float[24, 4 * hidden] */
    uint64_t base_va;      /* float[24] */
    uint64_t scale_va;     /* float[3] */
    uint64_t part_va;      /* float[m_tokens, n_chunks, 25] */
    uint64_t out_gates_va; /* float[m_tokens, 24] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t n_chunks;
    uint32_t sinkhorn_iters;
    float hc_eps;
    float rms_eps;
    uint32_t res_is_f32;
    uint32_t pad0;
};

struct Hix2Ds41MhcGatesPreMixArgs {
    uint64_t res_va;        /* f16 or f32[m_tokens, 4, hidden] */
    uint64_t fn_va;         /* float[24, 4 * hidden] */
    uint64_t base_va;       /* float[24] */
    uint64_t scale_va;      /* float[3] */
    uint64_t part_va;       /* float[m_tokens, n_chunks, 25] */
    uint64_t out_gates_va;  /* float[m_tokens, 24] */
    uint64_t prev_gates_va; /* float[m_tokens, 24] or 0 (uses stream 0) */
    uint64_t out_va;        /* f16 or f32[m_tokens, hidden] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t n_chunks;
    uint32_t sinkhorn_iters;
    float hc_eps;
    float rms_eps;
    uint32_t has_prev;
    uint32_t io_flags;      /* bit0: res_is_f32, bit1: out_is_f32 */
};

struct Hix2Ds41RouterSplitArgs {
    uint64_t x_va;         /* uint16_t[m_tokens, hidden] (f16) */
    uint64_t gate_w_va;    /* uint16_t[n_experts, hidden] (f16 or bf16) */
    uint64_t gate_bias_va; /* float[n_experts] or 0 */
    uint64_t scores_va;    /* float[m_tokens, n_experts] */
    uint64_t choices_va;   /* float[m_tokens, n_experts] */
    uint64_t out_eids_va;  /* int32_t[m_tokens, top_k] */
    uint64_t out_weights_va;/* float[m_tokens, top_k] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t w_is_bf16;
    uint32_t scoring_sqrtsoftplus;
    uint32_t norm_topk_prob;
    float routed_scaling_factor;
};

/* DeepSeek-V4.1 Engram & DSpark/MTP ABI */
struct Hix2Ds41EngramDequantArgs {
    uint64_t raw_q_va;      /* uint8_t[n_rows, head_dim] F8_E4M3 */
    uint64_t raw_sc_va;     /* uint8_t[n_rows, head_dim / 32] F8_E8M0 */
    uint64_t out_f16_va;    /* uint16_t[n_rows, head_dim] f16 */
    uint64_t token_mask_va; /* uint8_t[m_tokens] or 0 */
    uint32_t m_tokens;
    uint32_t n_hash_cols;   /* e.g. 24 */
    uint32_t head_dim;      /* 256 */
    uint32_t pad0;
};

struct Hix2Ds41EngramGateArgs {
    uint64_t res_va;        /* f16 or f32[m_tokens, hc_mult, hidden] in-place */
    uint64_t kv_va;         /* uint16_t[m_tokens, (hc_mult + 1) * hidden] f16 */
    uint64_t qk_weight_va;  /* float[hc_mult, hidden] (q_weight * k_weight) */
    uint64_t token_mask_va; /* uint8_t[m_tokens] or 0 */
    uint32_t m_tokens;
    uint32_t hidden;        /* 5120 */
    uint32_t hc_mult;       /* 4 */
    uint32_t res_is_f32;
    float rms_eps;          /* 1e-20 */
    float clamp_value;      /* 1e-6 */
    float inv_sqrt_dim;     /* 1 / sqrt(hidden) */
    uint32_t pad1;
};

struct Hix2Ds41DsparkTapsArgs {
    uint64_t res_va;   /* f16 or f32[m_tokens, hc_mult, hidden] */
    uint64_t out_va;   /* f16 or f32[m_tokens, n_taps * hidden] */
    uint32_t m_tokens;
    uint32_t hidden;   /* 5120 */
    uint32_t hc_mult;  /* 4 */
    uint32_t n_taps;   /* 3 */
    uint32_t tap_idx;  /* 0 .. n_taps - 1 */
    uint32_t io_flags; /* bit0: res_is_f32, bit1: out_is_f32 */
};

struct Hix2Ds41SafeScaleF32ToF16Args {
    uint64_t src_va;      /* float[m_tokens, row_elems] */
    uint64_t dst_va;      /* uint16_t[m_tokens, row_elems] f16 */
    uint32_t m_tokens;
    uint32_t row_elems;
    float max_abs_target; /* e.g. 16384.0f */
    uint32_t pad0;
};

struct Hix2Ds41DsparkKvCommitArgs {
    uint64_t kv_va;      /* uint16_t[m_tokens, head_dim] f16 */
    uint64_t window_va;  /* uint16_t[window_cap, head_dim] f16 */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t head_dim;   /* 512 */
    uint32_t window_cap; /* 128 */
};

struct Hix2Ds41DsparkSparseAttnArgs {
    uint64_t q_va;        /* uint16_t[block_size, n_heads, head_dim] f16 */
    uint64_t window_va;   /* uint16_t[window_cap, head_dim] f16 */
    uint64_t draft_kv_va; /* uint16_t[block_size, head_dim] f16 */
    uint64_t sink_va;     /* float[n_heads] */
    uint64_t out_va;      /* uint16_t[block_size, n_heads, head_dim] f16 */
    uint32_t block_size;  /* 5 */
    uint32_t start_pos;   /* > 0 */
    uint32_t n_heads;     /* 64 */
    uint32_t head_dim;    /* 512 */
    uint32_t window_cap;  /* 128 */
    float scale;          /* 1 / sqrt(head_dim) */
};

struct Hix2Ds41DsparkMarkovArgs {
    uint64_t markov_embed_va; /* uint16_t[vocab, rank] bf16/f16 */
    uint64_t markov_head_va;  /* uint16_t[vocab, rank] bf16/f16 */
    uint64_t logits_va;       /* float[vocab] updated in-place (+= bias) */
    uint64_t out_embed_va;    /* float[rank] or f16[rank] for confidence head */
    uint32_t token_id;
    uint32_t vocab;
    uint32_t rank;            /* 256 */
    uint32_t w_is_bf16;
    uint32_t out_embed_f16;
    uint32_t pad0;
};

struct Hix2Ds41DsparkMarkovStepArgs {
    uint64_t markov_embed_va; /* uint16_t[vocab, rank] bf16/f16 */
    uint64_t markov_head_va;  /* uint16_t[vocab, rank] bf16/f16 */
    uint64_t logits_va;       /* float[vocab] updated in-place (+= bias) */
    uint64_t out_embed_va;    /* float[rank] or f16[rank] for confidence head */
    uint64_t tok_ids_va;      /* uint32_t[...] indirect token ids */
    uint32_t tok_idx;         /* index into tok_ids_va */
    uint32_t vocab;
    uint32_t rank;            /* 256 */
    uint32_t w_is_bf16;
    uint32_t out_embed_f16;
    uint32_t pad0;
};

struct Hix2Ds41Mxfp8WoAArgs {
    uint64_t a_va;            /* uint16_t[m_tokens, o_groups * group_k] f16 */
    uint64_t b_q_va;          /* uint8_t[o_groups, ...] E4M3 */
    uint64_t b_scale_va;      /* uint8_t/uint16_t[o_groups, ...] */
    uint64_t c_va;            /* uint16_t[m_tokens, o_groups * group_n] f16 */
    uint32_t m_tokens;
    uint32_t o_groups;
    uint32_t group_n;
    uint32_t group_k;
    uint32_t q_stride;
    uint32_t sc_stride;
    uint32_t scale_mode;
    uint32_t layout_flags;
};

struct Hix2Ds41DsparkConfidenceArgs {
    uint64_t hidden_va;       /* uint16_t[block_size, hidden] f16 */
    uint64_t markov_embed_va; /* uint16_t[block_size, rank] f16 */
    uint64_t proj_w_va;       /* float[hidden + rank] or uint16_t[hidden + rank] */
    uint64_t out_conf_va;     /* float[block_size] */
    uint32_t block_size;      /* 5 */
    uint32_t hidden;          /* 5120 */
    uint32_t rank;            /* 256 */
    uint32_t w_dtype;         /* 0=f16, 1=bf16, 2=f32 */
};

struct Hix2Ds41MxfpMoeSortArgs {
    uint64_t eids_va;                 /* int32_t[size_m * top_k] */
    uint64_t sorted_token_ids_va;     /* int32_t[max_padded] */
    uint64_t expert_ids_va;           /* int32_t[max_blocks] */
    uint64_t num_tokens_post_padded_va; /* int32_t[1] */
    uint32_t size_m;
    uint32_t top_k;
    uint32_t n_experts;               /* <= 512 */
    uint32_t block_m;                 /* 4 (GEMV) or 32 (GEMM) */
    uint32_t identity_routes;         /* 1 => route slot is identity token row (w2 with top_k=1) */
    uint32_t pad0;
};

struct Hix2Ds41RemapI32Args {
    uint64_t map_va;                  /* int32_t[map_len] */
    uint64_t vals_va;                 /* int32_t[n_elems] in-place */
    uint32_t n_elems;
    uint32_t map_len;
};

struct Hix2Ds41SparseMlaMqaArgs {
    uint64_t q_va;           /* uint16_t[m_tokens, n_heads, 512] */
    uint64_t window_va;      /* uint16_t[window_cap, 512] */
    uint64_t recent_kv_va;   /* uint16_t[prefill_kv_len, 512] */
    uint64_t main_kv_va;     /* uint16_t[main_kv_stride, 512] or 0 */
    uint64_t selected_va;    /* int32_t[m_tokens, selected_stride] or 0 */
    uint64_t sink_va;        /* float[n_heads] */
    uint64_t out_va;         /* uint16_t[m_tokens, n_heads, 512] */
    uint64_t partial_o_va;   /* float[m_tokens, split_k, n_heads, 512] when split_k > 1 */
    uint64_t partial_lse_va; /* float2(high, denom)[m_tokens, split_k, n_heads] when split_k > 1 */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t n_heads;        /* <= 64 */
    uint32_t head_dim;       /* 512 */
    uint32_t window_cap;
    uint32_t ratio;
    uint32_t selected_k;
    uint32_t selected_stride;
    uint32_t prefill_kv_len;
    uint32_t split_k;        /* 1 = direct out_va; >1 = write partial_o + partial_lse */
    float scale;
    uint32_t pad0;
};

struct Hix2Ds41RmsNormFwhtArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_f16_va;     /* optional fp16 normalized output (0 => skip) */
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t prev_gates_va;  /* when in_is_f32 == 2: mHC pre_mix gates [m, 24] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t in_stride;      /* 0 => hidden (or 4*hidden when in_is_f32 == 2) */
    uint32_t w_is_bf16;
    uint32_t in_is_f32;      /* 0: f16, 1: f32, 2: f32[m,4,hidden] mHC pre_mix + rmsnorm + fwht */
    uint32_t rot_in;
    uint32_t col_off;
    uint32_t seed;
    float eps;
    uint32_t has_prev;
};

struct Hix2Ds41MoeAccumMhcArgs {
    uint64_t routed_va;      /* uint16_t[m_tokens, top_k, hidden] */
    uint64_t shared_va;      /* uint16_t[m_tokens, hidden] or 0 */
    uint64_t weights_va;     /* float[m_tokens, top_k] */
    uint64_t res_va;         /* float[m_tokens, 4, hidden] */
    uint64_t gates_va;       /* float[m_tokens, 24] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t has_shared;
    uint32_t res_is_f32;
    uint32_t pad0;
};

struct Hix2V6QkvP8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t wq_desc_va;
    uint64_t wkv_desc_va;
    uint64_t widx_desc_va;
    uint64_t out_q_va;
    uint64_t out_kv_va;
    uint64_t out_idx_va;
    uint32_t r_q;
    uint32_t r_kv;
    uint32_t r_idx;
    uint32_t pad0;
};

struct Hix2V6MoeM1W13Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t w1_desc_va;
    uint64_t w3_desc_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    float limit;
};

struct Hix2Ds41Bf16GemvArgs {
    uint64_t x_va;         /* uint16_t[m_tokens, k_cols] (f16) */
    uint64_t w_va;         /* uint16_t[n_rows, k_cols] (bf16 or f16) */
    uint64_t out_va;       /* float[m_tokens, n_rows] or f16[m_tokens, n_rows] */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t w_is_bf16;
    uint32_t out_f32;
    uint32_t pad0;
};

struct Hix2Ds41EpFilterArgs {
    uint64_t in_eids_va;     /* int32_t[pairs] */
    uint64_t in_weights_va;  /* float[pairs] */
    uint64_t out_eids_va;    /* int32_t[pairs] (local eid or 0xFFFFFFFF) */
    uint64_t out_weights_va; /* float[pairs] (weight or 0.0f) */
    uint32_t pairs;
    uint32_t n_experts;
    uint32_t ep_rank;
    uint32_t ep_world;
};

struct Hix2Ds41ClampedSwigluFwhtArgs {
    uint64_t gate_va;      /* uint16_t[n_rows, in_stride] f16 */
    uint64_t up_va;        /* uint16_t[n_rows, in_stride] f16 */
    uint64_t out_i8_va;    /* int8_t[n_rows, inter_dim] */
    uint64_t out_sc_va;    /* float[n_rows] */
    uint32_t n_rows;
    uint32_t inter_dim;
    uint32_t in_stride;    /* 0 => inter_dim */
    uint32_t rot_in;       /* <= 128 */
    uint32_t col_off;
    uint32_t seed;
    float limit;
    uint32_t pad0;
};

struct Hix2Ds41FwhtQuantStridedArgs {
    uint64_t x_va;         /* uint16_t[n_rows, src_stride] f16 */
    uint64_t out_i8_va;    /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va;    /* float[n_rows] */
    uint32_t n_rows;
    uint32_t k_cols;       /* multiple of 128 */
    uint32_t src_stride;   /* 0 => k_cols */
    uint32_t rot_in;       /* 0/1 => unrotated, 128 => FWHT-128 */
    uint32_t col_off;
    uint32_t seed;
};

/* Optional flag bits passed via Hix2Ds41SparseMlaMqaArgs::pad0 */
#define HIX2_DS41_MLA_FLAG_MAIN_KV_I8 1u

struct Hix2Ds41IndexerQuantI8Args {
    uint64_t src_f16_va; /* uint16_t[n_rows, head_dim] f16 */
    uint64_t dst_i8_va;  /* int8_t[n_rows, head_dim] */
    uint64_t dst_sc_va;  /* float[n_rows] (per-row / per-(m,head) absmax / 127) */
    uint32_t n_rows;     /* kv_len for K_idx, m_tokens * n_heads for Q_idx */
    uint32_t head_dim;   /* 128 (supports any multiple of 4) */
    uint32_t src_stride; /* 0 => head_dim */
    uint32_t pad0;
};

struct Hix2Ds41IndexerScoreI8Args {
    uint64_t q_i8_va;       /* int8_t[m_tokens, n_heads, head_dim] */
    uint64_t q_sc_va;       /* float[m_tokens, n_heads] */
    uint64_t weights_va;    /* uint16_t[m_tokens, n_heads] (f16) */
    uint64_t k_i8_va;       /* int8_t[kv_len, head_dim] */
    uint64_t k_sc_va;       /* float[kv_len] */
    uint64_t cand_mask_va;  /* uint8_t[m_tokens, max_kv_stride] or 0 */
    uint64_t out_scores_va; /* float[m_tokens, max_kv_stride] */
    uint32_t m_tokens;
    uint32_t kv_len;
    uint32_t max_kv_stride;
    uint32_t n_heads;       /* 32 */
    uint32_t head_dim;      /* 128 */
    uint32_t use_cand_mask;
    uint32_t start_pos;
    uint32_t ratio;
    float weight_scale;     /* 1 / sqrt(head_dim * n_heads) = 1/64 */
    uint32_t pad0;
};

struct Hix2Ds41IndexerScoreI8CompactArgs {
    uint64_t q_i8_va;        /* int8_t[m_tokens, n_heads, head_dim] */
    uint64_t q_sc_va;        /* float[m_tokens, n_heads] */
    uint64_t weights_va;     /* uint16_t[m_tokens, n_heads] (f16) */
    uint64_t k_i8_va;        /* int8_t[kv_len, head_dim] */
    uint64_t k_sc_va;        /* float[kv_len] */
    uint64_t in_cand_idx_va; /* int32_t[m_tokens, in_cand_stride] */
    uint64_t in_cand_cnt_va; /* uint32_t[m_tokens] or 0 */
    uint64_t out_scores_va;  /* float[m_tokens, in_cand_stride] (packed for cand_mode=2) */
    uint32_t m_tokens;
    uint32_t kv_len;
    uint32_t in_cand_stride;
    uint32_t n_heads;        /* 32 */
    uint32_t head_dim;       /* 128 */
    uint32_t start_pos;
    uint32_t ratio;
    float weight_scale;      /* 1 / sqrt(head_dim * n_heads) = 1/64 */
};

struct Hix2Ds41IndexerTopkRadixArgs {
    uint64_t scores_va;       /* float[m_tokens, score_stride] */
    uint64_t out_indices_va;  /* int32_t[m_tokens, topk] (sorted ascending) */
    uint64_t out_cand_va;     /* uint8_t[m_tokens, score_stride] or 0 (mask if candidate_blocks > 0) */
    uint64_t in_cand_idx_va;  /* int32_t[m_tokens, in_cand_stride] or 0 (compact candidate index list) */
    uint64_t in_cand_cnt_va;  /* uint32_t[m_tokens] or 0 (uses in_cand_len) */
    uint64_t out_cand_idx_va; /* int32_t[m_tokens, out_cand_stride] or 0 (compact output list) */
    uint64_t out_cand_cnt_va; /* uint32_t[m_tokens] or 0 */
    uint32_t m_tokens;
    uint32_t score_stride;
    uint32_t start_pos;
    uint32_t ratio;
    uint32_t fixed_kv_len;    /* used if ratio == 0 */
    uint32_t topk;            /* 512 or 2048 (<= 4096 uses LDS warp-bitonic sort) */
    uint32_t candidate_blocks;/* e.g. 2048 if candidate source layer, else 0 */
    uint32_t block_size;      /* e.g. 8 */
    uint32_t in_cand_stride;  /* row stride of in_cand_idx_va */
    uint32_t in_cand_len;     /* fallback count when in_cand_cnt_va == 0 */
    uint32_t out_cand_stride; /* capacity per token of out_cand_idx_va */
    uint32_t cand_mode;       /* 0=dense scores[0..count-1], 1=gather scores[cand_idx[j]], 2=packed scores[j] */
};

struct Hix2Ds41KvQuantI8G32Args {
    uint64_t src_f16_va; /* uint16_t[n_rows, head_dim] f16 */
    uint64_t dst_i8_va;  /* uint8_t[n_rows, head_dim + 4 * (head_dim / 32)] (576 B/row @ d=512) */
    uint32_t n_rows;
    uint32_t head_dim;   /* 512 (multiple of 32, <= 512) */
    uint32_t src_stride; /* 0 => head_dim */
    uint32_t pad0;
};

struct Hix2Ds41KvQuantRkvArgs {
    uint64_t src_f16_va;   /* uint16_t[n_rows, head_dim] f16 */
    uint64_t dst_rkv_va;   /* uint8_t[n_rows, row_bytes] */
    uint64_t sink_f16_va;  /* uint16_t[4, head_dim] f16 or 0 (S4 exact FP16 rows 0..3) */
    uint32_t n_rows;
    uint32_t head_dim;     /* 512 (c_dim + rope_dim, c_dim % 64 == 0) */
    uint32_t rope_dim;     /* 64 (last rope_dim dims stored exact FP16, 16B-aligned) */
    uint32_t src_stride;   /* 0 => head_dim */
    uint32_t row_start;    /* starting logical row index in main_kv (for sink rows < 4) */
    uint32_t kv_mode;      /* HIX2_KV_MODE_HI2_{8B,6B,5B,4B} */
    uint32_t row_bytes;    /* 16B-aligned record bytes (align16(rkv(c_dim)) + rope_dim*2) */
    uint32_t pad0;
};

struct Hix2Ds41SparseMlaRkvArgs {
    uint64_t q_va;           /* uint16_t[m_tokens, n_heads, head_dim] */
    uint64_t window_va;      /* uint16_t[window_cap, head_dim] (exact FP16 window >= 32) */
    uint64_t recent_kv_va;   /* uint16_t[prefill_kv_len, head_dim] */
    uint64_t main_kv_va;     /* uint8_t[n_rows, row_bytes] (HI2-KV c_kv + FP16 k_pe) */
    uint64_t sink_kv_va;     /* uint16_t[sink_rows, head_dim] f16 or 0 (S4 exact FP16 rows) */
    uint64_t selected_va;    /* int32_t[m_tokens, selected_stride] or 0 */
    uint64_t sink_va;        /* float[n_heads] (attention sink logit) */
    uint64_t out_va;         /* uint16_t[m_tokens, n_heads, head_dim] */
    uint64_t partial_o_va;   /* float[m_tokens, split_k, n_heads, head_dim] when split_k > 1 */
    uint64_t partial_lse_va; /* float2(high, denom)[m_tokens, split_k, n_heads] when split_k > 1 */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t n_heads;        /* <= 64 */
    uint32_t head_dim;       /* 512 (c_dim + rope_dim, c_dim % 64 == 0) */
    uint32_t rope_dim;       /* 64 (last rope_dim dims exact FP16) */
    uint32_t window_cap;
    uint32_t ratio;
    uint32_t selected_k;
    uint32_t selected_stride;
    uint32_t prefill_kv_len;
    uint32_t split_k;
    float scale;
    uint32_t kv_mode;        /* HIX2_KV_MODE_HI2_{8B,6B,5B,4B} */
    uint32_t row_bytes;      /* 16B-aligned record bytes */
    uint32_t sink_rows;      /* typically 4 (0 disables S4) */
    uint32_t pad0;
};

struct Hix2Ds41RouterGemmI8Args {
    uint64_t x_i8_va;      /* const int8_t[m_tokens, hidden] */
    uint64_t x_sc_va;      /* const float[m_tokens] or 0 */
    uint64_t gate_i8_va;   /* const int8_t[n_experts, hidden] */
    uint64_t gate_sc_va;   /* const float[n_experts] or 0 */
    uint64_t gate_bias_va; /* const float[n_experts] or 0 */
    uint64_t scores_va;    /* float[m_tokens, n_experts] */
    uint64_t choices_va;   /* float[m_tokens, n_experts] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t n_experts;
    uint32_t scoring_sqrtsoftplus;
    uint32_t pad0;
    uint32_t pad1;
};

struct Hix2Ds41ClampedSwigluFwhtCtaArgs {
    uint64_t gate_va;      /* uint16_t[pairs, in_stride] f16 */
    uint64_t up_va;        /* uint16_t[pairs, in_stride] f16 */
    uint64_t out_i8_va;    /* int8_t[pairs, inter_dim] */
    uint64_t out_sc_va;    /* float[pairs] */
    uint64_t sorted_ids_va;/* int32_t[] active pair IDs or 0 for dense */
    uint64_t cta_info_va;  /* struct Hix2MoeCtaInfo[] or 0 for dense */
    uint64_t num_ctas_va;  /* uint32_t[2] (num_ctas = [0]) or 0 for dense */
    uint32_t n_rows;       /* pairs (or dense n_rows) */
    uint32_t inter_dim;
    uint32_t in_stride;    /* 0 => inter_dim */
    uint32_t rot_in;       /* <= 128 */
    uint32_t col_off;
    uint32_t seed;
    float limit;
    uint32_t pad0;
    uint64_t w2_descs_va;  /* optional Hix2Hi2V6Desc[expert_mod] for variable-inter TPxEP */
    uint32_t expert_mod;   /* descriptor table modulo when w2_descs_va != 0 */
    uint32_t pad1;
};

struct Hix2Ds41RmsNormFwhtRouterArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_f16_va;        /* optional fp16 normalized output (0 => skip) */
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_router_i8_va;  /* optional unrotated int8[m, hidden] for router_gemm_i8 */
    uint64_t out_router_sc_va;  /* optional float[m] scale for out_router_i8_va */
    uint64_t prev_gates_va;     /* when in_is_f32 == 2: mHC pre_mix gates [m, 24] */
    uint32_t m_tokens;
    uint32_t hidden;
    uint32_t in_stride;         /* 0 => hidden (or 4*hidden when in_is_f32 == 2) */
    uint32_t w_is_bf16;
    uint32_t in_is_f32;         /* 0: f16, 1: f32, 2: f32[m,4,hidden] mHC pre_mix */
    uint32_t rot_in;
    uint32_t col_off;
    uint32_t seed;
    float eps;
    uint32_t has_prev;
};

struct Hix2Ds41SparseMlaMqaRingArgs {
    uint64_t q_va;           /* uint16_t[m_tokens, n_heads, 512] */
    uint64_t window_va;      /* uint16_t[window_cap, 512] */
    uint64_t recent_kv_va;   /* uint16_t[prefill_kv_len, 512] */
    uint64_t main_kv_va;     /* VRAM ring base (FP16 or INT8 per-32 rows) */
    uint64_t selected_va;    /* int32_t[m_tokens, selected_stride] or 0 */
    uint64_t sink_va;        /* float[n_heads] */
    uint64_t out_va;         /* uint16_t[m_tokens, n_heads, 512] */
    uint64_t partial_o_va;   /* float[m_tokens, split_k, n_heads, 512] when split_k > 1 */
    uint64_t partial_lse_va; /* float2(high, denom)[m_tokens, split_k, n_heads] when split_k > 1 */
    uint64_t res_va;         /* int32_t[n_rows] host-row -> ring-slot (-1 absent) */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t n_heads;        /* <= 64 */
    uint32_t head_dim;       /* 512 */
    uint32_t window_cap;
    uint32_t ratio;
    uint32_t selected_k;
    uint32_t selected_stride;
    uint32_t prefill_kv_len;
    uint32_t split_k;
    float scale;
    uint32_t n_rows;         /* owner host capacity for bounds check */
    uint32_t n_slots;        /* owner VRAM ring capacity for bounds check */
    uint32_t flags;
};

struct Hix2Ds41IndexerTopkMultiArgs {
    uint64_t scores_va;        /* float[m_tokens, score_stride] */
    uint64_t out_indices_va;   /* int32_t[m_tokens, topk] */
    uint64_t out_cand_va;      /* uint8_t[m_tokens, score_stride] or 0 */
    uint64_t out_cand_rows_va; /* int32_t[m_tokens, cand_row_stride] or 0 */
    uint64_t out_cand_len_va;  /* uint32_t[m_tokens] or 0 */
    uint64_t scratch_va;       /* per-token multi-TG radix workspace */
    uint32_t m_tokens;
    uint32_t score_stride;
    uint32_t start_pos;
    uint32_t ratio;
    uint32_t fixed_kv_len;
    uint32_t topk;             /* 512 */
    uint32_t candidate_blocks; /* 2048 or 0 */
    uint32_t block_size;       /* 8 */
    uint32_t cand_row_stride;  /* e.g. 16384 */
    uint32_t n_tg;             /* 64 */
};

struct Hix2Ds41IndexerScoreI8CrowsArgs {
    uint64_t q_idx_va;         /* uint16_t[m_tokens, n_heads, head_dim] f16 */
    uint64_t weights_va;       /* uint16_t[m_tokens, n_heads] f16 */
    uint64_t k_idx_i8_va;      /* int8_t[cap, head_dim] */
    uint64_t k_idx_sc_va;      /* uint16_t[cap] f16 per-row scale */
    uint64_t cand_rows_va;     /* int32_t[m_tokens, cand_row_stride] or 0 */
    uint64_t cand_len_va;      /* uint32_t[m_tokens] or 0 */
    uint64_t cand_mask_va;     /* uint8_t[m_tokens, kv_len] or 0 */
    uint64_t out_scores_va;    /* float[m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t kv_len;
    uint32_t out_stride;
    uint32_t n_heads;          /* 32 */
    uint32_t head_dim;         /* 128 */
    uint32_t cand_row_stride;
    uint32_t start_pos;
    uint32_t ratio;
    float weight_scale;
    uint32_t use_cand_mask;
};

struct Hix2Ds41SparseMlaMqaI8Args {
    uint64_t q_va;           /* uint16_t[m_tokens, n_heads, 512] */
    uint64_t window_va;      /* uint16_t[window_cap, 512] */
    uint64_t recent_kv_va;   /* uint16_t[prefill_kv_len, 512] */
    uint64_t main_kv_i8_va;  /* int8_t[main_kv_stride, 512] or 0 */
    uint64_t selected_va;    /* int32_t[m_tokens, selected_stride] or 0 */
    uint64_t sink_va;        /* float[n_heads] */
    uint64_t out_va;         /* uint16_t[m_tokens, n_heads, 512] */
    uint64_t partial_o_va;   /* float[m_tokens, split_k, n_heads, 512] when split_k > 1 */
    uint64_t partial_lse_va; /* float2(high, denom)[m_tokens, split_k, n_heads] when split_k > 1 */
    uint32_t m_tokens;
    uint32_t start_pos;
    uint32_t n_heads;        /* <= 64 */
    uint32_t head_dim;       /* 512 */
    uint32_t window_cap;
    uint32_t ratio;
    uint32_t selected_k;
    uint32_t selected_stride;
    uint32_t prefill_kv_len;
    uint32_t split_k;        /* 1 = direct out_va; >1 = write partial_o + partial_lse */
    float scale;
    uint32_t pad0;
    uint64_t main_kv_sc_va;  /* uint16_t[main_kv_stride, 16] f16 per-32 group scales */
};

/* DeepSeek-V4.1 TrellisMX-2.35bpw-FLARE (procedural-NPK + CSF + coupled boundaries + dense INT8 blk64) */
#define HIX2_TRELLIS_RATE_K2  0u
/* Rate 1 (P25) is omitted: DeepSeek-V4.1-Flash-1214-TrellisMX-2.35bpw-FLARE uses pure {k2, k3, k4}. */
#define HIX2_TRELLIS_RATE_K3  2u
#define HIX2_TRELLIS_RATE_K4  3u

#define HIX2_TRELLIS_FLAG_CSF 1u

struct Hix2Ds41TrellisDesc {
    uint64_t trellis_va;     /* uint32_t[n_rt, n_kt, words_per_tile]; 16x16 tiles, n_rt=N/16, n_kt=K/16 */
    uint64_t scale_base_va;  /* k2/k3 (CSF): uint8_t[N] eff row base exp; k4: 0 */
    uint64_t scale_meta_va;  /* k2/k3 (CSF): uint8_t[N] (base_shift[1:0] | has_exc<<7); k4: uint8_t[N, K/32] ue8m0 */
    uint64_t scale_bp_va;    /* k2/k3 (CSF): uint32_t[N, bp_words]; k4: 0 */
    uint64_t exc_row_off_va; /* uint32_t[N + 1] CSR offsets into exc_col/exc_exp, or 0 */
    uint64_t exc_col_va;     /* uint16_t[n_exc] K32 block col, or 0 */
    uint64_t exc_exp_va;     /* uint8_t[n_exc] exact UE8M0 exp, or 0 */
    uint32_t r_total;        /* N output rows (multiple of 16) */
    uint32_t k_cols;         /* K input cols (multiple of 32) */
    uint32_t rate;           /* HIX2_TRELLIS_RATE_* */
    uint32_t bits;           /* 2, 3, or 4 */
    uint32_t words_per_tile; /* 8 * bits (16, 24, 32) */
    uint32_t bp_words;       /* ceil((k_cols / 32) / 32.0) */
    uint32_t flags;          /* HIX2_TRELLIS_FLAG_* */
    uint32_t pad0;
};

struct Hix2Ds41TrellisInputArgs {
    uint64_t x_va;      /* uint16_t[m_tokens, hidden] (f16) */
    uint64_t suh_va;    /* uint16_t[hidden] (f16) gate_up_suh */
    uint64_t out_i8_va; /* int8_t[m_tokens, hidden] */
    uint64_t out_sc_va; /* float[m_tokens] */
    uint32_t m_tokens;
    uint32_t hidden;    /* multiple of 512 (5120) */
};

struct Hix2Ds41TrellisInterArgs {
    uint64_t gate_va;            /* uint16_t[pairs, inter] (f16) */
    uint64_t up_va;              /* uint16_t[pairs, inter] (f16) */
    uint64_t svh_interleaved_va; /* uint16_t[n_experts, 2 * inter] (f16) atom32(gate_svh, up_svh) */
    uint64_t down_suh_va;        /* uint16_t[n_experts, inter] (f16) */
    uint64_t pre_signs_va;       /* uint16_t[n_experts, 2 * inter] or 0 */
    uint64_t post_signs_va;      /* uint16_t[n_experts, inter] or 0 */
    uint64_t router_ids_va;      /* int32_t[pairs] local eid (<0 skips), or 0 */
    uint64_t out_i8_va;          /* int8_t[pairs, inter] */
    uint64_t out_sc_va;          /* float[pairs] */
    uint32_t pairs;
    uint32_t inter;              /* multiple of 128 (2304) */
    uint32_t n_experts;
    float silu_limit;            /* 10.0f */
};

struct Hix2Ds41TrellisOutputArgs {
    uint64_t routed_va;   /* uint16_t[pairs, hidden] (f16) */
    uint64_t shared_va;   /* uint16_t[m_tokens, hidden] (f16) or 0 */
    uint64_t weights_va;  /* float[pairs] */
    uint64_t down_svh_va; /* uint16_t[hidden] (f16) */
    uint64_t out_va;      /* uint16_t[m_tokens, hidden] (f16) */
    uint32_t m_tokens;
    uint32_t hidden;      /* multiple of 512 (5120) */
    uint32_t top_k;
    uint32_t has_shared;
};

struct Hix2Ds41TrellisDecodeArgs {
    uint64_t desc_va;      /* const Hix2Ds41TrellisDesc* */
    uint64_t lut_e2m1_va;  /* const uint32_t[8192] (32 KiB packed 4-bit) */
    uint64_t lut_e4m3_va;  /* const uint8_t[65536] (64 KiB) */
    uint64_t out_i8_va;    /* int8_t[ns, K] */
    uint64_t out_scale_va; /* k2/k3: float[ns] row_scale; k4: uint16_t[ns, K/64] f16 blk_scale */
    uint32_t r0;           /* 16-aligned start row */
    uint32_t ns;           /* 16-aligned row count */
    uint32_t k_cols;
    uint32_t pad0;
};

struct Hix2Ds41TrellisGemvGroupedArgs {
    uint64_t x_i8_va;     /* int8_t[m_src, K] */
    uint64_t x_sc_va;     /* float[m_src] */
    uint64_t descs_va;    /* const Hix2Ds41TrellisDesc[n_experts] */
    uint64_t lut_e2m1_va; /* const uint32_t[8192] */
    uint64_t lut_e4m3_va; /* const uint8_t[65536] */
    uint64_t groups_va;   /* const Hix2MoeUniqueGroup[pairs] */
    uint64_t num_uniq_va; /* const uint32_t[1] */
    uint64_t out_va;      /* uint16_t[pairs_or_m, out_stride] (f16) */
    uint32_t out_stride;
    uint32_t x_is_pid;
    uint32_t use_slc;
    uint32_t pad0;
};

struct Hix2Ds41TrellisMoeGemmArgs {
    uint64_t x_i8_va;       /* int8_t[m_src, K] */
    uint64_t x_sc_va;       /* float[m_src] */
    uint64_t descs_va;      /* const Hix2Ds41TrellisDesc[n_experts] */
    uint64_t lut_e2m1_va;   /* const uint32_t[8192] */
    uint64_t lut_e4m3_va;   /* const uint8_t[65536] */
    uint64_t sorted_ids_va; /* const int32_t[pairs] */
    uint64_t cta_info_va;   /* const Hix2MoeCtaInfo[max_ctas] */
    uint64_t num_ctas_va;   /* const uint32_t[1] */
    uint64_t out_va;        /* uint16_t[pairs, out_stride] (f16) */
    uint32_t x_src_div;     /* tk for w1/w3, 1 for w2 */
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t use_slc;
};

struct Hix2Ds41TrellisMoeBucketArgs {
    uint64_t x_i8_va;         /* int8_t[m_src, K] */
    uint64_t x_sc_va;         /* float[m_src] */
    uint64_t descs_va;        /* const Hix2Ds41TrellisDesc[n_experts] */
    uint64_t lut_e2m1_va;     /* const uint32_t[8192] */
    uint64_t lut_e4m3_va;     /* const uint8_t[65536] */
    uint64_t active_eids_va;  /* const uint32_t[max_active_u] */
    uint64_t active_offs_va;  /* const uint32_t[max_active_u * 2] (start, cnt) */
    uint64_t sorted_pairs_va; /* const uint32_t[pairs] */
    uint64_t out_va;          /* uint16_t[pairs, out_stride] (f16) */
    uint32_t max_active_u;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;       /* tk for w1/w3, 1 for w2 */
    uint32_t x_is_pid;        /* 0 for w1/w3, 1 for w2 */
    uint32_t use_slc;
};

struct Hix2Ds41TrellisMoeChunkedArgs {
    uint64_t x_i8_va;         /* int8_t[m_src, K] */
    uint64_t x_sc_va;         /* float[m_src] */
    uint64_t descs_va;        /* const Hix2Ds41TrellisDesc[n_experts] */
    uint64_t lut_e2m1_va;     /* const uint32_t[8192] */
    uint64_t lut_e4m3_va;     /* const uint8_t[65536] */
    uint64_t active_eids_va;  /* const uint32_t[max_active_u] */
    uint64_t active_offs_va;  /* const uint32_t[max_active_u * 2] (start, cnt) */
    uint64_t sorted_pairs_va; /* const uint32_t[pairs] */
    uint64_t chunks_va;       /* const uint32_t[max_chunks] ((u << 16) | (base_p >> 6)) */
    uint64_t out_va;          /* uint16_t[pairs, out_stride] (f16) */
    uint32_t max_chunks;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;       /* tk for w1/w3, 1 for w2 */
    uint32_t x_is_pid;        /* 0 for w1/w3, 1 for w2 */
    uint32_t use_slc;
};

struct Hix2Ds41QuantI8RowArgs {
    uint64_t x_va;      /* const uint16_t[n_rows, x_stride] (f16) */
    uint64_t out_i8_va; /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va; /* float[n_rows] */
    uint32_t n_rows;
    uint32_t k_cols;    /* multiple of 64 */
    uint32_t x_stride;  /* 0 => k_cols */
    uint32_t pad0;
};

struct Hix2Ds41I8BlkGemvArgs {
    uint64_t x_i8_va;   /* const int8_t[m_tokens, K] */
    uint64_t x_sc_va;   /* const float[m_tokens] */
    uint64_t w_i8_va;   /* const int8_t[N, K] */
    uint64_t blk_sc_va; /* const uint16_t[N, K/64] (f16) */
    uint64_t out_va;    /* uint16_t[m_tokens, out_stride] (f16) */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;    /* multiple of 64 */
    uint32_t out_stride;
    uint32_t use_slc;
    uint32_t pad0;
};
/* Wave 3C dense indexer BM32xBN64 H_TILE=4 & topk coarse block-max/min constants. */
#define HIX2_DS41_IDX_FAST_BM 32u
#define HIX2_DS41_IDX_FAST_BN 64u
#define HIX2_DS41_IDX_FAST_HTILE 4u
#define HIX2_DS41_TOPK_COARSE_BLOCKS 256u

struct Hix2Mxfp8W13SwigluArgs {
    uint64_t a_va;        /* uint16_t[M, K] */
    uint64_t w1_q_va;     /* uint8_t[N, K] N-major */
    uint64_t w1_scale_va; /* u8/u16 [N/32 or N, K/gs] */
    uint64_t w3_q_va;     /* uint8_t[N, K] N-major */
    uint64_t w3_scale_va; /* u8/u16 [N/32 or N, K/gs] */
    uint64_t c_va;        /* uint16_t[M, ldc] */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldc;
    uint32_t group_size;
    uint32_t scale_mode;
    uint32_t layout_flags;
    float limit;
};

/* Issue #307: materialize selected compressed KV rows once per verify step for KV-sharing layers. */
struct Hix2Ds41MatKvArgs {
    uint64_t src_kv_va;   /* FP16 [rows, head_dim] or INT8 per-32 [rows, head_dim + 4*(head_dim/32)] */
    uint64_t selected_va; /* int32_t[m_tokens, selected_stride] */
    uint64_t out_kv_va;   /* FP16 [m, k, head_dim] (_f16) or packed INT8 per-32 [m, k, rec_bytes] (_i8) */
    uint64_t res_va;      /* optional int32_t[n_src_rows] VRAM ring map (0 => flat) */
    uint32_t m_tokens;
    uint32_t selected_k;
    uint32_t selected_stride;
    uint32_t head_dim;
    uint32_t n_src_rows;
    uint32_t n_slots;
    uint32_t pad0;
    uint32_t pad1;
};

/* Issue #308: deterministic TP4 position-sharded top-K (score, id) pair merge. */
struct Hix2Ds41IdxTopkMergeArgs {
    uint64_t in_scores_va; /* float[world, k_local] */
    uint64_t in_ids_va;    /* int32_t[world, k_local] (<0 => invalid sentinel) */
    uint64_t out_ids_va;   /* int32_t[topk_out] */
    uint32_t world;
    uint32_t k_local;
    uint32_t topk_out;
    uint32_t pad0;
};

#ifdef __cplusplus
}
#endif

#if !defined(__METAL_VERSION__) && defined(__cplusplus)
static_assert(sizeof(struct Hix2Ds41Fitq2DecodePage) == 16, "Hix2Ds41Fitq2DecodePage size");
static_assert(sizeof(struct Hix2Ds41Fitq2PartitionArgs) == 40, "Hix2Ds41Fitq2PartitionArgs size");
static_assert(sizeof(struct Hix2Ds41Fitq2DecodeStageArgs) == 80, "Hix2Ds41Fitq2DecodeStageArgs size");
static_assert(sizeof(struct Hix2Ds41Fitq2DecodeLoanArgs) == 208, "Hix2Ds41Fitq2DecodeLoanArgs size");
static_assert(sizeof(struct Hix2Ds41Fitq2KvLoanArgs) == 288, "Hix2Ds41Fitq2KvLoanArgs size");
static_assert(sizeof(struct Hix2Ds41ZeroArgs) == 16, "Hix2Ds41ZeroArgs size");
static_assert(1 + 16 + HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS + HIX2_DS41_FITQ2_KV_LOAN_SLOTS <= HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX, "KV loan admissions must not reach the profile word");
static_assert(sizeof(struct Hix2Ds41TrellisDesc) == 88, "Hix2Ds41TrellisDesc size");
static_assert(sizeof(struct Hix2Ds41TrellisInputArgs) == 40, "Hix2Ds41TrellisInputArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisInterArgs) == 88, "Hix2Ds41TrellisInterArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisOutputArgs) == 56, "Hix2Ds41TrellisOutputArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisDecodeArgs) == 56, "Hix2Ds41TrellisDecodeArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisGemvGroupedArgs) == 80, "Hix2Ds41TrellisGemvGroupedArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisMoeGemmArgs) == 88, "Hix2Ds41TrellisMoeGemmArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisMoeBucketArgs) == 96, "Hix2Ds41TrellisMoeBucketArgs size");
static_assert(sizeof(struct Hix2Ds41TrellisMoeChunkedArgs) == 104, "Hix2Ds41TrellisMoeChunkedArgs size");
static_assert(sizeof(struct Hix2Ds41QuantI8RowArgs) == 40, "Hix2Ds41QuantI8RowArgs size");
static_assert(sizeof(struct Hix2Ds41I8BlkGemvArgs) == 64, "Hix2Ds41I8BlkGemvArgs size");
static_assert(sizeof(struct Hix2Ds41EmbedArgs) == 48, "Hix2Ds41EmbedArgs size");
static_assert(sizeof(struct Hix2Ds41RmsNormArgs) == 56, "Hix2Ds41RmsNormArgs size");
static_assert(sizeof(struct Hix2Ds41MhcGatesArgs) == 64, "Hix2Ds41MhcGatesArgs size");
static_assert(sizeof(struct Hix2Ds41MhcPreMixArgs) == 40, "Hix2Ds41MhcPreMixArgs size");
static_assert(sizeof(struct Hix2Ds41MhcCombineArgs) == 40, "Hix2Ds41MhcCombineArgs size");
static_assert(sizeof(struct Hix2Ds41MhcCollapseArgs) == 56, "Hix2Ds41MhcCollapseArgs size");
static_assert(sizeof(struct Hix2Ds41MhcCombineCollapseArgs) == 64, "Hix2Ds41MhcCombineCollapseArgs size");
static_assert(sizeof(struct Hix2Ds41RopeArgs) == 64, "Hix2Ds41RopeArgs size");
static_assert(sizeof(struct Hix2Ds41KvWindowStoreArgs) == 32, "Hix2Ds41KvWindowStoreArgs size");
static_assert(sizeof(struct Hix2Ds41CompressPoolArgs) == 32, "Hix2Ds41CompressPoolArgs size");
static_assert(sizeof(struct Hix2Ds41IndexerScoreArgs) == 80, "Hix2Ds41IndexerScoreArgs size");
static_assert(sizeof(struct Hix2Ds41IndexerTopkArgs) == 56, "Hix2Ds41IndexerTopkArgs size");
static_assert(sizeof(struct Hix2Ds41SparseMlaArgs) == 96, "Hix2Ds41SparseMlaArgs size");
static_assert(sizeof(struct Hix2Ds41RouterArgs) == 72, "Hix2Ds41RouterArgs size");
static_assert(sizeof(struct Hix2Ds41ClampedSwigluArgs) == 48, "Hix2Ds41ClampedSwigluArgs size");
static_assert(sizeof(struct Hix2Ds41MoeAccumArgs) == 48, "Hix2Ds41MoeAccumArgs size");
static_assert(sizeof(struct Hix2Ds41MoeAccumP2pArgs) == 64, "Hix2Ds41MoeAccumP2pArgs size");
static_assert(sizeof(struct Hix2Ds41MoeBucketArgs) == 40, "Hix2Ds41MoeBucketArgs size");
static_assert(sizeof(struct Hix2Ds41StridedCopy2dArgs) == 32, "Hix2Ds41StridedCopy2dArgs size");
static_assert(sizeof(struct Hix2Ds41MhcGatesSplitArgs) == 80, "Hix2Ds41MhcGatesSplitArgs size");
static_assert(sizeof(struct Hix2Ds41MhcGatesPreMixArgs) == 96, "Hix2Ds41MhcGatesPreMixArgs size");
static_assert(sizeof(struct Hix2Ds41RouterSplitArgs) == 88, "Hix2Ds41RouterSplitArgs size");
static_assert(sizeof(struct Hix2Ds41EngramDequantArgs) == 48, "Hix2Ds41EngramDequantArgs size");
static_assert(sizeof(struct Hix2Ds41EngramGateArgs) == 64, "Hix2Ds41EngramGateArgs size");
static_assert(sizeof(struct Hix2Ds41DsparkTapsArgs) == 40, "Hix2Ds41DsparkTapsArgs size");
static_assert(sizeof(struct Hix2Ds41SafeScaleF32ToF16Args) == 32, "Hix2Ds41SafeScaleF32ToF16Args size");
static_assert(sizeof(struct Hix2Ds41DsparkKvCommitArgs) == 32, "Hix2Ds41DsparkKvCommitArgs size");
static_assert(sizeof(struct Hix2Ds41DsparkSparseAttnArgs) == 64, "Hix2Ds41DsparkSparseAttnArgs size");
static_assert(sizeof(struct Hix2Ds41DsparkMarkovArgs) == 56, "Hix2Ds41DsparkMarkovArgs size");
static_assert(sizeof(struct Hix2Ds41DsparkMarkovStepArgs) == 64, "Hix2Ds41DsparkMarkovStepArgs size");
static_assert(sizeof(struct Hix2Ds41Mxfp8WoAArgs) == 64, "Hix2Ds41Mxfp8WoAArgs size");
static_assert(sizeof(struct Hix2Ds41DsparkConfidenceArgs) == 48, "Hix2Ds41DsparkConfidenceArgs size");
static_assert(sizeof(struct Hix2Ds41MxfpMoeSortArgs) == 56, "Hix2Ds41MxfpMoeSortArgs size");
static_assert(sizeof(struct Hix2Ds41RemapI32Args) == 24, "Hix2Ds41RemapI32Args size");
static_assert(sizeof(struct Hix2Ds41SparseMlaMqaArgs) == 120, "Hix2Ds41SparseMlaMqaArgs size");
static_assert(sizeof(struct Hix2Ds41RmsNormFwhtArgs) == 88, "Hix2Ds41RmsNormFwhtArgs size");
static_assert(sizeof(struct Hix2Ds41MoeAccumMhcArgs) == 64, "Hix2Ds41MoeAccumMhcArgs size");
static_assert(sizeof(struct Hix2V6QkvP8Args) == 80, "Hix2V6QkvP8Args size");
static_assert(sizeof(struct Hix2V6MoeM1W13Args) == 72, "Hix2V6MoeM1W13Args size");
static_assert(sizeof(struct Hix2Ds41Bf16GemvArgs) == 48, "Hix2Ds41Bf16GemvArgs size");
static_assert(sizeof(struct Hix2Ds41EpFilterArgs) == 48, "Hix2Ds41EpFilterArgs size");
static_assert(sizeof(struct Hix2Ds41ClampedSwigluFwhtArgs) == 64, "Hix2Ds41ClampedSwigluFwhtArgs size");
static_assert(sizeof(struct Hix2Ds41FwhtQuantStridedArgs) == 48, "Hix2Ds41FwhtQuantStridedArgs size");
static_assert(sizeof(struct Hix2Ds41ArgmaxPairArgs) == 32, "Hix2Ds41ArgmaxPairArgs size");
static_assert(sizeof(struct Hix2Ds41IndexerQuantI8Args) == 40, "Hix2Ds41IndexerQuantI8Args size");
static_assert(sizeof(struct Hix2Ds41IndexerScoreI8Args) == 96, "Hix2Ds41IndexerScoreI8Args size");
static_assert(sizeof(struct Hix2Ds41IndexerScoreI8CompactArgs) == 96, "Hix2Ds41IndexerScoreI8CompactArgs size");
static_assert(sizeof(struct Hix2Ds41IndexerTopkRadixArgs) == 104, "Hix2Ds41IndexerTopkRadixArgs size");
static_assert(sizeof(struct Hix2Ds41KvQuantI8G32Args) == 32, "Hix2Ds41KvQuantI8G32Args size");
static_assert(sizeof(struct Hix2Ds41KvQuantRkvArgs) == 56, "Hix2Ds41KvQuantRkvArgs size");
static_assert(sizeof(struct Hix2Ds41SparseMlaRkvArgs) == 144, "Hix2Ds41SparseMlaRkvArgs size");
static_assert(sizeof(struct Hix2Ds41RouterGemmI8Args) == 80, "Hix2Ds41RouterGemmI8Args size");
static_assert(sizeof(struct Hix2Ds41SparseMlaMqaRingArgs) == 136, "Hix2Ds41SparseMlaMqaRingArgs size");
static_assert(sizeof(struct Hix2Ds41IndexerTopkMultiArgs) == 88, "Hix2Ds41IndexerTopkMultiArgs size");
static_assert(sizeof(struct Hix2Ds41IndexerScoreI8CrowsArgs) == 104, "Hix2Ds41IndexerScoreI8CrowsArgs size");
static_assert(sizeof(struct Hix2Ds41SparseMlaMqaI8Args) == 128, "Hix2Ds41SparseMlaMqaI8Args size");
static_assert(sizeof(struct Hix2Ds41ClampedSwigluFwhtCtaArgs) == 104, "Hix2Ds41ClampedSwigluFwhtCtaArgs size");
static_assert(sizeof(struct Hix2Ds41RmsNormFwhtRouterArgs) == 104, "Hix2Ds41RmsNormFwhtRouterArgs size");
static_assert(sizeof(struct Hix2Mxfp8W13SwigluArgs) == 80, "Hix2Mxfp8W13SwigluArgs size");
static_assert(sizeof(struct Hix2Ds41MatKvArgs) == 64, "Hix2Ds41MatKvArgs size");
static_assert(sizeof(struct Hix2Ds41IdxTopkMergeArgs) == 40, "Hix2Ds41IdxTopkMergeArgs size");
#endif

#endif /* HIX2_DEEPSEEK41_ABI_H */
