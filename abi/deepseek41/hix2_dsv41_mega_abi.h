#ifndef HIX2_DSV41_MEGA_ABI_H
#define HIX2_DSV41_MEGA_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * DeepSeek-V4.1 HI2 HIX2-KIR Persistent Megakernel ABI (10H Phases 1 & 2 core)
 *
 * - All layer/model dimensions are dynamic from descriptors/state (never hardcoded).
 * - Reserved `mla_kvstream_*` fields stay 0 until Phase 3/4 host-authoritative KV streaming.
 * - `Hix2Ds41StepPacket` is cacheline-split at offset 64: CL0 host->GPU, CL1 GPU->host.
 */

#define HIX2_DS41_MEGA_MAX_CTAS            96u
#define HIX2_DS41_MEGA_MAX_M               8u
#define HIX2_DS41_MEGA_MAX_COMPRESS_LEVELS 4u
#define HIX2_DS41_MEGA_MAX_INDEX_LEVELS 16u
#define HIX2_DS41_MEGA_TIMEOUT_MS          5000u

#define HIX2_DS41_MEGA_CMD_NONE            0u
#define HIX2_DS41_MEGA_CMD_RUN             1u
#define HIX2_DS41_MEGA_CMD_SHUTDOWN        2u
#define HIX2_DS41_MEGA_CMD_RUN_ONCE        3u

#define HIX2_DS41_MEGA_STATUS_OK           0u
#define HIX2_DS41_MEGA_STATUS_ABORT        1u

/* Slice selection for 3-segment execution around Engram layers (default 1 and 14) */
#define HIX2_DS41_SLICE_ALL                0u
#define HIX2_DS41_SLICE_SEG0               1u /* embed + [0, engram_layer0) */
#define HIX2_DS41_SLICE_SEG1               2u /* [engram_layer0, engram_layer1) */
#define HIX2_DS41_SLICE_SEG2               3u /* [engram_layer1, num_layers) + LM head */
#define HIX2_DS41_SLICE_RANGE              4u /* explicit [layer_begin, layer_end) */

/* Hix2Ds41StepPacket.flags */
#define HIX2_DS41_PKT_FLAG_ENGRAM_BUF1     (1u << 0)
#define HIX2_DS41_PKT_FLAG_FULL_LOGITS     (1u << 1)
#define HIX2_DS41_PKT_FLAG_ALLOW_NO_ENGRAM (1u << 2)
#define HIX2_DS41_PKT_FLAG_ENGRAM_READY    (1u << 3)
#define HIX2_DS41_PKT_FLAG_FORCE_SLICE_ALL (1u << 4)

/* Hix2Ds41MegaSliceArgs.flags */
#define HIX2_DS41_SLICE_FLAG_RUN_EMBED     (1u << 0)
#define HIX2_DS41_SLICE_FLAG_RUN_LM        (1u << 1)
#define HIX2_DS41_SLICE_FLAG_WAIT_ENGRAM   (1u << 2)
#define HIX2_DS41_SLICE_FLAG_HAS_PREV      (1u << 3)

/* Hix2Ds41MegaLayerDesc.flags */
#define HIX2_DS41_LAY_HAS_ENGRAM           (1u << 0)
#define HIX2_DS41_LAY_IS_KV_SOURCE         (1u << 1)
#define HIX2_DS41_LAY_IS_INDEX_SOURCE      (1u << 2)
#define HIX2_DS41_LAY_IS_CAND_SOURCE       (1u << 3)
#define HIX2_DS41_LAY_USE_CAND_MASK        (1u << 4)
#define HIX2_DS41_LAY_SHARED_ACTIVE        (1u << 5)
#define HIX2_DS41_LAY_MOE_IS_EP            (1u << 6)
#define HIX2_DS41_LAY_ATTN_NORM_BF16       (1u << 7)
#define HIX2_DS41_LAY_Q_NORM_BF16          (1u << 8)
#define HIX2_DS41_LAY_KV_NORM_BF16         (1u << 9)
#define HIX2_DS41_LAY_COMP_NORM_BF16       (1u << 10)
#define HIX2_DS41_LAY_IDX_K_NORM_BF16      (1u << 11)
#define HIX2_DS41_LAY_FFN_NORM_BF16        (1u << 12)
#define HIX2_DS41_LAY_GATE_W_BF16          (1u << 13)
#define HIX2_DS41_LAY_HAS_WGATE            (1u << 14)
#define HIX2_DS41_LAY_DSPARK_TAP           (1u << 15)
#define HIX2_DS41_LAY_ENGRAM_WKV_SHARDED   (1u << 16)

/* Hix2Ds41MegaState.state_flags */
#define HIX2_DS41_ST_EMBED_BF16            (1u << 0)
#define HIX2_DS41_ST_FINAL_NORM_BF16       (1u << 1)
#define HIX2_DS41_ST_HEAD_BF16             (1u << 2)
#define HIX2_DS41_ST_SQRTSOFTPLUS          (1u << 3)
#define HIX2_DS41_ST_NORM_TOPK_PROB        (1u << 4)
#define HIX2_DS41_ST_HEAD_SHARDED          (1u << 5)
#define HIX2_DS41_ST_MOE_IS_EP             (1u << 6)
#define HIX2_DS41_ST_ALLOW_NO_ENGRAM       (1u << 7)
#define HIX2_DS41_ST_MAIN_KV_I8            (1u << 8)
/* Bits [15:12]: detected hierarchical P2P group size G (0 = flat/disabled, 2..15 = topo_cfg G). */
#define HIX2_DS41_ST_HIER_GROUP_SHIFT      12u
#define HIX2_DS41_ST_HIER_GROUP_MASK       (0xFu << HIX2_DS41_ST_HIER_GROUP_SHIFT)

struct Hix2Ds41MegaLayerDesc {
    uint32_t compress_ratio;       /* 0 => SWA only */
    uint32_t flags;                /* HIX2_DS41_LAY_* */
    uint32_t kv_source_slot;       /* 0 .. MAX_COMPRESS_LEVELS - 1 */
    uint32_t index_source_slot;    /* 0 .. MAX_COMPRESS_LEVELS - 1 */
    uint32_t engram_slot;          /* index into engram_ready_sigs_va */
    uint32_t engram_n_hash_cols;   /* dynamic per-layer hash columns */
    uint32_t engram_head_dim;      /* dynamic Engram row head_dim */
    uint32_t pad0;
    /* Delayed mHC weights */
    uint64_t hc_attn_fn_va;        /* float[24, hc_count * hidden_size] */
    uint64_t hc_attn_base_va;      /* float[24] */
    uint64_t hc_attn_scale_va;     /* float[3] */
    uint64_t hc_ffn_fn_va;         /* float[24, hc_count * hidden_size] */
    uint64_t hc_ffn_base_va;       /* float[24] */
    uint64_t hc_ffn_scale_va;      /* float[3] */
    /* Attention norms & sink */
    uint64_t attn_norm_va;
    uint64_t q_norm_va;
    uint64_t kv_norm_va;
    uint64_t attn_sink_va;         /* float[n_heads_local] */
    /* HI2 v6 Q/KV projections */
    uint64_t wq_a_desc_va;         /* Hix2Hi2V6Desc* */
    uint64_t wq_b_desc_va;         /* Hix2Hi2V6Desc* */
    uint64_t wkv_desc_va;          /* Hix2Hi2V6Desc* */
    /* 2:1 Compressor (when IS_KV_SOURCE) */
    uint64_t comp_wkv_desc_va;     /* Hix2Hi2V6Desc* */
    uint64_t comp_wgate_desc_va;   /* Hix2Hi2V6Desc* or 0 */
    uint64_t comp_norm_va;
    /* Sparse Indexer (when IS_INDEX_SOURCE / IS_KV_SOURCE) */
    uint64_t idx_wq_b_desc_va;     /* Hix2Hi2V6Desc* */
    uint64_t idx_wproj_desc_va;    /* Hix2Hi2V6Desc* */
    uint64_t idx_wk_desc_va;       /* Hix2Hi2V6Desc* */
    uint64_t idx_k_norm_va;
    /* Grouped O projection */
    uint64_t wo_a_descs_va;        /* Hix2Hi2V6Desc[o_groups_local] */
    uint64_t wo_b_desc_va;         /* Hix2Hi2V6Desc* */
    /* FFN / Router / Shared / Routed MoE */
    uint64_t ffn_norm_va;
    uint64_t gate_w_va;            /* f16/bf16[n_experts, hidden_size] */
    uint64_t gate_bias_va;         /* float[n_experts] or 0 */
    uint64_t shared_w1_desc_va;    /* Hix2Hi2V6Desc* */
    uint64_t shared_w3_desc_va;    /* Hix2Hi2V6Desc* */
    uint64_t shared_w2_desc_va;    /* Hix2Hi2V6Desc* */
    uint64_t moe_w1_descs_va;      /* Hix2Hi2V6Desc[n_experts_local] */
    uint64_t moe_w3_descs_va;      /* Hix2Hi2V6Desc[n_experts_local] */
    uint64_t moe_w2_descs_va;      /* Hix2Hi2V6Desc[n_experts_local] */
    /* Engram conditional memory (optional; 0 when no Engram at layer) */
    uint64_t engram_wkv_q_va;      /* MXFP8 F8_E4M3[(hc_count+1)*hidden, n_hash_cols*engram_head_dim] */
    uint64_t engram_wkv_sc_va;     /* UE8M0 scales */
    uint64_t engram_qk_weight_va;  /* float[hc_count, hidden_size] */
    uint64_t engram_raw_q_va[2];   /* double-buffered gathered F8_E4M3 rows */
    uint64_t engram_raw_sc_va[2];  /* double-buffered gathered UE8M0 scales */
    /* Per-layer SWA KV ring */
    uint64_t kv_window_va;         /* f16[window_cap, head_dim] */
    /* Reserved host-authoritative MLA KV streaming fields (must stay 0) */
    uint64_t mla_kvstream_host_pool_va;
    uint64_t mla_kvstream_res_va;
    uint64_t mla_kvstream_slot_block_va;
    uint64_t mla_kvstream_slot_state_va;
    uint64_t mla_kvstream_ctl_va;
    uint32_t mla_kvstream_n_blocks;
    uint32_t mla_kvstream_n_slots;
};

struct Hix2Ds41StepPacket {
    /* Cacheline 0 (64 B): Host -> GPU inputs */
    uint64_t seq;
    uint32_t cmd;
    uint32_t pos_start;
    uint32_t m_tokens;
    uint32_t flags;
    uint32_t slot_idx;
    uint32_t engram_ready_mask;
    uint32_t tokens[HIX2_DS41_MEGA_MAX_M];
    /* Cacheline 1 (64 B): GPU -> Host outputs */
    uint64_t done_seq;
    uint64_t step_cycles;
    uint32_t status;
    uint32_t preds[HIX2_DS41_MEGA_MAX_M];
    uint32_t pad_cl1[3];
};

struct Hix2Ds41MegaState {
    uint64_t step_pkt_va;          /* Hix2Ds41StepPacket* */
    uint64_t layers_va;            /* Hix2Ds41MegaLayerDesc[num_layers] */
    uint64_t barrier_ctr_va;       /* uint32_t[HIX2_MEGA_SYNC_WORDS] */
    uint64_t barrier_gen_va;       /* uint32_t[HIX2_MEGA_SYNC_WORDS] (abort word @ +HIX2_MEGA_ABORT_BYTE_OFF) */
    uint64_t p2p_state_va;         /* Hix2P2pState* or 0 */
    uint64_t profile_va;           /* uint64_t[32] or 0 */
    uint64_t engram_ready_sigs_va; /* uint64_t[num_engram_slots] or 0 */
    uint64_t p2p_wait_ticks;       /* 0 => derive 5000ms from ps->ticks_per_ms */
    /* Global weights */
    uint64_t embed_va;
    uint64_t final_norm_va;
    uint64_t head_va;              /* dense f16/bf16 [head_vocab_local, hidden_size] */
    uint64_t head_desc_va;         /* optional Hix2Hi2V6Desc* (0 => dense head_va) */
    /* Multi-level compressed KV & indexer pools */
    uint64_t main_kv_vas[HIX2_DS41_MEGA_MAX_COMPRESS_LEVELS];
    uint64_t index_k_vas[HIX2_DS41_MEGA_MAX_COMPRESS_LEVELS];
    uint64_t partial_kv_vas[HIX2_DS41_MEGA_MAX_COMPRESS_LEVELS];
    uint64_t partial_gate_vas[HIX2_DS41_MEGA_MAX_COMPRESS_LEVELS];
    uint64_t selected_slots_vas[HIX2_DS41_MEGA_MAX_INDEX_LEVELS];
    /* Scratch buffers (sized for MaxM) */
    uint64_t res_va;               /* float[MaxM, hc_count, hidden_size] */
    uint64_t gates_va;             /* float[MaxM, 24] */
    uint64_t prev_gates_va;        /* float[MaxM, 24] */
    uint64_t mhc_part_va;          /* float[MaxM, 25] */
    uint64_t norm_out_va;          /* f16[MaxM, hidden_size] */
    uint64_t x_i8_va;              /* int8_t[...] */
    uint64_t x_sc_va;              /* float[...] */
    uint64_t x_i8_alt_va;          /* int8_t[...] */
    uint64_t x_sc_alt_va;          /* float[...] */
    uint64_t qr_va;                /* f16[MaxM, q_lora_rank] */
    uint64_t q_va;                 /* f16[MaxM, n_heads_local, head_dim] */
    uint64_t kv_va;                /* f16[MaxM, head_dim] */
    uint64_t comp_kv_tmp_va;       /* f16[MaxM, head_dim] */
    uint64_t comp_gate_tmp_va;     /* f16[MaxM, head_dim] */
    uint64_t q_idx_va;             /* f16[MaxM, indexer_n_heads, indexer_head_dim] */
    uint64_t w_idx_va;             /* f16[MaxM, indexer_n_heads] */
    uint64_t scores_va;            /* uint32_t/float[MaxM, score_stride] */
    uint64_t cand_mask_va;         /* uint8_t[MaxM, score_stride] */
    uint64_t mla_part_o_va;        /* float[MaxM, mla_split_k, n_heads_local, head_dim] */
    uint64_t mla_part_lse_va;      /* float[MaxM, mla_split_k, n_heads_local * 2] */
    uint64_t o_va;                 /* f16[MaxM, n_heads_local, head_dim] */
    uint64_t grouped_va;           /* f16[MaxM, o_groups_local * o_lora_rank] */
    uint64_t delta_va;             /* f16[MaxM, hidden_size] */
    uint64_t router_sc_va;         /* float[MaxM, n_experts] */
    uint64_t router_ch_va;         /* float[MaxM, n_experts] */
    uint64_t router_ids_va;        /* int32_t[MaxM * top_k] */
    uint64_t router_wts_va;        /* float[MaxM * top_k] */
    uint64_t gate_buf_va;          /* f16[MaxM * top_k, moe_inter_local] */
    uint64_t up_buf_va;            /* f16[MaxM * top_k, moe_inter_local] */
    uint64_t routed_out_va;        /* f16[MaxM * top_k, hidden_size] */
    uint64_t shared_out_va;        /* f16[MaxM, hidden_size] */
    uint64_t final_h_va;           /* f16[MaxM, hidden_size] */
    uint64_t logits_va;            /* float[MaxM, head_vocab_local] */
    uint64_t argmax_val_va;        /* float[MaxM, mega_ctas] */
    uint64_t argmax_idx_va;        /* uint32_t[MaxM, mega_ctas] */
    uint64_t engram_emb_va;        /* f16[MaxM, max_engram_k] */
    uint64_t engram_kv_va;         /* f16[MaxM, (hc_count + 1) * hidden_size] */
    /* Dynamic dimensions & hyperparameters */
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t hc_sinkhorn_iters;
    uint32_t num_layers;
    uint32_t n_heads_local;
    uint32_t head_dim;
    uint32_t q_lora_rank;
    uint32_t qk_rope_head_dim;
    uint32_t o_groups_local;
    uint32_t o_lora_rank;
    uint32_t window_cap;
    uint32_t max_seq_len;
    uint32_t indexer_n_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_budget;
    uint32_t score_stride;
    uint32_t candidate_topk_blocks;
    uint32_t candidate_block_size;
    uint32_t n_experts;
    uint32_t n_experts_local;
    uint32_t top_k;
    uint32_t moe_inter_local;
    uint32_t shared_inter_local;
    uint32_t shared_w2_col_off;
    uint32_t moe_w2_col_off;
    uint32_t vocab_size;
    uint32_t head_vocab_local;
    uint32_t head_vocab_offset;
    uint32_t tp_world;
    uint32_t tp_rank;
    uint32_t ep_world;
    uint32_t ep_rank;
    uint32_t mega_ctas;
    uint32_t mla_split_k;
    uint32_t hi2_rot_in;
    uint32_t hi2_col_seed;
    uint32_t mxfp_group_size;
    uint32_t engram_layer0;
    uint32_t engram_layer1;
    uint32_t state_flags;          /* HIX2_DS41_ST_* */
    float rms_eps;
    float hc_eps;
    float swiglu_limit;
    float routed_scaling_factor;
    float rope_theta;
    float compress_rope_theta;
    uint32_t rope_compress_orig_max_pos;
    float rope_compress_factor;
    float rope_compress_beta_fast;
    float rope_compress_beta_slow;
    float mla_scale;
    float idx_w_scale;
    float engram_clamp;
    float inv_sqrt_hidden;
    /* Reserved host-authoritative MLA KV streaming config (must stay 0) */
    uint32_t mla_kvstream_flags;
    uint32_t mla_kvstream_pad;
    /* Optional DSpark tap output (rank 0 only; 0 => disabled) */
    uint64_t dspark_taps_va;       /* f32[MaxM, dspark_n_taps, hidden_size] */
    uint32_t dspark_n_taps;
    uint32_t dspark_pad0;
};

struct Hix2Ds41MegaLaunchArgs {
    uint64_t state_va;
};

struct Hix2Ds41MegaSliceArgs {
    uint64_t state_va;
    uint32_t layer_begin;
    uint32_t layer_end;
    uint32_t slice_kind;
    uint32_t flags;
};

#ifdef __cplusplus
}
#endif

#if !defined(__METAL_VERSION__) && defined(__cplusplus)
static_assert(sizeof(struct Hix2Ds41MegaLayerDesc) == 392, "Hix2Ds41MegaLayerDesc size");
static_assert(sizeof(struct Hix2Ds41StepPacket) == 128, "Hix2Ds41StepPacket size");
static_assert(__builtin_offsetof(struct Hix2Ds41StepPacket, done_seq) == 64, "Hix2Ds41StepPacket CL split");
static_assert(sizeof(struct Hix2Ds41MegaState) == 888, "Hix2Ds41MegaState size");
static_assert(sizeof(struct Hix2Ds41MegaLaunchArgs) == 8, "Hix2Ds41MegaLaunchArgs size");
static_assert(sizeof(struct Hix2Ds41MegaSliceArgs) == 24, "Hix2Ds41MegaSliceArgs size");
#endif

#endif /* HIX2_DSV41_MEGA_ABI_H */
