#ifndef HIX2_QUANT_ABI_H
#define HIX2_QUANT_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SEED_COL 0x12345678u
#define HIX2_SEED_ROW 0x9E3779B9u
#define HIX2_HASH_MUL 2654435761u
#define HIX2_TILE     128u

struct Hix2Fwht128Args {
    uint64_t x_va;
    uint64_t y_va;
    uint32_t num_tiles;
    uint32_t col_off;
    uint32_t seed;
    uint32_t pad;
};

struct Hix2FwhtScaleArgs {
    uint64_t x_va;
    uint64_t inv_col_scale_va;
    uint64_t y_va;
    uint32_t m_tokens;
    uint32_t k_local;
    uint32_t k_pad;
    uint32_t act_offset;
    uint32_t col_off;
    uint32_t seed;
};

struct Hix2GemvArgs {
    uint64_t x_rot_va;
    uint64_t w_i3_va;
    uint64_t w_i4_va;
    uint64_t w_i2_va;
    uint64_t row_scale_va;
    uint64_t row_id_va;
    uint64_t cb2_va;
    uint64_t cb4_va;
    uint64_t out_va;
    uint32_t cb3_pack[4];
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t c3;
    uint32_t c4;
    uint32_t c2;
    uint32_t k_pad;
};

struct Hix2Hi2ExpertDesc {
    uint64_t w_i3_va;
    uint64_t w_i4_va;
    uint64_t w_i2_va;
    uint64_t row_scale_va;
    uint64_t row_id_va;
    uint64_t inv_col_scale_va;
    uint64_t cb2_va;
    uint64_t cb4_va;
    uint64_t w_i3_i8_va;
    uint64_t w_i4_i8_va;
    uint64_t w_i2_i8_va;
    uint64_t row_scale_i8_va;
    uint32_t cb3_pack[4];
    uint32_t cb2_i8;
    uint32_t cb3_i8[2];
    uint32_t cb4_i8[4];
    uint32_t r_total;
    uint32_t c3;
    uint32_t c4;
    uint32_t c2;
    uint32_t k_pad;
};

struct Hix2MoeCtaInfo {
    int32_t eid;
    int32_t start;
    int32_t count;
    int32_t pad;
};

struct Hix2MoeSortTilesArgs {
    uint64_t router_ids_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t tile_bm;
};

struct Hix2MoeFwhtI8Args {
    uint64_t x_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t use_swiglu;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t act_off;
};

struct Hix2MoePrefillA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t experts_desc_va;
    uint64_t out_f16_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
};

struct Hix2BatchedMoeGroupArgs {
    uint64_t router_ids_va;
    uint64_t active_experts_va;
    uint64_t expert_offsets_va;
    uint64_t expert_pairs_va;
    uint64_t num_active_va;
    uint32_t m_batch;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t pad;
};

struct Hix2BatchedMoeFwhtArgs {
    uint64_t x_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t y_rot_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t use_swiglu;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t act_off;
};

struct Hix2BatchedHi2MoeArgs {
    uint64_t x_rot_va;
    uint64_t experts_desc_va;
    uint64_t active_experts_va;
    uint64_t expert_offsets_va;
    uint64_t expert_pairs_va;
    uint64_t num_active_va;
    uint64_t out_f16_va;
    uint32_t out_stride;
    uint32_t max_row_tiles;
    uint32_t pad0;
    uint32_t pad1;
};

/* -------------------------------------------------------------------------
 * HI2 v5.0 (hi2v5) ABI (R_GROUP=64 uniform blocks, byte-lane 2/3/4 + plain8)
 * ------------------------------------------------------------------------- */
#define HIX2_HI2V5_R_GROUP          64u
#define HIX2_HI2V5_FLAG_PLAIN8_ONLY (1u << 0)
#define HIX2_HI2V5_FLAG_UNIFORM_NB  (1u << 1)

#define HIX2_ACT_SWIGLU_NONE        0u
#define HIX2_ACT_SWIGLU_SOFTCAPPED  1u
#define HIX2_ACT_SWIGLU_PLAIN       2u /* standard silu(gate) * up (Qwen4) */

#define HIX2_V5_CB2_I8_DEFAULT      0x7F30D081u
#define HIX2_V5_CB3_I8_POS_DEFAULT  0x7F4F2E0Fu
#define HIX2_V5_CB3_I8_NEG_DEFAULT  0x81B1D2F1u

struct Hix2Hi2V5Desc {
    uint64_t codes_va;         /* K-first block-transposed words: block g at block_off[g], layout [wr, 64] */
    uint64_t block_off_va;     /* uint32_t[G_R + 1] word offsets into codes_va (each block padded to 64 rows) */
    uint64_t block_nbits_va;   /* uint8_t[G_R] bit-width in {2, 3, 4, 8} per 64-row block */
    uint64_t row_scale_va;     /* float[r_total] pre-folded scale */
    uint64_t inv_col_scale_va; /* optional uint16_t[k_cols] fp16 (0 if absent; mandatory 0 on MoE w13) */
    uint32_t cb2_i8;           /* 4x int8 LE: default 0x7F30D081 */
    uint32_t cb3_i8_pos;       /* 4x int8 [cb3[4], cb3[5], cb3[6], cb3[7]]: default 0x7F4F2E0F */
    uint32_t cb3_i8_neg;       /* 4x int8 [cb3[3], cb3[2], cb3[1], cb3[0]]: default 0x81B1D2F1 */
    uint32_t cb4_i8[4];        /* 16x int8 LE: ascending levels */
    uint32_t r_total;          /* logical output rows R */
    uint32_t k_cols;           /* logical input cols K (multiple of rot_in) */
    uint16_t rot_in;           /* 128, 256, or 512 */
    uint16_t rot_out;          /* 1 or 128 */
    uint32_t flags;            /* HIX2_HI2V5_FLAG_* | (uniform_nbits << 8) */
    uint32_t col_off;          /* global K shard offset for SEED_COL */
    uint32_t row_off;          /* global R shard offset for SEED_ROW */
    uint32_t pad;
};

struct Hix2FwhtQuantI8Args {
    uint64_t x_va;
    uint64_t inv_col_scale_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t n_rows;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_cols;
    uint32_t rot_in;
    uint32_t swiglu_mode;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t seed;
};

struct Hix2UnrotOut128Args {
    uint64_t in_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};

#define HIX2_V5_USE_SLC_BIT       (1u << 0)
#define HIX2_V5_DISABLE_CID18_BIT (1u << 1)
#define HIX2_V5_KIR_PREFETCH_BIT  (1u << 2)
#define HIX2_V5_DLC_BYPASS_BIT    (1u << 3)
#define HIX2_V5_GEMM_OUT_F32_BIT       (1u << 0)
#define HIX2_V5_GEMM_X_STRIDE_K16_SHIFT 8u
#define HIX2_V5_GEMM_X_STRIDE_K16_MASK  0xFFFFu
#define HIX2_V5_GEMM_PREFETCH_BIT      (1u << 31)

struct Hix2V5GemvA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t use_slc;
};

struct Hix2V5GemmA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t descs_va;
    uint64_t out_va;        /* out_f16/out_f32 (normal) or int32_t partial[split_k, pairs, out_stride] (split_k) */
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t out_f32;
    uint32_t split_k;       /* 0 or 1 = normal, >1 = K slices for hix2_v5_gemm_a8_splitk */
};

struct Hix2V6GemmA8DualArgs {
    struct Hix2V5GemmA8Args base;
    uint64_t descs3_va;     /* optional fused w3 descriptor array (0 = single matrix) */
    uint64_t out3_va;       /* optional fused w3 output buffer (0 = single matrix) */
};

struct Hix2V5SplitKReduceArgs {
    uint64_t partial_va;    /* int32_t[split_k, m_tokens, r_total] */
    uint64_t row_scale_va;  /* float[r_total] */
    uint64_t x_sc_va;       /* float[m_tokens] */
    uint64_t out_va;        /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t out_stride;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t pad;
};

struct Hix2V5GemvA8ConvSiluArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t out_va;
    uint64_t conv_w_va;
    uint64_t conv_state_vas[4];
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t kernel_size;
    uint32_t update_state;
    uint32_t use_slc;
    uint32_t batched_slots;
};

struct Hix2MoeUniqueGroup {
    uint32_t eid;
    uint32_t count;      /* 1 .. 8 */
    uint8_t xrow[8];     /* source token row (pid / top_k) */
    uint8_t out_pid[8];  /* output pair index pid */
};

struct Hix2V5GemvA8GroupedArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t groups_va;   /* Hix2MoeUniqueGroup[pairs] */
    uint64_t num_uniq_va; /* uint32_t[1] */
    uint64_t out_va;
    uint32_t out_stride;
    uint32_t out_f32;
    uint32_t use_slc;
    uint32_t x_is_pid;    /* 0 = use grp.xrow[m], 1 = use grp.out_pid[m] */
};

/* -------------------------------------------------------------------------
 * HI2 v6.0 / v6.1 (hi2v6) ABI (16x16 tiles, 39 u24_trellis/plain codecs, outer_svh, optional blk_scale)
 * ------------------------------------------------------------------------- */
#define HIX2_HI2V6_TILE_H           16u
#define HIX2_HI2V6_TILE_W           16u
#define HIX2_HI2V6_FLAG_SOA             (1u << 0)
#define HIX2_HI2V6_FLAG_HAS_CB3         (1u << 1)
#define HIX2_HI2V6_FLAG_OUTER_SVH       (1u << 2)
#define HIX2_HI2V6_FLAG_APPLY_RS        (1u << 3) /* apply row_scale in GEMV/GEMM epilogue */
#define HIX2_HI2V6_FLAG_HAS_BLK_SCALE   (1u << 4) /* blk_scale_va != 0 (HI2 v6.1) */

struct Hix2Hi2V6Desc {
    uint64_t codes_va;       /* SoA int32[n_rt, n_words, n_kt] or AoS tile words */
    uint64_t tile_off_va;    /* 0 if SoA; else uint32_t[n_rt * n_kt + 1] */
    uint64_t tile_cid_va;    /* 0 if SoA; else uint8_t[n_rt * n_kt] */
    uint64_t row_scale_va;   /* float[r_total] */
    uint32_t cb3_a_words[2]; /* 8x int8 packed LE */
    uint32_t cb3_b_words[2]; /* 8x int8 packed LE */
    uint32_t r_total;        /* logical output rows R (multiple of 16) */
    uint32_t k_cols;         /* logical input cols K (multiple of 16 and rot_in) */
    int32_t  uniform_cid;    /* 0..38 if uniform SoA, -1 if mixed */
    uint32_t n_words;        /* words per tile if uniform_cid >= 0, else 0 */
    uint16_t rot_in;         /* 128, 256, or 512 */
    uint16_t rot_out;        /* 1 or 128 */
    uint32_t flags;          /* HIX2_HI2V6_FLAG_* */
    uint32_t col_off;        /* global K shard offset for SEED_COL */
    uint32_t row_off;        /* global R shard offset for SEED_ROW */
    uint32_t col_seed;       /* column sign-flip PRNG seed (default HIX2_SEED_COL) */
    uint32_t row_seed;       /* row sign-flip PRNG seed (default HIX2_SEED_ROW) */
    uint64_t blk_scale_va;   /* 0 if v6.0; else uint16_t (FP16) [r_total, k_cols / blk_k] */
    uint32_t blk_k;          /* 0 if v6.0; else block K size (positive multiple of rot_in) */
    uint32_t _pad;
};

struct Hix2V6MulRowScaleArgs {
    uint64_t inout_va;     /* f16 or f32 [m_tokens, out_stride] */
    uint64_t row_scale_va; /* float[n_cols] */
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t out_stride;
    uint32_t is_f32;
};

struct Hix2V6MulRowScaleMoeArgs {
    uint64_t inout_va;       /* f16 [pairs, n_cols] */
    uint64_t descs_va;       /* Hix2Hi2V6Desc[expert_mod] */
    uint64_t router_ids_va;  /* int32[pairs] */
    uint32_t pairs;
    uint32_t n_cols;
    uint32_t expert_mod;
    uint32_t _pad;
};

/* Two-pass HI2v6 prefill GEMM Pass 1: decode non-plain8 trellis weights [r0..r0+ns, K] -> int8[ns, K]. */
struct Hix2V6DecodeToI8Args {
    uint64_t desc_va;        /* const Hix2Hi2V6Desc* */
    uint64_t out_i8_va;      /* int8_t[ns, K] destination */
    uint32_t r0;             /* start row in matrix (must be 16-aligned) */
    uint32_t ns;             /* row count in this chunk (must be 16-aligned or tail) */
    uint32_t n_kt;           /* K / 16 (cached from desc->n_kt) */
    uint32_t _pad;
};

/* Two-pass HI2v6 prefill GEMM Pass 2: 64x128x64 pure int8 GEMM over decoded W_i8[ns, K]. */
#define HIX2_V6_PF_FLAG_APPLY_RS  (1u << 0)
#define HIX2_V6_PF_FLAG_OUT_F32   (1u << 1)

struct Hix2V6PfDot4Args {
    uint64_t x_q_va;         /* const int8_t[M, K] */
    uint64_t x_sc_va;        /* const float[M] (or 0) */
    uint64_t w_i8_va;        /* const int8_t[ns, K] from Pass 1 */
    uint64_t blk_scale_va;   /* const __half* (base at desc->blk_scale_va + (r0 * n_blk + 0) * 2, or 0) */
    uint64_t row_scale_va;   /* const float* (base at desc->row_scale_va + r0 * 4, or 0) */
    uint64_t out_va;         /* half/float[M, out_stride] + r0 * elem_bytes, or float[split_k, M, ns] */
    uint32_t M;
    uint32_t ns;             /* rows in this chunk */
    uint32_t K;
    uint32_t out_stride;     /* full output N stride (>= ns when chunked) */
    uint32_t blk_k;          /* sub-row block size in K (0 or multiple of 64) */
    uint32_t n_blk;          /* K / blk_k when blk_k > 0 */
    uint32_t flags;          /* bit0: APPLY_RS, bit1: OUT_F32 */
    uint32_t split_k;        /* >= 1 */
};

/* Opt-in W4A4 prefill GEMM (HIX2_W4A4_PREFILL=1, default OFF):
 *   gfx1030: v_dot8_i32_i4; gfx1100: v_wmma_i32_16x16x16_iu4_w32. */
#define HIX2_W4A4_FLAG_APPLY_RS   (1u << 0)
#define HIX2_W4A4_FLAG_OUT_F32    (1u << 1)

struct Hix2W4a4PackActArgs {
    uint64_t x_i8_va;        /* const int8_t[M, K] */
    uint64_t x_sc_va;        /* const float[M] (or 0 => unit scale) */
    uint64_t aq_va;          /* uint32_t[M, K/8] packed LE signed int4 */
    uint64_t sa_va;          /* float[M, K/32] */
    uint64_t zp_va;          /* float[M, K/32] */
    uint32_t m_tokens;
    uint32_t k_cols;         /* multiple of 32 */
};

struct Hix2W4a4PackWArgs {
    uint64_t w_i8_va;        /* const int8_t[ns, K] (or MXFP4 e2m1 bytes) */
    uint64_t blk_scale_va;   /* const __half[ns, n_blk] (or MXFP4 e8m0 bytes), or 0 */
    uint64_t wq_va;          /* uint32_t[ns, K/8] packed LE signed int4 */
    uint64_t ws_va;          /* uint16_t[ns, K/32] fp16 group scale */
    uint64_t sumq_va;        /* int16_t[ns, K/32] sum of 32 signed int4 codes */
    uint32_t ns;
    uint32_t k_cols;         /* multiple of 32 */
    uint32_t blk_k;          /* 0 => unit scale, >=32 => blk_scale_va stride */
    uint32_t n_blk;          /* k_cols / blk_k when blk_k > 0 */
};

struct Hix2W4a4GemmArgs {
    uint64_t aq_va;          /* const uint32_t[M, K/8] */
    uint64_t sa_va;          /* const float[M, K/32] */
    uint64_t zp_va;          /* const float[M, K/32] */
    uint64_t wq_va;          /* const uint32_t[ns, K/8] */
    uint64_t ws_va;          /* const uint16_t[ns, K/32] */
    uint64_t sumq_va;        /* const int16_t[ns, K/32] */
    uint64_t row_scale_va;   /* const float[ns] (or 0) */
    uint64_t out_va;         /* half/float[M, out_stride] + r0 * elem_bytes */
    uint32_t M;
    uint32_t ns;
    uint32_t K;              /* multiple of 64 */
    uint32_t out_stride;
    uint32_t flags;          /* bit0: APPLY_RS, bit1: OUT_F32 */
    uint32_t pad0;
};

/* Canonical unified HI4: W4A4 midrise16 (q + 0.5) x sym15 (or opt-in asym16),
 * stage-2 E4M3 groups of G in {32, 128}, per-row fp16 stage-1,
 * block-aligned FWHT (had_block in {32, 64, 128}), pre-FWHT esc_cols (K_out <= 16).
 * Dispatches via v_wmma_i32_16x16x16_iu4 (RDNA3) / v_dot8_i32_i4 (RDNA2) / sdot4 (RDNA1). */
#define HIX2_HI4_FLAG_MIDRISE16 (1u << 0)
#define HIX2_HI4_FLAG_ASYM_ZP   (1u << 1)
#define HIX2_HI4_FLAG_OUT_F32   (1u << 2)

struct Hix2Hi4ActPrepArgs {
    uint64_t x_va;          /* const __half[M, K] (16B aligned) */
    uint64_t rot_signs_va;  /* const int8_t[K] (+/-1), or 0 => no sign flip */
    uint64_t esc_cols_va;   /* const int32_t[K_out] strictly ascending, or 0 */
    uint64_t aq_va;         /* uint32_t[M, K/8] packed LE signed int4 out (16B aligned) */
    uint64_t sa_sum_va;     /* uint32_t (half2)[M, K/G] = (sa, 0.5*sum_a*sa) out */
    uint64_t zp_va;         /* __half[M, K/G] opt-in asym zero point out (or 0) */
    uint64_t x_out_va;      /* __half[M, K_out] pre-FWHT outlier values out (or 0) */
    uint32_t M;
    uint32_t K;             /* multiple of 256 */
    uint32_t had_block;     /* 32, 64, or 128 */
    uint32_t group_size;    /* 32 or 128 */
    uint32_t k_out;         /* 0..16 */
    uint32_t flags;         /* HIX2_HI4_FLAG_MIDRISE16 | ASYM_ZP */
};

struct Hix2Hi4GemmArgs {
    uint64_t aq_va;         /* const uint32_t[M, K/8] (16B aligned) */
    uint64_t sa_sum_va;     /* const uint32_t (half2)[M, K/G] = (sa, 0.5*sum_a*sa) */
    uint64_t zp_va;         /* const __half[M, K/G] opt-in asym zp (or 0) */
    uint64_t wq_va;         /* const uint32_t[N, K/8] (16B aligned) */
    uint64_t s1_va;         /* const __half[N] per-row fp16 scale */
    uint64_t s2_va;         /* const uint8_t[N, K/G] per-(row, g) E4M3FN scale */
    uint64_t sumq_va;       /* const int32_t[N, K/G] sum of signed int4 codes (for ASYM_ZP) */
    uint64_t x_out_va;      /* const __half[M, K_out] pre-FWHT outliers (or 0) */
    uint64_t esc_cw8_va;    /* const int8_t[N, K_out] outlier weights (or 0) */
    uint64_t esc_cs_va;     /* const __half[K_out] outlier scales (or 0) */
    uint64_t out_va;        /* __half or float [M, out_stride] */
    uint32_t M;
    uint32_t N;
    uint32_t K;             /* multiple of 128 */
    uint32_t out_stride;
    uint32_t k_out;         /* 0..16 */
    uint32_t flags;         /* HIX2_HI4_FLAG_MIDRISE16 | ASYM_ZP | OUT_F32 */
};

/* -------------------------------------------------------------------------
 * Unified GGML Quantized ABI (R_GROUP=64 K-first: IQ4_NL/XS, Q4_K/Q5_K/Q6_K, Q8_0)
 * ------------------------------------------------------------------------- */
#define HIX2_GGML_R_GROUP     64u
#define HIX2_GGML_KIND_IQ4_NL 0u
#define HIX2_GGML_KIND_IQ4_XS 1u
#define HIX2_GGML_KIND_Q4_K   2u
#define HIX2_GGML_KIND_Q5_K   3u
#define HIX2_GGML_KIND_Q6_K   4u
#define HIX2_GGML_KIND_Q8_0   5u

#define HIX2_IQ4_R_GROUP 64u
#define HIX2_IQ4_KIND_NL HIX2_GGML_KIND_IQ4_NL
#define HIX2_IQ4_KIND_XS HIX2_GGML_KIND_IQ4_XS

#define HIX2_IQ4_CB0 0xBFAD9881u /* [-127, -104, -83, -65] */
#define HIX2_IQ4_CB1 0xF6EADDCFu /* [-49, -35, -22, -10]   */
#define HIX2_IQ4_CB2 0x26190D01u /* [1, 13, 25, 38]        */
#define HIX2_IQ4_CB3 0x71594535u /* [53, 69, 89, 113]      */

struct Hix2GgmlDesc {
    uint64_t qs_va;     /* [rg][kb][w][64] u32: IQ4_NL w=4, Q8_0 w=8, IQ4_XS/Q4_K/Q5_K/Q6_K w=32 */
    uint64_t d_va;      /* [rg][kb][64]: IQ4_NL/IQ4_XS/Q6_K/Q8_0 u16 d; Q4_K/Q5_K u32 {f16 d, f16 dmin} */
    uint64_t scales_va; /* [rg][kb][w][64] u32: IQ4_XS w=2 (i8[8]); Q4_K/Q5_K w=4 (u8[8] sc,mn); Q6_K w=4 (i8[16]); else 0 */
    uint64_t aux_va;    /* [rg][kb][w][64] u32: Q5_K w=8 (qh[32]); Q6_K w=16 (qh[64]); else 0 */
    uint32_t r_total;
    uint32_t k_cols;
    uint32_t kind;      /* HIX2_GGML_KIND_* */
    uint32_t flags;
    uint32_t pad[4];
};

struct Hix2GgmlQuantA8Args {
    uint64_t x_va;       /* uint16_t[n_rows, x_stride] (or [n_rows, 2*k_cols] when swiglu_mode!=0) */
    uint64_t out_i8_va;  /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va;  /* float[n_rows, k_cols/32] */
    uint64_t out_sum_va; /* float[n_rows, k_cols/32] = float(sum_i8) * out_sc */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t swiglu_mode;
    uint32_t x_stride;   /* 0 => dense k_cols (or 2*k_cols if swiglu_mode != 0) */
};

struct Hix2GgmlGemvA8Args {
    uint64_t x_i8_va;       /* int8_t[m, k_cols] */
    uint64_t x_sc_va;       /* float[m, k_cols/32] */
    uint64_t x_sum_va;      /* float[m, k_cols/32] */
    uint64_t desc_va;       /* Hix2GgmlDesc* (single or [expert_mod]) */
    uint64_t router_ids_va; /* int32_t[m_tokens], or 0 for dense */
    uint64_t out_va;        /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t use_slc;
};

struct Hix2GgmlGemvA8GroupedArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_sum_va;
    uint64_t desc_va;
    uint64_t groups_va;   /* Hix2MoeUniqueGroup[pairs] */
    uint64_t num_uniq_va; /* uint32_t[1] */
    uint64_t out_va;
    uint32_t out_stride;
    uint32_t out_f32;
    uint32_t use_slc;
    uint32_t x_is_pid;
};

struct Hix2GgmlGemmA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_sum_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t descs_va;
    uint64_t out_va;      /* out_f16/out_f32 or float partial[split_k, pairs, out_stride] */
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t out_f32;
    uint32_t split_k;
};

/* -------------------------------------------------------------------------
 * FITQ (Fewest-Instruction Trellis Quantization) ABI
 * Specification: Morrowmake FITQ v1 (https://github.com/Morrowmake/fitq,
 * FORMAT.md CC-BY-4.0; codebooks/reference Apache-2.0).
 * Native codecs t2..t6 (16x16 row-major tiles) and plain8 (row-major u8).
 * ------------------------------------------------------------------------- */
#define HIX2_FITQ_TILE_H      16u
#define HIX2_FITQ_TILE_W      16u

#define HIX2_FITQ_CODE_T2         0u
#define HIX2_FITQ_CODE_T2P5       1u
#define HIX2_FITQ_CODE_T3         2u
#define HIX2_FITQ_CODE_T3P5       3u
#define HIX2_FITQ_CODE_T4         4u
#define HIX2_FITQ_CODE_T5         5u
#define HIX2_FITQ_CODE_T6         6u
#define HIX2_FITQ_CODE_PLAIN8     7u

#define HIX2_FITQ_CODE_V2_BASE    16u
#define HIX2_FITQ_CODE_FQ0P5      16u
#define HIX2_FITQ_CODE_FQ0P75     17u
#define HIX2_FITQ_CODE_FQ1        18u
#define HIX2_FITQ_CODE_FQ1P25     19u
#define HIX2_FITQ_CODE_FQ1P5      20u
#define HIX2_FITQ_CODE_FQ1P75     21u
#define HIX2_FITQ_CODE_FQ2        22u
#define HIX2_FITQ_CODE_FQ2P5      23u
#define HIX2_FITQ_CODE_FQ3        24u
#define HIX2_FITQ_CODE_FQ3P5      25u
#define HIX2_FITQ_CODE_FQ4        26u
#define HIX2_FITQ_CODE_FQ4P5      27u
#define HIX2_FITQ_CODE_FQ5        28u
#define HIX2_FITQ_CODE_FQ5P5      29u
#define HIX2_FITQ_CODE_FQ6        30u
#define HIX2_FITQ_CODE_V2_PLAIN8  31u

#define HIX2_FITQ_FLAG_OUT_ROT     (1u << 0)
#define HIX2_FITQ_FLAG_V2          (1u << 1)
#define HIX2_FITQ_FLAG_INPUT_MAJOR (1u << 2)

#define HIX2_FITQ_A8_BLOCK_SIZE    128u

struct Hix2FitqDesc {
    uint64_t qdata_va;     /* v1 packed: u32[r_tiles, k_tiles, W]; v2 packed: u32[k_tiles, r_tiles, W]; plain8: u8[r_total, k_cols] */
    uint64_t eff_scale_va; /* v1: float[r_total] = unit * f16_to_f32(s_row[r]); v2: float[r_total] = s_row[r] */
    uint64_t sign_in_va;   /* uint32_t[k_cols/32] LSB-first sign bits, or 0 if rot_in == 1 */
    uint64_t out_signs_va; /* uint32_t[ceil(r_total/32)] LSB-first sign bits, or 0 if rot_out == 1 */
    uint32_t r_total;
    uint32_t k_cols;
    uint32_t code;         /* HIX2_FITQ_CODE_* */
    uint32_t rot_in;       /* power of 2 in [1..4096] */
    uint32_t rot_out;      /* power of 2 in [1..128] */
    uint32_t flags;        /* HIX2_FITQ_FLAG_* */
    uint32_t pad[2];       /* v1: reserved (0); v2: pad[0] = bit-cast float unit, pad[1] = reserved */
};

struct Hix2FitqQuantA8Args {
    uint64_t x_va;         /* uint16_t[n_rows, x_stride] */
    uint64_t sign_in_va;   /* uint32_t[k_cols/32], or 0 if rot_in == 1 */
    uint64_t out_i8_va;    /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va;    /* float[n_rows] */
    uint64_t out_sum_va;   /* int32_t[n_rows] */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t rot_in;       /* power of 2 in [1..4096] */
    uint32_t x_stride;     /* 0 => k_cols */
};

struct Hix2FitqQuantA8Blk128Args {
    uint64_t x_va;         /* uint16_t[n_rows, x_stride] */
    uint64_t sign_in_va;   /* uint32_t[k_cols/32], or 0 if rot_in == 1 */
    uint64_t out_i8_va;    /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va;    /* float[n_rows, ceil(k_cols / blk_size)] */
    uint64_t out_sum_va;   /* int32_t[n_rows, ceil(k_cols / blk_size)] */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t rot_in;       /* power of 2 in [1..4096] */
    uint32_t x_stride;     /* 0 => k_cols */
    uint32_t blk_size;     /* 0 => HIX2_FITQ_A8_BLOCK_SIZE (128) */
    uint32_t _pad;
};

struct Hix2FitqUnrotQuantA8Blk128Args {
    uint64_t y_va;         /* uint16_t[n_rows, y_stride] (read; written back if write_unrot != 0) */
    uint64_t out_signs_va; /* uint32_t[k_cols/32], or 0 if rot_out <= 1 */
    uint64_t sign_in_va;   /* uint32_t[k_cols/32], or 0 if rot_in <= 1 */
    uint64_t out_i8_va;    /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va;    /* float[n_rows, ceil(k_cols / 128)] */
    uint64_t out_sum_va;   /* int32_t[n_rows, ceil(k_cols / 128)] */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t rot_out;      /* power of 2 in [1..128] */
    uint32_t rot_in;       /* 1 or 128 */
    uint32_t y_stride;     /* 0 => k_cols */
    uint32_t write_unrot;  /* 0 => quantize only, 1 => also write unrotated f16 to y_va */
    uint32_t out_k_stride; /* 0 => k_cols; enables strided column-group writes */
    uint32_t _pad;
};

struct Hix2FitqSwigluQuantA8Args {
    uint64_t gate_up_va;   /* uint16_t[n_pairs, gate_up_stride] */
    uint64_t w13_descs_va; /* Hix2FitqDesc* for w13 output unrot (optional, 0 if already unrotated) */
    uint64_t w2_descs_va;  /* Hix2FitqDesc* for w2 input rotation (optional, 0 if rot_in == 1) */
    uint64_t sorted_ids_va;/* int32_t[n_pairs] expert id, or 0 for dense */
    uint64_t out_i8_va;    /* int8_t[n_pairs, k_cols] */
    uint64_t out_sc_va;    /* float[n_pairs] */
    uint64_t out_sum_va;   /* int32_t[n_pairs] */
    uint32_t n_pairs;
    uint32_t k_cols;       /* inter_size */
    uint32_t expert_mod;
    uint32_t gate_up_stride; /* 0 => 2 * k_cols */
};

struct Hix2FitqClampedSwigluQuantA8Args {
    struct Hix2FitqSwigluQuantA8Args swiglu;
    float limit;
    uint32_t _pad;
};

struct Hix2FitqUnrotOutArgs {
    uint64_t y_va;         /* uint16_t or float [n_rows, out_stride] (in-place) */
    uint64_t out_signs_va; /* uint32_t[ceil(n_cols/32)], or 0 (dense path) */
    uint64_t descs_va;     /* Hix2FitqDesc* (if eids_va != 0), else 0 */
    uint64_t eids_va;      /* int32_t[n_rows] (e.g. router_ids), or 0 */
    uint32_t n_rows;
    uint32_t n_cols;
    uint32_t rot_out;      /* power of 2 in [1..128]; ignored when descs_va!=0 */
    uint32_t out_stride;   /* 0 => n_cols */
    uint32_t expert_mod;
    uint32_t is_f32;
};

struct Hix2FitqMoeUnrotReduceArgs {
    uint64_t y_pairs_va;   /* float or u16 [n_pairs, y_stride] */
    uint64_t descs_va;     /* Hix2FitqDesc[expert_mod] */
    uint64_t sorted_ids_va;/* int32_t[n_tokens, top_k] pair indices (<0 skipped) */
    uint64_t eids_va;      /* int32_t[n_tokens, top_k] expert ids */
    uint64_t weights_va;   /* float[n_tokens, top_k] */
    uint64_t out_va;       /* uint16_t or float [n_tokens, out_stride] */
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t n_cols;
    uint32_t y_stride;     /* 0 => n_cols */
    uint32_t out_stride;   /* 0 => n_cols */
    uint32_t expert_mod;
    uint32_t y_f32;        /* 1 if y_pairs_va is float, 0 if u16 */
    uint32_t out_f32;      /* 1 if out_va is float, 0 if u16 */
    uint32_t accum;        /* 0 = overwrite, 1 = add */
    uint32_t _pad;
};

struct Hix2FitqGemvA8Args {
    uint64_t x_i8_va;       /* int8_t[m, k_cols] */
    uint64_t x_sc_va;       /* float[m] */
    uint64_t x_sum_va;      /* int32_t[m] */
    uint64_t desc_va;       /* Hix2FitqDesc* (single or [expert_mod]) */
    uint64_t router_ids_va; /* int32_t[m_tokens], or 0 for dense */
    uint64_t out_va;        /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t use_slc;
};

struct Hix2FitqGemvA8GroupedArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_sum_va;
    uint64_t desc_va;
    uint64_t groups_va;   /* Hix2MoeUniqueGroup[pairs] */
    uint64_t num_uniq_va; /* uint32_t[1] */
    uint64_t out_va;
    uint32_t out_stride;
    uint32_t out_f32;
    uint32_t use_slc;
    uint32_t x_is_pid;
};

#define HIX2_FITQ_GEMM_SPLITK_FLAG_UNROT 0x80000000u /* non-splitk bm64_bn128: apply rot_out==128 + out_signs */

struct Hix2FitqGemmA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_sum_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t descs_va;
    uint64_t out_va;      /* out_f16/out_f32 or float partial[split_k, pairs, r_total] */
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t out_f32;
    uint32_t split_k;
};

struct Hix2FitqSplitKReduceUnrotArgs {
    uint64_t partial_va;   /* float[split_k, m_tokens, r_total] */
    uint64_t eff_scale_va; /* float[r_total], or 0 => 1.0 */
    uint64_t out_signs_va; /* uint32_t[ceil(r_total/32)], or 0 */
    uint64_t out_va;       /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t out_stride;
    uint32_t split_k;
    uint32_t rot_out;      /* power of 2 in [1..128] */
    uint32_t out_f32;
};

struct Hix2FitqSwigluDualQuantA8Args {
    uint64_t gate_up_va;     /* uint16_t[n_pairs, gate_up_stride] */
    uint64_t gate_desc_va;   /* Hix2FitqDesc* for gate output unrot (optional, 0 if rot_out <= 1) */
    uint64_t up_desc_va;     /* Hix2FitqDesc* for up output unrot (optional, 0 if rot_out <= 1) */
    uint64_t w2_desc_va;     /* Hix2FitqDesc* for w2/sh_down input rotation (optional, 0 if rot_in <= 1) */
    uint64_t out_i8_va;      /* int8_t[n_pairs, k_cols] */
    uint64_t out_sc_va;      /* float[n_pairs, k_blk] */
    uint64_t out_sum_va;     /* int32_t[n_pairs, k_blk] */
    uint32_t n_pairs;
    uint32_t k_cols;
    uint32_t gate_up_stride; /* 0 => 2 * k_cols */
    uint32_t _pad;
};

/* Two-pass FITQ 2.0 prefill GEMM Pass 1: decode input-major packed tiles [r0..r0+ns, K] -> signed int8[ns, K]. */
struct Hix2Fitq2DecodeToI8Args {
    uint64_t desc_va;        /* const Hix2FitqDesc* */
    uint64_t out_i8_va;      /* int8_t[ns, K] (pre-XORed with 0x80 for fq5/fq5p5/fq6) */
    uint32_t r0;             /* start row (16-aligned) */
    uint32_t ns;             /* row count in this chunk (16-aligned) */
    uint32_t n_kt;           /* K / 16 */
    uint32_t _pad;
};

/* Two-pass FITQ 2.0 prefill GEMM Pass 2: pure signed int8xint8 64x128 GEMM over decoded W_i8[ns, K]. */
#define HIX2_FITQ2_I8_GEMM_FLAG_OUT_F32 (1u << 0)
#define HIX2_FITQ2_I8_GEMM_FLAG_UNROT   (1u << 1)

struct Hix2Fitq2I8GemmA8Args {
    uint64_t x_i8_va;        /* const int8_t[M, K] */
    uint64_t x_sc_va;        /* const float[M, K/128] */
    uint64_t x_sum_va;       /* const int32_t[M, K/128] */
    uint64_t w_i8_va;        /* const int8_t[ns, K] from Pass 1 */
    uint64_t eff_scale_va;   /* const float[ns] (base + r0 * 4) */
    uint64_t out_signs_va;   /* const uint32_t[ceil(ns/32)] (base + (r0/32)*4, or 0) */
    uint64_t out_va;         /* half/float[M, out_stride] + r0*elem_bytes, or float[split_k, M, ns] */
    uint32_t M;
    uint32_t ns;
    uint32_t K;              /* multiple of 128 */
    uint32_t out_stride;     /* full output N stride (>= ns) */
    float    shift_c;        /* runtime code shift_c (-centre or 128-centre) */
    float    unit;           /* runtime code unit scale */
    uint32_t flags;          /* HIX2_FITQ2_I8_GEMM_FLAG_* */
    uint32_t split_k;        /* >= 1 */
};

/* -------------------------------------------------------------------------- */
/* Vocab-weighted variable-bitwidth LM head (HIX2-KIR)                        */
/* Vocabulary rows are partitioned by token frequency into variable-bitwidth  */
/* HI2v6 class runs (widest class first, ascending vocab_id inside each class)*/
/* with a 16-bit hi+lo int8 activation two-pass GEMM and stage/scatter output. */
/* -------------------------------------------------------------------------- */

#define HIX2_VOCAB_HEAD_MAX_CLASSES   8u
#define HIX2_VOCAB_HEAD_STAGE_MAX_M   32u
#define HIX2_VOCAB_HEAD_PASS_MAX_M    64u
#define HIX2_VOCAB_HEAD_ROW_SENTINEL  0xFFFFFFFFu
#define HIX2_VOCAB_HEAD_FLAG_ROT_IN   (1u << 0) /* apply Rademacher + FWHT-128 input rotation */

struct Hix2VocabHeadClassDesc {
    uint64_t codes_va;       /* uint32_t non-SoA HI2v6 tiles [n_rt, n_kt, n_words] */
    uint64_t scales_va;      /* float (FP32) [n_rows_padded] per-row scale */
    uint64_t blk_scale_va;   /* 0 if v6.0; else uint16_t (FP16) [n_rows_padded, k_cols / blk_k] */
    uint32_t stage_off;      /* starting row offset in packed class/stage ordering */
    uint32_t n_rows_valid;   /* unpadded row count in this class for this rank */
    uint32_t n_rows_padded;  /* padded row count in this class (multiple of 16) */
    uint32_t n_words;        /* uint32_t words per 16x16 tile */
    uint32_t code_id;        /* HI2v6 code_id (0..32) */
    uint32_t blk_k;          /* 0 if v6.0; else block K size (positive multiple of 128) */
    uint32_t row_off;        /* global row offset (diagnostic / row_seed) */
    uint32_t _pad;
};

struct Hix2VocabHeadQuantArgs {
    uint64_t x_in_va;        /* f16 [m_tokens, x_stride] */
    uint64_t x_hi_va;        /* int8 [m_tokens, k_cols] */
    uint64_t x_lo_va;        /* int8 [m_tokens, k_cols] */
    uint64_t x_scale_va;     /* float [m_tokens, k_cols / 128] */
    uint32_t m_tokens;       /* active tokens in this pass (<= 64) */
    uint32_t k_cols;         /* hidden size (multiple of 128) */
    uint32_t x_stride;       /* f16 row stride of x_in_va (>= k_cols) */
    uint32_t flags;          /* bit 0: HIX2_VOCAB_HEAD_FLAG_ROT_IN */
    uint32_t col_off;        /* K shard offset for HIX2_SEED_COL */
    uint32_t col_seed;       /* column sign-flip PRNG seed (default HIX2_SEED_COL) */
};

struct Hix2VocabHeadGemmArgs {
    uint64_t x_hi_va;        /* int8 [m_tokens, k_cols] */
    uint64_t x_lo_va;        /* int8 [m_tokens, k_cols] */
    uint64_t x_scale_va;     /* float [m_tokens, k_cols / 128] */
    uint64_t classes_va;     /* Hix2VocabHeadClassDesc[n_classes] */
    uint64_t row_map_va;     /* uint32_t[total_padded] -> local vocab row or SENTINEL */
    uint64_t out_va;         /* STAGE=1: float stage[total_padded, out_stride]; STAGE=0: out */
    uint32_t m_tokens;       /* STAGE=1: <= 32; STAGE=0: <= 64 */
    uint32_t k_cols;         /* hidden size (multiple of 128) */
    uint32_t n_classes;      /* 1..HIX2_VOCAB_HEAD_MAX_CLASSES */
    uint32_t total_padded;   /* sum of n_rows_padded across classes */
    uint32_t out_stride;     /* STAGE=1: stage row stride; STAGE=0: out row stride */
    uint32_t out_f32;        /* STAGE=0: 1 -> f32, 0 -> f16; ignored when STAGE=1 */
    uint32_t row_gate_valid; /* STAGE=0: local vocab_valid bound */
    uint32_t _pad;
};

struct Hix2VocabHeadGatherArgs {
    uint64_t stage_va;       /* float [total_padded, stage_stride] */
    uint64_t vrow_to_stage_va; /* uint32_t [vocab_valid] -> packed stage row */
    uint64_t out_va;         /* f16 or f32 [m_tokens, out_stride] */
    uint32_t m_tokens;       /* <= HIX2_VOCAB_HEAD_STAGE_MAX_M */
    uint32_t vocab_valid;    /* local vocab size for this rank */
    uint32_t stage_stride;   /* stride of stage_va rows */
    uint32_t out_stride;     /* stride of out_va rows */
    uint32_t out_f32;        /* 1 -> f32, 0 -> f16 */
    uint32_t src_row_major;  /* 0: stage[st * stage_stride + t], 1: stage[t * stage_stride + st] */
};

/* -------------------------------------------------------------------------
 * OCP MXFP4 (E2M1 + UE8M0/32) & MXFP8 (E4M3 + UE8M0/32 or E4M3/16 or FP16)
 * ------------------------------------------------------------------------- */
#define HIX2_MXFP_SCALE_UE8M0_32 0u
#define HIX2_MXFP_SCALE_E4M3_16  1u
#define HIX2_MXFP_SCALE_F16_GRP  2u

#define HIX2_MXFP_LAYOUT_K_MAJOR 0u /* [K/8, N] packed u32 (MXFP4) or [K, N] (MXFP8) */
#define HIX2_MXFP_LAYOUT_N_MAJOR 1u /* [N, K/2] packed u8 (MXFP4) or [N, K] (MXFP8) */
#define HIX2_MXFP_LAYOUT_MAJOR_MASK 0xFFu
#define HIX2_MXFP_LAYOUT_SCALE_2D32 (1u << 8) /* b_scale is [ceil(N/32), K/gs] (2D 32x32 tiles) */

struct Hix2Mxfp4QuantActArgs {
    uint64_t a_va;     /* uint16_t[m_tokens, k_cols] (fp16) */
    uint64_t a_q_va;   /* int8_t[m_tokens, k_cols] */
    uint64_t a_s_va;   /* float[m_tokens, k_cols / 32] */
    uint32_t m_tokens;
    uint32_t k_cols;
};

struct Hix2Mxfp4GemmArgs {
    uint64_t a_va;       /* uint16_t[M, K] (fp16) or int8_t[M, K] (W4A8) */
    uint64_t a_scale_va; /* 0 for fp16, or float[M, K/32] for W4A8 */
    uint64_t b_q_va;     /* [N, K/2] u8 or [K/8, N] u32 E2M1 */
    uint64_t b_scale_va; /* [N, K/32] or [K/32, N] u8 UE8M0 */
    uint64_t c_va;       /* uint16_t or float [M, ldc] */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldc;
    uint32_t out_f32;
    uint32_t use_slc;
    uint32_t layout_flags; /* HIX2_MXFP_LAYOUT_* */
    uint32_t split_k;
};

struct Hix2Mxfp4MoeArgs {
    uint64_t a_va;
    uint64_t a_scale_va;
    uint64_t c_va;
    uint64_t b_q_va;
    uint64_t b_scale_va;
    uint64_t topk_weights_va;
    uint64_t sorted_token_ids_va;
    uint64_t expert_ids_va;
    uint64_t num_tokens_post_padded_va;
    uint32_t size_m;
    uint32_t size_n;
    uint32_t size_k;
    uint32_t top_k;
    uint32_t expert_weight_stride;
    uint32_t expert_scales_stride;
    uint32_t mul_topk_weight;
    uint32_t output_topk; /* 0 = [size_m * top_k, size_n] route rows; != 0 = [size_m, size_n] token atomic sum (requires out_f32 != 0 and zeroed c_va) */
    uint32_t use_slc;
    uint32_t out_f32;
};

struct Hix2Mxfp8GemmArgs {
    uint64_t a_va;       /* uint16_t[M, K] (W8A16) or uint8_t[M, K] E4M3 (W8A8) */
    uint64_t a_scale_va; /* 0 (W8A16), or fp16/e4m3/ue8m0 scale for W8A8 */
    uint64_t b_q_va;     /* uint8_t[N, K] or [K, N] E4M3 */
    uint64_t b_scale_va; /* [N, K/gs] or [K/gs, N] u8/u16 */
    uint64_t c_va;       /* uint16_t or float [M, ldc] */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;           /* must be divisible by 16 and group_size */
    uint32_t ldc;
    uint32_t group_size;       /* 16 (e4m3_e4m3_16), 32 (e4m3_ue8m0_32), or >= 8 (multiple of 8) */
    uint32_t scale_mode;       /* HIX2_MXFP_SCALE_* */
    uint32_t a_scale_k_groups; /* 0 = per-row, >0 = [M, a_scale_k_groups] */
    uint32_t out_f32;
    uint32_t use_slc;
    uint32_t layout_flags;     /* HIX2_MXFP_LAYOUT_* */
};

struct Hix2Mxfp8MoeArgs {
    uint64_t a_va;
    uint64_t a_scale_va;
    uint64_t c_va;
    uint64_t b_q_va;
    uint64_t b_scale_va;
    uint64_t topk_weights_va;
    uint64_t sorted_token_ids_va;
    uint64_t expert_ids_va;
    uint64_t num_tokens_post_padded_va;
    uint32_t size_m;
    uint32_t size_n;
    uint32_t size_k;
    uint32_t group_size;
    uint32_t scale_mode;
    uint32_t top_k;
    uint32_t expert_weight_stride;
    uint32_t expert_scales_stride;
    uint32_t mul_topk_weight;
    uint32_t output_topk; /* 0 = [size_m * top_k, size_n] route rows; != 0 = [size_m, size_n] token atomic sum (requires out_f32 != 0 and zeroed c_va) */
    uint32_t use_slc;
    uint32_t a_scale_k_groups;
    uint32_t out_f32;
    uint32_t pad;
};

struct Hix2V6BucketGemvArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t active_eids_va;
    uint64_t active_offs_va;
    uint64_t sorted_pairs_va;
    uint64_t out_va;
    uint32_t max_active_u;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t _pad0;
};

struct Hix2V6DecodeBatchI8Args {
    uint64_t desc_va;
    uint64_t active_eids_va;
    uint64_t out_i8_va;
    uint32_t r_total;
    uint32_t n_kt;
    uint32_t expert_mod;
    uint32_t u_off;
    uint32_t u_cnt;
    uint32_t _pad0;
};

struct Hix2V6MoeTwoPassArgs {
    uint64_t x_g_i8_va;
    uint64_t x_g_sc_va;
    uint64_t w_batch_i8_va;
    uint64_t desc_va;
    uint64_t active_eids_va;
    uint64_t active_offs_va;
    uint64_t sorted_pairs_va;
    uint64_t out_va;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t u_off;
    uint32_t u_cnt;
    uint32_t out_f32;
    uint32_t _pad0;
};

struct Hix2V6MoeW13Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t w1_desc_va;
    uint64_t w3_desc_va;
    uint64_t active_eids_va;
    uint64_t active_offs_va;
    uint64_t sorted_pairs_va;
    uint64_t out_va;
    uint32_t max_active_u;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t grid_z;
    float swiglu_limit;
    uint32_t _pad0;
};

struct Hix2V6MoeChunkedArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t active_eids_va;
    uint64_t active_offs_va;
    uint64_t sorted_pairs_va;
    uint64_t chunks_va;
    uint64_t out_va;
    uint32_t max_chunks;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t _pad0;
};
#ifdef __cplusplus
}
#endif
#if defined(__cplusplus) && !defined(__METAL_VERSION__)

static_assert(sizeof(struct Hix2V5GemvA8ConvSiluArgs) == 96, "Hix2V5GemvA8ConvSiluArgs size");
static_assert(sizeof(struct Hix2MoeUniqueGroup) == 24, "Hix2MoeUniqueGroup size");
static_assert(sizeof(struct Hix2V5GemvA8GroupedArgs) == 64, "Hix2V5GemvA8GroupedArgs size");
static_assert(sizeof(struct Hix2Hi2V6Desc) == 104, "Hix2Hi2V6Desc size");
static_assert(sizeof(struct Hix2V6MulRowScaleArgs) == 32, "Hix2V6MulRowScaleArgs size");
static_assert(sizeof(struct Hix2V6MulRowScaleMoeArgs) == 40, "Hix2V6MulRowScaleMoeArgs size");
static_assert(sizeof(struct Hix2V6DecodeToI8Args) == 32, "Hix2V6DecodeToI8Args size");
static_assert(sizeof(struct Hix2V6PfDot4Args) == 80, "Hix2V6PfDot4Args size");
static_assert(sizeof(struct Hix2W4a4PackActArgs) == 48, "Hix2W4a4PackActArgs size");
static_assert(sizeof(struct Hix2W4a4PackWArgs) == 56, "Hix2W4a4PackWArgs size");
static_assert(sizeof(struct Hix2W4a4GemmArgs) == 88, "Hix2W4a4GemmArgs size");
static_assert(sizeof(struct Hix2Hi4ActPrepArgs) == 80, "Hix2Hi4ActPrepArgs size");
static_assert(sizeof(struct Hix2Hi4GemmArgs) == 112, "Hix2Hi4GemmArgs size");
static_assert(sizeof(struct Hix2GgmlDesc) == 64, "Hix2GgmlDesc size");
static_assert(sizeof(struct Hix2GgmlQuantA8Args) == 48, "Hix2GgmlQuantA8Args size");
static_assert(sizeof(struct Hix2GgmlGemvA8Args) == 72, "Hix2GgmlGemvA8Args size");
static_assert(sizeof(struct Hix2GgmlGemvA8GroupedArgs) == 72, "Hix2GgmlGemvA8GroupedArgs size");
static_assert(sizeof(struct Hix2GgmlGemmA8Args) == 88, "Hix2GgmlGemmA8Args size");
static_assert(sizeof(struct Hix2FitqDesc) == 64, "Hix2FitqDesc size");
static_assert(sizeof(struct Hix2FitqQuantA8Args) == 56, "Hix2FitqQuantA8Args size");
static_assert(sizeof(struct Hix2FitqQuantA8Blk128Args) == 64, "Hix2FitqQuantA8Blk128Args size");
static_assert(sizeof(struct Hix2FitqUnrotQuantA8Blk128Args) == 80, "Hix2FitqUnrotQuantA8Blk128Args size");
static_assert(sizeof(struct Hix2FitqSwigluQuantA8Args) == 72, "Hix2FitqSwigluQuantA8Args size");
static_assert(sizeof(struct Hix2FitqClampedSwigluQuantA8Args) == 80, "Hix2FitqClampedSwigluQuantA8Args size");
static_assert(sizeof(struct Hix2FitqUnrotOutArgs) == 56, "Hix2FitqUnrotOutArgs size");
static_assert(sizeof(struct Hix2FitqMoeUnrotReduceArgs) == 88, "Hix2FitqMoeUnrotReduceArgs size");
static_assert(sizeof(struct Hix2FitqGemvA8Args) == 72, "Hix2FitqGemvA8Args size");
static_assert(sizeof(struct Hix2FitqGemvA8GroupedArgs) == 72, "Hix2FitqGemvA8GroupedArgs size");
static_assert(sizeof(struct Hix2FitqGemmA8Args) == 88, "Hix2FitqGemmA8Args size");
static_assert(sizeof(struct Hix2FitqSplitKReduceUnrotArgs) == 56, "Hix2FitqSplitKReduceUnrotArgs size");
static_assert(sizeof(struct Hix2FitqSwigluDualQuantA8Args) == 72, "Hix2FitqSwigluDualQuantA8Args size");
static_assert(sizeof(struct Hix2Fitq2DecodeToI8Args) == 32, "Hix2Fitq2DecodeToI8Args size");
static_assert(sizeof(struct Hix2Fitq2I8GemmA8Args) == 88, "Hix2Fitq2I8GemmA8Args size");
static_assert(sizeof(struct Hix2VocabHeadClassDesc) == 56, "Hix2VocabHeadClassDesc size");
static_assert(sizeof(struct Hix2VocabHeadQuantArgs) == 56, "Hix2VocabHeadQuantArgs size");
static_assert(sizeof(struct Hix2VocabHeadGemmArgs) == 80, "Hix2VocabHeadGemmArgs size");
static_assert(sizeof(struct Hix2VocabHeadGatherArgs) == 48, "Hix2VocabHeadGatherArgs size");
static_assert(sizeof(struct Hix2Mxfp4QuantActArgs) == 32, "Hix2Mxfp4QuantActArgs size");
static_assert(sizeof(struct Hix2Mxfp4GemmArgs) == 72, "Hix2Mxfp4GemmArgs size");
static_assert(sizeof(struct Hix2Mxfp4MoeArgs) == 112, "Hix2Mxfp4MoeArgs size");
static_assert(sizeof(struct Hix2Mxfp8GemmArgs) == 80, "Hix2Mxfp8GemmArgs size");
static_assert(sizeof(struct Hix2Mxfp8MoeArgs) == 128, "Hix2Mxfp8MoeArgs size");
static_assert(sizeof(struct Hix2V6BucketGemvArgs) == 80, "Hix2V6BucketGemvArgs size");
static_assert(sizeof(struct Hix2V6DecodeBatchI8Args) == 48, "Hix2V6DecodeBatchI8Args size");
static_assert(sizeof(struct Hix2V6MoeTwoPassArgs) == 88, "Hix2V6MoeTwoPassArgs size");
static_assert(sizeof(struct Hix2V6MoeW13Args) == 96, "Hix2V6MoeW13Args size");
static_assert(sizeof(struct Hix2V6MoeChunkedArgs) == 88, "Hix2V6MoeChunkedArgs size");
#endif

#endif /* HIX2_QUANT_ABI_H */
