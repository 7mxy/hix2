#ifndef HIX2_HI2_V7_ABI_H
#define HIX2_HI2_V7_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * HI2 v7.0 (hi2v7) ABI
 *   - Normative spec: docs/specs/hi2-v7.md (format_version "7.0", "HI2BLOB7")
 *   - Strict <= 12 VALU/4w RDNA2 decode ceiling
 *   - Slim uniform-codec-per-tensor layout (no intra-tensor CID mixing)
 *   - tile_order: 0 = input_major (SoA [n_kt, n_words, n_rt] or AoS [n_kt, n_rt, n_words])
 *   - Removed plain codecs: plain5, plain6 (22), plain7 (32)
 *   - New v7 codecs: 40 (v7_w4nl_perm), 41 (v7_mxfp_e2m1_k2),
 *                    42 (v7_mxfp_e2m1_k3), 43 (v7_draft_u2)
 * ------------------------------------------------------------------------- */
#define HIX2_HI2V7_TILE_H             16u
#define HIX2_HI2V7_TILE_W             16u
#define HIX2_HI2V7_MAX_VALU_PER_4W    12u
#define HIX2_HI2V7_TILE_ORDER_INPUT_MAJOR 0u

#define HIX2_HI2V7_FLAG_SOA               (1u << 0)
#define HIX2_HI2V7_FLAG_HAS_CB3           (1u << 1)
#define HIX2_HI2V7_FLAG_OUTER_SVH         (1u << 2)
#define HIX2_HI2V7_FLAG_HAS_MICRO_EXP_U4  (1u << 3)
#define HIX2_HI2V7_FLAG_HAS_OUTLIER_STRIP (1u << 4)
#define HIX2_HI2V7_FLAG_HAS_W4NL_LUT      (1u << 5)
#define HIX2_HI2V7_FLAG_HAS_QAD_SCALE_MULT (1u << 6)
#define HIX2_HI2V7_FLAG_APPLY_RS          (1u << 7)

#define HIX2_HI2V7_CID_PLAIN8         23u
#define HIX2_HI2V7_CID_W4NL_PERM      40u
#define HIX2_HI2V7_CID_MXFP_E2M1_K2   41u
#define HIX2_HI2V7_CID_MXFP_E2M1_K3   42u
#define HIX2_HI2V7_CID_DRAFT_U2       43u

#define HIX2_HI2V7_DRAFT_U2_GROUP     128u

/* Packed LE 16-entry signed int8 LUT for v7_w4nl_perm:
 *   {5, 16, 26, 38, 51, 66, 85, 114, -5, -16, -26, -38, -51, -66, -85, -114} */
#define HIX2_HI2V7_W4NL_LUT_W0        0x261A1005u
#define HIX2_HI2V7_W4NL_LUT_W1        0x72554233u
#define HIX2_HI2V7_W4NL_LUT_W2        0xDAE6F0FBu
#define HIX2_HI2V7_W4NL_LUT_W3        0x8EABBECDu

/* Packed LE 16-entry signed int8 LUT for v7_mxfp_e2m1_k2/k3 (2 x OCP E2M1):
 *   {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} */
#define HIX2_HI2V7_E2M1_LUT_W0        0x03020100u
#define HIX2_HI2V7_E2M1_LUT_W1        0x0C080604u
#define HIX2_HI2V7_E2M1_LUT_W2        0xFDFEFF00u
#define HIX2_HI2V7_E2M1_LUT_W3        0xF4F8FAFCu

/* Runtime launch flags for Hix2Hi2V7MatmulArgs / Hix2Hi2V7DecodeI8Args */
#define HIX2_HI2V7_USE_SLC_BIT        (1u << 0)
#define HIX2_HI2V7_OUT_F32_BIT        (1u << 1)
#define HIX2_HI2V7_X_RAW_F32_BIT      (1u << 2)
#define HIX2_HI2V7_X_DEDUP_BIT        (1u << 3)
/* Optional raw activation row divisor packed into Hix2Qwen4Hi2V7MoeGemmArgs.flags[31:24].
 * When 0, x_raw uses the same row index as x_i8 (derived from x_src_div).
 * When > 1, x_i8/x_sc use pid (x_src_div == 1) while x_raw uses pid / raw_div. */
#define HIX2_HI2V7_X_RAW_DIV_SHIFT    24u
#define HIX2_HI2V7_X_RAW_DIV_MASK     0xFFu

struct Hix2Hi2V7Desc {
    uint64_t codes_va;          /* input_major: SoA [n_kt, n_words, n_rt] or AoS [n_kt, n_rt, n_words] */
    uint64_t row_scale_va;      /* float[r_total] (unused for v7_draft_u2 unless overridden) */
    uint64_t qad_scale_mult_va; /* optional float[r_total] from hi2v7_qad_delta.safetensors */
    uint64_t exp_u4_va;         /* optional uint8_t[r_total, (k_cols / blk_k) / 2] when blk_k > 0 */
    uint64_t out_idx_va;        /* optional uint16_t[k_out] strictly ascending, < k_cols */
    uint64_t out_w_va;          /* optional int8_t[r_total, k_out] (no -128) */
    uint64_t out_scale_va;      /* optional uint16_t[r_total] f16 bits (positive finite) */
    uint64_t draft_scale_va;    /* optional uint16_t[r_total, k_cols / 128] f16 bits (v7_draft_u2) */
    uint64_t draft_zp_va;       /* optional uint16_t[r_total, k_cols / 128] f16 bits (v7_draft_u2) */
    uint32_t w4nl_lut_words[4]; /* 16x int8_t LE LUT for v7_w4nl_perm */
    uint32_t r_total;           /* output rows R (multiple of 16) */
    uint32_t k_cols;            /* input cols K (multiple of 16 and rot_in) */
    uint32_t n_words;           /* u32 words per 16x16 tile for uniform_cid */
    uint32_t flags;             /* HIX2_HI2V7_FLAG_* */
    uint32_t blk_k;             /* 0, 32, or 64 (0 required for v7_draft_u2) */
    uint16_t rot_in;            /* 128, 256, or 512 */
    uint16_t rot_out;           /* 1 or 128 */
    uint16_t k_out;             /* 0, 4, 8, or 16 */
    uint8_t  uniform_cid;       /* CODES_V7 codec ID (uniform across tensor) */
    uint8_t  tile_order;        /* HIX2_HI2V7_TILE_ORDER_INPUT_MAJOR (0) */
    uint32_t col_seed;          /* SEED_COL (0x12345678) */
    uint32_t row_seed;          /* SEED_ROW_V6 (0x9E3779B9) */
    uint32_t _pad0;
};

struct Hix2Hi2V7MatmulArgs {
    uint64_t x_i8_va;      /* int8_t[m_tokens, x_stride] post-FWHT quantized input */
    uint64_t x_sc_va;      /* float[m_tokens] activation row scale */
    uint64_t x_raw_va;     /* optional f16 or f32 [m_tokens, x_raw_stride] for OutlierStrip */
    uint64_t desc_va;      /* const Hix2Hi2V7Desc* */
    uint64_t out_va;       /* uint16_t (f16) or float (f32) [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t out_stride;   /* 0 => r_total */
    uint32_t x_stride;     /* 0 => k_cols */
    uint32_t x_raw_stride; /* 0 => k_cols */
    uint32_t flags;        /* HIX2_HI2V7_USE_SLC_BIT | OUT_F32_BIT | X_RAW_F32_BIT */
    uint32_t _pad0;
};

struct Hix2Hi2V7DualMatmulArgs {
    uint64_t x_i8_va;      /* shared int8_t[1, x_stride] post-FWHT quantized input */
    uint64_t x_sc_va;      /* shared float[1] activation row scale */
    uint64_t x_raw_va;     /* optional f16 or f32 [1, x_raw_stride] for OutlierStrip */
    uint64_t desc0_va;     /* const Hix2Hi2V7Desc* for matrix 0 (e.g. k_proj) */
    uint64_t desc1_va;     /* const Hix2Hi2V7Desc* for matrix 1 (e.g. v_proj) */
    uint64_t out0_va;      /* uint16_t (f16) or float (f32) [1, out0_stride] */
    uint64_t out1_va;      /* uint16_t (f16) or float (f32) [1, out1_stride] */
    uint32_t m_tokens;     /* must be 1 */
    uint32_t out0_stride;  /* 0 => desc0.r_total */
    uint32_t out1_stride;  /* 0 => desc1.r_total */
    uint32_t x_stride;     /* 0 => k_cols */
    uint32_t x_raw_stride; /* 0 => k_cols */
    uint32_t flags;        /* HIX2_HI2V7_USE_SLC_BIT | OUT_F32_BIT | X_RAW_F32_BIT */
};

struct Hix2Hi2V7DecodeI8Args {
    uint64_t desc_va;   /* const Hix2Hi2V7Desc* */
    uint64_t out_i8_va; /* int8_t[ns, k_cols] destination */
    uint32_t r0;        /* start row (multiple of 16) */
    uint32_t ns;        /* row count (multiple of 16) */
    uint32_t flags;     /* HIX2_HI2V7_USE_SLC_BIT */
    uint32_t _pad0;
};

struct Hix2Hi2V7DecodeI4Args {
    uint64_t desc_va;   /* const Hix2Hi2V7Desc* */
    uint64_t wq_va;     /* uint32_t[ns, k_cols / 8] packed LE signed int4 in [-8, 7] */
    uint64_t ws_va;     /* uint16_t[ns, k_cols / 32] f16 per-(row, g32) scale */
    uint64_t sumq_va;   /* int16_t[ns, k_cols / 32] sum of 32 signed int4 codes in [-256, 224] */
    uint32_t r0;        /* start row (multiple of 16) */
    uint32_t ns;        /* row count (multiple of 16) */
    uint32_t flags;     /* HIX2_HI2V7_USE_SLC_BIT */
    uint32_t _pad0;
};

struct Hix2Hi2V7StripOutliersArgs {
    uint64_t x_raw_va;     /* f16 or f32 [m_tokens, x_raw_stride] source */
    uint64_t x_clean_va;   /* f16 or f32 [m_tokens, x_raw_stride] dest (may equal x_raw_va) */
    uint64_t out_vals_va;  /* optional f16 or f32 [m_tokens, k_out] saved outlier columns (or 0) */
    uint64_t desc_va;      /* const Hix2Hi2V7Desc* */
    uint32_t m_tokens;
    uint32_t x_raw_stride; /* 0 => k_cols */
    uint32_t flags;        /* HIX2_HI2V7_X_RAW_F32_BIT */
    uint32_t _pad0;
};

struct Hix2Hi2V7EpilogueArgs {
    uint64_t x_raw_va;  /* f16 or f32 [m_tokens, x_raw_stride] unrotated input (optional) */
    uint64_t desc_va;   /* const Hix2Hi2V7Desc* */
    uint64_t inout_va;  /* f16 or f32 [m_tokens, out_stride] in-place */
    uint32_t m_tokens;
    uint32_t out_stride;   /* 0 => r_total */
    uint32_t x_raw_stride; /* 0 => k_cols */
    uint32_t flags;        /* HIX2_HI2V7_OUT_F32_BIT | HIX2_HI2V7_X_RAW_F32_BIT */
};

#ifndef __METAL_VERSION__
struct Hix2Hi2V7MoeExpertEntry {
    uint64_t desc_va;
    uint64_t inv_col_scale_va;
    uint64_t post_unrot_scale_va;
    uint64_t pad0;
};
#endif

#ifdef __cplusplus
}
#endif

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
static_assert(sizeof(struct Hix2Hi2V7Desc) == 128, "Hix2Hi2V7Desc size");
static_assert(sizeof(struct Hix2Hi2V7MatmulArgs) == 64, "Hix2Hi2V7MatmulArgs size");
static_assert(sizeof(struct Hix2Hi2V7DecodeI8Args) == 32, "Hix2Hi2V7DecodeI8Args size");
static_assert(sizeof(struct Hix2Hi2V7DecodeI4Args) == 48, "Hix2Hi2V7DecodeI4Args size");
static_assert(sizeof(struct Hix2Hi2V7StripOutliersArgs) == 48, "Hix2Hi2V7StripOutliersArgs size");
static_assert(sizeof(struct Hix2Hi2V7EpilogueArgs) == 40, "Hix2Hi2V7EpilogueArgs size");
static_assert(sizeof(struct Hix2Hi2V7MoeExpertEntry) == 32, "Hix2Hi2V7MoeExpertEntry size");
#endif

#endif /* HIX2_HI2_V7_ABI_H */
