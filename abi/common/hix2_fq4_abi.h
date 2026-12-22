#ifndef HIX2_FQ4_ABI_H
#define HIX2_FQ4_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Native HIX2-KIR fractional_q4 (fq4) Quantization ABI.
 * Format: uint4 packed nibbles (low_nibble_even_col) [N, K/2] u8,
 * float16 per-group scale [N, K/256], float16 per-group offset [N, K/256].
 * Dequant: w = (q + weight_offset) * weight_scale, q in [0..15].
 */
#define HIX2_FQ4_GROUP_SIZE 256u
#define HIX2_FQ4_LAYOUT_ROW_MAJOR 0u
#define HIX2_FQ4_LAYOUT_KTILE32   1u

struct Hix2Fq4Desc {
    uint64_t packed_va;  /* uint8_t[n_rows, k_cols/2] (layout=0) or ktile32 uint4[N/32, K/256, 8, 32] (layout=1) */
    uint64_t scale_va;   /* uint16_t(f16)[n_rows, k_cols/group_size] (layout=0) or [N/32, K/256, 32] (layout=1) */
    uint64_t offset_va;  /* uint16_t(f16)[n_rows, k_cols/group_size] (layout=0) or [N/32, K/256, 32] (layout=1) */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t group_size; /* 256 */
    uint32_t layout;     /* HIX2_FQ4_LAYOUT_* */
};

struct Hix2Fq4EmbedLookupArgs {
    uint64_t packed_va;  /* uint8_t[vocab_size, hidden_size/2] */
    uint64_t scale_va;   /* uint16_t(f16)[vocab_size, hidden_size/group_size] */
    uint64_t offset_va;  /* uint16_t(f16)[vocab_size, hidden_size/group_size] */
    uint64_t ids_va;     /* uint32_t[m_tokens] */
    uint64_t out_va;     /* uint16_t(f16)[m_tokens, hidden_size] */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t m_tokens;
    uint32_t group_size; /* 256 */
    float scale_out;
    uint32_t pad;
};

struct Hix2Fq4QuantA8Args {
    uint64_t x_va;        /* uint16_t(f16)[n_rows, x_stride] */
    uint64_t out_i8_va;   /* int8_t[n_rows, k_cols] */
    uint64_t out_sc_va;   /* float[n_rows] */
    uint64_t out_gsum_va; /* float[n_rows, k_cols/group_size] */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t x_stride;    /* 0 => k_cols */
    uint32_t group_size;  /* 256 */
};

struct Hix2Fq4GemvA8Args {
    uint64_t packed_va;   /* uint8_t[n_rows, k_cols/2] */
    uint64_t scale_va;    /* uint16_t(f16)[n_rows, k_cols/group_size] */
    uint64_t offset_va;   /* uint16_t(f16)[n_rows, k_cols/group_size] */
    uint64_t x_i8_va;     /* int8_t[m_tokens, k_cols] */
    uint64_t x_sc_va;     /* float[m_tokens] */
    uint64_t x_gsum_va;   /* float[m_tokens, k_cols/group_size] */
    uint64_t out_va;      /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;    /* 1..8 */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t out_stride;
    uint32_t group_size;  /* 256 */
    uint32_t out_f32;
    uint32_t use_slc;
    float out_mult;
    uint32_t layout;     /* HIX2_FQ4_LAYOUT_* */
    uint32_t split_k;    /* >= 1 */
};

struct Hix2Fq4GemmA8Args {
    uint64_t packed_va;   /* uint8_t[n_rows, k_cols/2] or ktile32 */
    uint64_t scale_va;    /* uint16_t(f16)[n_rows, k_cols/group_size] or ktile32 */
    uint64_t offset_va;   /* uint16_t(f16)[n_rows, k_cols/group_size] or ktile32 */
    uint64_t x_i8_va;     /* int8_t[m_tokens, k_cols] */
    uint64_t x_sc_va;     /* float[m_tokens] */
    uint64_t x_gsum_va;   /* float[m_tokens, k_cols/group_size] */
    uint64_t out_va;      /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t out_stride;
    uint32_t group_size;  /* 256 */
    uint32_t out_f32;
    uint32_t use_slc;
    float out_mult;
    uint32_t layout;      /* HIX2_FQ4_LAYOUT_* */
    uint32_t split_k;     /* >= 1 */
};

struct Hix2Fq4Multi4Args {
    uint64_t packed_va[4];
    uint64_t scale_va[4];
    uint64_t offset_va[4];
    uint64_t out_va[4];
    uint32_t t32_end[4];  /* cumulative n_rows/32 end per matrix (unused slots repeat last) */
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t x_gsum_va;
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t group_size;  /* 256 */
    uint32_t out_f32;
    uint32_t use_slc;
    float out_mult;
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2Fq4Desc) == 40, "Hix2Fq4Desc size");
static_assert(sizeof(struct Hix2Fq4EmbedLookupArgs) == 64, "Hix2Fq4EmbedLookupArgs size");
static_assert(sizeof(struct Hix2Fq4QuantA8Args) == 48, "Hix2Fq4QuantA8Args size");
static_assert(sizeof(struct Hix2Fq4GemvA8Args) == 96, "Hix2Fq4GemvA8Args size");
static_assert(sizeof(struct Hix2Fq4GemmA8Args) == 96, "Hix2Fq4GemmA8Args size");
static_assert(sizeof(struct Hix2Fq4Multi4Args) == 192, "Hix2Fq4Multi4Args size");
#endif

#endif /* HIX2_FQ4_ABI_H */
