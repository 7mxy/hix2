#ifndef HIX2_GLP_ABI_H
#define HIX2_GLP_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#endif

#define HIX2_GLP_MAX_RANK         64u
#define HIX2_GLP_MAX_LAYERS       128u
#define HIX2_GLP_LAYER_MASK_WORDS 2u
#define HIX2_GLP_SLOT_MAX_TOKENS  64u

enum Hix2GlpMode {
    HIX2_GLP_MODE_ADD     = 0u,
    HIX2_GLP_MODE_PROJECT = 1u
};

enum Hix2GlpClamp {
    HIX2_GLP_CLAMP_NONE = 0u,
    HIX2_GLP_CLAMP_RELU = 1u
};

enum Hix2GlpStreamConvention {
    HIX2_GLP_STREAM_SINGLE     = 0u,
    HIX2_GLP_STREAM_MEAN       = 1u,
    HIX2_GLP_STREAM_PER_STREAM = 2u,
    HIX2_GLP_STREAM_CONCAT     = 3u
};

enum Hix2GlpDtype {
    HIX2_GLP_DTYPE_F16  = 0u,
    HIX2_GLP_DTYPE_F32  = 1u,
    HIX2_GLP_DTYPE_BF16 = 2u
};

/*
 * Double-buffered per-slot control block (64 decode/batch tokens max inline;
 * larger prefills address GlpRuntime's tok_alphas_va / tok_layer_masks_va).
 * Layout size is fixed at 1288 bytes.
 */
struct Hix2GlpSlotControl {
    uint32_t m_tokens;
    uint32_t flags;
    float    tok_alphas[HIX2_GLP_SLOT_MAX_TOKENS];
    uint64_t tok_layer_masks[HIX2_GLP_SLOT_MAX_TOKENS][HIX2_GLP_LAYER_MASK_WORDS];
};

/*
 * Common kernel arguments for HIX2-KIR / HIX2-KIR-Metal GLP v1-v4 steering.
 * Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
 * — https://github.com/msuiche/weightless
 * Layout size is fixed at 104 bytes.
 */
struct Hix2GlpArgs {
    uint64_t x_io_va;            /* [m_tokens, hc_rows, D] f16/f32/bf16 in-place tensor */
    uint64_t write_dirs_va;      /* [rank, D] f32 direction basis U[j, :] for this layer */
    uint64_t read_probes_va;     /* [rank, D] f32 probe basis W[j, :] (or == write_dirs_va) */
    uint64_t scales_va;          /* [rank] f32 per-component scales for this layer */
    uint64_t biases_va;          /* optional [rank] f32 affine probe biases (0 => 0.0) */
    uint64_t taus_va;            /* optional [rank] f32 relu thresholds (0 => clamp_tau) */
    uint64_t tok_alphas_va;      /* optional [m_tokens] f32 per-token alpha (0 => scalar alpha) */
    uint64_t tok_layer_masks_va; /* optional [m_tokens, 2] u64 layer bitmasks (0 => enabled) */
    float    alpha;              /* scalar steer_alpha when tok_alphas_va == 0 */
    float    clamp_tau;          /* scalar clamp_tau when taus_va == 0 */
    uint32_t m_tokens;           /* M */
    uint32_t hidden_size;        /* D (H, or S*H when stream_conv == CONCAT) */
    uint32_t hc_count;           /* S (1 for non-HC or collapsed sites) */
    uint32_t rank;               /* k (1..64) */
    uint32_t stream_conv;        /* Hix2GlpStreamConvention */
    uint32_t clamp_mode;         /* Hix2GlpClamp */
    uint32_t layer_idx;          /* L (< 128) */
    uint32_t flags;              /* reserved (0) */
};

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(sizeof(struct Hix2GlpSlotControl) == 1288, "Hix2GlpSlotControl must be 1288 bytes");
static_assert(sizeof(struct Hix2GlpArgs) == 104, "Hix2GlpArgs must be 104 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct Hix2GlpSlotControl) == 1288, "Hix2GlpSlotControl must be 1288 bytes");
_Static_assert(sizeof(struct Hix2GlpArgs) == 104, "Hix2GlpArgs must be 104 bytes");
#endif

#ifdef __cplusplus
}
#endif
#endif /* !__METAL_VERSION__ */

#endif /* HIX2_GLP_ABI_H */
