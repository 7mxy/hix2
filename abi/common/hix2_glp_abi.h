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

#define HIX2_ACT_PROG_MAX_REGS    64u
#define HIX2_ACT_PROG_MAX_VECS    128u
#define HIX2_ACT_PROG_MAX_INSTS   512u

enum Hix2GlpMode {
    HIX2_GLP_MODE_ADD     = 0u,
    HIX2_GLP_MODE_PROJECT = 1u,
    HIX2_GLP_MODE_SET     = 2u,
    HIX2_GLP_MODE_BASIS   = 3u
};

enum Hix2GlpGate {
    HIX2_GLP_GATE_NONE   = 0u,
    HIX2_GLP_GATE_LINEAR = 1u
};

enum Hix2GlpGateActivation {
    HIX2_GLP_GATE_IDENTITY = 0u,
    HIX2_GLP_GATE_SIGMOID  = 1u,
    HIX2_GLP_GATE_RELU     = 2u
};

enum Hix2ActProgOpcode {
    HIX2_ACT_OP_NOP           = 0u,
    HIX2_ACT_OP_READ_PROBE    = 1u,
    HIX2_ACT_OP_GATE          = 2u,
    HIX2_ACT_OP_CONST         = 3u,
    HIX2_ACT_OP_ADD_REG       = 4u,
    HIX2_ACT_OP_SUB_REG       = 5u,
    HIX2_ACT_OP_MUL_REG       = 6u,
    HIX2_ACT_OP_MIN_REG       = 7u,
    HIX2_ACT_OP_MAX_REG       = 8u,
    HIX2_ACT_OP_ADD           = 9u,
    HIX2_ACT_OP_PROJECT       = 10u,
    HIX2_ACT_OP_SET_BASIS     = 11u,
    HIX2_ACT_OP_NORM_PRESERVE = 12u,
    HIX2_ACT_OP_CLAMP_NORM    = 13u
};

enum Hix2ActGateFn {
    HIX2_ACT_GATE_STEP    = 0u,
    HIX2_ACT_GATE_RELU    = 1u,
    HIX2_ACT_GATE_SIGMOID = 2u,
    HIX2_ACT_GATE_CLAMP   = 3u,
    HIX2_ACT_GATE_BAND    = 4u
};

#define HIX2_ACT_FLAG_GATE_MASK              0x000Fu
#define HIX2_ACT_FLAG_EXPORT_PROBE           0x0010u
#define HIX2_ACT_FLAG_UNIT_CLAMP             0x0020u
#define HIX2_ACT_FLAG_IGNORE_ALPHA           0x0040u

#define HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA 0x0001u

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

/*
 * GLP v5 basis/set step arguments. One CTA per token; rank <= 64.
 * target_* and gate_b are [rank]; gate_w is [rank, D] or 0.
 * mix is [rank] or 0 (default 1).
 * hc_count == 0 defaults to 1; stream_conv selects SINGLE/MEAN/PER_STREAM/CONCAT.
 * Layout size is fixed at 120 bytes (4 B trailing alignment padding).
 */
struct Hix2GlpV5Args {
    uint64_t x_io_va;
    uint64_t dirs_va;
    uint64_t target_pos_va;
    uint64_t target_neg_va;
    uint64_t mix_va;
    uint64_t gate_w_va;
    uint64_t gate_b_va;
    uint64_t tok_alphas_va;
    uint64_t tok_layer_masks_va;
    float    alpha;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t stream_conv;
    uint32_t rank;
    uint32_t gate_activation;
    uint32_t gate_mode;
    uint32_t layer_idx;
    uint32_t enabled;
    uint32_t flags;
};

/*
 * Native Activation-Space Programming (ASP) instruction.
 * Layout size is fixed at 20 bytes (zero padding).
 */
struct Hix2ActProgInst {
    uint8_t  opcode;    /* Hix2ActProgOpcode */
    uint8_t  dst_reg;   /* 0..HIX2_ACT_PROG_MAX_REGS-1 */
    uint8_t  src_reg_a; /* 0..HIX2_ACT_PROG_MAX_REGS-1 */
    uint8_t  src_reg_b; /* 0..HIX2_ACT_PROG_MAX_REGS-1 */
    uint16_t vec_idx;   /* 0..n_vecs-1 */
    uint16_t aux_idx;   /* 0..n_vecs-1 */
    float    param0;    /* bias / tau / scale / const / max_norm */
    float    param1;    /* margin / probe bias / target */
    uint32_t flags;     /* HIX2_ACT_FLAG_* */
};

/*
 * Native Activation-Space Programming (ASP) kernel arguments.
 * One CTA per token (256 threads, Wave32/SIMD32).
 * Layout size is fixed at 88 bytes (4 B trailing alignment padding).
 */
struct Hix2ActProgArgs {
    uint64_t x_io_va;            /* [m_tokens, hc_rows, D] f16/f32/bf16 in-place */
    uint64_t insts_va;           /* [n_insts] Hix2ActProgInst */
    uint64_t vecs_va;            /* [n_vecs, D] f32 */
    uint64_t tok_alphas_va;      /* optional [m_tokens] f32 (0 => scalar alpha) */
    uint64_t tok_layer_masks_va; /* optional [m_tokens, 2] u64 (0 => enabled) */
    uint64_t probe_out_va;       /* optional [m_tokens, n_passes, n_insts] f32 */
    uint32_t n_insts;            /* 1..HIX2_ACT_PROG_MAX_INSTS */
    uint32_t n_vecs;             /* 0..HIX2_ACT_PROG_MAX_VECS */
    float    alpha;              /* scalar alpha when tok_alphas_va == 0 */
    uint32_t m_tokens;           /* M */
    uint32_t hidden_size;        /* D */
    uint32_t hc_count;           /* S (1 for single-stream) */
    uint32_t stream_conv;        /* Hix2GlpStreamConvention */
    uint32_t layer_idx;          /* L (< 128) */
    uint32_t flags;              /* HIX2_ACT_PROG_ARG_FLAG_* */
};

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(sizeof(struct Hix2GlpSlotControl) == 1288, "Hix2GlpSlotControl must be 1288 bytes");
static_assert(sizeof(struct Hix2GlpArgs) == 104, "Hix2GlpArgs must be 104 bytes");
static_assert(sizeof(struct Hix2GlpV5Args) == 120, "Hix2GlpV5Args must be 120 bytes");
static_assert(sizeof(struct Hix2ActProgInst) == 20, "Hix2ActProgInst must be 20 bytes");
static_assert(sizeof(struct Hix2ActProgArgs) == 88, "Hix2ActProgArgs must be 88 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct Hix2GlpSlotControl) == 1288, "Hix2GlpSlotControl must be 1288 bytes");
_Static_assert(sizeof(struct Hix2GlpArgs) == 104, "Hix2GlpArgs must be 104 bytes");
_Static_assert(sizeof(struct Hix2GlpV5Args) == 120, "Hix2GlpV5Args must be 120 bytes");
_Static_assert(sizeof(struct Hix2ActProgInst) == 20, "Hix2ActProgInst must be 20 bytes");
_Static_assert(sizeof(struct Hix2ActProgArgs) == 88, "Hix2ActProgArgs must be 88 bytes");
#endif

#ifdef __cplusplus
}
#endif
#endif /* !__METAL_VERSION__ */

#endif /* HIX2_GLP_ABI_H */
