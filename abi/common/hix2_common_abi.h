#ifndef HIX2_COMMON_ABI_H
#define HIX2_COMMON_ABI_H

#ifndef __METAL_VERSION__
#include <stddef.h>
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_WAVE 32u

#define HIX2_DENSE_MODE_FP16  0u
#define HIX2_DENSE_MODE_W8A16 1u

/*
 * Megakernel cross-CTA barrier buffer geometry & bounded-spin abort contract.
 * Striped barrier uses 128 B-isolated cache lines for ctr/gen:
 *   g_ctr[0..7] @ words 0,32,..,224 (bytes 0..1023)
 *   m_ctr       @ word 256          (byte 1024)
 *   g_gen[0..7] @ words 0,32,..,224 (bytes 0..1023)
 * Word 256 in gen (byte offset 1024) sits on its own 128 B cacheline and holds
 * the persistent abort flag (0 = ok, 1 = grid barrier timeout, 2 = router timeout).
 * Words 257..260 hold first-writer diagnostic snapshot written on timeout.
 */
#define HIX2_MEGA_SYNC_WORDS        512u
#define HIX2_MEGA_SYNC_BYTES        (HIX2_MEGA_SYNC_WORDS * 4u)
#define HIX2_MEGA_ABORT_WORD_OFF    256u
#define HIX2_MEGA_ABORT_BYTE_OFF    (HIX2_MEGA_ABORT_WORD_OFF * 4u)
#define HIX2_MEGA_DIAG_TAG_WORD_OFF 257u
#define HIX2_MEGA_DIAG_GEN_WORD_OFF 258u
#define HIX2_MEGA_DIAG_CTR_WORD_OFF 259u
#define HIX2_MEGA_DIAG_AUX_WORD_OFF 260u
#define HIX2_MEGA_ABORT_GRID        1u
#define HIX2_MEGA_ABORT_ROUTER      2u
#define HIX2_MEGA_BARRIER_MAX_SPINS 50000000u
#define HIX2_MEGA_BARRIER_MAX_TICKS 500000000ull /* ~5s at 100MHz (< 10s waitSignal) */

struct Hix2PingArgs {
    uint64_t out_va;
    uint64_t val;
};

struct Hix2RmsNormArgs {
    uint64_t x0_va;
    uint64_t x1_va;
    uint64_t weight_va;
    uint64_t out_f16_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2DenseGemvArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_f16_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t use_slc;
};

struct Hix2MoeAccumArgs {
    uint64_t expert_outs_va;
    uint64_t topk_weights_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

struct Hix2MoeWeightedSumF32Args {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

#define HIX2_PREFILL_MAX_GEMM_SEG 6u

struct Hix2DenseGemmSeg {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_va;
    uint32_t g_begin;
    uint32_t g_end;
    uint32_t n_rows;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_f32;
};

struct Hix2DenseGemmArgs {
    struct Hix2DenseGemmSeg seg[HIX2_PREFILL_MAX_GEMM_SEG];
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t n_seg;
    uint32_t pad;
};

#define HIX2_MAX_BATCH_DECODE      8u
#define HIX2_BATCHED_DENSE_MAX_SEGS 8u

struct Hix2BatchedDenseSeg {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t w_scale_va; /* 0 = FP16 weights; non-zero = W8A16 u8-biased-128 + FP32 row scale */
    uint64_t out_va;
    uint32_t n_rows;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_f32;
};

struct Hix2BatchedDenseMultiArgs {
    struct Hix2BatchedDenseSeg segs[HIX2_BATCHED_DENSE_MAX_SEGS];
    uint32_t num_segs;
    uint32_t m_batch;
    uint32_t k_cols;
    uint32_t use_slc;
};

struct Hix2SoftcapArgmaxArgs {
    uint64_t logits_va;
    uint64_t out_tok_va;
    uint32_t vocab_size;
    float softcap;
};

struct Hix2SoftcapArgmaxValArgs {
    uint64_t logits_va;
    uint64_t out_val_va;
    uint64_t out_idx_va;
    uint32_t vocab_size;
    float softcap;
};

struct Hix2BatchedSoftcapArgmaxArgs {
    uint64_t logits_va;
    uint64_t out_tok_va;
    uint32_t m_batch;
    uint32_t vocab_size;
    float softcap;
    uint32_t pad;
};

struct Hix2SoftcapArgmaxPartArgs {
    uint64_t logits_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint32_t vocab_size;
    float softcap;
};

struct Hix2SoftcapArgmaxFinalArgs {
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint64_t out_tok_va;
    uint64_t out_val_va;
    uint32_t num_parts;
    uint32_t pad;
};

struct Hix2CopyF32Args {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t count;
    uint32_t pad;
};

struct Hix2CopyBytesU32Args {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t count_u32;
    uint32_t pad;
};

struct Hix2BatchCopyDesc {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t count_u32;
    uint32_t pad;
};

struct Hix2BatchCopyArgs {
    uint64_t descs_va;
    uint32_t num_descs;
    uint32_t pad;
};

struct Hix2SampleLogitsArgs {
    uint64_t logits_va;
    uint64_t out_tok_va;
    uint32_t vocab_size;
    uint32_t top_k;
    float softcap;
    float temperature;
    float top_p;
    float rand_u01;
};

/* -------------------------------------------------------------------------
 * Bare-Metal Single-Process TP=2,4 Push-Only P2P Collective ABI
 * ------------------------------------------------------------------------- */
enum {
    HIX2_TP_MAX_WORLD = 8u,
    HIX2_AR_FLAG_PAGE = 4096u,
    HIX2_AR_REC_LIVE  = 2u,
    HIX2_AR_REC_SEEN  = 4u,
    HIX2_P2P_FLAG_HOST_MAILBOX = 1u << 0,
    HIX2_P2P_HIER_FLAG_PRESTAGED_L1 = 1u << 8,
};

#define HIX2_AR_SLOW_MS  2000ull
#define HIX2_AR_PROBE_MS 1000ull
#define HIX2_AR_LOST_MS  10000ull
#define HIX2_AR_WAIT_MS  60000ull

struct Hix2P2pState {
    uint64_t peer_stage_va[HIX2_TP_MAX_WORLD];
    uint64_t peer_flags_va[HIX2_TP_MAX_WORLD];
    uint64_t arrive_va;
    uint64_t seq_va;
    uint64_t timeout_va;
    uint64_t report_va;
    uint64_t max_bytes;
    uint64_t wait_ticks;
    uint64_t ticks_per_ms;
    uint32_t rank;
    uint32_t world;
    uint32_t pace;
    uint32_t pad;
};

struct Hix2P2pAllReduceArgs {
    uint64_t p2p_state_va;
    uint64_t in_va;
    uint64_t out_va;
    uint32_t n_elems;
    uint32_t n_blocks;
    uint32_t dtype; /* 0 = fp16, 1 = fp32 */
    uint32_t pad;
};

struct Hix2P2pTi8PhaseArgs {
    uint64_t in_va;
    uint64_t out_va;
    uint64_t buf_va[3];   /* dst peer stages (p1) or local src peer stages (p2/p3) */
    uint64_t aux_va[3];   /* dst peer stages (p2 only) */
    uint32_t rank;
    uint32_t sg;          /* n_groups / 4 (n_elems must be multiple of 128) */
    uint64_t sc_off_b;    /* 16B-aligned offset of fp16 scales inside each slot */
}; /* 80 bytes */

struct Hix2P2pAllReduceMhcArgs {
    uint64_t p2p_state_va;
    uint64_t in_va;      /* uint16_t[n_elems] local partial delta (f16) */
    uint64_t out_va;     /* optional uint16_t[n_elems] or 0 to skip delta write */
    uint64_t res_va;     /* f16 or f32[m_tokens, 4, hidden] updated in-place */
    uint64_t gates_va;   /* float[m_tokens, 24] */
    uint32_t n_elems;    /* m_tokens * hidden */
    uint32_t n_blocks;
    uint32_t hidden;
    uint32_t res_is_f32; /* 1 = fp32 res_va, 0 = fp16 res_va */
    uint32_t pad;        /* [1:0]=wire_mode (0=coded_u4,1=i8,2=f32,3=f16_ov), [7:4]=group_size */
    uint32_t pad1;
};

struct Hix2P2pAllReducePipeArgs {
    uint64_t p2p_state_va;
    uint64_t in_va;
    uint64_t out_va;
    uint32_t n_elems;
    uint32_t n_blocks;
    uint32_t dtype;    /* 0 = fp16, 1 = fp32, 2 = bf16 */
    uint32_t n_pieces; /* >= 1 */
    uint32_t shard_off[HIX2_TP_MAX_WORLD + 1];
    uint32_t sh_max;
    uint32_t flags;    /* bit 0 = host_mailbox */
    uint32_t pad;
};

struct Hix2P2pArgmaxArgs {
    uint64_t p2p_state_va;
    uint64_t in_val_va;
    uint64_t in_idx_va;
    uint64_t out_idx_va;
    uint32_t n_rows;
    uint32_t n_blocks;
    uint32_t vocab_offset;
    uint32_t pad;
};

struct Hix2ZeroU32Args {
    uint64_t va;
    uint32_t n_words;
    uint32_t pad;
};

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIP__)
struct Hix2BlitCopyArgs {
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t nbytes;
};
#endif

typedef struct {
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t nbytes;
    uint64_t flags;   /* reserved (0) */
} Hix2BlitDesc; /* 32 bytes */

typedef struct {
    uint64_t descs_va;   /* pointer to Hix2BlitDesc[max_descs] */
    uint64_t count_va;   /* 0 => copy max_descs entries; non-zero => device reads uint32_t count = min(*count_va, max_descs) */
    uint32_t max_descs;
    uint32_t pad;
} Hix2BlitBatchArgs; /* 24 bytes */

enum {
    HIX2_AQL_CHAIN_MAX_M = 64u,
    HIX2_AQL_CHAIN_FLAG_NONE = 0u,
    HIX2_AQL_CHAIN_FLAG_WAIT = 1u << 0,
    HIX2_AQL_CHAIN_FLAG_DONE = 1u << 1,
};

struct Hix2AqlChainTicket {
    uint64_t counter_va;
    uint64_t wait_target;
    uint32_t flags;
    uint32_t pad;
};

enum {
    HIX2_METAL_PIXEL_NV12_FULL_601 = 0u,
    HIX2_METAL_PIXEL_NV12_VIDEO_709 = 1u,
    HIX2_METAL_PIXEL_BGRA8 = 2u,
    HIX2_METAL_PIXEL_NV12_FULL_709 = 3u,
    HIX2_METAL_PIXEL_NV12_VIDEO_601 = 4u,
};

enum {
    HIX2_METAL_FILTER_BILINEAR = 0u,
    HIX2_METAL_FILTER_AREA_3X3 = 1u,
};

typedef struct {
    uint64_t dst_va;       /* FP16 patch buffer OR RGB u8 output buffer */
    uint32_t src_w;        /* decoded surface width */
    uint32_t src_h;        /* decoded surface height */
    uint32_t dst_w;        /* target resized width (multiple of 32 for patchify) */
    uint32_t dst_h;        /* target resized height (multiple of 32 for patchify) */
    uint32_t pixel_format; /* HIX2_METAL_PIXEL_* */
    uint32_t t_mode;       /* 0 = write both temporal slots, 1 = write t0 only, 2 = write t1 only */
    uint32_t filter_mode;  /* 0 = single TMU bilinear, 1 = 3x3 antialiased TMU taps */
    uint32_t pad0;
    float mean[3];         /* normalized [0,1] channel mean, e.g. {0.5, 0.5, 0.5} */
    float inv_std[3];      /* normalized [0,1] inverse std, e.g. {2.0, 2.0, 2.0} */
} Hix2MetalVisionPrepArgs; /* 64 bytes */

/* -------------------------------------------------------------------------
 * Wave C2 (K3 P1): MPK-style 1-wave device-side step-scheduler epilogue ABI
 * Cacheline-split 128 B state so host polls complete_seq/done_flag on line 1
 * without false sharing against step counters/config on line 0.
 * ------------------------------------------------------------------------- */
enum {
    HIX2_MPK_NO_STOP_TOKEN = 0xFFFFFFFFu,
    HIX2_MPK_STEP_FLAG_NONE = 0u,
    HIX2_MPK_STEP_FLAG_PATCH_KERNARGS = 1u << 0,
    HIX2_MPK_STEP_FLAG_SET_ACTIVE_K = 1u << 1,
};

enum {
    HIX2_MPK_STATUS_OK = 0u,
    HIX2_MPK_STATUS_BYPASSED_CU_MASK = 1u,
    HIX2_MPK_STATUS_DONE_EOS = 2u,
    HIX2_MPK_STATUS_DONE_MAX_LEN = 3u,
    HIX2_MPK_STATUS_DONE_ALREADY = 4u,
    HIX2_MPK_STATUS_OVERFLOW = 5u,
};

struct Hix2MpkStepState {
    /* Cacheline 0 (bytes 0..63): step state, bounds, and patch targets */
    uint32_t pos;                    /* offset  0: next token position after commit */
    uint32_t seq_len;                /* offset  4: next step seq_len (pos + 1 + active_k when running, pos when done) */
    uint32_t active_k;               /* offset  8: active speculative draft depth (clamped) */
    uint32_t max_k;                  /* offset 12: upper bound on active_k */
    uint32_t max_seq_len;            /* offset 16: hard sequence length limit (0 = unbounded) */
    uint32_t stop_token;             /* offset 20: EOS/stop token id (HIX2_MPK_NO_STOP_TOKEN disables) */
    uint32_t last_token;             /* offset 24: most recently committed/emitted token id */
    uint32_t accepted_tokens;        /* offset 28: tokens committed this step (0 treated as 1) */
    uint32_t target_active_k;        /* offset 32: requested next active_k */
    uint32_t cu_mask_full_residency; /* offset 36: non-zero ONLY when 100% resident in active CU mask */
    uint32_t flags;                  /* offset 40: HIX2_MPK_STEP_FLAG_* */
    uint32_t reserved0;              /* offset 44: explicit pad */
    uint64_t patch_pos_va;           /* offset 48: optional AqlGraph kernarg pos_u32 VA */
    uint64_t patch_seq_len_va;       /* offset 56: optional AqlGraph kernarg seq_len_u32 VA */

    /* Cacheline 1 (bytes 64..127): host-polled completion & termination */
    uint64_t complete_seq;           /* offset 64: monotonic wrap-free step counter */
    uint32_t done_flag;              /* offset 72: 0 = running, 1 = terminated */
    uint32_t status;                 /* offset 76: HIX2_MPK_STATUS_* */
    uint64_t patch_active_k_va;      /* offset 80: optional AqlGraph kernarg spec_active_k_u32 VA */
    uint32_t reserved1[10];          /* offset 88..127: explicit pad to 128 B */
};

struct Hix2MpkStepEpilogueArgs {
    uint64_t state_va;
};

#ifdef __cplusplus
}

static_assert(sizeof(Hix2BlitDesc) == 32, "Hix2BlitDesc size");
static_assert(sizeof(Hix2AqlChainTicket) == 24, "Hix2AqlChainTicket size");
static_assert(sizeof(Hix2P2pAllReducePipeArgs) == 88, "Hix2P2pAllReducePipeArgs size");
static_assert(sizeof(Hix2P2pAllReduceMhcArgs) == 64, "Hix2P2pAllReduceMhcArgs size");
static_assert(sizeof(Hix2MetalVisionPrepArgs) == 64, "Hix2MetalVisionPrepArgs size");
static_assert(sizeof(Hix2MpkStepState) == 128, "Hix2MpkStepState size");
static_assert(alignof(Hix2MpkStepState) == 8, "Hix2MpkStepState align");
static_assert(sizeof(Hix2MpkStepEpilogueArgs) == 8, "Hix2MpkStepEpilogueArgs size");
static_assert(alignof(Hix2MpkStepEpilogueArgs) == 8, "Hix2MpkStepEpilogueArgs align");
#ifndef __METAL_VERSION__
static_assert(offsetof(Hix2MpkStepState, cu_mask_full_residency) == 36, "Hix2MpkStepState cu_mask_full_residency offset");
static_assert(offsetof(Hix2MpkStepState, patch_pos_va) == 48, "Hix2MpkStepState patch_pos_va offset");
static_assert(offsetof(Hix2MpkStepState, patch_seq_len_va) == 56, "Hix2MpkStepState patch_seq_len_va offset");
static_assert(offsetof(Hix2MpkStepState, complete_seq) == 64, "Hix2MpkStepState complete_seq cacheline split");
static_assert(offsetof(Hix2MpkStepState, done_flag) == 72, "Hix2MpkStepState done_flag offset");
static_assert(offsetof(Hix2MpkStepState, status) == 76, "Hix2MpkStepState status offset");
static_assert(offsetof(Hix2MpkStepState, patch_active_k_va) == 80, "Hix2MpkStepState patch_active_k_va offset");
#else
static_assert(__builtin_offsetof(Hix2MpkStepState, cu_mask_full_residency) == 36, "Hix2MpkStepState cu_mask_full_residency offset");
static_assert(__builtin_offsetof(Hix2MpkStepState, patch_pos_va) == 48, "Hix2MpkStepState patch_pos_va offset");
static_assert(__builtin_offsetof(Hix2MpkStepState, patch_seq_len_va) == 56, "Hix2MpkStepState patch_seq_len_va offset");
static_assert(__builtin_offsetof(Hix2MpkStepState, complete_seq) == 64, "Hix2MpkStepState complete_seq cacheline split");
static_assert(__builtin_offsetof(Hix2MpkStepState, done_flag) == 72, "Hix2MpkStepState done_flag offset");
static_assert(__builtin_offsetof(Hix2MpkStepState, status) == 76, "Hix2MpkStepState status offset");
static_assert(__builtin_offsetof(Hix2MpkStepState, patch_active_k_va) == 80, "Hix2MpkStepState patch_active_k_va offset");
#endif
#elif !defined(__METAL_VERSION__)
_Static_assert(sizeof(struct Hix2MpkStepState) == 128, "Hix2MpkStepState size");
_Static_assert(_Alignof(struct Hix2MpkStepState) == 8, "Hix2MpkStepState align");
_Static_assert(offsetof(struct Hix2MpkStepState, cu_mask_full_residency) == 36, "Hix2MpkStepState cu_mask_full_residency offset");
_Static_assert(offsetof(struct Hix2MpkStepState, complete_seq) == 64, "Hix2MpkStepState complete_seq cacheline split");
_Static_assert(offsetof(struct Hix2MpkStepState, done_flag) == 72, "Hix2MpkStepState done_flag offset");
_Static_assert(offsetof(struct Hix2MpkStepState, status) == 76, "Hix2MpkStepState status offset");
_Static_assert(sizeof(struct Hix2MpkStepEpilogueArgs) == 8, "Hix2MpkStepEpilogueArgs size");
#endif

#endif /* HIX2_COMMON_ABI_H */
