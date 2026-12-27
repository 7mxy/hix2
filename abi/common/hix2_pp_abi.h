#ifndef HIX2_PP_ABI_H
#define HIX2_PP_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Pipeline Parallel (PP=N) Wave32 P2P Stage Handoff ABI
 * ------------------------------------------------------------------------- */
enum {
    HIX2_PP_MAX_STAGES        = 16u,
    HIX2_PP_MAX_SLOTS         = 2u,
    HIX2_PP_FLAG_NONE         = 0u,
    HIX2_PP_FLAG_HOST_FALLBACK = 1u << 0, /* coherent host-pinned / SDMA fallback */
    HIX2_PP_FLAG_TOKEN_RETURN  = 1u << 1, /* last stage -> stage 0 token-ID writeback */
    HIX2_PP_FLAG_STREAM_NT     = 1u << 2, /* non-temporal 128b PCIe WC streaming stores */
};

struct Hix2PpHandoffArgs {
    uint64_t src_va;          /* push: local activation/token src; wait_recv: local staging slot */
    uint64_t dst_stage_va;    /* push: peer BAR/host slot; wait_recv: local dst (0 => zero-copy wait) */
    uint64_t dst_flag_va;     /* peer/host release doorbell uint32_t address (push / token_writeback) */
    uint64_t local_flag_va;   /* local acquire doorbell uint32_t address (wait_recv) */
    uint64_t local_arrive_va; /* local multi-CTA arrival counter array (push release / wait wake) */
    uint64_t p2p_state_va;    /* optional Hix2P2pState* for timeout/abort reporting (0 => defaults) */
    uint64_t wait_ticks;      /* optional timeout override in wall-clock ticks (0 => default) */
    uint32_t n_bytes;         /* exact payload byte count ([M, H] * elem_bytes or n_toks * 4) */
    uint32_t seq;             /* monotonically increasing micro-batch doorbell sequence ID */
    uint32_t slot;            /* double-buffer slot index (0..HIX2_PP_MAX_SLOTS-1) */
    uint32_t n_blocks;        /* gridDim.x */
    uint32_t flags;           /* HIX2_PP_FLAG_* */
    uint32_t pad;
}; /* 80 bytes */

#ifdef __cplusplus
}

#ifndef __METAL_VERSION__
static_assert(sizeof(Hix2PpHandoffArgs) == 80, "Hix2PpHandoffArgs size");
#endif
#endif

#endif /* HIX2_PP_ABI_H */
