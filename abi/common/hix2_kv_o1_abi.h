#ifndef HIX2_KV_O1_ABI_H
#define HIX2_KV_O1_ABI_H

/*
 * Shared ABI for HIX2 Clean-Room O(1) Constant-Memory KV-Cache (KirKvO1).
 * Apache-2.0 clean-room implementation from open literature:
 *   - Complementary Learning Systems two-tier memory
 *   - Delta-rule associative fast weights with trust-region update clipping
 *   - Shannon surprisal + top-2 margin intrinsic salience scoring
 *   - Compact 128-byte Bloom n-gram fingerprint & fail-closed spill guard
 */

#ifndef __METAL_VERSION__
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#endif

#define HIX2_KVO1_VERSION        1u
#define HIX2_KVO1_BLOOM_BYTES    128u
#define HIX2_KVO1_MAX_HEAD_DIM   256u
#define HIX2_KVO1_SNAPSHOT_MAGIC 0x314F564B58494831ULL /* "1HIXKVO1" LE */

#define HIX2_KVO1_SAL_FLAG_EXT_BOOST     (1u << 0)
#define HIX2_KVO1_SAL_FLAG_READ_ONLY_EMA (1u << 1)

/*
 * Single-pass salience scoring arguments (Wave32 + Metal).
 * Reads next-token logits [n_rows, vocab_size] (f32) and computes:
 *   surprisal        = max(0, logsumexp(z) - z[y_t])
 *   excess_surprisal = max(0, surprisal - H_ema)
 *   margin           = max(0, z_(1) - z_(2))
 *   salience         = w_surprisal * excess_surprisal
 *                    + w_fork * (1 / (1 + margin))
 *                    + w_ext * ext_boost
 * Note: h_ema_va[0] is updated only when n_rows == 1 and READ_ONLY_EMA is unset.
 * Layout size is fixed at 104 bytes.
 */
struct Hix2KvO1SalienceArgs {
    uint64_t logits_va;        /* [n_rows, logits_stride] f32 */
    uint64_t target_ids_va;    /* optional [n_rows] u32 (0 => use argmax token) */
    uint64_t h_ema_va;         /* optional [1] f32 baseline surprisal EMA */
    uint64_t ext_boost_va;     /* optional [n_rows] f32 external indexer boost */
    uint64_t out_salience_va;  /* [n_rows] f32 */
    uint64_t out_surprisal_va; /* optional [n_rows] f32 */
    uint64_t out_margin_va;    /* optional [n_rows] f32 */
    uint64_t out_top1_id_va;   /* optional [n_rows] u32 */
    uint32_t n_rows;
    uint32_t vocab_size;
    uint32_t logits_stride;
    uint32_t flags;
    float    w_surprisal;
    float    w_fork;
    float    w_ext;
    float    ema_alpha;
    float    eps;
    uint32_t pad0;
};

/*
 * Trust-region fast-weight delta-rule update arguments (FP16 K/V I/O, FP32 S/z master).
 * Per KV head h:
 *   phi = L2_normalize(elu(k) + 1)
 *   pred = gamma * (S[h]^T phi)
 *   err = v - pred
 *   eta_eff = (eta * ||err||_2 > trust_max_norm) ? (trust_max_norm / max(||err||_2, eps)) : eta
 *   S[h] <- gamma * S[h] + eta_eff * phi * err^T
 *   z_dot = phi^T (gamma * z[h])
 *   z[h] <- gamma * z[h] + min(eta_eff, 1.0) * (1 - z_dot) * phi
 *   err_ratio[t, h] = ||err||_2 / max(||v||_2, eps)
 * Layout size is fixed at 80 bytes.
 */
struct Hix2KvO1FwDeltaArgs {
    uint64_t k_va;           /* [n_tokens, n_kv_heads, d_k] f16 */
    uint64_t v_va;           /* [n_tokens, n_kv_heads, d_v] f16 */
    uint64_t state_s_va;     /* [n_kv_heads, d_k, d_v] f32 */
    uint64_t norm_z_va;      /* [n_kv_heads, d_k] f32 */
    uint64_t err_ratio_va;   /* optional [n_tokens, n_kv_heads] f32 */
    uint32_t n_tokens;
    uint32_t n_kv_heads;
    uint32_t d_k;            /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    uint32_t d_v;            /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    float    gamma;
    float    eta;
    float    trust_max_norm;
    float    eps;
    uint32_t flags;
    uint32_t pad0;
};

/*
 * Fast-weight retrieval and confidence-calibrated fusion with Tier 0 exact attention.
 * Per query head q_h (mapped to kv_h = q_h / (n_q_heads / n_kv_heads)):
 *   phi = L2_normalize(elu(q) + 1)
 *   z_dot = max(0, z[kv_h]^T phi)
 *   o_fw = (S[kv_h]^T phi) / (z_dot + eps)
 *   alpha_exact = sigmoid(gate_logit_h)
 *   fw_conf = z_dot / (z_dot + eps)
 *   w_fw = (1 - alpha_exact) * fw_conf
 *   o_fused = (alpha_exact * o_exact + w_fw * o_fw) / (alpha_exact + w_fw)
 * Layout size is fixed at 80 bytes.
 */
struct Hix2KvO1FwQueryFuseArgs {
    uint64_t q_va;         /* [n_q_heads, d_k] f16 */
    uint64_t state_s_va;   /* [n_kv_heads, d_k, d_v] f32 */
    uint64_t norm_z_va;    /* [n_kv_heads, d_k] f32 */
    uint64_t exact_out_va; /* [n_q_heads, d_v] f16 */
    uint64_t fused_out_va; /* [n_q_heads, d_v] f16 */
    uint64_t gate_va;      /* optional [n_q_heads] f32 logit bias (0 => gate_logit) */
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t d_k;          /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    uint32_t d_v;          /* 1..HIX2_KVO1_MAX_HEAD_DIM */
    float    gate_logit;
    float    eps;
    uint32_t flags;
    uint32_t pad0;
};

#ifndef __METAL_VERSION__
#ifdef __cplusplus
static_assert(sizeof(struct Hix2KvO1SalienceArgs) == 104, "Hix2KvO1SalienceArgs must be 104 bytes");
static_assert(sizeof(struct Hix2KvO1FwDeltaArgs) == 80, "Hix2KvO1FwDeltaArgs must be 80 bytes");
static_assert(sizeof(struct Hix2KvO1FwQueryFuseArgs) == 80, "Hix2KvO1FwQueryFuseArgs must be 80 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct Hix2KvO1SalienceArgs) == 104, "Hix2KvO1SalienceArgs must be 104 bytes");
_Static_assert(sizeof(struct Hix2KvO1FwDeltaArgs) == 80, "Hix2KvO1FwDeltaArgs must be 80 bytes");
_Static_assert(sizeof(struct Hix2KvO1FwQueryFuseArgs) == 80, "Hix2KvO1FwQueryFuseArgs must be 80 bytes");
#endif

#ifdef __cplusplus
}
#endif
#endif /* !__METAL_VERSION__ */

#endif /* HIX2_KV_O1_ABI_H */
