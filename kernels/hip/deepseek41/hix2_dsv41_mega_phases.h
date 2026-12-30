#pragma once

// DeepSeek-V4.1 HI2 HIX2-KIR Persistent Megakernel Phase Helpers (Stages 0..8)
// Strictly Wave32, zero flat_load_/flat_store_, zero v_movrel, dynamic dims from ABI descriptors.
// Uses hoisted hix2_mega_p2p_sync_fused from hix2_mega_sync.h (5s timeout + kHix2MegaAbortBit).
// Single unified HI2 v6 dispatch helper (`ds41_v6_gemv_site`) keeps ALL 39 CID decoders
// instantiated ONCE per entrypoint -> small .hsaco, fast I-cache, SGPR <= 96, VGPR <= 128.

#ifndef HIX2_V6_GENERIC_LANE_NOUNROLL
#define HIX2_V6_GENERIC_LANE_NOUNROLL 1
#endif

#include "deepseek41/hix2_dsv41_mega_abi.h"
#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v6.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"
#include "hix2_mega_sample.h"
#include "hix2_mega_sync.h"
#include "hix2_p2p_common.h"

namespace ds41_mega {

static constexpr uint32_t kWaveSize = static_cast<uint32_t>(hix2_kir::kTargetArch.wave_size);
static constexpr uint32_t kWaves = 8u;
static constexpr uint32_t kThreads = kWaves * kWaveSize;
static constexpr bool kUseSlcMall = (hix2_kir::kTargetArch.l3_infinity_cache_mb > 0);
static constexpr uint32_t kSkipEid = 0xFFFFFFFFu;
static constexpr uint32_t kRadixP1Bins = 4096u; // bits [31:20] -> 16 KiB LDS
static constexpr uint32_t kRadixP2Bins = 1024u; // bits [19:10] -> 4 KiB LDS

enum SliceKind : int {
    kSliceAll = HIX2_DS41_SLICE_ALL,
    kSliceSeg0 = HIX2_DS41_SLICE_SEG0,
    kSliceSeg1 = HIX2_DS41_SLICE_SEG1,
    kSliceSeg2 = HIX2_DS41_SLICE_SEG2,
    kSliceDynamic = HIX2_DS41_SLICE_RANGE,
};

enum V6Site : uint32_t {
    kSiteQkv = 0u,      // fused wq_a + wkv + optional idx_wproj (SLC on L3 targets)
    kSiteWqB = 1u,      // wq_b + inline partial YaRN RoPE
    kSiteCompPool = 2u, // comp_wkv + optional comp_wgate
    kSiteIdxWk = 3u,    // idx_wk
    kSiteIdxWqB = 4u,   // idx_wq_b + inline partial YaRN RoPE
    kSiteWoA = 5u,      // grouped wo_a with split-K=2
    kSiteWoB = 6u,      // wo_b + NT P2P epilogue push
    kSiteSharedW13 = 7u,// shared w1+w3+clamped_swiglu (supports TP=2 1152=9*128)
    kSiteMoeW13 = 8u,   // routed MoE w1+w3+clamped_swiglu (EP skip aware)
    kSiteMoeW2 = 9u,    // routed MoE w2 + shared w2
    kSiteLmHead = 10u,  // optional HI2 v6 lm_head with inline top-1
};

enum PhaseId : uint32_t {
    kPhEmbed = 0u,
    kPhEngram = 1u,
    kPhAttnMhcPart = 2u,
    kPhAttnMhcNorm = 3u,
    kPhV6Dispatch = 4u, // SINGLE unified HI2 v6 GEMV call site!
    kPhQrKvPrep = 5u,
    kPhCompPoolReduce = 6u,
    kPhCompNormPrep = 7u,
    kPhCompIdxNormRope = 8u,
    kPhIdxScore = 9u,
    kPhIdxTopk = 10u,
    kPhMlaSplitK = 11u,
    kPhMlaReduce = 12u,
    kPhWoAPrep = 13u,
    kPhWoQuant = 14u,
    kPhAr1Combine = 15u,
    kPhFfnMhcPart = 16u,
    kPhFfnMhcNorm = 17u,
    kPhRouterScore = 18u,
    kPhRouterSelect = 19u,
    kPhMoeQuant = 20u,
    kPhMoeAccumPush = 21u,
    kPhAr2Combine = 22u,
    kPhFinalCollapse = 23u,
    kPhLmHeadDense = 24u,
    kPhLmFinish = 25u,
    kPhDone = 26u,
    kPhArHierHop1 = 27u,
    kPhArHierHop2 = 28u,
    kPhArHierHop3 = 29u,
    kPhAr1Push = 30u,
};

template <uint32_t MaxM>
union MegaSmem {
    float red[kWaves];
    struct {
        float proj[25];
        float red[kWaves];
    } mhc;
    struct {
        float red[kWaves][16][(MaxM <= 4u) ? MaxM : 4u]; // <= 2 KiB
        float acc_hi[kWaves][(MaxM > 4u) ? (MaxM - 4u) : 1u][kWaveSize]; // <= 4 KiB
        uint32_t m_off[kWaves][16]; // 512 B (16-tile metadata prefetch)
        uint8_t m_cid[kWaves][16];  // 128 B (16-tile metadata prefetch)
        uint32_t grp_n;
        uint32_t grp_max_cnt;
        uint32_t v6_active_jobs;
        uint32_t v6_sub_iters;
        uint32_t v6_wpr;
        uint32_t v6_m_inner_lim;
        uint32_t v6_job_step;
        uint32_t v6_n_iters;
        uint32_t grp_eid[HIX2_DS41_MEGA_MAX_M * 8u];
        uint32_t grp_cnt[HIX2_DS41_MEGA_MAX_M * 8u];
        uint32_t grp_xr_lo[HIX2_DS41_MEGA_MAX_M * 8u];
        uint32_t grp_xr_hi[HIX2_DS41_MEGA_MAX_M * 8u];
        uint32_t grp_op_lo[HIX2_DS41_MEGA_MAX_M * 8u];
        uint32_t grp_op_hi[HIX2_DS41_MEGA_MAX_M * 8u];
        // Per-wave running top-1 for tokens >= 4 in single-pass kSiteLmHead (no extra LDS vs topk.hist).
        float lm_hi_val[kWaves][(MaxM > 4u) ? (MaxM - 4u) : 1u][16];
        uint32_t lm_hi_idx[kWaves][(MaxM > 4u) ? (MaxM - 4u) : 1u][16];
    } gemv;
    struct {
        alignas(16) uint2 s_q[32][32]; // 8 KiB
        float s_w[32];
    } idx_sc;
    struct {
        uint32_t hist[kRadixP1Bins]; // 16 KiB
        uint32_t scan[kWaves];
        uint32_t prefix;
        uint32_t rem_k;
        uint32_t thresh;
        uint32_t emit;
    } topk;
    struct {
        alignas(16) union {
            uint2 s_k[8][128]; // 8 KiB
            struct {
                uint32_t k_i8[8][128]; // 4 KiB
                uint32_t k_meta[8][16]; // 512 B
            } i8;
        } u;
        uint8_t s_valid[8];
        float s_red[kWaves];
    } mla;
    struct {
        float s_score[512];
        float s_choice[512];
        float s_val[kWaves];
        uint32_t s_idx[kWaves];
    } router;
    struct {
        float s_val[kWaves];
        uint32_t s_idx[kWaves];
        float acc_hi[kWaves][(MaxM > 4u) ? (MaxM - 4u) : 1u][kWaveSize]; // <= 4 KiB
        float hi_bv[kWaves][(MaxM > 4u) ? (MaxM - 4u) : 1u];
        uint32_t hi_bi[kWaves][(MaxM > 4u) ? (MaxM - 4u) : 1u];
        float tp_val[MaxM];
        uint32_t tp_in_idx[MaxM];
        uint32_t tp_out_idx[MaxM];
        uint32_t timed_out;
    } lm;
};

struct MegaLoopState {
    uint64_t state_va;
    uint64_t seen_seq;
    uint64_t t0_clk;
    uint64_t p2p_timeout_ticks;
    uint32_t step_gen;
    uint32_t cta;
    uint32_t mega_ctas;
    uint32_t phase;
    uint32_t v6_site;
    uint32_t v6_next_phase;
    uint32_t layer_idx;
    uint32_t layer_end;
    uint32_t cmd;
    uint32_t pos_start;
    uint32_t m_tokens;
    uint32_t pkt_flags;
    uint32_t slice_kind;
    uint32_t slice_flags;
    uint32_t has_prev;
    uint32_t engram_buf_idx;
    uint32_t run_lm;
    uint32_t need_full_logits;
    uint32_t lm_n_out;
    uint32_t p2p_seq_ar1;
    uint32_t p2p_seq_ar2;
    uint32_t p2p_ar1_active;
    uint32_t p2p_ar2_active;
    uint32_t ar_is_ar2;
    uint32_t comp_new_rows;
    uint32_t tokens[HIX2_DS41_MEGA_MAX_M];
};

__device__ __forceinline__ float exp_f32(float x) {
    return (x < -88.0f) ? 0.0f : hw_exp2_f32(x * HIX2_LOG2E);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp_f32(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -12.0f) return exp_f32(x);
    return logf(1.0f + exp_f32(x));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) {
        return __uint_as_float(0x7FC00000u | (static_cast<uint32_t>(b & 0x80u) << 24));
    }
    const uint16_t raw = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return hix2_h_bits2f(raw) * 256.0f;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return __uint_as_float(0x7FC00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Pure streaming NT store (slc only, no glc flag so it is never confused with a release flag).
// All peer writes are explicitly drained by `s_waitcnt_vscnt null, 0` in `hix2_mega_p2p_sync_fused`.
__device__ __forceinline__ void store_nt_u4(G_PTR(uint4) p, uint4 v) {
    hix2_kir::store_nt_u4(
        reinterpret_cast<G_PTR(hix2_kir::kir_u32x4_vec)>(p),
        hix2_kir::kir_u32x4_vec{ v.x, v.y, v.z, v.w });
}

__device__ __forceinline__ void store_nt_u16_scalar(G_PTR(uint16_t) p, uint16_t v) {
    hix2_kir::store_nt_u16(p, v);
}

__device__ __forceinline__ float rope_freq(
    uint32_t pair_i,
    uint32_t rope_dim,
    float theta,
    uint32_t orig_max_pos,
    float factor,
    float beta_fast,
    float beta_slow,
    bool compressed) {
    const float rd = static_cast<float>(rope_dim);
    float freq = powf(theta, -static_cast<float>(2u * pair_i) / rd);
    if (compressed && orig_max_pos > 0u) {
        constexpr float kPi = 3.14159265358979323846f;
        const float ltheta = logf(theta);
        const float lorig = logf(static_cast<float>(orig_max_pos) / (beta_fast * 2.0f * kPi));
        const float hiorig = logf(static_cast<float>(orig_max_pos) / (beta_slow * 2.0f * kPi));
        const float low = fmaxf(floorf(rd * lorig / (2.0f * ltheta)), 0.0f);
        const float high = fminf(ceilf(rd * hiorig / (2.0f * ltheta)), rd - 1.0f);
        const float ramp = fminf(fmaxf((static_cast<float>(pair_i) - low) / fmaxf(high - low, 1.0e-3f), 0.0f), 1.0f);
        const float smooth = 1.0f - ramp;
        freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
    }
    return freq;
}

__device__ __forceinline__ void prof_mark(uint64_t prof_va, uint32_t bucket, uint32_t cta, uint32_t tid) {
    if (prof_va != 0ull && cta == 0u && tid == 0u) {
        const uint64_t now = gpu_wall_clock64();
        G_PTR(uint64_t) p = reinterpret_cast<G_PTR(uint64_t)>(prof_va);
        if (bucket < 31u) p[bucket] += now - p[31];
        p[31] = now;
    }
}

__device__ __forceinline__ uint64_t resolve_timeout_ticks(G_CPTR(Hix2Ds41MegaState) st) {
    if (st->p2p_wait_ticks != 0ull) return st->p2p_wait_ticks;
    if (st->p2p_state_va == 0ull) return HIX2_DS41_MEGA_TIMEOUT_MS * 100000ull;
    return hix2_p2p_mega_wait_ticks(reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va));
}

__device__ __forceinline__ G_CPTR(Hix2Ds41MegaLayerDesc) layer_ptr(G_CPTR(Hix2Ds41MegaState) st, uint32_t li) {
    uint32_t stride = static_cast<uint32_t>(sizeof(Hix2Ds41MegaLayerDesc));
    return reinterpret_cast<G_CPTR(Hix2Ds41MegaLayerDesc)>(
        hix2_uniform_u64<false>(st->layers_va + static_cast<uint64_t>(li) * static_cast<uint64_t>(stride)));
}

__device__ __forceinline__ float block_sum_256_safe(float v, uint32_t wave, uint32_t lane, float* s_red) {
    return hix2_kir::block_sum_f32<kThreads>(v, wave * kWaveSize + lane, s_red);
}

__device__ __forceinline__ float reduce_max_256(float v, uint32_t wave, uint32_t lane, float* s_red) {
    return hix2_kir::block_max_f32<kThreads>(v, wave * kWaveSize + lane, s_red);
}

// ---------------------------------------------------------------------------
// Stage 0: Embed gather, Engram wait+dequant+wkv+gate, Redundant Sinkhorn-20 mHC
// ---------------------------------------------------------------------------

__device__ __forceinline__ void phase_embed_gather(
    G_CPTR(Hix2Ds41MegaState) st,
    const MegaLoopState& lp,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t h = st->hidden_size;
    const uint32_t hc = st->hc_count;
    const bool emb_bf16 = (st->state_flags & HIX2_DS41_ST_EMBED_BF16) != 0u;
    G_CPTR(uint16_t) emb_base = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_va);
    G_PTR(float) res_base = reinterpret_cast<G_PTR(float)>(st->res_va);
    const uint32_t total = lp.m_tokens * h;
    const uint32_t gstride = mega_ctas * kThreads;
    for (uint32_t idx = cta * kThreads + tid; idx < total; idx += gstride) {
        const uint32_t m = idx / h;
        const uint32_t d = idx - m * h;
        const uint32_t tok = lp.tokens[m];
        const uint16_t raw = emb_base[static_cast<uint64_t>(tok) * h + d];
        const float fv = emb_bf16 ? hix2_bf16_bits2f(raw) : hix2_h_bits2f(raw);
        G_PTR(float) dst = res_base + static_cast<uint64_t>(m) * hc * h + d;
        for (uint32_t s = 0u; s < hc; ++s) {
            dst[static_cast<uint64_t>(s) * h] = fv;
        }
    }
}

__device__ __forceinline__ void phase_engram_wait_cta0(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    const MegaLoopState& lp,
    uint32_t cta,
    uint32_t tid,
    uint32_t* s_step_gen,
    uint64_t timeout_ticks) {
    const bool allow_no = ((st->state_flags & HIX2_DS41_ST_ALLOW_NO_ENGRAM) != 0u) ||
                          ((lp.pkt_flags & HIX2_DS41_PKT_FLAG_ALLOW_NO_ENGRAM) != 0u);
    const bool already_ready = (lp.pkt_flags & HIX2_DS41_PKT_FLAG_ENGRAM_READY) != 0u;
    if (allow_no || already_ready || st->engram_ready_sigs_va == 0ull) return;
    if (cta == 0u && tid == 0u) {
        G_CPTR(uint64_t) sigs = reinterpret_cast<G_CPTR(uint64_t)>(st->engram_ready_sigs_va);
        const uint64_t want = lp.seen_seq;
        const uint64_t t0 = gpu_wall_clock64();
        uint32_t spins = 0u;
        while (__hip_atomic_load(
                   const_cast<G_PTR(uint64_t)>(&sigs[lay->engram_slot]),
                   __ATOMIC_ACQUIRE,
                   __HIP_MEMORY_SCOPE_SYSTEM) < want) {
            if (++spins > 8u) __builtin_amdgcn_s_sleep(1);
            if ((spins & 0xFFu) == 0u) {
                if ((gpu_wall_clock64() - t0) > timeout_ticks) {
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                    G_PTR(uint32_t) gen_p = reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va);
                    hix2_mega_record_abort(
                        gen_p,
                        HIX2_MEGA_ABORT_GRID,
                        0xFFFFu,
                        cta,
                        hix2_load_u32_glc(gen_p),
                        hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(st->barrier_ctr_va)),
                        lay->engram_slot);
                    *s_step_gen |= kHix2MegaAbortBit;
                    break;
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void phase_engram_dequant_f8(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    const MegaLoopState& lp,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t b = lp.engram_buf_idx & 1u;
    const uint64_t rq_va = lay->engram_raw_q_va[b];
    const uint64_t rsc_va = lay->engram_raw_sc_va[b];
    if (rq_va == 0ull || rsc_va == 0ull) return;
    const uint32_t n_rows = lp.m_tokens * lay->engram_n_hash_cols;
    const uint32_t hd = lay->engram_head_dim;
    const uint32_t n_sc = hd >> 5;
    G_CPTR(uint8_t) raw_q = reinterpret_cast<G_CPTR(uint8_t)>(rq_va);
    G_CPTR(uint8_t) raw_sc = reinterpret_cast<G_CPTR(uint8_t)>(rsc_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(st->engram_emb_va);
    for (uint32_t row = cta; row < n_rows; row += mega_ctas) {
        G_CPTR(uint8_t) qr = raw_q + static_cast<uint64_t>(row) * hd;
        G_CPTR(uint8_t) sr = raw_sc + static_cast<uint64_t>(row) * n_sc;
        G_PTR(uint16_t) dr = out + static_cast<uint64_t>(row) * hd;
        for (uint32_t d = tid; d < hd; d += kThreads) {
            dr[d] = hix2_f2h_bits(e4m3_to_f32(qr[d]) * ue8m0_to_f32(sr[d >> 5]));
        }
    }
}

__device__ __forceinline__ void phase_engram_wkv_mxfp8(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    const MegaLoopState& lp,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane) {
    if (lay->engram_wkv_q_va == 0ull || lay->engram_wkv_sc_va == 0ull) return;
    const uint32_t n_rows_total = (st->hc_count + 1u) * st->hidden_size;
    const bool sharded = ((lay->flags & HIX2_DS41_LAY_ENGRAM_WKV_SHARDED) != 0u) && (st->tp_world > 1u);
    const uint32_t n_rows_loc = sharded ? (n_rows_total / st->tp_world) : n_rows_total;
    const uint32_t row_off = sharded ? (st->tp_rank * n_rows_loc) : 0u;
    const uint32_t k_cols = lay->engram_n_hash_cols * lay->engram_head_dim;
    const uint32_t gs = (st->mxfp_group_size != 0u) ? st->mxfp_group_size : 32u;
    const uint32_t n_grp = (k_cols + gs - 1u) / gs;
    const uint32_t global_wave = cta * kWaves + wave;
    const uint32_t total_waves = mega_ctas * kWaves;
    G_CPTR(uint8_t) wq = reinterpret_cast<G_CPTR(uint8_t)>(lay->engram_wkv_q_va);
    G_CPTR(uint8_t) ws = reinterpret_cast<G_CPTR(uint8_t)>(lay->engram_wkv_sc_va);
    G_CPTR(uint16_t) emb = reinterpret_cast<G_CPTR(uint16_t)>(st->engram_emb_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(st->engram_kv_va);
    const uint32_t tot_jobs = lp.m_tokens * n_rows_loc;
    for (uint32_t job = global_wave; job < tot_jobs; job += total_waves) {
        const uint32_t m = job / n_rows_loc;
        const uint32_t r = job - m * n_rows_loc;
        G_CPTR(uint16_t) er = emb + static_cast<uint64_t>(m) * k_cols;
        G_CPTR(uint8_t) wr = wq + static_cast<uint64_t>(r) * k_cols;
        G_CPTR(uint8_t) sr = ws + static_cast<uint64_t>(r) * n_grp;
        float acc = 0.0f;
        for (uint32_t k = lane; k < k_cols; k += kWaveSize) {
            acc = fmaf(hix2_h_bits2f(er[k]), e4m3_to_f32(wr[k]) * ue8m0_to_f32(sr[k / gs]), acc);
        }
        acc = hix2_wave_sum_f32(acc);
        if (lane == 0u) out[static_cast<uint64_t>(m) * n_rows_total + row_off + r] = hix2_f2h_bits(acc);
    }
}

__device__ __forceinline__ void phase_engram_gate_add(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    const MegaLoopState& lp,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    if (lay->engram_qk_weight_va == 0ull) return;
    const uint32_t h = st->hidden_size;
    const uint32_t hc = st->hc_count;
    const uint32_t kv_stride = (hc + 1u) * h;
    const uint32_t tot_jobs = lp.m_tokens * hc;
    for (uint32_t job = cta; job < tot_jobs; job += mega_ctas) {
        const uint32_t m = job / hc;
        const uint32_t c = job - m * hc;
        G_PTR(float) res = reinterpret_cast<G_PTR(float)>(st->res_va) +
                           (static_cast<uint64_t>(m) * hc + c) * h;
        G_CPTR(uint16_t) key = reinterpret_cast<G_CPTR(uint16_t)>(st->engram_kv_va) +
                               static_cast<uint64_t>(m) * kv_stride + static_cast<uint64_t>(c) * h;
        G_CPTR(uint16_t) val = reinterpret_cast<G_CPTR(uint16_t)>(st->engram_kv_va) +
                               static_cast<uint64_t>(m) * kv_stride + static_cast<uint64_t>(hc) * h;
        G_CPTR(float) qkw = reinterpret_cast<G_CPTR(float)>(lay->engram_qk_weight_va) +
                            static_cast<uint64_t>(c) * h;
        float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
        for (uint32_t d = tid; d < h; d += kThreads) {
            const float hv = res[d];
            const float kv = hix2_h_bits2f(key[d]);
            h_sq = fmaf(hv, hv, h_sq);
            k_sq = fmaf(kv, kv, k_sq);
            dot = fmaf(hv * kv, qkw[d], dot);
        }
        const float th = block_sum_256_safe(h_sq, wave, lane, s_red);
        const float tk = block_sum_256_safe(k_sq, wave, lane, s_red);
        const float td = block_sum_256_safe(dot, wave, lane, s_red);
        const float inv_d = 1.0f / static_cast<float>(h);
        const float rstd = rsqrtf(th * inv_d + st->rms_eps) * rsqrtf(tk * inv_d + st->rms_eps);
        const float dnorm = td * rstd * st->inv_sqrt_hidden;
        const float mag = sqrtf(fmaxf(fabsf(dnorm), st->engram_clamp));
        const float gate = sigmoid_f32((dnorm < 0.0f) ? -mag : mag);
        if (gate != 0.0f) {
            for (uint32_t d = tid; d < h; d += kThreads) {
                res[d] = fmaf(gate, hix2_h_bits2f(val[d]), res[d]);
            }
        }
    }
}

__device__ __forceinline__ void phase_dspark_tap_capture(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    if (st->dspark_taps_va == 0ull ||
        (lay->flags & HIX2_DS41_LAY_DSPARK_TAP) == 0u || st->dspark_n_taps == 0u) return;
    const uint32_t h = st->hidden_size;
    const uint32_t hc = st->hc_count;
    const float f_hc = static_cast<float>(hc);
    const uint32_t n_taps = st->dspark_n_taps;
    const uint32_t tap_idx = lay->pad0;
    G_CPTR(float) res_base = reinterpret_cast<G_CPTR(float)>(st->res_va);
    G_PTR(float) out_base = reinterpret_cast<G_PTR(float)>(st->dspark_taps_va);
    for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
        G_CPTR(float) rm = res_base + static_cast<uint64_t>(m) * hc * h;
        G_PTR(float) om = out_base + (static_cast<uint64_t>(m) * n_taps + tap_idx) * h;
        for (uint32_t d = tid; d < h; d += kThreads) {
            float sum = 0.0f;
            for (uint32_t c = 0u; c < hc; ++c) {
                sum += rm[static_cast<uint64_t>(c) * h + d];
            }
            om[d] = sum / f_hc;
        }
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void phase_mhc_proj_part(
    G_CPTR(Hix2Ds41MegaState) st,
    uint64_t fn_va,
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    const uint32_t dim4 = st->hidden_size * st->hc_count;
    const uint32_t dim4_v4 = dim4 >> 2;
    const bool aligned = ((dim4 & 3u) == 0u);
    G_CPTR(float) fn = reinterpret_cast<G_CPTR(float)>(fn_va);
    G_PTR(float) part = reinterpret_cast<G_PTR(float)>(st->mhc_part_va);
    constexpr uint32_t kTileM = (MaxM <= 4u) ? MaxM : 4u;
    // Read fn[r] ONCE per <=4-token sub-batch (no dynamic acc[m] -> zero v_movrel/scratch).
    for (uint32_t r = cta; r < 25u; r += mega_ctas) {
        if (r == 24u) {
            for (uint32_t m = 0u; m < m_tokens; ++m) {
                G_CPTR(float) res = reinterpret_cast<G_CPTR(float)>(st->res_va) + static_cast<uint64_t>(m) * dim4;
                float a = 0.0f;
                if (aligned) {
                    G_CPTR(float4) r4 = reinterpret_cast<G_CPTR(float4)>(res);
                    for (uint32_t i = tid; i < dim4_v4; i += kThreads) {
                        const float4 v = r4[i];
                        a = fmaf(v.x, v.x, a);
                        a = fmaf(v.y, v.y, a);
                        a = fmaf(v.z, v.z, a);
                        a = fmaf(v.w, v.w, a);
                    }
                } else {
                    for (uint32_t c = tid; c < dim4; c += kThreads) {
                        const float v = res[c];
                        a = fmaf(v, v, a);
                    }
                }
                const float sum = block_sum_256_safe(a, wave, lane, s_red);
                if (tid == 0u) part[static_cast<uint64_t>(m) * 25u + r] = sum;
            }
        } else {
            G_CPTR(float) fr = fn + static_cast<uint64_t>(r) * dim4;
            for (uint32_t m_base = 0u; m_base < m_tokens; m_base += kTileM) {
                float acc[kTileM];
                #pragma unroll
                for (uint32_t tm = 0u; tm < kTileM; ++tm) acc[tm] = 0.0f;
                if (aligned) {
                    G_CPTR(float4) f4 = reinterpret_cast<G_CPTR(float4)>(fr);
                    for (uint32_t i = tid; i < dim4_v4; i += kThreads) {
                        const float4 w = f4[i];
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            const uint32_t m = m_base + tm;
                            if (m < m_tokens) {
                                const float4 v = reinterpret_cast<G_CPTR(float4)>(
                                    reinterpret_cast<G_CPTR(float)>(st->res_va) + static_cast<uint64_t>(m) * dim4)[i];
                                acc[tm] = fmaf(v.x, w.x, acc[tm]);
                                acc[tm] = fmaf(v.y, w.y, acc[tm]);
                                acc[tm] = fmaf(v.z, w.z, acc[tm]);
                                acc[tm] = fmaf(v.w, w.w, acc[tm]);
                            }
                        }
                    }
                } else {
                    for (uint32_t c = tid; c < dim4; c += kThreads) {
                        const float w = fr[c];
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            const uint32_t m = m_base + tm;
                            if (m < m_tokens) {
                                const float v = reinterpret_cast<G_CPTR(float)>(st->res_va)[static_cast<uint64_t>(m) * dim4 + c];
                                acc[tm] = fmaf(v, w, acc[tm]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                    const uint32_t m = hix2_uniform_u32<false>(m_base + tm);
                    if (m < m_tokens) {
                        const float sum = block_sum_256_safe(acc[tm], wave, lane, s_red);
                        if (tid == 0u) part[static_cast<uint64_t>(m) * 25u + r] = sum;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void mhc_sinkhorn20_redundant(
    G_CPTR(Hix2Ds41MegaState) st,
    uint64_t base_va,
    uint64_t scale_va,
    uint64_t out_gates_va,
    uint32_t m,
    uint32_t tid,
    float* s_proj) {
    const uint32_t dim4 = st->hidden_size * st->hc_count;
    G_CPTR(float) part = reinterpret_cast<G_CPTR(float)>(st->mhc_part_va) + static_cast<uint64_t>(m) * 25u;
    if (tid < 25u) s_proj[tid] = part[tid];
    __syncthreads();
    if (tid == 0u) {
        G_CPTR(float) base = reinterpret_cast<G_CPTR(float)>(base_va);
        G_CPTR(float) scale = reinterpret_cast<G_CPTR(float)>(scale_va);
        const float r_inv = rsqrtf(s_proj[24] / static_cast<float>(dim4) + st->rms_eps);
        const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
        const float hc_eps = st->hc_eps;
        float pre_post[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pre_post[i] = sigmoid_f32(fmaf(s_proj[i] * r_inv, s0, base[i])) + hc_eps;
            pre_post[i + 4] = 2.0f * sigmoid_f32(fmaf(s_proj[i + 4] * r_inv, s1, base[i + 4]));
        }
        float comb[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float hi = -__builtin_huge_valf();
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int at = i * 4 + j;
                const float v = fmaf(s_proj[at + 8] * r_inv, s2, base[at + 8]);
                comb[at] = v;
                hi = fmaxf(hi, v);
            }
            float denom = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = exp_f32(comb[i * 4 + j] - hi);
                comb[i * 4 + j] = e;
                denom += e;
            }
            const float inv_d = 1.0f / denom;
            #pragma unroll
            for (int j = 0; j < 4; ++j) comb[i * 4 + j] = comb[i * 4 + j] * inv_d + hc_eps;
        }
        const uint32_t iters = st->hc_sinkhorn_iters;
        for (uint32_t it = 0u; it < iters; ++it) {
            if (it != 0u) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float id = 1.0f / ((comb[i * 4] + comb[i * 4 + 2]) + (comb[i * 4 + 1] + comb[i * 4 + 3]) + hc_eps);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) comb[i * 4 + j] *= id;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float id = 1.0f / ((comb[j] + comb[8 + j]) + (comb[4 + j] + comb[12 + j]) + hc_eps);
                #pragma unroll
                for (int i = 0; i < 4; ++i) comb[i * 4 + j] *= id;
            }
        }
        G_PTR(float) og = reinterpret_cast<G_PTR(float)>(out_gates_va) + static_cast<uint64_t>(m) * 24u;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { s_proj[k] = pre_post[k]; og[k] = pre_post[k]; }
        #pragma unroll
        for (int k = 0; k < 16; ++k) { s_proj[8 + k] = comb[k]; og[8 + k] = comb[k]; }
    }
    __syncthreads();
}

__device__ __forceinline__ void phase_rmsnorm_fwht_i8_row(
    uint64_t x_va,
    uint64_t norm_w_va,
    bool w_is_bf16,
    bool do_pre_mix,
    bool has_prev,
    const float* pm_g,
    uint64_t out_f16_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t dim,
    uint32_t hc_count,
    uint32_t row_idx,
    uint32_t col_off,
    uint32_t rot_in,
    uint32_t seed,
    float eps,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    const uint32_t tiles = dim >> 7;
    G_CPTR(float) x32 = reinterpret_cast<G_CPTR(float)>(x_va) +
                        static_cast<uint64_t>(row_idx) * (do_pre_mix ? (hc_count * dim) : dim);
    G_CPTR(uint16_t) x16 = reinterpret_cast<G_CPTR(uint16_t)>(x_va) + static_cast<uint64_t>(row_idx) * dim;
    G_CPTR(uint16_t) w = reinterpret_cast<G_CPTR(uint16_t)>(norm_w_va);
    G_PTR(uint16_t) o16 = (out_f16_va != 0ull)
        ? (reinterpret_cast<G_PTR(uint16_t)>(out_f16_va) + static_cast<uint64_t>(row_idx) * dim)
        : nullptr;
    G_PTR(int8_t) oi8 = (out_i8_va != 0ull)
        ? (reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(row_idx) * dim)
        : nullptr;
    G_PTR(float) osc = (out_sc_va != 0ull)
        ? (reinterpret_cast<G_PTR(float)>(out_sc_va) + static_cast<uint64_t>(row_idx))
        : nullptr;

    auto load_x4 = [&](uint32_t col0, float (&xv)[4]) __attribute__((always_inline)) {
        if (do_pre_mix) {
            if (has_prev && pm_g != nullptr) {
                xv[0] = xv[1] = xv[2] = xv[3] = 0.0f;
                for (uint32_t s = 0u; s < hc_count && s < 4u; ++s) {
                    const float4 r = *reinterpret_cast<G_CPTR(float4)>(x32 + static_cast<uint64_t>(s) * dim + col0);
                    const float g = pm_g[s];
                    xv[0] = fmaf(g, r.x, xv[0]);
                    xv[1] = fmaf(g, r.y, xv[1]);
                    xv[2] = fmaf(g, r.z, xv[2]);
                    xv[3] = fmaf(g, r.w, xv[3]);
                }
            } else {
                const float4 r0 = *reinterpret_cast<G_CPTR(float4)>(x32 + col0);
                xv[0] = r0.x; xv[1] = r0.y; xv[2] = r0.z; xv[3] = r0.w;
            }
        } else {
            const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(x16 + col0);
            hix2_unpack_h2_word(xp.x, xv[0], xv[1]);
            hix2_unpack_h2_word(xp.y, xv[2], xv[3]);
        }
    };
    auto load_w4 = [&](uint32_t col0, float (&wv)[4]) __attribute__((always_inline)) {
        const uint2 wp = *reinterpret_cast<G_CPTR(uint2)>(w + col0);
        if (w_is_bf16) {
            wv[0] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x & 0xFFFFu));
            wv[1] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.x >> 16));
            wv[2] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y & 0xFFFFu));
            wv[3] = hix2_bf16_bits2f(static_cast<uint16_t>(wp.y >> 16));
        } else {
            hix2_unpack_h2_word(wp.x, wv[0], wv[1]);
            hix2_unpack_h2_word(wp.y, wv[2], wv[3]);
        }
    };

    float sq = 0.0f;
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4];
        load_x4(col0, xv);
        sq = fmaf(xv[0], xv[0], sq);
        sq = fmaf(xv[1], xv[1], sq);
        sq = fmaf(xv[2], xv[2], sq);
        sq = fmaf(xv[3], xv[3], sq);
    }
    const float rms_inv = rsqrtf(block_sum_256_safe(sq, wave, lane, s_red) / static_cast<float>(dim) + eps);

    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float xv[4], wv[4];
        load_x4(col0, xv);
        load_w4(col0, wv);
        const uint16_t h0 = hix2_f2h_bits(xv[0] * rms_inv * wv[0]);
        const uint16_t h1 = hix2_f2h_bits(xv[1] * rms_inv * wv[1]);
        const uint16_t h2 = hix2_f2h_bits(xv[2] * rms_inv * wv[2]);
        const uint16_t h3 = hix2_f2h_bits(xv[3] * rms_inv * wv[3]);
        if (o16 != nullptr) {
            *reinterpret_cast<G_PTR(uint2)>(o16 + col0) = make_uint2(
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
        }
        if (oi8 != nullptr) {
            float f[4] = {
                hix2_h_bits2f(h0) * hix2_rademacher_sign(seed, col_off + col0 + 0u),
                hix2_h_bits2f(h1) * hix2_rademacher_sign(seed, col_off + col0 + 1u),
                hix2_h_bits2f(h2) * hix2_rademacher_sign(seed, col_off + col0 + 2u),
                hix2_h_bits2f(h3) * hix2_rademacher_sign(seed, col_off + col0 + 3u),
            };
            if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
            local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
        }
    }
    if (oi8 == nullptr) {
        __syncthreads();
        return;
    }
    const float tok_am = reduce_max_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u && osc != nullptr) osc[0] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        if (o16 != nullptr) {
            // Read normalized FP16 outputs from o16 so in-place (x_va == out_f16_va) never double-applies rms_inv * wv.
            const uint2 hp = *reinterpret_cast<G_CPTR(uint2)>(o16 + col0);
            hix2_unpack_h2_word(hp.x, f[0], f[1]);
            hix2_unpack_h2_word(hp.y, f[2], f[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] *= hix2_rademacher_sign(seed, col_off + col0 + static_cast<uint32_t>(i));
            }
        } else {
            float xv[4], wv[4];
            load_x4(col0, xv);
            load_w4(col0, wv);
            f[0] = hix2_round_f16_f(xv[0] * rms_inv * wv[0]) * hix2_rademacher_sign(seed, col_off + col0 + 0u);
            f[1] = hix2_round_f16_f(xv[1] * rms_inv * wv[1]) * hix2_rademacher_sign(seed, col_off + col0 + 1u);
            f[2] = hix2_round_f16_f(xv[2] * rms_inv * wv[2]) * hix2_rademacher_sign(seed, col_off + col0 + 2u);
            f[3] = hix2_round_f16_f(xv[3] * rms_inv * wv[3]) * hix2_rademacher_sign(seed, col_off + col0 + 3u);
        }
        if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        *reinterpret_cast<G_PTR(uint32_t)>(oi8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
    __syncthreads();
}

__device__ __forceinline__ void phase_fwht_quant_f16_row(
    uint64_t x_f16_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t dim,
    uint32_t row_in,
    uint32_t row_out,
    uint32_t col_off,
    uint32_t rot_in,
    uint32_t seed,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red,
    uint32_t row_stride = 0u) {
    const uint32_t tiles = dim >> 7;
    const uint32_t st = (row_stride > 0u) ? row_stride : dim;
    G_CPTR(uint16_t) xr = reinterpret_cast<G_CPTR(uint16_t)>(x_f16_va) + static_cast<uint64_t>(row_in) * st;
    G_PTR(int8_t) oi8 = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(row_out) * st;
    G_PTR(float) osc = reinterpret_cast<G_PTR(float)>(out_sc_va) + static_cast<uint64_t>(row_out);
    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(xr + col0);
        float f[4];
        hix2_unpack_h2_word(xp.x, f[0], f[1]);
        hix2_unpack_h2_word(xp.y, f[2], f[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] *= hix2_rademacher_sign(seed, col_off + col0 + static_cast<uint32_t>(i));
        }
        if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = reduce_max_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) osc[0] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(xr + col0);
        float f[4];
        hix2_unpack_h2_word(xp.x, f[0], f[1]);
        hix2_unpack_h2_word(xp.y, f[2], f[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[i] *= hix2_rademacher_sign(seed, col_off + col0 + static_cast<uint32_t>(i));
        }
        if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        *reinterpret_cast<G_PTR(uint32_t)>(oi8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

__device__ __forceinline__ void phase_swiglu_fwht_quant_f16_row(
    uint64_t gate_f16_va,
    uint64_t up_f16_va,
    uint64_t out_i8_va,
    uint64_t out_sc_va,
    uint32_t dim,
    uint32_t row_in,
    uint32_t row_out,
    uint32_t col_off,
    uint32_t rot_in,
    uint32_t seed,
    float lim,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red,
    uint32_t row_stride = 0u) {
    const uint32_t tiles = dim >> 7;
    const uint32_t st = (row_stride > 0u) ? row_stride : dim;
    G_CPTR(uint16_t) gr = reinterpret_cast<G_CPTR(uint16_t)>(gate_f16_va) + static_cast<uint64_t>(row_in) * st;
    G_CPTR(uint16_t) ur = reinterpret_cast<G_CPTR(uint16_t)>(up_f16_va) + static_cast<uint64_t>(row_in) * st;
    G_PTR(int8_t) oi8 = reinterpret_cast<G_PTR(int8_t)>(out_i8_va) + static_cast<uint64_t>(row_out) * st;
    G_PTR(float) osc = reinterpret_cast<G_PTR(float)>(out_sc_va) + static_cast<uint64_t>(row_out);
    auto load4 = [&](uint32_t col0, float (&f)[4]) __attribute__((always_inline)) {
        const uint2 gp = *reinterpret_cast<G_CPTR(uint2)>(gr + col0);
        const uint2 up = *reinterpret_cast<G_CPTR(uint2)>(ur + col0);
        float gv[4], uv[4];
        hix2_unpack_h2_word(gp.x, gv[0], gv[1]);
        hix2_unpack_h2_word(gp.y, gv[2], gv[3]);
        hix2_unpack_h2_word(up.x, uv[0], uv[1]);
        hix2_unpack_h2_word(up.y, uv[2], uv[3]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g = gv[i];
            float u = uv[i];
            if (lim > 0.0f) {
                g = fminf(g, lim);
                u = fminf(fmaxf(u, -lim), lim);
            }
            f[i] = hix2_round_f16_f(silu_f32(g) * u) * hix2_rademacher_sign(seed, col_off + col0 + static_cast<uint32_t>(i));
        }
    };
    float local_am = 0.0f;
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        float f[4];
        load4(t * 128u + lane * 4u, f);
        if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
    const float tok_am = reduce_max_256(local_am, wave, lane, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) osc[0] = tok_am * (1.0f / 127.0f);
    for (uint32_t t = wave; t < tiles; t += kWaves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        float f[4];
        load4(col0, f);
        if (rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
        *reinterpret_cast<G_PTR(uint32_t)>(oi8 + col0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
    }
}

__device__ __forceinline__ void phase_rope_partial_row(
    uint64_t x_va,
    uint32_t m_tokens,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t start_pos,
    uint32_t pos_stride,
    bool inverse,
    bool compressed,
    uint32_t orig_max_pos,
    float theta,
    float factor,
    float beta_fast,
    float beta_slow,
    uint32_t global_wave,
    uint32_t total_waves,
    uint32_t lane) {
    const uint32_t half_r = rope_dim >> 1;
    const uint32_t tot_jobs = m_tokens * n_heads;
    const uint32_t at0 = head_dim - rope_dim;
    G_PTR(uint16_t) base = reinterpret_cast<G_PTR(uint16_t)>(x_va);
    for (uint32_t job = global_wave; job < tot_jobs; job += total_waves) {
        const uint32_t m = job / n_heads;
        if (lane < half_r) {
            const float freq = rope_freq(lane, rope_dim, theta, orig_max_pos, factor, beta_fast, beta_slow, compressed);
            float s = 0.0f, c = 0.0f;
            sincosf(static_cast<float>(start_pos + m * pos_stride) * freq, &s, &c);
            if (inverse) s = -s;
            G_PTR(uint16_t) row = base + static_cast<uint64_t>(job) * head_dim + at0 + 2u * lane;
            const float x0 = hix2_h_bits2f(row[0]);
            const float x1 = hix2_h_bits2f(row[1]);
            row[0] = hix2_f2h_bits(x0 * c - x1 * s);
            row[1] = hix2_f2h_bits(x0 * s + x1 * c);
        }
    }
}

// ---------------------------------------------------------------------------
// Batched Wave32-Cooperative HI2 v6 Tile Evaluator (decodes each 16x16 tile ONCE
// for all m=1..MaxM tokens, coalesced loads, ZERO 16x redundant decodes, ZERO 6x HBM re-reads!)
// ---------------------------------------------------------------------------

// NBIO-friendly P2P push order (matches #315 p2p_allreduce.hip kOff={1,3,2} for world==4).
__device__ __forceinline__ uint32_t ds41_p2p_push_peer_idx(uint32_t rank, uint32_t world, uint32_t step) {
    if (world == 4u) {
        static constexpr uint32_t kOff[3] = { 1u, 3u, 2u };
        return rank ^ kOff[step - 1u];
    }
    return ((world & (world - 1u)) == 0u)
        ? (rank ^ step)
        : ((rank + step < world) ? (rank + step) : (rank + step - world));
}

__device__ __forceinline__ uint32_t unpack_grp_u8(uint32_t lo, uint32_t hi, uint32_t idx) {
    const uint32_t w = (idx < 4u) ? lo : hi;
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

__device__ __forceinline__ uint32_t ds41_p2p_hier_topo_cfg(G_CPTR(Hix2Ds41MegaState) st) {
    return (st->state_flags & HIX2_DS41_ST_HIER_GROUP_MASK) >> (HIX2_DS41_ST_HIER_GROUP_SHIFT - 4u);
}

__device__ __forceinline__ void ds41_p2p_flat_push_u4(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t seq,
    uint32_t u4_idx,
    uint4 pk) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va);
    const uint32_t world = ps->world;
    if (world <= 1u) return;
    const uint32_t rank = ps->rank;
    const uint64_t dst_off4 = (static_cast<uint64_t>(seq & 1u) * world + rank) * (ps->max_bytes >> 4);
    if ((ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u) {
        G_PTR(uint4) self_st4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[rank]) + dst_off4;
        store_nt_u4(&self_st4[u4_idx], pk);
    } else {
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
            G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
            store_nt_u4(&peer4[u4_idx], pk);
        }
    }
}

__device__ __forceinline__ uint32_t p2p_pick_ar_mode(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t m_tokens) {
    if (st->p2p_state_va == 0ull) return 0u;
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va);
    const uint32_t world = ps->world;
    if (world <= 1u) return 0u;
    const uint32_t h = st->hidden_size;
    const uint32_t n_elems = m_tokens * h;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const bool aligned8 = ((h & 7u) == 0u) && (((st->routed_out_va | st->shared_out_va | st->delta_va) & 15ull) == 0ull);
    const uint32_t topo_cfg = ds41_p2p_hier_topo_cfg(st);
    // Use 1-hop flat P2P AR (1 barrier/AR vs 3) for small decode/verify payloads (m=1..8).
    if (!host_mb && aligned8 && topo_cfg != 0u && world >= 4u && (world & 1u) == 0u && n_elems >= 65536u) {
        const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, ps->rank, topo_cfg);
        if (topo.group_size >= 2u &&
            (topo.group_size & (topo.group_size - 1u)) == 0u &&
            (n_elems % (topo.group_size * 8u)) == 0u) {
            const uint32_t chunk_elems = n_elems / topo.group_size;
            const uint64_t half_slot = (ps->max_bytes >> 1) & ~15ull;
            if (static_cast<uint64_t>(chunk_elems) * 4ull <= half_slot) {
                return 2u; // exact-FP32 3-hop hierarchical P2P AR (Hop1 fused into producer)
            }
        }
    }
    return 1u; // 1-hop vectorized uint4 flat P2P AR
}

__device__ __forceinline__ uint32_t pick_waves_per_rt(uint32_t n_rt_jobs, uint32_t n_kt_hint, uint32_t total_waves) {
    if (n_rt_jobs == 0u || n_kt_hint < 4u) return 1u;
    uint32_t best_w = 1u;
    uint32_t best_cost = ((n_rt_jobs + total_waves - 1u) / total_waves) * n_kt_hint;
    for (uint32_t w = 2u; w <= kWaves && n_kt_hint >= (w << 2); w <<= 1) {
        const uint32_t rts_per_cta = kWaves / w;
        const uint32_t eff_rt_slots = (total_waves / kWaves) * rts_per_cta;
        const uint32_t iters = (n_rt_jobs + eff_rt_slots - 1u) / eff_rt_slots;
        const uint32_t kt_per_w = (n_kt_hint + w - 1u) / w;
        const uint32_t cost = iters * kt_per_w;
        // Require >=6.25% wave-cost win to amortize wpr>1 LDS reduction barriers.
        if (cost * 16u < best_cost * 15u) {
            best_cost = cost;
            best_w = w;
        }
    }
    return best_w;
}

__device__ __forceinline__ uint32_t ds41_v6_load_u32_slc(G_CPTR(uint32_t) p) {
#if defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
    if constexpr (kUseSlcMall) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

// Compact DeepSeek-V4.1 HI2-2.8bpw Wave32-cooperative tile decoder.
// Specializes the hot CID set {1, 2, 5, 6, 17, 33, 23} and drops unused {9,10,18,20,25,27}
// inline arms so sgpr<=96 / vgpr<=128 stay green without falling into generic nounroll loops.
__device__ __forceinline__ void ds41_v6_decode_tile_w32(
    G_CPTR(Hix2Hi2V6Desc) desc,
    bool has_cb3,
    bool is_soa,
    G_CPTR(uint32_t) tile_ptr,
    int cid,
    uint32_t lane,
    uint32_t tile_stride,
    uint32_t& q0_out,
    uint32_t& q1_out) {
    uint32_t ln = lane;
    asm volatile("" : "+v"(ln));
    const uint32_t lo_off = is_soa ? (ln * tile_stride) : ln;
    if (cid == 5) {
        const uint32_t w_lo = (ln < 22u) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
        hix2_v6_decode_cid5_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 6) {
        const uint32_t w_lo = (ln < 24u) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
        hix2_v6_decode_cid6_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 2) {
        const uint32_t w_lo = (ln < 20u) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
        hix2_v6_decode_cid2_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 1) {
        const uint32_t w_lo = (ln < 16u) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
        hix2_v6_decode_cid1_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 33) {
        const uint32_t w_lo = (ln < 18u) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
        hix2_v6_decode_cid33_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 17 && !has_cb3) {
        const uint32_t w_lo = (ln < 26u) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
        hix2_v6_decode_cid17_pre(ln, w_lo, q0_out, q1_out);
        return;
    }
    if (cid == 23) {
        if (is_soa) {
            q0_out = ds41_v6_load_u32_slc(tile_ptr + static_cast<size_t>(2u * ln) * tile_stride);
            q1_out = ds41_v6_load_u32_slc(tile_ptr + static_cast<size_t>(2u * ln + 1u) * tile_stride);
        } else {
            q0_out = ds41_v6_load_u32_slc(tile_ptr + 2u * ln);
            q1_out = ds41_v6_load_u32_slc(tile_ptr + 2u * ln + 1u);
        }
        return;
    }
    const Hix2V6CodeMeta meta = hix2_v6_code_meta(cid);
    const uint32_t nw = static_cast<uint32_t>(meta.n_words);
    const uint32_t w_lo = (ln < nw) ? ds41_v6_load_u32_slc(tile_ptr + lo_off) : 0u;
    const uint32_t w_hi = (32u + ln < nw)
        ? ds41_v6_load_u32_slc(tile_ptr + (is_soa ? (static_cast<size_t>(32u + ln) * tile_stride) : static_cast<size_t>(32u + ln)))
        : 0u;
    hix2_v6_decode_tile_coop_w32_generic_w_fn(
        [&]() __attribute__((always_inline)) { return desc; },
        has_cb3, cid, ln, w_lo, w_hi, q0_out, q1_out);
}

template <uint32_t TileM, uint32_t MaxM>
__device__ __forceinline__ void v6_eval_tile_m(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t rt,
    G_CPTR(uint32_t) x_base_u32,
    uint32_t x_stride_u32,
    uint32_t m_base,
    uint32_t m_cnt_all,
    bool is_grouped,
    uint32_t xr_lo,
    uint32_t xr_hi,
    uint32_t wave,
    uint32_t lane,
    uint32_t k_step,
    uint32_t k_off,
    float (&acc_out)[TileM],
    MegaSmem<MaxM>& smem) {
    constexpr uint32_t kExtraM = (MaxM > TileM) ? (MaxM - TileM) : 0u;
    constexpr bool kRegAccEx = (kExtraM > 0u && kExtraM <= 2u);
    const uint32_t m_cnt_lo = (m_cnt_all < TileM) ? m_cnt_all : TileM;
    #pragma unroll
    for (uint32_t tm = 0u; tm < TileM; ++tm) acc_out[tm] = 0.0f;
    float acc_ex[kRegAccEx ? kExtraM : 1u];
    if constexpr (kRegAccEx) {
        #pragma unroll
        for (uint32_t ex = 0u; ex < kExtraM; ++ex) acc_ex[ex] = 0.0f;
    } else if constexpr (kExtraM > 0u) {
        if (m_cnt_all > TileM) {
            #pragma unroll 1
            for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                if (TileM + ex < m_cnt_all) smem.gemv.acc_hi[wave][ex][lane] = 0.0f;
            }
        }
    }

    const uint32_t n_kt = desc->k_cols >> 4;
    if (k_off >= n_kt) return;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    const int u_cid = desc->uniform_cid;
    const uint32_t nw_soa = desc->n_words;
    const uint32_t tile_stride = is_soa ? n_kt : 1u;
    const bool has_bs = (desc->blk_scale_va != 0ull) && (desc->blk_k > 0u) && (desc->k_cols >= desc->blk_k);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);

    // Single-loop 16-tile LDS metadata batch; re-read cold blk_* fields inside
    // the rare has_bs branch so verify_* keeps sgpr<=96 and 0v/0s on ROCm 7.14.
    uint32_t slot = 0u;
    for (uint32_t kt = k_off; kt < n_kt; kt += k_step) {
        if (!is_soa && slot == 0u) {
            uint8_t raw_c = 0u;
            uint32_t raw_o = 0u;
            if (lane < 16u) {
                const uint32_t kt_l = kt + lane * k_step;
                if (kt_l < n_kt) {
                    const uint32_t tid_l = rt * n_kt + kt_l;
                    raw_c = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va)[tid_l];
                    raw_o = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va)[tid_l];
                }
            }
            if (lane < 16u) {
                smem.gemv.m_cid[wave][lane] = raw_c;
                smem.gemv.m_off[wave][lane] = raw_o;
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
        const int cid = is_soa ? u_cid : static_cast<int>(smem.gemv.m_cid[wave][slot]);
        G_CPTR(uint32_t) tp = is_soa
            ? (codes + (static_cast<uint64_t>(rt) * nw_soa) * n_kt + kt)
            : (codes + smem.gemv.m_off[wave][slot]);
        slot = (slot + 1u) & 15u;
        uint32_t q0 = 0u, q1 = 0u;
        ds41_v6_decode_tile_w32(desc, has_cb3, is_soa, tp, cid, lane, tile_stride, q0, q1);
        float bs = 1.0f;
        if (has_bs) {
            const uint32_t blk_k_b = desc->blk_k;
            const uint32_t n_blk_b = desc->k_cols / blk_k_b;
            const uint32_t row_b = rt * 16u + (lane >> 1);
            bs = hix2_h_bits2f(
                reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va)[static_cast<uint64_t>(row_b) * n_blk_b + (kt * 16u) / blk_k_b]);
        }
        const uint32_t xk_off = kt * 4u + (lane & 1u) * 2u;
        #pragma unroll
        for (uint32_t tm = 0u; tm < TileM; ++tm) {
            if (tm < m_cnt_lo) {
                const uint32_t m_abs = m_base + tm;
                const uint32_t xr = is_grouped ? unpack_grp_u8(xr_lo, xr_hi, m_abs) : m_abs;
                const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(
                    x_base_u32 + static_cast<uint64_t>(xr) * x_stride_u32 + xk_off);
                int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
                d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                acc_out[tm] = has_bs ? fmaf(static_cast<float>(d), bs, acc_out[tm]) : (acc_out[tm] + static_cast<float>(d));
            }
        }
        if constexpr (kRegAccEx) {
            if (m_cnt_all > TileM) {
                #pragma unroll
                for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                    if (TileM + ex < m_cnt_all) {
                        const uint32_t m_abs = m_base + TileM + ex;
                        const uint32_t xr = is_grouped ? unpack_grp_u8(xr_lo, xr_hi, m_abs) : m_abs;
                        const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(
                            x_base_u32 + static_cast<uint64_t>(xr) * x_stride_u32 + xk_off);
                        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
                        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                        acc_ex[ex] = has_bs
                            ? fmaf(static_cast<float>(d), bs, acc_ex[ex])
                            : (acc_ex[ex] + static_cast<float>(d));
                    }
                }
            }
        } else if constexpr (kExtraM > 0u) {
            if (m_cnt_all > TileM) {
                #pragma unroll 1
                for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                    if (TileM + ex < m_cnt_all) {
                        const uint32_t m_abs = m_base + TileM + ex;
                        const uint32_t xr = is_grouped ? unpack_grp_u8(xr_lo, xr_hi, m_abs) : m_abs;
                        const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(
                            x_base_u32 + static_cast<uint64_t>(xr) * x_stride_u32 + xk_off);
                        int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
                        d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
                        const float cur = smem.gemv.acc_hi[wave][ex][lane];
                        smem.gemv.acc_hi[wave][ex][lane] = has_bs
                            ? fmaf(static_cast<float>(d), bs, cur)
                            : (cur + static_cast<float>(d));
                    }
                }
            }
        }
    }
    if constexpr (kRegAccEx) {
        if (m_cnt_all > TileM) {
            #pragma unroll
            for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                if (TileM + ex < m_cnt_all) {
                    smem.gemv.acc_hi[wave][ex][lane] = hix2_dpp_add_step<1>(acc_ex[ex]);
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t tm = 0u; tm < TileM; ++tm) {
        if (tm < m_cnt_lo) {
            acc_out[tm] = hix2_dpp_add_step<1>(acc_out[tm]);
        }
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void build_moe_unique_groups(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t m_tokens,
    MegaSmem<MaxM>& smem) {
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        const uint32_t tk = st->top_k;
        const uint32_t pairs = m_tokens * tk;
        const uint32_t n_exp_loc = st->n_experts_local;
        G_CPTR(int32_t) rids = reinterpret_cast<G_CPTR(int32_t)>(st->router_ids_va);
        uint32_t n_grp = 0u;
        uint32_t max_c = 0u;
        const uint32_t cap = HIX2_DS41_MEGA_MAX_M * 8u;
        for (uint32_t p = 0u; p < pairs && n_grp < cap; ++p) {
            const uint32_t eid = static_cast<uint32_t>(rids[p]);
            if (eid == kSkipEid || eid >= n_exp_loc) continue;
            const uint32_t m = p / tk;
            uint32_t found = kSkipEid;
            if (pairs <= cap) {
                for (uint32_t g = 0u; g < n_grp; ++g) {
                    if (smem.gemv.grp_eid[g] == eid && smem.gemv.grp_cnt[g] < MaxM) {
                        found = g;
                        break;
                    }
                }
            }
            if (found != kSkipEid) {
                const uint32_t c = smem.gemv.grp_cnt[found];
                if (c < 4u) {
                    smem.gemv.grp_xr_lo[found] |= (m << (c * 8u));
                    smem.gemv.grp_op_lo[found] |= (p << (c * 8u));
                } else {
                    smem.gemv.grp_xr_hi[found] |= (m << ((c - 4u) * 8u));
                    smem.gemv.grp_op_hi[found] |= (p << ((c - 4u) * 8u));
                }
                const uint32_t nc = c + 1u;
                smem.gemv.grp_cnt[found] = nc;
                if (nc > max_c) max_c = nc;
            } else {
                smem.gemv.grp_eid[n_grp] = eid;
                smem.gemv.grp_cnt[n_grp] = 1u;
                smem.gemv.grp_xr_lo[n_grp] = m;
                smem.gemv.grp_xr_hi[n_grp] = 0u;
                smem.gemv.grp_op_lo[n_grp] = p;
                smem.gemv.grp_op_hi[n_grp] = 0u;
                n_grp += 1u;
                if (max_c == 0u) max_c = 1u;
            }
        }
        smem.gemv.grp_n = n_grp;
        smem.gemv.grp_max_cnt = max_c;
    }
    __syncthreads();
}

// Unified batched dispatcher: handles ALL HI2 v6 sites with ONE single `v6_eval_tile_m` call site!
// Each wave cooperates on a 16x16 weight tile ONCE across all m=1..MaxM tokens (or grouped MoE pairs).
template <bool IsTp, uint32_t MaxM>
__device__ __forceinline__ void phase_v6_dispatch_site(
    const MegaLoopState& lp,
    MegaSmem<MaxM>& smem) {
    constexpr uint32_t kTileM = (MaxM <= 4u) ? MaxM : 4u;
    constexpr uint32_t kExtraM = (MaxM > kTileM) ? (MaxM - kTileM) : 0u;
    static_assert(offsetof(decltype(smem.gemv), grp_n) >= sizeof(smem.red),
                  "smem.gemv.grp_* must not alias smem.red used in kPhMoeQuant");
    static_assert(offsetof(decltype(smem.gemv), lm_hi_val) >=
                      offsetof(decltype(smem.lm), s_idx) + sizeof(smem.lm.s_idx),
                  "smem.gemv.lm_hi_* must not alias smem.lm.s_val/s_idx");
    static_assert(sizeof(smem.gemv) <= sizeof(smem.topk),
                  "smem.gemv must fit inside existing MegaSmem topk footprint");
    const uint32_t site_s = hix2_uniform_u32<false>(lp.v6_site);
    // kSiteMoeW2 reuses grp_* built for kSiteMoeW13 (kPhMoeQuant only touches smem.red).
    if (site_s == kSiteMoeW13 || site_s == kSiteSharedW13) {
        build_moe_unique_groups<MaxM>(
            reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va)),
            hix2_uniform_u32<false>(lp.m_tokens),
            smem);
    }
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        uint32_t active_jobs_v = 0u;
        uint32_t sub_iters = 1u;
        G_CPTR(Hix2Ds41MegaState) st = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(lp.state_va);
        const uint32_t site = lp.v6_site;
        const uint32_t li = lp.layer_idx;
        G_CPTR(Hix2Ds41MegaLayerDesc) lay = (site == kSiteLmHead) ? nullptr : layer_ptr(st, li);
        const uint32_t mc = lp.mega_ctas;
        const uint32_t mc_w = mc * kWaves;
        const uint32_t h = st->hidden_size;
        const uint32_t og = st->o_groups_local;
        const uint32_t o_rank = st->o_lora_rank;
        const uint32_t pos_start = lp.pos_start;
        const uint32_t m_tokens = lp.m_tokens;
        uint32_t n_kt_hint = h >> 4;
        uint32_t m_inner_lim_u = m_tokens;

        if (site == kSiteQkv) {
            const uint32_t n_rt_q = (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wq_a_desc_va)->r_total + 15u) >> 4;
            const uint32_t n_rt_kv = (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wkv_desc_va)->r_total + 15u) >> 4;
            const uint32_t n_rt_idx = ((lay->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u && lay->idx_wproj_desc_va != 0ull)
                ? ((reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->idx_wproj_desc_va)->r_total + 15u) >> 4)
                : 0u;
            active_jobs_v = n_rt_q + n_rt_kv + n_rt_idx;
        } else if (site == kSiteWqB) {
            active_jobs_v = (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wq_b_desc_va)->r_total + 15u) >> 4;
            n_kt_hint = st->q_lora_rank >> 4;
        } else if (site == kSiteCompPool) {
            active_jobs_v = (st->head_dim + 15u) >> 4;
            sub_iters = ((lay->flags & HIX2_DS41_LAY_HAS_WGATE) != 0u && lay->comp_wgate_desc_va != 0ull) ? 2u : 1u;
        } else if (site == kSiteIdxWk) {
            const uint32_t cn = lp.comp_new_rows;
            active_jobs_v = (lay->idx_wk_desc_va != 0ull && cn > 0u) ? ((st->indexer_head_dim + 15u) >> 4) : 0u;
            n_kt_hint = st->head_dim >> 4;
            m_inner_lim_u = cn;
        } else if (site == kSiteIdxWqB) {
            const uint32_t ratio = lay->compress_ratio;
            const uint32_t max_c = (ratio > 0u) ? ((pos_start + m_tokens) / ratio) : 0u;
            active_jobs_v = (max_c > 0u && lay->idx_wq_b_desc_va != 0ull)
                ? ((reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->idx_wq_b_desc_va)->r_total + 15u) >> 4)
                : 0u;
            n_kt_hint = st->q_lora_rank >> 4;
        } else if (site == kSiteWoA) {
            const uint32_t n_rt_q = (o_rank + 15u) >> 4;
            active_jobs_v = og * n_rt_q;
            n_kt_hint = ((st->n_heads_local * st->head_dim) / og) >> 4;
        } else if (site == kSiteWoB) {
            active_jobs_v = (h + 15u) >> 4;
            n_kt_hint = (og * o_rank) >> 4;
        } else if (site == kSiteMoeW13 || site == kSiteSharedW13) {
            // Flatten shared and routed w1/w3 into one concurrent job grid (fused SwiGLU in kPhMoeQuant).
            const uint32_t n_uniq = smem.gemv.grp_n;
            const uint32_t n_rt_sh = ((lay->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u &&
                       lay->shared_w1_desc_va != 0ull && lay->shared_w3_desc_va != 0ull)
                ? ((st->shared_inter_local + 15u) >> 4)
                : 0u;
            const uint32_t n_rt_moe = (st->moe_inter_local + 15u) >> 4;
            active_jobs_v = 2u * n_rt_sh + 2u * n_uniq * n_rt_moe;
            n_kt_hint = h >> 4;
            sub_iters = 1u;
            m_inner_lim_u = (n_rt_sh > 0u && m_tokens > smem.gemv.grp_max_cnt) ? m_tokens : smem.gemv.grp_max_cnt;
        } else if (site == kSiteMoeW2) {
            const uint32_t n_uniq = smem.gemv.grp_n;
            const uint32_t n_rt_sh = ((lay->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u && lay->shared_w2_desc_va != 0ull)
                ? ((h + 15u) >> 4)
                : 0u;
            const uint32_t n_rt_moe = (h + 15u) >> 4;
            active_jobs_v = n_rt_sh + n_uniq * n_rt_moe;
            n_kt_hint = st->moe_inter_local >> 4;
            m_inner_lim_u = (n_rt_sh > 0u && m_tokens > smem.gemv.grp_max_cnt) ? m_tokens : smem.gemv.grp_max_cnt;
        } else if (site == kSiteLmHead) {
            active_jobs_v = (st->head_vocab_local + 15u) >> 4;
            m_inner_lim_u = lp.lm_n_out;
        }
        const uint32_t wpr_s = pick_waves_per_rt(active_jobs_v, n_kt_hint, mc_w);
        const uint32_t rts_s = kWaves >> __builtin_ctz(wpr_s);
        const uint32_t jstep_s = mc * rts_s;
        smem.gemv.v6_active_jobs = active_jobs_v;
        smem.gemv.v6_sub_iters = sub_iters;
        smem.gemv.v6_wpr = wpr_s;
        smem.gemv.v6_m_inner_lim = m_inner_lim_u;
        smem.gemv.v6_job_step = jstep_s;
        smem.gemv.v6_n_iters = (active_jobs_v + jstep_s - 1u) / jstep_s;
    }
    __syncthreads();

    const uint32_t wave_l = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t lane_l = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t ri_l = lane_l >> 1;
    const bool is_lm_top1 = (hix2_uniform_u32<false>(lp.v6_site) == kSiteLmHead);

    // Single-pass lm_head for all m=1..MaxM tokens (no 2x weight reload when MaxM > 4).
    float lm_bv[kTileM];
    uint32_t lm_bi[kTileM];
    if (is_lm_top1) {
        #pragma unroll
        for (uint32_t tm = 0u; tm < kTileM; ++tm) { lm_bv[tm] = -__builtin_huge_valf(); lm_bi[tm] = kSkipEid; }
        if constexpr (kExtraM > 0u) {
            if (hix2_uniform_u32<false>(lp.lm_n_out) > kTileM && (lane_l & 1u) == 0u) {
                #pragma unroll
                for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                    smem.gemv.lm_hi_val[wave_l][ex][ri_l] = -__builtin_huge_valf();
                    smem.gemv.lm_hi_idx[wave_l][ex][ri_l] = kSkipEid;
                }
            }
        }
    }

    const uint32_t n_iters = hix2_uniform_u32<false>(smem.gemv.v6_n_iters);
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t wpr_it = hix2_uniform_u32<false>(smem.gemv.v6_wpr);
        const uint32_t wpr_sh = static_cast<uint32_t>(__builtin_ctz(wpr_it));
        const uint32_t rts_per_cta = kWaves >> wpr_sh;
        const uint32_t job = (hix2_uniform_u32<false>(lp.cta) * rts_per_cta + (wave_l >> wpr_sh)) +
                             it * hix2_uniform_u32<false>(smem.gemv.v6_job_step);
        const bool job_ok = (job < hix2_uniform_u32<false>(smem.gemv.v6_active_jobs));
        const uint32_t sub_iters = hix2_uniform_u32<false>(smem.gemv.v6_sub_iters);

        for (uint32_t sub = 0u; sub < sub_iters; ++sub) {
            G_CPTR(Hix2Hi2V6Desc) desc = nullptr;
            uint32_t rt_local = 0u;
            G_CPTR(uint32_t) x_base_u32 = nullptr;
            uint32_t x_stride_u32 = 0u;
            G_CPTR(float) x_sc_base = nullptr;
            uint32_t m_cnt = 0u;
            uint32_t xr_lo = 0u, xr_hi = 0u, op_lo = 0u, op_hi = 0u;
            // Pack [3:0]=out_tag, [12]=is_grouped to save live VGPRs across v6_eval_tile_m.
            uint32_t tag_pack = 0u;
            uint32_t grp_or_g = 0u;
            bool active = job_ok;

            if (active) {
                G_CPTR(Hix2Ds41MegaState) st_d = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                const uint32_t site_d = hix2_uniform_u32<false>(lp.v6_site);
                const uint32_t li_d = hix2_uniform_u32<false>(lp.layer_idx);
                G_CPTR(Hix2Ds41MegaLayerDesc) lay_d = (site_d == kSiteLmHead) ? nullptr : layer_ptr(st_d, li_d);
                const uint32_t m_tok_d = hix2_uniform_u32<false>(lp.m_tokens);
                const uint32_t h_d = st_d->hidden_size;
                const uint32_t og_d = st_d->o_groups_local;

                if (site_d == kSiteQkv) {
                    const uint32_t n_rt_q = (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wq_a_desc_va)->r_total + 15u) >> 4;
                    const uint32_t n_rt_kv = (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wkv_desc_va)->r_total + 15u) >> 4;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                    x_stride_u32 = h_d >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                    m_cnt = m_tok_d;
                    if (job < n_rt_q) { desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wq_a_desc_va); rt_local = job; tag_pack = 0u; }
                    else if (job < n_rt_q + n_rt_kv) { desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wkv_desc_va); rt_local = job - n_rt_q; tag_pack = 1u; }
                    else { desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->idx_wproj_desc_va); rt_local = job - n_rt_q - n_rt_kv; tag_pack = 2u; }
                } else if (site_d == kSiteWqB || site_d == kSiteIdxWqB) {
                    desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>((site_d == kSiteWqB) ? lay_d->wq_b_desc_va : lay_d->idx_wq_b_desc_va);
                    rt_local = job;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_alt_va);
                    x_stride_u32 = st_d->q_lora_rank >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_alt_va);
                    m_cnt = m_tok_d;
                } else if (site_d == kSiteCompPool) {
                    desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>((sub == 0u) ? lay_d->comp_wkv_desc_va : lay_d->comp_wgate_desc_va);
                    rt_local = job;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                    x_stride_u32 = h_d >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                    m_cnt = m_tok_d;
                } else if (site_d == kSiteIdxWk) {
                    desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->idx_wk_desc_va);
                    rt_local = job;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                    x_stride_u32 = st_d->head_dim >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                    m_cnt = hix2_uniform_u32<false>(lp.comp_new_rows);
                } else if (site_d == kSiteWoA) {
                    const uint32_t n_rt_q = (st_d->o_lora_rank + 15u) >> 4;
                    grp_or_g = job / n_rt_q;
                    rt_local = job - grp_or_g * n_rt_q;
                    const uint32_t o_grp_in = (st_d->n_heads_local * st_d->head_dim) / og_d;
                    desc = &reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wo_a_descs_va)[grp_or_g];
                    // Token m's group g sits at row m * og + grp_or_g -> x_stride_u32 = og * (o_grp_in / 4)!
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(grp_or_g) * o_grp_in);
                    x_stride_u32 = (og_d * o_grp_in) >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va) + grp_or_g;
                    m_cnt = m_tok_d;
                } else if (site_d == kSiteWoB) {
                    desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wo_b_desc_va);
                    rt_local = job;
                    const uint32_t o_tot = og_d * st_d->o_lora_rank;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                    x_stride_u32 = o_tot >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                    m_cnt = m_tok_d;
                } else if (site_d == kSiteMoeW13 || site_d == kSiteSharedW13) {
                    const uint32_t n_rt_sh = ((lay_d->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u &&
                               lay_d->shared_w1_desc_va != 0ull && lay_d->shared_w3_desc_va != 0ull)
                        ? ((st_d->shared_inter_local + 15u) >> 4)
                        : 0u;
                    const uint32_t n_sh_jobs = 2u * n_rt_sh;
                    const uint32_t n_rt_moe = (st_d->moe_inter_local + 15u) >> 4;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                    x_stride_u32 = h_d >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                    if (job < n_sh_jobs) {
                        const uint32_t is_w3 = job & 1u;
                        rt_local = job >> 1;
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>((is_w3 == 0u) ? lay_d->shared_w1_desc_va : lay_d->shared_w3_desc_va);
                        m_cnt = m_tok_d;
                        tag_pack = 2u + is_w3; // 2=shared w1, 3=shared w3
                    } else {
                        const uint32_t mj = job - n_sh_jobs;
                        const uint32_t is_w3 = mj & 1u;
                        const uint32_t mj2 = mj >> 1;
                        const uint32_t gi = mj2 / n_rt_moe;
                        rt_local = mj2 - gi * n_rt_moe;
                        const uint32_t eid = smem.gemv.grp_eid[gi];
                        desc = &reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>((is_w3 == 0u) ? lay_d->moe_w1_descs_va : lay_d->moe_w3_descs_va)[eid];
                        if (rt_local * 16u >= desc->r_total) {
                            active = false;
                        } else {
                            m_cnt = smem.gemv.grp_cnt[gi];
                            xr_lo = smem.gemv.grp_xr_lo[gi];
                            xr_hi = smem.gemv.grp_xr_hi[gi];
                            op_lo = smem.gemv.grp_op_lo[gi];
                            op_hi = smem.gemv.grp_op_hi[gi];
                            tag_pack = is_w3 | (1u << 12); // 0=routed w1, 1=routed w3
                        }
                    }
                } else if (site_d == kSiteMoeW2) {
                    const uint32_t n_rt_sh = ((lay_d->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u && lay_d->shared_w2_desc_va != 0ull)
                        ? ((h_d + 15u) >> 4)
                        : 0u;
                    const uint32_t n_rt_moe = (h_d + 15u) >> 4;
                    if (job < n_rt_sh) {
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->shared_w2_desc_va);
                        rt_local = job;
                        x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_alt_va);
                        x_stride_u32 = st_d->shared_inter_local >> 2;
                        x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_alt_va);
                        m_cnt = m_tok_d;
                        tag_pack = 1u; // shared
                    } else {
                        const uint32_t mj = job - n_rt_sh;
                        const uint32_t gi = mj / n_rt_moe;
                        rt_local = mj - gi * n_rt_moe;
                        const uint32_t eid = smem.gemv.grp_eid[gi];
                        desc = &reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->moe_w2_descs_va)[eid];
                        x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                        x_stride_u32 = st_d->moe_inter_local >> 2;
                        x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                        m_cnt = smem.gemv.grp_cnt[gi];
                        xr_lo = smem.gemv.grp_op_lo[gi]; // for W2, x row IS pair index p!
                        xr_hi = smem.gemv.grp_op_hi[gi];
                        op_lo = xr_lo;
                        op_hi = xr_hi;
                        tag_pack = (1u << 12); // routed
                    }
                } else if (site_d == kSiteLmHead) {
                    desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(st_d->head_desc_va);
                    rt_local = job;
                    x_base_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va);
                    x_stride_u32 = h_d >> 2;
                    x_sc_base = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va);
                    m_cnt = hix2_uniform_u32<false>(lp.lm_n_out);
                }
            }

            uint32_t active_u = active ? 1u : 0u;
            asm volatile("" : "+v"(active_u));
            const bool active_e = (active_u != 0u);
            float acc[kTileM];
            if (active_e) {
                if (m_cnt > 0u) {
                    const uint32_t wpr_e = hix2_uniform_u32<false>(smem.gemv.v6_wpr);
                    v6_eval_tile_m<kTileM, MaxM>(
                        desc, rt_local, x_base_u32, x_stride_u32, 0u, m_cnt,
                        (tag_pack & (1u << 12)) != 0u, xr_lo, xr_hi,
                        wave_l, lane_l, wpr_e, wave_l & (wpr_e - 1u), acc, smem);
                } else {
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < kTileM; ++tm) acc[tm] = 0.0f;
                }
            } else {
                #pragma unroll
                for (uint32_t tm = 0u; tm < kTileM; ++tm) acc[tm] = 0.0f;
            }

            const uint32_t wpr = hix2_uniform_u32<false>(smem.gemv.v6_wpr);
            const uint32_t sp = wave_l & (wpr - 1u);
            const uint32_t m_inner_lim = hix2_uniform_u32<false>(smem.gemv.v6_m_inner_lim);
            const uint32_t m_epi_lim = (m_inner_lim > kTileM) ? m_inner_lim : 1u;
            for (uint32_t m_inner = 0u; m_inner < m_epi_lim; m_inner += kTileM) {
            // Skip m_inner >= 4 on routed-only CTAs (kSiteMoeW13/W2) instead of forcing
            // cnt=1..2 expert waves through acc_hi reloads and extra wpr>1 barriers.
            if (m_inner >= kTileM) {
                if (wpr > 1u) {
                    if (!__syncthreads_or(active_e && m_inner < m_cnt)) break;
                } else if (!active_e || m_inner >= m_cnt) {
                    break;
                }
            }
            const uint32_t m_base_eff = m_inner;
            const uint32_t m_cnt_sub = (active_e && m_base_eff < m_cnt)
                ? ((m_cnt - m_base_eff < kTileM) ? (m_cnt - m_base_eff) : kTileM)
                : 0u;
            const bool eval_active = active_e && (m_cnt_sub > 0u);
            if constexpr (kExtraM > 0u) {
                if (m_inner >= kTileM) {
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                        if (tm < kExtraM && tm < m_cnt_sub) {
                            if constexpr (kExtraM <= 2u) {
                                // hix2_dpp_add_step<1> already applied once after kt loop in v6_eval_tile_m.
                                acc[tm] = smem.gemv.acc_hi[wave_l][tm][lane_l];
                            } else {
                                acc[tm] = hix2_dpp_add_step<1>(smem.gemv.acc_hi[wave_l][tm][lane_l]);
                            }
                        } else {
                            acc[tm] = 0.0f;
                        }
                    }
                }
            }

            if (wpr > 1u) {
                if ((lane_l & 1u) == 0u) {
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < kTileM; ++tm) smem.gemv.red[wave_l][ri_l][tm] = acc[tm];
                }
                __syncthreads();
                if (sp == 0u && (lane_l & 1u) == 0u) {
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                        float sum = smem.gemv.red[wave_l][ri_l][tm];
                        for (uint32_t s = 1u; s < wpr; ++s) sum += smem.gemv.red[wave_l + s][ri_l][tm];
                        acc[tm] = sum;
                    }
                }
                __syncthreads();
            }

            if (eval_active && sp == 0u) {
                G_CPTR(Hix2Ds41MegaState) st_e = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                const uint32_t site_e = hix2_uniform_u32<false>(lp.v6_site);
                const uint32_t li_e = hix2_uniform_u32<false>(lp.layer_idx);
                G_CPTR(Hix2Ds41MegaLayerDesc) lay_e = (site_e == kSiteLmHead) ? nullptr : layer_ptr(st_e, li_e);
                const uint32_t row_e = rt_local * 16u + ri_l;
                const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
                const float rs = (apply_rs && desc->row_scale_va != 0ull && row_e < desc->r_total)
                    ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row_e]
                    : 1.0f;
                const uint32_t og_e = st_e->o_groups_local;
                const uint32_t h_e = st_e->hidden_size;
                const uint32_t pos_e = hix2_uniform_u32<false>(lp.pos_start);
                const uint32_t v_loc_e = st_e->head_vocab_local;

                if (site_e == kSiteWqB || site_e == kSiteIdxWqB) {
                    const uint32_t d_hd = (site_e == kSiteWqB) ? st_e->head_dim : st_e->indexer_head_dim;
                    const uint32_t rd = st_e->qk_rope_head_dim;
                    const bool comp = (site_e == kSiteIdxWqB) || (lay_e->compress_ratio != 0u);
                    const uint32_t d_in_h = row_e % d_hd;
                    const bool do_rope = (d_in_h >= d_hd - rd);
                    const float freq = do_rope
                        ? rope_freq(
                              (d_in_h - (d_hd - rd)) >> 1, rd,
                              comp ? st_e->compress_rope_theta : st_e->rope_theta,
                              comp ? st_e->rope_compress_orig_max_pos : 0u,
                              st_e->rope_compress_factor, st_e->rope_compress_beta_fast, st_e->rope_compress_beta_slow, comp)
                        : 0.0f;
                    const uint64_t ova = (site_e == kSiteWqB) ? st_e->q_va : st_e->q_idx_va;
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                        if (tm < m_cnt_sub) {
                            const uint32_t m_abs = m_base_eff + tm;
                            const float sc = x_sc_base[m_abs] * rs;
                            const float v_me = acc[tm] * sc;
                            // Exchange adjacent even/odd rows (ri ^ 1) directly via lane ^ 2 shuffle!
                            const float v_nb = hix2_shfl_xor_f32<2>(v_me);
                            if ((lane_l & 1u) == 0u && row_e < desc->r_total) {
                                float v_out = v_me;
                                if (do_rope) {
                                    float s = 0.0f, c = 0.0f;
                                    sincosf(static_cast<float>(pos_e + m_abs) * freq, &s, &c);
                                    v_out = ((ri_l & 1u) == 0u) ? (v_me * c - v_nb * s) : (v_nb * s + v_me * c);
                                }
                                reinterpret_cast<G_PTR(uint16_t)>(ova)[static_cast<uint64_t>(m_abs) * desc->r_total + row_e] = hix2_f2h_bits(v_out);
                            }
                        }
                    }
                } else if (site_e == kSiteWoB) {
                    #pragma unroll
                    for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                        if (tm < m_cnt_sub) {
                            const uint32_t m_abs = m_base_eff + tm;
                            const float v_me = acc[tm] * (x_sc_base[m_abs] * rs);
                            const uint32_t h_me = static_cast<uint32_t>(hix2_f2h_bits(v_me));
                            const uint32_t h_nb = hix2_shfl_xor_u32<2>(h_me);
                            const uint32_t p32 = ((ri_l & 1u) == 0u) ? (h_me | (h_nb << 16)) : 0u;
                            const uint32_t w0 = p32;
                            const uint32_t w1 = hix2_shfl_xor_u32<4>(p32);
                            const uint32_t w2 = hix2_shfl_xor_u32<8>(p32);
                            const uint32_t w3 = hix2_shfl_xor_u32<8>(w1);
                            if ((lane_l == 0u || lane_l == 16u) && (row_e + 7u < h_e)) {
                                const uint4 pk = make_uint4(w0, w1, w2, w3);
                                const uint32_t u4_idx = (m_abs * h_e + row_e) >> 3;
                                reinterpret_cast<G_PTR(uint4)>(st_e->delta_va)[u4_idx] = pk;
                                if constexpr (IsTp) {
                                    // Keep only 1-hop flat push (ar_mode==3, m=1..8) fused in kSiteWoB;
                                    // large payloads (ar_mode==2, n_elems>=65536) use phase_ar_hier_hop1.
                                    if (hix2_uniform_u32<false>(lp.p2p_ar1_active) == 3u) {
                                        ds41_p2p_flat_push_u4(
                                            st_e,
                                            hix2_uniform_u32<false>(lp.p2p_seq_ar1),
                                            u4_idx,
                                            pk);
                                    }
                                }
                            }
                        }
                    }
                } else if ((lane_l & 1u) == 0u && row_e < desc->r_total) {
                    if (site_e == kSiteQkv) {
                        const uint32_t out_tag_e = tag_pack & 0xFu;
                        const uint64_t ova = (out_tag_e == 0u) ? st_e->qr_va : ((out_tag_e == 1u) ? st_e->kv_va : st_e->w_idx_va);
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                reinterpret_cast<G_PTR(uint16_t)>(ova)[static_cast<uint64_t>(m_abs) * desc->r_total + row_e] =
                                    hix2_f2h_bits(acc[tm] * (x_sc_base[m_abs] * rs));
                            }
                        }
                    } else if (site_e == kSiteCompPool) {
                        const uint64_t ova = (sub == 0u) ? st_e->comp_kv_tmp_va : st_e->comp_gate_tmp_va;
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                reinterpret_cast<G_PTR(uint16_t)>(ova)[static_cast<uint64_t>(m_abs) * st_e->head_dim + row_e] =
                                    hix2_f2h_bits(acc[tm] * (x_sc_base[m_abs] * rs));
                            }
                        }
                    } else if (site_e == kSiteIdxWk) {
                        const uint32_t row_start = pos_e / lay_e->compress_ratio;
                        const uint64_t idx_dst = st_e->index_k_vas[lay_e->kv_source_slot] +
                                                 static_cast<uint64_t>(row_start) * st_e->indexer_head_dim * 2ull;
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                reinterpret_cast<G_PTR(uint16_t)>(idx_dst)[static_cast<uint64_t>(m_abs) * st_e->indexer_head_dim + row_e] =
                                    hix2_f2h_bits(acc[tm] * (x_sc_base[m_abs] * rs));
                            }
                        }
                    } else if (site_e == kSiteWoA) {
                        const uint32_t o_rank_e = st_e->o_lora_rank;
                        const uint32_t o_tot_e = og_e * o_rank_e;
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                const float sc = x_sc_base[static_cast<uint64_t>(m_abs) * og_e] * rs;
                                reinterpret_cast<G_PTR(uint16_t)>(st_e->grouped_va)[
                                    (static_cast<uint64_t>(m_abs) * o_tot_e) + grp_or_g * o_rank_e + row_e] = hix2_f2h_bits(acc[tm] * sc);
                            }
                        }
                    } else if (site_e == kSiteMoeW13 || site_e == kSiteSharedW13) {
                        const uint32_t out_tag_e = tag_pack & 0xFu;
                        const bool is_sh = (out_tag_e >= 2u);
                        const uint32_t is_w3 = out_tag_e & 1u;
                        G_PTR(uint16_t) ova = reinterpret_cast<G_PTR(uint16_t)>(
                            is_sh
                                ? ((is_w3 == 0u) ? st_e->delta_va : st_e->shared_out_va)
                                : ((is_w3 == 0u) ? st_e->gate_buf_va : st_e->up_buf_va));
                        const uint32_t out_st = is_sh ? st_e->shared_inter_local : st_e->moe_inter_local;
                        const bool is_grouped_e = (tag_pack & (1u << 12)) != 0u;
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                const uint32_t xr = is_grouped_e ? unpack_grp_u8(xr_lo, xr_hi, m_abs) : m_abs;
                                const uint32_t op = is_grouped_e ? unpack_grp_u8(op_lo, op_hi, m_abs) : m_abs;
                                ova[static_cast<uint64_t>(op) * out_st + row_e] = hix2_f2h_bits(acc[tm] * (x_sc_base[xr] * rs));
                            }
                        }
                    } else if (site_e == kSiteMoeW2) {
                        const bool is_sh = ((tag_pack & 0xFu) != 0u);
                        const bool is_grouped_e = (tag_pack & (1u << 12)) != 0u;
                        G_PTR(uint16_t) ova = reinterpret_cast<G_PTR(uint16_t)>(is_sh ? st_e->shared_out_va : st_e->routed_out_va);
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                const uint32_t xr = is_grouped_e ? unpack_grp_u8(xr_lo, xr_hi, m_abs) : m_abs;
                                const uint32_t op = is_grouped_e ? unpack_grp_u8(op_lo, op_hi, m_abs) : m_abs;
                                ova[static_cast<uint64_t>(op) * h_e + row_e] = hix2_f2h_bits(acc[tm] * (x_sc_base[xr] * rs));
                            }
                        }
                    } else if (site_e == kSiteLmHead) {
                        const uint32_t g_vid = st_e->head_vocab_offset + row_e;
                        #pragma unroll
                        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                            if (tm < m_cnt_sub) {
                                const uint32_t m_abs = m_base_eff + tm;
                                const float val = acc[tm] * (x_sc_base[m_abs] * rs);
                                if (lp.need_full_logits != 0u) {
                                    reinterpret_cast<G_PTR(float)>(st_e->logits_va)[static_cast<uint64_t>(m_abs) * v_loc_e + row_e] = val;
                                }
                                if (m_base_eff == 0u) {
                                    if (val > lm_bv[tm] || (val == lm_bv[tm] && g_vid < lm_bi[tm])) {
                                        lm_bv[tm] = val;
                                        lm_bi[tm] = g_vid;
                                    }
                                } else if constexpr (kExtraM > 0u) {
                                    if (tm < kExtraM) {
                                        const float prev_v = smem.gemv.lm_hi_val[wave_l][tm][ri_l];
                                        const uint32_t prev_i = smem.gemv.lm_hi_idx[wave_l][tm][ri_l];
                                        if (val > prev_v || (val == prev_v && g_vid < prev_i)) {
                                            smem.gemv.lm_hi_val[wave_l][tm][ri_l] = val;
                                            smem.gemv.lm_hi_idx[wave_l][tm][ri_l] = g_vid;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            } // m_inner
        }
    }

    if (is_lm_top1) {
        const uint32_t lm_tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t lm_sp = (lm_tid >> 5) & (hix2_uniform_u32<false>(smem.gemv.v6_wpr) - 1u);
        const uint32_t n_out = hix2_uniform_u32<false>(lp.lm_n_out);
        #pragma unroll
        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
            const uint32_t oi = hix2_uniform_u32<false>(tm);
            if (oi < n_out) {
                const float lane_bv = (lm_sp == 0u && (lm_tid & 1u) == 0u) ? lm_bv[tm] : -__builtin_huge_valf();
                const uint32_t lane_bi = (lm_sp == 0u && (lm_tid & 1u) == 0u) ? lm_bi[tm] : kSkipEid;
                hix2_block_argmax_256(lane_bv, lane_bi, lm_tid, smem.lm.s_val, smem.lm.s_idx);
                if (lm_tid == 0u) {
                    G_CPTR(Hix2Ds41MegaState) st_lm = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                    const uint32_t mc_lm = hix2_uniform_u32<false>(lp.mega_ctas);
                    const uint32_t cta_lm = hix2_uniform_u32<false>(lp.cta);
                    reinterpret_cast<G_PTR(float)>(st_lm->argmax_val_va)[static_cast<uint64_t>(oi) * mc_lm + cta_lm] = smem.lm.s_val[0];
                    reinterpret_cast<G_PTR(uint32_t)>(st_lm->argmax_idx_va)[static_cast<uint64_t>(oi) * mc_lm + cta_lm] = smem.lm.s_idx[0];
                }
                __syncthreads();
            }
        }
        if constexpr (kExtraM > 0u) {
            for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                const uint32_t oi = hix2_uniform_u32<false>(kTileM + ex);
                if (oi < n_out) {
                    const float lane_bv = (lm_sp == 0u && (lm_tid & 1u) == 0u)
                        ? smem.gemv.lm_hi_val[wave_l][ex][ri_l]
                        : -__builtin_huge_valf();
                    const uint32_t lane_bi = (lm_sp == 0u && (lm_tid & 1u) == 0u)
                        ? smem.gemv.lm_hi_idx[wave_l][ex][ri_l]
                        : kSkipEid;
                    hix2_block_argmax_256(lane_bv, lane_bi, lm_tid, smem.lm.s_val, smem.lm.s_idx);
                    if (lm_tid == 0u) {
                        G_CPTR(Hix2Ds41MegaState) st_lm = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                        const uint32_t mc_lm = hix2_uniform_u32<false>(lp.mega_ctas);
                        const uint32_t cta_lm = hix2_uniform_u32<false>(lp.cta);
                        reinterpret_cast<G_PTR(float)>(st_lm->argmax_val_va)[static_cast<uint64_t>(oi) * mc_lm + cta_lm] = smem.lm.s_val[0];
                        reinterpret_cast<G_PTR(uint32_t)>(st_lm->argmax_idx_va)[static_cast<uint64_t>(oi) * mc_lm + cta_lm] = smem.lm.s_idx[0];
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2: Indexer scoring (ZERO flat_load!) + 2-pass MSB Radix TopK
// ---------------------------------------------------------------------------

__device__ __forceinline__ void phase_indexer_score(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t start_pos,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    uint2 (*s_q)[32],
    float* s_w) {
    const uint32_t ratio = lay->compress_ratio;
    if (ratio == 0u) return;
    const uint32_t max_c_rows = (start_pos + m_tokens) / ratio;
    if (max_c_rows == 0u) return;
    const uint32_t n_heads = st->indexer_n_heads;
    const uint32_t hd = st->indexer_head_dim;
    const uint32_t kv_owner = lay->kv_source_slot;
    const bool use_cand = ((lay->flags & HIX2_DS41_LAY_USE_CAND_MASK) != 0u) && (st->cand_mask_va != 0ull);
    const bool use_tg = (hd == 128u && n_heads <= 32u);
    G_CPTR(uint16_t) k_idx = reinterpret_cast<G_CPTR(uint16_t)>(st->index_k_vas[kv_owner]);
    G_PTR(uint32_t) out_sc = reinterpret_cast<G_PTR(uint32_t)>(st->scores_va);

    for (uint32_t m = 0u; m < m_tokens; ++m) {
        G_CPTR(uint16_t) q_tok = reinterpret_cast<G_CPTR(uint16_t)>(st->q_idx_va) +
                                 static_cast<uint64_t>(m) * n_heads * hd;
        G_CPTR(uint16_t) w_tok = reinterpret_cast<G_CPTR(uint16_t)>(st->w_idx_va) +
                                 static_cast<uint64_t>(m) * n_heads;
        if (use_tg) {
            if (tid < n_heads) s_w[tid] = hix2_h_bits2f(w_tok[tid]) * st->idx_w_scale;
            const uint32_t tot_u2 = n_heads * 32u;
            for (uint32_t qi = tid; qi < tot_u2; qi += kThreads) {
                const uint32_t h = qi >> 5;
                const uint32_t l = qi & 31u;
                s_q[h][l] = *reinterpret_cast<G_CPTR(uint2)>(q_tok + static_cast<uint64_t>(h) * hd + l * 4u);
            }
        }
        __syncthreads();
        const uint32_t causal = (start_pos + m + 1u) / ratio;
        const uint32_t gw = cta * kWaves + wave;
        const uint32_t tw = mega_ctas * kWaves;
        for (uint32_t row = gw; row < max_c_rows; row += tw) {
            float sc = -__builtin_huge_valf();
            bool skip = (row >= causal);
            if (!skip && use_cand) {
                skip = (reinterpret_cast<G_CPTR(uint8_t)>(st->cand_mask_va)[static_cast<uint64_t>(m) * max_c_rows + row] == 0u);
            }
            if (!skip) {
                G_CPTR(uint16_t) kr = k_idx + static_cast<uint64_t>(row) * hd;
                const uint32_t c0 = lane * 4u;
                uint2 k_pk = make_uint2(0u, 0u);
                if (c0 + 3u < hd) {
                    k_pk = *reinterpret_cast<G_CPTR(uint2)>(kr + c0);
                }
                float sum = 0.0f;
                // Separate if/else prevents LLVM from creating a flat generic pointer phi!
                if (use_tg) {
                    for (uint32_t h = 0u; h < n_heads; ++h) {
                        const uint2 q_pk = s_q[h][lane];
                        float dot = hix2_dot2_u32(k_pk.x, q_pk.x, 0.0f);
                        dot = hix2_dot2_u32(k_pk.y, q_pk.y, dot);
                        dot = hix2_wave_sum_f32(dot);
                        if (lane == 0u) sum += fmaxf(dot, 0.0f) * s_w[h];
                    }
                } else {
                    for (uint32_t h = 0u; h < n_heads; ++h) {
                        float dot = 0.0f;
                        if (c0 + 3u < hd) {
                            const uint2 q_pk = *reinterpret_cast<G_CPTR(uint2)>(q_tok + static_cast<uint64_t>(h) * hd + c0);
                            dot = hix2_dot2_u32(k_pk.x, q_pk.x, dot);
                            dot = hix2_dot2_u32(k_pk.y, q_pk.y, dot);
                        }
                        dot = hix2_wave_sum_f32(dot);
                        if (lane == 0u) sum += fmaxf(dot, 0.0f) * (hix2_h_bits2f(w_tok[h]) * st->idx_w_scale);
                    }
                }
                sc = sum;
            }
            if (lane == 0u) {
                out_sc[static_cast<uint64_t>(m) * max_c_rows + row] = hix2_float_to_ordered_u32(sc);
            }
        }
        __syncthreads();
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void phase_indexer_topk_2pass_radix(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t start_pos,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    MegaSmem<MaxM>& smem) {
    const uint32_t ratio = lay->compress_ratio;
    if (ratio == 0u) return;
    const uint32_t max_c_rows = (start_pos + m_tokens) / ratio;
    if (max_c_rows == 0u) return;
    const uint32_t owner = lay->index_source_slot;
    const uint32_t topk = st->indexer_budget;
    const bool is_cand_src = ((lay->flags & HIX2_DS41_LAY_IS_CAND_SOURCE) != 0u) &&
                             (st->candidate_topk_blocks > 0u) &&
                             (st->cand_mask_va != 0ull);
    const uint32_t lane = tid & 31u;
    auto& tk = smem.topk;

    for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
        const uint32_t count = (start_pos + m + 1u) / ratio;
        const uint32_t k_sel = (count < topk) ? count : topk;
        G_CPTR(uint32_t) keys = reinterpret_cast<G_CPTR(uint32_t)>(st->scores_va) + static_cast<uint64_t>(m) * max_c_rows;
        G_PTR(int32_t) out_idx = reinterpret_cast<G_PTR(int32_t)>(st->selected_slots_vas[owner]) +
                                 static_cast<uint64_t>(m) * topk;

        if (is_cand_src && count > 0u) {
            G_PTR(uint8_t) cand = reinterpret_cast<G_PTR(uint8_t)>(st->cand_mask_va) +
                                  static_cast<uint64_t>(m) * max_c_rows;
            const uint32_t bs = (st->candidate_block_size > 0u) ? st->candidate_block_size : 64u;
            const uint32_t nblocks = (count + bs - 1u) / bs;
            if (nblocks <= st->candidate_topk_blocks) {
                for (uint32_t i = tid; i < count; i += kThreads) cand[i] = 1u;
            } else {
                for (uint32_t i = tid; i < count; i += kThreads) cand[i] = 0u;
                for (uint32_t b = tid; b < kRadixP1Bins; b += kThreads) tk.hist[b] = 0u;
                __syncthreads();
                const uint32_t last_b = nblocks - 1u;
                for (uint32_t b = tid; b < last_b; b += kThreads) {
                    uint32_t mx = 0u;
                    const uint32_t r1 = ((b + 1u) * bs < count) ? ((b + 1u) * bs) : count;
                    for (uint32_t r = b * bs; r < r1; ++r) {
                        const uint32_t kv = keys[r];
                        if (kv > mx) mx = kv;
                    }
                    atomicAdd(&tk.hist[mx >> 20], 1u);
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t rem = st->candidate_topk_blocks - 1u;
                    uint32_t thr_b = 0u;
                    for (int bi = static_cast<int>(kRadixP1Bins) - 1; bi >= 0; --bi) {
                        const uint32_t c = tk.hist[bi];
                        if (c >= rem) { thr_b = static_cast<uint32_t>(bi); break; }
                        rem -= c;
                    }
                    tk.thresh = thr_b << 20;
                    tk.emit = 0u;
                }
                __syncthreads();
                const uint32_t thr = tk.thresh;
                const uint32_t rem_target = st->candidate_topk_blocks - 1u;
                for (uint32_t r = last_b * bs + tid; r < count; r += kThreads) cand[r] = 1u;
                for (uint32_t b = tid; b < last_b; b += kThreads) {
                    uint32_t mx = 0u;
                    const uint32_t r1 = ((b + 1u) * bs < count) ? ((b + 1u) * bs) : count;
                    for (uint32_t r = b * bs; r < r1; ++r) {
                        const uint32_t kv = keys[r];
                        if (kv > mx) mx = kv;
                    }
                    if (mx >= thr) {
                        const uint32_t slot = atomicAdd(&tk.emit, 1u);
                        if (slot < rem_target) {
                            for (uint32_t r = b * bs; r < r1; ++r) cand[r] = 1u;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (k_sel == 0u || count <= topk) {
            for (uint32_t i = tid; i < topk; i += kThreads) {
                out_idx[i] = (i < k_sel) ? static_cast<int32_t>(i) : -1;
            }
            continue;
        }

        // Pass 1: 12-bit MSB radix (bits [31:20])
        for (uint32_t b = tid; b < kRadixP1Bins; b += kThreads) tk.hist[b] = 0u;
        __syncthreads();
        const uint32_t n_round = (count + 255u) & ~255u;
        for (uint32_t i = tid; i < n_round; i += kThreads) {
            const bool valid = (i < count);
            const uint32_t bkt = valid ? (keys[i] >> 20) : 0u;
            uint32_t pending = static_cast<uint32_t>(__ballot(valid ? 1 : 0));
            while (pending != 0u) {
                const uint32_t lead = static_cast<uint32_t>(__ffs(static_cast<int>(pending)) - 1);
                const uint32_t target = static_cast<uint32_t>(__shfl(static_cast<int>(bkt), static_cast<int>(lead), kWaveSize));
                const uint32_t eq_m = static_cast<uint32_t>(__ballot((valid && bkt == target) ? 1 : 0));
                if (lane == lead) atomicAdd(&tk.hist[target], static_cast<uint32_t>(__popc(eq_m)));
                pending &= ~eq_m;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t rem = k_sel;
            uint32_t p1 = 0u;
            for (int bi = static_cast<int>(kRadixP1Bins) - 1; bi >= 0; --bi) {
                const uint32_t c = tk.hist[bi];
                if (c >= rem) { p1 = static_cast<uint32_t>(bi); break; }
                rem -= c;
            }
            tk.prefix = p1 << 20;
            tk.rem_k = rem;
        }
        __syncthreads();

        // Pass 2: 10-bit mid radix (bits [19:10])
        for (uint32_t b = tid; b < kRadixP2Bins; b += kThreads) tk.hist[b] = 0u;
        __syncthreads();
        const uint32_t pref1 = tk.prefix;
        for (uint32_t i = tid; i < n_round; i += kThreads) {
            bool match = false;
            uint32_t bkt = 0u;
            if (i < count) {
                const uint32_t kv = keys[i];
                match = ((kv & 0xFFF00000u) == pref1);
                bkt = (kv >> 10) & 0x3FFu;
            }
            uint32_t pending = static_cast<uint32_t>(__ballot(match ? 1 : 0));
            while (pending != 0u) {
                const uint32_t lead = static_cast<uint32_t>(__ffs(static_cast<int>(pending)) - 1);
                const uint32_t target = static_cast<uint32_t>(__shfl(static_cast<int>(bkt), static_cast<int>(lead), kWaveSize));
                const uint32_t eq_m = static_cast<uint32_t>(__ballot((match && bkt == target) ? 1 : 0));
                if (lane == lead) atomicAdd(&tk.hist[target], static_cast<uint32_t>(__popc(eq_m)));
                pending &= ~eq_m;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t rem = tk.rem_k;
            uint32_t p2 = 0u;
            for (int bi = static_cast<int>(kRadixP2Bins) - 1; bi >= 0; --bi) {
                const uint32_t c = tk.hist[bi];
                if (c >= rem) { p2 = static_cast<uint32_t>(bi); break; }
                rem -= c;
            }
            tk.thresh = pref1 | (p2 << 10);
        }
        __syncthreads();

        const uint32_t thresh = tk.thresh;
        uint32_t l_gt = 0u, l_eq = 0u;
        for (uint32_t i = tid; i < count; i += kThreads) {
            const uint32_t k_hi = keys[i] & 0xFFFFFC00u;
            if (k_hi > thresh) ++l_gt;
            else if (k_hi == thresh) ++l_eq;
        }
        uint32_t tot_gt = 0u, tot_eq = 0u;
        uint32_t gt_pos = hix2_block256_exc_scan_u32(l_gt, tid, tk.scan, &tot_gt);
        uint32_t eq_pos = tot_gt + hix2_block256_exc_scan_u32(l_eq, tid, tk.scan, &tot_eq);
        (void)tot_eq;
        for (uint32_t i = tid; i < count; i += kThreads) {
            const uint32_t k_hi = keys[i] & 0xFFFFFC00u;
            if (k_hi > thresh) {
                if (gt_pos < k_sel) out_idx[gt_pos++] = static_cast<int32_t>(i);
            } else if (k_hi == thresh) {
                if (eq_pos < k_sel) out_idx[eq_pos++] = static_cast<int32_t>(i);
            }
        }
        for (uint32_t i = k_sel + tid; i < topk; i += kThreads) out_idx[i] = -1;
    }
}

// ---------------------------------------------------------------------------
// Stage 3: 72-CTA Split-K 8-head MQA Sparse MLA + inline inv-RoPE / FWHT128+i8
// ---------------------------------------------------------------------------

__device__ __forceinline__ void phase_kv_quant_i8_g32(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t new_rows,
    uint32_t row_start,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t hd = st->head_dim;
    if ((hd & 31u) != 0u) return;
    const uint32_t n_grp = hd >> 5;
    const uint32_t rec_bytes = hd + 4u * n_grp;
    const uint32_t global_wave = cta * kWaves + wave;
    const uint32_t total_waves = mega_ctas * kWaves;
    const uint32_t total_jobs = new_rows * n_grp;
    G_CPTR(uint16_t) src_base = reinterpret_cast<G_CPTR(uint16_t)>(st->comp_kv_tmp_va);
    G_PTR(uint8_t) dst_base = reinterpret_cast<G_PTR(uint8_t)>(st->main_kv_vas[lay->kv_source_slot]) +
                              static_cast<uint64_t>(row_start) * rec_bytes;
    for (uint32_t job = global_wave; job < total_jobs; job += total_waves) {
        const uint32_t r = job / n_grp;
        const uint32_t grp = job - r * n_grp;
        const float val = hix2_h_bits2f(src_base[static_cast<uint64_t>(r) * hd + grp * 32u + lane]);
        hix2_kv_quant_group32_write(val, grp, lane, hd, dst_base + static_cast<uint64_t>(r) * rec_bytes);
    }
}

template <bool MainKvI8, uint32_t MaxM>
__device__ __forceinline__ void phase_mla_splitk_mqa8(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t start_pos,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane,
    MegaSmem<MaxM>& smem) {
    auto& s_u = smem.mla.u;
    uint8_t* s_valid = smem.mla.s_valid;
    const uint32_t n_heads = st->n_heads_local;
    const uint32_t hd = st->head_dim;
    const uint32_t h_groups = (n_heads + 7u) >> 3;
    const uint32_t max_sk = (st->mla_split_k > 0u) ? st->mla_split_k : 1u;
    const uint32_t fit_sk = mega_ctas / (h_groups * m_tokens);
    const uint32_t split_k = (fit_sk > 0u) ? ((fit_sk < max_sk) ? fit_sk : max_sk) : 1u;
    const uint32_t tot_jobs = m_tokens * h_groups * split_k;
    if (cta >= tot_jobs) return;

    const uint32_t win_cap = st->window_cap;
    const uint32_t ratio = lay->compress_ratio;
    G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(lay->kv_window_va);
    G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->kv_va);
    const uint64_t main_kv_va = (ratio > 0u) ? st->main_kv_vas[lay->kv_source_slot] : 0ull;
    G_CPTR(int32_t) sel_base = (ratio > 0u) ? reinterpret_cast<G_CPTR(int32_t)>(st->selected_slots_vas[lay->index_source_slot]) : nullptr;
    G_PTR(float) part_o = reinterpret_cast<G_PTR(float)>(st->mla_part_o_va);
    G_PTR(float) part_lse = reinterpret_cast<G_PTR(float)>(st->mla_part_lse_va);

    for (uint32_t job = cta; job < tot_jobs; job += mega_ctas) {
        const uint32_t sk = job % split_k;
        const uint32_t tmp = job / split_k;
        const uint32_t hg = tmp % h_groups;
        const uint32_t m = tmp / h_groups;
        const uint32_t head = hg * 8u + wave;

        const uint32_t cur_pos = start_pos + m;
        const uint32_t swa_count = ((cur_pos + 1u) < win_cap) ? (cur_pos + 1u) : win_cap;
        const uint32_t swa_first = cur_pos + 1u - swa_count;
        G_CPTR(int32_t) sel_ptr = (sel_base != nullptr) ? (sel_base + static_cast<uint64_t>(m) * st->indexer_budget) : nullptr;
        const uint32_t sel_avail = (ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / ratio) : 0u;
        const uint32_t sel_count = (sel_avail < st->indexer_budget) ? sel_avail : st->indexer_budget;
        const uint32_t total_keys = swa_count + sel_count;
        const uint32_t k_per = (total_keys + split_k - 1u) / split_k;
        const uint32_t k0 = sk * k_per;
        const uint32_t k1 = ((k0 + k_per) < total_keys) ? (k0 + k_per) : total_keys;

        uint2 qp[4];
        float acc[16];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
            acc[b * 4 + 0] = acc[b * 4 + 1] = acc[b * 4 + 2] = acc[b * 4 + 3] = 0.0f;
            qp[b] = make_uint2(0u, 0u);
            if (head < n_heads && d + 3u < hd) {
                G_CPTR(uint16_t) q_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->q_va) +
                                         (static_cast<uint64_t>(m) * n_heads + head) * hd;
                qp[b] = *reinterpret_cast<G_CPTR(uint2)>(q_ptr + d);
            }
        }
        float high = -1.0e30f;
        float denom = 0.0f;

        // Phase 1: FP16 SWA window / recent keys in [swa_lo, swa_hi).
        const uint32_t swa_lo = (k0 < swa_count) ? k0 : swa_count;
        const uint32_t swa_hi = (k1 < swa_count) ? k1 : swa_count;
        for (uint32_t k_base = swa_lo; k_base < swa_hi; k_base += 8u) {
            const uint32_t k_idx = k_base + wave;
            G_CPTR(uint16_t) key_row = nullptr;
            if (k_idx < swa_hi) {
                const uint32_t kpos = swa_first + k_idx;
                key_row = (kpos >= start_pos)
                    ? (rec_ptr + static_cast<uint64_t>(kpos - start_pos) * hd)
                    : (win_ptr + static_cast<uint64_t>(kpos % win_cap) * hd);
            }
            if (lane == 0u) s_valid[wave] = (key_row != nullptr) ? 1u : 0u;
            if (key_row != nullptr) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                    uint2 kv_v = make_uint2(0u, 0u);
                    if (d + 3u < hd) {
                        kv_v = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
                    }
                    s_u.s_k[wave][static_cast<uint32_t>(b) * 32u + lane] = kv_v;
                }
            }
            __syncthreads();
            if (head < n_heads) {
                const uint32_t rem = swa_hi - k_base;
                const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                    if (s_valid[kt] == 0u) continue;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_u.s_k[kt][static_cast<uint32_t>(b) * 32u + lane];
                        dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                        dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                    }
                    const float score = hix2_wave_sum_f32(dot) * st->mla_scale;
                    const float next_high = fmaxf(high, score);
                    const float corr = exp_f32(high - next_high);
                    const float p = exp_f32(score - next_high);
                    denom = denom * corr + p;
                    high = next_high;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint2 kv = s_u.s_k[kt][static_cast<uint32_t>(b) * 32u + lane];
                        float k0f, k1f, k2f, k3f;
                        hix2_unpack_h2_word(kv.x, k0f, k1f);
                        hix2_unpack_h2_word(kv.y, k2f, k3f);
                        acc[b * 4 + 0] = fmaf(p, k0f, acc[b * 4 + 0] * corr);
                        acc[b * 4 + 1] = fmaf(p, k1f, acc[b * 4 + 1] * corr);
                        acc[b * 4 + 2] = fmaf(p, k2f, acc[b * 4 + 2] * corr);
                        acc[b * 4 + 3] = fmaf(p, k3f, acc[b * 4 + 3] * corr);
                    }
                }
            }
            __syncthreads();
        }

        // Phase 2: Compressed main_kv_va keys in [sel_lo, sel_hi) (FP16 or v11 i8_g32 sdot4).
        const uint32_t sel_lo = (k0 > swa_count) ? (k0 - swa_count) : 0u;
        const uint32_t sel_hi = (k1 > swa_count) ? (k1 - swa_count) : 0u;
        if (sel_lo < sel_hi && main_kv_va != 0ull && sel_ptr != nullptr) {
            if constexpr (!MainKvI8) {
                G_CPTR(uint16_t) main_ptr = reinterpret_cast<G_CPTR(uint16_t)>(main_kv_va);
                for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 8u) {
                    const uint32_t s_idx = s_base + wave;
                    G_CPTR(uint16_t) key_row = nullptr;
                    if (s_idx < sel_hi) {
                        const int32_t crow = sel_ptr[s_idx];
                        if (crow >= 0) {
                            key_row = main_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * hd;
                        }
                    }
                    if (lane == 0u) s_valid[wave] = (key_row != nullptr) ? 1u : 0u;
                    if (key_row != nullptr) {
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                            uint2 kv_v = make_uint2(0u, 0u);
                            if (d + 3u < hd) {
                                kv_v = *reinterpret_cast<G_CPTR(uint2)>(key_row + d);
                            }
                            s_u.s_k[wave][static_cast<uint32_t>(b) * 32u + lane] = kv_v;
                        }
                    }
                    __syncthreads();
                    if (head < n_heads) {
                        const uint32_t rem = sel_hi - s_base;
                        const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
                            if (s_valid[kt] == 0u) continue;
                            float dot = 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint2 kv = s_u.s_k[kt][static_cast<uint32_t>(b) * 32u + lane];
                                dot = hix2_dot2_u32(qp[b].x, kv.x, dot);
                                dot = hix2_dot2_u32(qp[b].y, kv.y, dot);
                            }
                            const float score = hix2_wave_sum_f32(dot) * st->mla_scale;
                            const float next_high = fmaxf(high, score);
                            const float corr = exp_f32(high - next_high);
                            const float p = exp_f32(score - next_high);
                            denom = denom * corr + p;
                            high = next_high;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint2 kv = s_u.s_k[kt][static_cast<uint32_t>(b) * 32u + lane];
                                float k0f, k1f, k2f, k3f;
                                hix2_unpack_h2_word(kv.x, k0f, k1f);
                                hix2_unpack_h2_word(kv.y, k2f, k3f);
                                acc[b * 4 + 0] = fmaf(p, k0f, acc[b * 4 + 0] * corr);
                                acc[b * 4 + 1] = fmaf(p, k1f, acc[b * 4 + 1] * corr);
                                acc[b * 4 + 2] = fmaf(p, k2f, acc[b * 4 + 2] * corr);
                                acc[b * 4 + 3] = fmaf(p, k3f, acc[b * 4 + 3] * corr);
                            }
                        }
                    }
                    __syncthreads();
                }
            } else {
                int32_t q_i8[4] = { 0, 0, 0, 0 };
                float q_sc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float q_lane_sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float zp_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                if (head < n_heads) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        float q0, q1, q2, q3;
                        hix2_unpack_h2_word(qp[b].x, q0, q1);
                        hix2_unpack_h2_word(qp[b].y, q2, q3);
                        float fsum_unused = 0.0f;
                        const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(q0, q1, q2, q3, fsum_unused));
                        q_sc[b] = amax * (1.0f / 127.0f) * st->mla_scale;
                        q_lane_sum[b] = ((q0 + q1) + (q2 + q3)) * st->mla_scale;
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        q_i8[b] = static_cast<int32_t>(hix2_pack_i8x4_from_f(q0, q1, q2, q3, inv));
                    }
                }
                const uint32_t rec_bytes = hd + 4u * (hd >> 5);
                const uint32_t n_u4 = hd >> 4;
                const uint32_t n_grp = hd >> 5;
                G_CPTR(uint8_t) main_i8_ptr = reinterpret_cast<G_CPTR(uint8_t)>(main_kv_va);
                for (uint32_t s_base = sel_lo; s_base < sel_hi; s_base += 8u) {
                    const uint32_t s_idx = s_base + wave;
                    G_CPTR(uint8_t) key_rec = nullptr;
                    if (s_idx < sel_hi) {
                        const int32_t crow = sel_ptr[s_idx];
                        if (crow >= 0) {
                            key_rec = main_i8_ptr + static_cast<uint64_t>(static_cast<uint32_t>(crow)) * rec_bytes;
                        }
                    }
                    if (lane == 0u) s_valid[wave] = (key_rec != nullptr) ? 1u : 0u;
                    if (key_rec != nullptr) {
                        if ((hd & 127u) == 0u) {
                            if (lane < n_u4) {
                                *reinterpret_cast<uint4*>(&s_u.i8.k_i8[wave][lane * 4u]) =
                                    reinterpret_cast<G_CPTR(uint4)>(key_rec)[lane];
                            }
                        } else {
                            const uint32_t n_u32 = hd >> 2;
                            for (uint32_t wi = lane; wi < n_u32; wi += kWaveSize) {
                                s_u.i8.k_i8[wave][wi] = reinterpret_cast<G_CPTR(uint32_t)>(key_rec)[wi];
                            }
                        }
                        if (lane < n_grp) {
                            s_u.i8.k_meta[wave][lane] = reinterpret_cast<G_CPTR(uint32_t)>(key_rec + hd)[lane];
                        }
                    }
                    __syncthreads();
                    if (head < n_heads) {
                        const uint32_t rem = sel_hi - s_base;
                        const uint32_t n_kt = (rem < 8u) ? rem : 8u;
                        const uint32_t g_in_b = lane >> 3;
                        for (uint32_t kt_base = 0u; kt_base < n_kt; kt_base += 4u) {
                            const uint32_t sub_rem = n_kt - kt_base;
                            const uint32_t n_sub = (sub_rem < 4u) ? sub_rem : 4u;
                            float tile_scores[4];
                            float tile_high = high;
                            uint32_t valid_mask = 0u;
                            #pragma unroll
                            for (uint32_t s = 0u; s < 4u; ++s) {
                                const uint32_t kt = kt_base + s;
                                if (s >= n_sub || s_valid[kt] == 0u) continue;
                                valid_mask |= (1u << s);
                                float d_acc = 0.0f;
                                #pragma unroll
                                for (int b = 0; b < 4; ++b) {
                                    const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                                    if (d + 3u < hd) {
                                        const uint32_t kw = s_u.i8.k_i8[kt][static_cast<uint32_t>(b) * 32u + lane];
                                        const uint32_t km = s_u.i8.k_meta[kt][static_cast<uint32_t>(b) * 4u + g_in_b];
                                        float k_sc = 0.0f, k_zp = 0.0f;
                                        hix2_unpack_h2_word(km, k_sc, k_zp);
                                        const int32_t gd = sdot4_i8(q_i8[b], static_cast<int32_t>(kw), 0);
                                        d_acc = fmaf(k_zp, q_lane_sum[b], fmaf(q_sc[b] * k_sc, static_cast<float>(gd), d_acc));
                                    }
                                }
                                const float score_v = hix2_wave_sum_f32(d_acc);
                                const float score = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, score_v)));
                                tile_scores[s] = score;
                                tile_high = fmaxf(tile_high, score);
                            }
                            if (valid_mask != 0u) {
                                if (tile_high > high) {
                                    const float tile_corr = exp_f32(high - tile_high);
                                    denom *= tile_corr;
                                    #pragma unroll
                                    for (int i = 0; i < 16; ++i) acc[i] *= tile_corr;
                                    #pragma unroll
                                    for (int b = 0; b < 4; ++b) zp_acc[b] *= tile_corr;
                                    high = tile_high;
                                }
                                #pragma unroll
                                for (uint32_t s = 0u; s < 4u; ++s) {
                                    if ((valid_mask & (1u << s)) == 0u) continue;
                                    const uint32_t kt = kt_base + s;
                                    const float p = exp_f32(tile_scores[s] - high);
                                    denom += p;
                                    #pragma unroll
                                    for (int b = 0; b < 4; ++b) {
                                        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                                        if (d + 3u < hd) {
                                            const uint32_t kw = s_u.i8.k_i8[kt][static_cast<uint32_t>(b) * 32u + lane];
                                            const uint32_t km = s_u.i8.k_meta[kt][static_cast<uint32_t>(b) * 4u + g_in_b];
                                            float k_sc = 0.0f, k_zp = 0.0f;
                                            hix2_unpack_h2_word(km, k_sc, k_zp);
                                            const float p_sc = p * k_sc;
                                            zp_acc[b] = fmaf(p, k_zp, zp_acc[b]);
                                            acc[b * 4 + 0] = fmaf(p_sc, static_cast<float>(static_cast<int8_t>(kw & 0xFFu)), acc[b * 4 + 0]);
                                            acc[b * 4 + 1] = fmaf(p_sc, static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFu)), acc[b * 4 + 1]);
                                            acc[b * 4 + 2] = fmaf(p_sc, static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFu)), acc[b * 4 + 2]);
                                            acc[b * 4 + 3] = fmaf(p_sc, static_cast<float>(static_cast<int8_t>((kw >> 24) & 0xFFu)), acc[b * 4 + 3]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
                if (head < n_heads) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                        if (d + 3u < hd) {
                            const float zb = zp_acc[b];
                            acc[b * 4 + 0] += zb;
                            acc[b * 4 + 1] += zb;
                            acc[b * 4 + 2] += zb;
                            acc[b * 4 + 3] += zb;
                        }
                    }
                }
            }
        }
        if (head < n_heads) {
            const uint64_t lse_off = ((static_cast<uint64_t>(m) * split_k + sk) * n_heads + head) * 2ull;
            if (lane == 0u) {
                part_lse[lse_off + 0ull] = high;
                part_lse[lse_off + 1ull] = denom;
            }
            G_PTR(float) dst = part_o + ((static_cast<uint64_t>(m) * split_k + sk) * n_heads + head) * hd;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t d = static_cast<uint32_t>(b) * 128u + lane * 4u;
                if (d + 3u < hd) {
                    *reinterpret_cast<G_PTR(float4)>(dst + d) =
                        make_float4(acc[b * 4 + 0], acc[b * 4 + 1], acc[b * 4 + 2], acc[b * 4 + 3]);
                }
            }
        }
    }
}

__device__ __forceinline__ void phase_mla_reduce_invrope_fwht(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t start_pos,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    const uint32_t n_heads = st->n_heads_local;
    const uint32_t hd = st->head_dim;
    const uint32_t rd = st->qk_rope_head_dim;
    const uint32_t h_groups = (n_heads + 7u) >> 3;
    const uint32_t max_sk = (st->mla_split_k > 0u) ? st->mla_split_k : 1u;
    const uint32_t fit_sk = mega_ctas / (h_groups * m_tokens);
    const uint32_t split_k = (fit_sk > 0u) ? ((fit_sk < max_sk) ? fit_sk : max_sk) : 1u;
    const bool compressed = (lay->compress_ratio != 0u);
    const float theta = compressed ? st->compress_rope_theta : st->rope_theta;
    const uint32_t orig_max = compressed ? st->rope_compress_orig_max_pos : 0u;
    const uint32_t o_grp_in = (n_heads * hd) / st->o_groups_local;
    const bool fuse_fwht = (o_grp_in == hd) && ((hd & 127u) == 0u) && (st->hi2_rot_in <= 128u);

    if (cta == 0u) {
        const uint32_t win_cap = st->window_cap;
        const uint32_t win_rows = (m_tokens < win_cap) ? m_tokens : win_cap;
        const uint32_t win_skip = m_tokens - win_rows;
        G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(st->kv_va) + static_cast<uint64_t>(win_skip) * hd;
        G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(lay->kv_window_va);
        for (uint32_t rm = 0u; rm < win_rows; ++rm) {
            const uint32_t slot = (start_pos + win_skip + rm) % win_cap;
            for (uint32_t d = tid; d < hd; d += kThreads) {
                dst[static_cast<uint64_t>(slot) * hd + d] = src[static_cast<uint64_t>(rm) * hd + d];
            }
        }
    }

    G_CPTR(float) part_o = reinterpret_cast<G_CPTR(float)>(st->mla_part_o_va);
    G_CPTR(float) part_lse = reinterpret_cast<G_CPTR(float)>(st->mla_part_lse_va);
    G_CPTR(float) sink = reinterpret_cast<G_CPTR(float)>(lay->attn_sink_va);
    G_PTR(uint16_t) o_out = reinterpret_cast<G_PTR(uint16_t)>(st->o_va);
    const uint32_t tot_jobs = m_tokens * n_heads;
    const uint32_t tiles = hd >> 7;
    const uint32_t rope_start = hd - rd;

    for (uint32_t job = cta; job < tot_jobs; job += mega_ctas) {
        const uint32_t m = job / n_heads;
        const uint32_t head = job - m * n_heads;
        const float sink_val = sink[head];
        float max_h = sink_val;
        for (uint32_t sk = 0u; sk < split_k; ++sk) {
            const uint64_t loff = ((static_cast<uint64_t>(m) * split_k + sk) * n_heads + head) * 2ull;
            if (part_lse[loff + 1ull] > 0.0f) max_h = fmaxf(max_h, part_lse[loff]);
        }
        float tot_d = exp_f32(sink_val - max_h);
        for (uint32_t sk = 0u; sk < split_k; ++sk) {
            const uint64_t loff = ((static_cast<uint64_t>(m) * split_k + sk) * n_heads + head) * 2ull;
            const float dm = part_lse[loff + 1ull];
            if (dm > 0.0f) tot_d += dm * exp_f32(part_lse[loff] - max_h);
        }
        const float inv_d = (tot_d > 0.0f) ? (1.0f / tot_d) : 0.0f;

        float local_am = 0.0f;
        G_PTR(uint16_t) o_row = o_out + static_cast<uint64_t>(job) * hd;
        for (uint32_t t = wave; t < tiles; t += kWaves) {
            const uint32_t d0 = t * 128u + lane * 4u;
            float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint32_t sk = 0u; sk < split_k; ++sk) {
                const uint64_t loff = ((static_cast<uint64_t>(m) * split_k + sk) * n_heads + head) * 2ull;
                const float dm = part_lse[loff + 1ull];
                if (dm <= 0.0f) continue;
                const float corr = exp_f32(part_lse[loff] - max_h);
                const float4 po = *reinterpret_cast<G_CPTR(float4)>(
                    part_o + ((static_cast<uint64_t>(m) * split_k + sk) * n_heads + head) * hd + d0);
                v[0] = fmaf(po.x, corr, v[0]);
                v[1] = fmaf(po.y, corr, v[1]);
                v[2] = fmaf(po.z, corr, v[2]);
                v[3] = fmaf(po.w, corr, v[3]);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= inv_d;
            if (d0 >= rope_start) {
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint32_t pi = (d0 + static_cast<uint32_t>(pair * 2) - rope_start) >> 1;
                    const float freq = rope_freq(
                        pi, rd, theta, orig_max,
                        st->rope_compress_factor, st->rope_compress_beta_fast, st->rope_compress_beta_slow, compressed);
                    float s = 0.0f, c = 0.0f;
                    sincosf(static_cast<float>(start_pos + m) * freq, &s, &c);
                    s = -s;
                    const float x0 = v[pair * 2 + 0], x1 = v[pair * 2 + 1];
                    v[pair * 2 + 0] = x0 * c - x1 * s;
                    v[pair * 2 + 1] = x0 * s + x1 * c;
                }
            }
            *reinterpret_cast<G_PTR(uint2)>(o_row + d0) = make_uint2(
                hix2_pack_h2_bits(v[0], v[1]),
                hix2_pack_h2_bits(v[2], v[3]));
            if (fuse_fwht) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v[i] = hix2_round_f16_f(v[i]) * hix2_rademacher_sign(st->hi2_col_seed, d0 + static_cast<uint32_t>(i));
                }
                if (st->hi2_rot_in >= 128u) hix2_fwht128_wave32_regs(v, lane);
                local_am = fmaxf(local_am, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
            }
        }
        if (fuse_fwht) {
            const float tok_am = reduce_max_256(local_am, wave, lane, s_red);
            const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
            G_PTR(int8_t) oi8 = reinterpret_cast<G_PTR(int8_t)>(st->x_i8_va) + static_cast<uint64_t>(job) * hd;
            if (tid == 0u) reinterpret_cast<G_PTR(float)>(st->x_sc_va)[job] = tok_am * (1.0f / 127.0f);
            for (uint32_t t = wave; t < tiles; t += kWaves) {
                const uint32_t d0 = t * 128u + lane * 4u;
                const uint2 xp = *reinterpret_cast<G_CPTR(uint2)>(o_row + d0);
                float f[4];
                hix2_unpack_h2_word(xp.x, f[0], f[1]);
                hix2_unpack_h2_word(xp.y, f[2], f[3]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    f[i] *= hix2_rademacher_sign(st->hi2_col_seed, d0 + static_cast<uint32_t>(i));
                }
                if (st->hi2_rot_in >= 128u) hix2_fwht128_wave32_regs(f, lane);
                *reinterpret_cast<G_PTR(uint32_t)>(oi8 + d0) = hix2_pack_i8x4_from_f(f[0], f[1], f[2], f[3], inv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused AR + mhc_combine, Vectorized float4 router + EP filter, MoE accum, LM head
// ---------------------------------------------------------------------------

// Exact-FP32 3-hop hierarchical 4+4 PLX P2P AR (n_elems >= 65536u prefill payloads).
// Small decode/verify payloads (m=1..8) use fused 1-hop flat push (ar_mode==3/1).
__device__ __forceinline__ uint32_t phase_ar_hier_hop1(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t m_tokens,
    uint32_t seq_base,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    G_CPTR(Hix2P2pState) ps = (st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    if (ps == nullptr) return 0u;
    const uint32_t tot_elems = m_tokens * st->hidden_size;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t topo_cfg = ds41_p2p_hier_topo_cfg(st);
    if (topo_cfg == 0u) return 0u;
    const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, rank, topo_cfg);
    const uint32_t G = topo.group_size;
    if (G < 2u || (G & (G - 1u)) != 0u) return 0u;
    const uint32_t chunk_elems = tot_elems >> static_cast<uint32_t>(__builtin_ctz(G));
    const uint64_t max_bytes = ps->max_bytes;
    const uint32_t p1 = (seq_base + 1u) & 1u;
    const uint32_t gid = cta * kThreads + tid;
    const uint32_t gstride = mega_ctas * kThreads;
    G_CPTR(uint4) self4 = reinterpret_cast<G_CPTR(uint4)>(st->delta_va);
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t lj = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
        const uint32_t peer = topo.group_base + lj;
        const uint32_t j_start = (lj * chunk_elems < tot_elems) ? (lj * chunk_elems) : tot_elems;
        const uint32_t j_end = ((lj + 1u) * chunk_elems < tot_elems) ? ((lj + 1u) * chunk_elems) : tot_elems;
        const uint32_t n4 = (j_end - j_start) >> 3;
        const uint32_t s4_off = j_start >> 3;
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
            (static_cast<uint64_t>(p1) * world + rank) * max_bytes);
        for (uint32_t i = gid; i < n4; i += gstride) {
            store_nt_u4(&dst4[i], self4[s4_off + i]);
        }
    }
    return topo.group_peer_mask;
}

__device__ __forceinline__ uint32_t phase_ar_hier_hop2(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t m_tokens,
    uint32_t seq_base,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    G_CPTR(Hix2P2pState) ps = (st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    if (ps == nullptr) return 0u;
    const uint32_t tot_elems = m_tokens * st->hidden_size;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t topo_cfg = ds41_p2p_hier_topo_cfg(st);
    if (topo_cfg == 0u) return 0u;
    const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, rank, topo_cfg);
    const uint32_t G = topo.group_size;
    if (G < 2u) return 0u;
    const uint32_t chunk_elems = (((tot_elems + G - 1u) / G) + 7u) & ~7u;
    const uint64_t max_bytes = ps->max_bytes;
    const uint64_t half_slot = (max_bytes >> 1) & ~15ull;
    const uint32_t p1 = (seq_base + 1u) & 1u;
    const uint32_t p2 = (seq_base + 2u) & 1u;
    const uint32_t gid = cta * kThreads + tid;
    const uint32_t gstride = mega_ctas * kThreads;
    const uint32_t my_start = (topo.local_rank * chunk_elems < tot_elems) ? (topo.local_rank * chunk_elems) : tot_elems;
    const uint32_t my_end = ((topo.local_rank + 1u) * chunk_elems < tot_elems) ? ((topo.local_rank + 1u) * chunk_elems) : tot_elems;
    const uint32_t my_n4f = (my_end - my_start) >> 2;
    const uint32_t my_u2_off = my_start >> 2;
    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * world * max_bytes;
    G_CPTR(uint2) self2 = reinterpret_cast<G_CPTR(uint2)>(st->delta_va);
    G_PTR(uint4) self_p2 = reinterpret_cast<G_PTR(uint4)>(
        reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) +
        (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot);
    for (uint32_t i = gid; i < my_n4f; i += gstride) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (uint32_t lj = 0u; lj < G; ++lj) {
            uint2 v2;
            if (lj == topo.local_rank) {
                v2 = self2[my_u2_off + i];
            } else {
                v2 = reinterpret_cast<G_CPTR(uint2)>(mine_p1 + static_cast<uint64_t>(topo.group_base + lj) * max_bytes)[i];
            }
            float f0, f1, f2, f3;
            hix2_unpack_h2_word(v2.x, f0, f1);
            hix2_unpack_h2_word(v2.y, f2, f3);
            s0 += f0; s1 += f1; s2 += f2; s3 += f3;
        }
        const uint4 pk_f4 = make_uint4(
            __builtin_bit_cast(uint32_t, s0), __builtin_bit_cast(uint32_t, s1),
            __builtin_bit_cast(uint32_t, s2), __builtin_bit_cast(uint32_t, s3));
        self_p2[i] = pk_f4;
        uint32_t cm = topo.cross_peer_mask;
        while (cm != 0u) {
            const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
            cm &= (cm - 1u);
            G_PTR(uint4) dst_cp = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot);
            store_nt_u4(&dst_cp[i], pk_f4);
        }
    }
    return topo.cross_peer_mask;
}

__device__ __forceinline__ uint32_t phase_ar_hier_hop3(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t m_tokens,
    uint32_t seq_base,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    G_CPTR(Hix2P2pState) ps = (st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    if (ps == nullptr) return 0u;
    const uint32_t tot_elems = m_tokens * st->hidden_size;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t topo_cfg = ds41_p2p_hier_topo_cfg(st);
    if (topo_cfg == 0u) return 0u;
    const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, rank, topo_cfg);
    const uint32_t G = topo.group_size;
    if (G < 2u) return 0u;
    const uint32_t chunk_elems = (((tot_elems + G - 1u) / G) + 7u) & ~7u;
    const uint64_t max_bytes = ps->max_bytes;
    const uint64_t half_slot = (max_bytes >> 1) & ~15ull;
    const uint32_t p2 = (seq_base + 2u) & 1u;
    const uint32_t p3 = (seq_base + 1u) & 1u;
    const uint32_t gid = cta * kThreads + tid;
    const uint32_t gstride = mega_ctas * kThreads;
    const uint32_t my_start = (topo.local_rank * chunk_elems < tot_elems) ? (topo.local_rank * chunk_elems) : tot_elems;
    const uint32_t my_end = ((topo.local_rank + 1u) * chunk_elems < tot_elems) ? ((topo.local_rank + 1u) * chunk_elems) : tot_elems;
    const uint32_t my_n4h = (my_end - my_start) >> 3;
    const uint32_t my_u4_off = my_start >> 3;
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * world * max_bytes + half_slot;
    G_PTR(uint4) self_delta4 = reinterpret_cast<G_PTR(uint4)>(st->delta_va);
    for (uint32_t i = gid; i < my_n4h; i += gstride) {
        float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
            const uint32_t sr = isl * G + topo.local_rank;
            G_CPTR(float4) sf = reinterpret_cast<G_CPTR(float4)>(mine_p2 + static_cast<uint64_t>(sr) * max_bytes);
            const float4 f0 = sf[i * 2u + 0u];
            const float4 f1 = sf[i * 2u + 1u];
            a[0] += f0.x; a[1] += f0.y; a[2] += f0.z; a[3] += f0.w;
            a[4] += f1.x; a[5] += f1.y; a[6] += f1.z; a[7] += f1.w;
        }
        const uint4 pk_h = make_uint4(
            hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]),
            hix2_pack_h2_bits(a[4], a[5]), hix2_pack_h2_bits(a[6], a[7]));
        self_delta4[my_u4_off + i] = pk_h;
        for (uint32_t k = 1u; k < G; ++k) {
            const uint32_t lj = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
            const uint32_t peer = topo.group_base + lj;
            G_PTR(uint4) dst_ag = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot);
            store_nt_u4(&dst_ag[i], pk_h);
        }
    }
    return topo.group_peer_mask;
}

template <bool IsTp>
__device__ __forceinline__ void phase_ar_mhc_combine_fused(
    G_CPTR(Hix2Ds41MegaState) st,
    uint64_t gates_va,
    uint32_t m_tokens,
    uint32_t p2p_seq_or_base,
    uint32_t p2p_ar_mode,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t h = st->hidden_size;
    const uint32_t hc = st->hc_count;
    const uint32_t tot_elems = m_tokens * h;
    G_CPTR(uint16_t) self_d = reinterpret_cast<G_CPTR(uint16_t)>(st->delta_va);
    G_PTR(float) res_base = reinterpret_cast<G_PTR(float)>(st->res_va);
    G_CPTR(float) g_base = reinterpret_cast<G_CPTR(float)>(gates_va);
    G_CPTR(Hix2P2pState) ps = (IsTp && p2p_ar_mode != 0u && st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    const uint32_t gid = cta * kThreads + tid;
    const uint32_t gstride = mega_ctas * kThreads;

    auto combine_u4 = [&](uint32_t idx8, uint4 dv_pk) __attribute__((always_inline)) {
        const uint32_t idx = idx8 * 8u;
        const uint32_t m = idx / h;
        const uint32_t d = idx - m * h;
        G_CPTR(float) g = g_base + static_cast<uint64_t>(m) * 24u;
        G_PTR(float) res = res_base + static_cast<uint64_t>(m) * hc * h + d;
        float dv[8];
        hix2_unpack_h2_word(dv_pk.x, dv[0], dv[1]);
        hix2_unpack_h2_word(dv_pk.y, dv[2], dv[3]);
        hix2_unpack_h2_word(dv_pk.z, dv[4], dv[5]);
        hix2_unpack_h2_word(dv_pk.w, dv[6], dv[7]);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t off = half * 4u;
            float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 r1 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 r2 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 r3 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (hc > 0u) r0 = *reinterpret_cast<G_CPTR(float4)>(res + off);
            if (hc > 1u) r1 = *reinterpret_cast<G_CPTR(float4)>(res + h + off);
            if (hc > 2u) r2 = *reinterpret_cast<G_CPTR(float4)>(res + static_cast<uint64_t>(2u) * h + off);
            if (hc > 3u) r3 = *reinterpret_cast<G_CPTR(float4)>(res + static_cast<uint64_t>(3u) * h + off);
            for (uint32_t j = 0u; j < hc && j < 4u; ++j) {
                const float gj_d = g[4u + j];
                const float g0 = g[8u + 0u + j], g1 = g[8u + 4u + j], g2 = g[8u + 8u + j], g3 = g[8u + 12u + j];
                float4 o;
                o.x = fmaf(g3, r3.x, fmaf(g2, r2.x, fmaf(g1, r1.x, fmaf(g0, r0.x, gj_d * dv[off + 0u]))));
                o.y = fmaf(g3, r3.y, fmaf(g2, r2.y, fmaf(g1, r1.y, fmaf(g0, r0.y, gj_d * dv[off + 1u]))));
                o.z = fmaf(g3, r3.z, fmaf(g2, r2.z, fmaf(g1, r1.z, fmaf(g0, r0.z, gj_d * dv[off + 2u]))));
                o.w = fmaf(g3, r3.w, fmaf(g2, r2.w, fmaf(g1, r1.w, fmaf(g0, r0.w, gj_d * dv[off + 3u]))));
                *reinterpret_cast<G_PTR(float4)>(res + static_cast<uint64_t>(j) * h + off) = o;
            }
        }
    };

    if constexpr (IsTp) {
        if (ps != nullptr && p2p_ar_mode == 2u) {
            // Final fused float4 mHC combine from own delta_va + intra-island AG chunks (after Hop 1..3).
            const uint32_t rank = ps->rank;
            const uint32_t world = ps->world;
            const uint32_t topo_cfg = ds41_p2p_hier_topo_cfg(st);
            if (topo_cfg == 0u) return;
            const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, rank, topo_cfg);
            const uint32_t G = topo.group_size;
            if (G < 2u) return;
            const uint32_t chunk_elems = (((tot_elems + G - 1u) / G) + 7u) & ~7u;
            const uint64_t max_bytes = ps->max_bytes;
            const uint64_t half_slot = (max_bytes >> 1) & ~15ull;
            const uint32_t p3 = (p2p_seq_or_base + 1u) & 1u;
            G_CPTR(uint4) self_delta4 = reinterpret_cast<G_CPTR(uint4)>(st->delta_va);
            G_CPTR(uint8_t) mine_p3 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                      static_cast<uint64_t>(p3) * world * max_bytes + half_slot;
            const uint32_t tot_u4 = tot_elems >> 3;
            for (uint32_t idx8 = gid; idx8 < tot_u4; idx8 += gstride) {
                const uint32_t owner_l = (idx8 * 8u) / chunk_elems;
                const uint32_t loc_i = idx8 - (owner_l * (chunk_elems >> 3));
                uint4 dv_pk;
                if (owner_l == topo.local_rank) {
                    dv_pk = self_delta4[idx8];
                } else {
                    dv_pk = reinterpret_cast<G_CPTR(uint4)>(mine_p3 + static_cast<uint64_t>(topo.group_base + owner_l) * max_bytes)[loc_i];
                }
                combine_u4(idx8, dv_pk);
            }
            return;
        }
    }

    const uint32_t rank = (ps != nullptr) ? ps->rank : 0u;
    const uint32_t world = (ps != nullptr) ? ps->world : 1u;
    if ((h & 7u) == 0u && ((st->delta_va & 15ull) == 0ull)) {
        const uint32_t tot_u4 = tot_elems >> 3;
        const uint64_t max_u4 = (ps != nullptr) ? (ps->max_bytes >> 4) : 0ull;
        G_CPTR(uint4) self4 = reinterpret_cast<G_CPTR(uint4)>(self_d);
        G_CPTR(uint4) mine4 = (ps != nullptr)
            ? (reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
               static_cast<uint64_t>(p2p_seq_or_base & 1u) * world * max_u4)
            : nullptr;
        for (uint32_t idx8 = gid; idx8 < tot_u4; idx8 += gstride) {
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            if (IsTp && ps != nullptr) {
                for (uint32_t j = 0u; j < world; ++j) {
                    uint4 v4;
                    if (j == rank) {
                        v4 = self4[idx8];
                    } else {
                        v4 = mine4[static_cast<uint64_t>(j) * max_u4 + idx8];
                    }
                    float f0, f1;
                    hix2_unpack_h2_word(v4.x, f0, f1); a[0] += f0; a[1] += f1;
                    hix2_unpack_h2_word(v4.y, f0, f1); a[2] += f0; a[3] += f1;
                    hix2_unpack_h2_word(v4.z, f0, f1); a[4] += f0; a[5] += f1;
                    hix2_unpack_h2_word(v4.w, f0, f1); a[6] += f0; a[7] += f1;
                }
            } else {
                const uint4 v4 = self4[idx8];
                hix2_unpack_h2_word(v4.x, a[0], a[1]);
                hix2_unpack_h2_word(v4.y, a[2], a[3]);
                hix2_unpack_h2_word(v4.z, a[4], a[5]);
                hix2_unpack_h2_word(v4.w, a[6], a[7]);
            }
            const uint4 dv_pk = make_uint4(
                hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]),
                hix2_pack_h2_bits(a[4], a[5]), hix2_pack_h2_bits(a[6], a[7]));
            combine_u4(idx8, dv_pk);
        }
        return;
    }

    const uint64_t max_u16 = (ps != nullptr) ? (ps->max_bytes >> 1) : 0ull;
    G_CPTR(uint16_t) mine = (ps != nullptr)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
           static_cast<uint64_t>(p2p_seq_or_base & 1u) * world * max_u16)
        : nullptr;
    for (uint32_t idx = gid; idx < tot_elems; idx += gstride) {
        float dv = 0.0f;
        if (IsTp && ps != nullptr) {
            for (uint32_t j = 0u; j < world; ++j) {
                dv += hix2_h_bits2f((j == rank) ? self_d[idx] : mine[static_cast<uint64_t>(j) * max_u16 + idx]);
            }
        } else {
            dv = hix2_h_bits2f(self_d[idx]);
        }
        const uint32_t m = idx / h;
        const uint32_t d = idx - m * h;
        G_CPTR(float) g = g_base + static_cast<uint64_t>(m) * 24u;
        G_PTR(float) res = res_base + static_cast<uint64_t>(m) * hc * h + d;
        float r0 = (hc > 0u) ? res[0] : 0.0f;
        float r1 = (hc > 1u) ? res[h] : 0.0f;
        float r2 = (hc > 2u) ? res[static_cast<uint64_t>(2u) * h] : 0.0f;
        float r3 = (hc > 3u) ? res[static_cast<uint64_t>(3u) * h] : 0.0f;
        for (uint32_t j = 0u; j < hc && j < 4u; ++j) {
            float acc = g[4u + j] * dv;
            acc = fmaf(g[8u + 0u + j], r0, acc);
            acc = fmaf(g[8u + 4u + j], r1, acc);
            acc = fmaf(g[8u + 8u + j], r2, acc);
            acc = fmaf(g[8u + 12u + j], r3, acc);
            res[static_cast<uint64_t>(j) * h] = acc;
        }
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void phase_router_score_f4(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t wave,
    uint32_t lane) {
    const uint32_t h = st->hidden_size;
    const uint32_t ne = st->n_experts;
    const bool w_bf16 = (lay->flags & HIX2_DS41_LAY_GATE_W_BF16) != 0u;
    const bool sqrt_sp = (st->state_flags & HIX2_DS41_ST_SQRTSOFTPLUS) != 0u;
    G_CPTR(float) bias = (lay->gate_bias_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(lay->gate_bias_va) : nullptr;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(st->router_sc_va);
    G_PTR(float) out_ch = reinterpret_cast<G_PTR(float)>(st->router_ch_va);
    const uint32_t k_vec = h & ~7u;
    const uint32_t gw = cta * kWaves + wave;
    const uint32_t tw = mega_ctas * kWaves;
    constexpr uint32_t kTileM = (MaxM <= 4u) ? MaxM : 4u;
    // Read gate_w[e] ONCE per <=4-token sub-batch (no dynamic dots[m] -> zero v_movrel/scratch).
    for (uint32_t e = gw; e < ne; e += tw) {
        G_CPTR(uint16_t) wr = reinterpret_cast<G_CPTR(uint16_t)>(lay->gate_w_va) + static_cast<uint64_t>(e) * h;
        const float b_e = (bias != nullptr) ? bias[e] : 0.0f;
        for (uint32_t m_base = 0u; m_base < m_tokens; m_base += kTileM) {
            float dots[kTileM];
            #pragma unroll
            for (uint32_t tm = 0u; tm < kTileM; ++tm) dots[tm] = 0.0f;
            for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
                const float4 wv4 = *reinterpret_cast<G_CPTR(float4)>(wr + k);
                const uint32_t wp[4] = {
                    __builtin_bit_cast(uint32_t, wv4.x), __builtin_bit_cast(uint32_t, wv4.y),
                    __builtin_bit_cast(uint32_t, wv4.z), __builtin_bit_cast(uint32_t, wv4.w),
                };
                #pragma unroll
                for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                    const uint32_t m = m_base + tm;
                    if (m < m_tokens) {
                        G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(st->norm_out_va) + static_cast<uint64_t>(m) * h;
                        const float4 xv4 = *reinterpret_cast<G_CPTR(float4)>(x + k);
                        const uint32_t xp[4] = {
                            __builtin_bit_cast(uint32_t, xv4.x), __builtin_bit_cast(uint32_t, xv4.y),
                            __builtin_bit_cast(uint32_t, xv4.z), __builtin_bit_cast(uint32_t, xv4.w),
                        };
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            if (w_bf16) {
                                float x0, x1;
                                hix2_unpack_h2_word(xp[j], x0, x1);
                                dots[tm] = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), dots[tm]);
                                dots[tm] = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), dots[tm]);
                            } else {
                                dots[tm] = hix2_dot2_u32(xp[j], wp[j], dots[tm]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                const uint32_t m = m_base + tm;
                if (m < m_tokens) {
                    const float d = hix2_wave_sum_f32(dots[tm]);
                    if (lane == 0u) {
                        const float sc = sqrt_sp ? sqrtf(fmaxf(softplus_f32(d), 1.0e-30f)) : sigmoid_f32(d);
                        out_sc[static_cast<uint64_t>(m) * ne + e] = sc;
                        out_ch[static_cast<uint64_t>(m) * ne + e] = sc + b_e;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void phase_router_topk_ep_filter(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    float* s_score,
    float* s_choice,
    float* s_val,
    uint32_t* s_idx) {
    const uint32_t ne = st->n_experts;
    const uint32_t tk = st->top_k;
    const bool norm_prob = (st->state_flags & HIX2_DS41_ST_NORM_TOPK_PROB) != 0u;
    const bool is_ep = ((lay->flags & HIX2_DS41_LAY_MOE_IS_EP) != 0u) && (st->ep_world > 1u);
    const uint32_t ep_world = st->ep_world;
    const uint32_t ep_rank = st->ep_rank;
    for (uint32_t m = cta; m < m_tokens; m += mega_ctas) {
        G_CPTR(float) sc_r = reinterpret_cast<G_CPTR(float)>(st->router_sc_va) + static_cast<uint64_t>(m) * ne;
        G_PTR(float) ch_mut = reinterpret_cast<G_PTR(float)>(st->router_ch_va) + static_cast<uint64_t>(m) * ne;
        G_PTR(int32_t) out_ids = reinterpret_cast<G_PTR(int32_t)>(st->router_ids_va) + static_cast<uint64_t>(m) * tk;
        G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(st->router_wts_va) + static_cast<uint64_t>(m) * tk;
        const bool use_lds = (ne <= 512u);
        if (use_lds) {
            for (uint32_t e = tid; e < ne; e += kThreads) {
                s_score[e] = sc_r[e];
                s_choice[e] = ch_mut[e];
            }
            __syncthreads();
        }
        float sel_sum = 0.0f;
        for (uint32_t slot = 0u; slot < tk; ++slot) {
            float bv = -__builtin_huge_valf();
            uint32_t bi = kSkipEid;
            if (use_lds) {
                for (uint32_t e = tid; e < ne; e += kThreads) {
                    const float cv = s_choice[e];
                    if (cv > bv || (cv == bv && e < bi)) { bv = cv; bi = e; }
                }
            } else {
                for (uint32_t e = tid; e < ne; e += kThreads) {
                    const float cv = ch_mut[e];
                    if (cv > bv || (cv == bv && e < bi)) { bv = cv; bi = e; }
                }
            }
            hix2_block_argmax_256(bv, bi, tid, s_val, s_idx);
            const uint32_t best = s_idx[0];
            if (tid == 0u) {
                const float w = (best < ne) ? (use_lds ? s_score[best] : sc_r[best]) : 0.0f;
                out_ids[slot] = static_cast<int32_t>(best);
                out_wts[slot] = w;
                sel_sum += w;
                if (best < ne) {
                    if (use_lds) s_choice[best] = -__builtin_huge_valf();
                    else ch_mut[best] = -__builtin_huge_valf();
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            const float mul = (norm_prob && sel_sum > 0.0f)
                ? (st->routed_scaling_factor / sel_sum)
                : st->routed_scaling_factor;
            for (uint32_t slot = 0u; slot < tk; ++slot) {
                const uint32_t geid = static_cast<uint32_t>(out_ids[slot]);
                const float w = out_wts[slot] * mul;
                if (is_ep) {
                    if (geid < ne && (geid % ep_world) == ep_rank) {
                        out_ids[slot] = static_cast<int32_t>(geid / ep_world);
                        out_wts[slot] = w;
                    } else {
                        out_ids[slot] = static_cast<int32_t>(kSkipEid);
                        out_wts[slot] = 0.0f;
                    }
                } else {
                    out_wts[slot] = w;
                }
            }
        }
        __syncthreads();
    }
}

template <bool IsTp>
__device__ __forceinline__ void phase_ar1_nt_push(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t m_tokens,
    uint32_t p2p_seq,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    if constexpr (!IsTp) return;
    if (st->p2p_state_va == 0ull) return;
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va);
    const uint32_t world = ps->world;
    if (world <= 1u) return;
    const uint32_t rank = ps->rank;
    const uint32_t h = st->hidden_size;
    const uint32_t gid = cta * kThreads + tid;
    const uint32_t gstride = mega_ctas * kThreads;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    if ((h & 7u) == 0u && ((st->delta_va & 15ull) == 0ull)) {
        const uint32_t tot_u4 = (m_tokens * h) >> 3;
        const uint64_t max_u4 = ps->max_bytes >> 4;
        const uint64_t dst_off4 = (static_cast<uint64_t>(p2p_seq & 1u) * world + rank) * max_u4;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(st->delta_va);
        if (tot_u4 <= gstride) {
            if (host_mb) {
                if (gid < tot_u4) {
                    G_PTR(uint4) self_st4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[rank]) + dst_off4;
                    store_nt_u4(&self_st4[gid], src4[gid]);
                }
            } else {
                // Distribute (peer, idx8) across all CTAs instead of serializing world-1 writes on CTAs 0..2.
                const uint32_t flat_n = tot_u4 * (world - 1u);
                for (uint32_t flat = gid; flat < flat_n; flat += gstride) {
                    const uint32_t k = 1u + flat / tot_u4;
                    const uint32_t idx8 = flat - (k - 1u) * tot_u4;
                    const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
                    G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                    store_nt_u4(&peer4[idx8], src4[idx8]);
                }
            }
            return;
        }
        if (host_mb) {
            G_PTR(uint4) self_st4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[rank]) + dst_off4;
            for (uint32_t i = gid; i < tot_u4; i += gstride) store_nt_u4(&self_st4[i], src4[i]);
        } else {
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
                G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                for (uint32_t i = gid; i < tot_u4; i += gstride) store_nt_u4(&peer4[i], src4[i]);
            }
        }
        return;
    }
    const uint32_t tot_elems = m_tokens * h;
    const uint64_t max_u16 = ps->max_bytes >> 1;
    const uint64_t dst_off = (static_cast<uint64_t>(p2p_seq & 1u) * world + rank) * max_u16;
    G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(st->delta_va);
    if (host_mb) {
        G_PTR(uint16_t) self_st = reinterpret_cast<G_PTR(uint16_t)>(ps->peer_stage_va[rank]) + dst_off;
        for (uint32_t i = gid; i < tot_elems; i += gstride) store_nt_u16_scalar(&self_st[i], src[i]);
    } else {
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
            G_PTR(uint16_t) peer = reinterpret_cast<G_PTR(uint16_t)>(ps->peer_stage_va[j]) + dst_off;
            for (uint32_t i = gid; i < tot_elems; i += gstride) store_nt_u16_scalar(&peer[i], src[i]);
        }
    }
}

template <bool IsTp>
__device__ __forceinline__ void phase_moe_accum_nt_push(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t p2p_seq,
    uint32_t p2p_ar_mode,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t h = st->hidden_size;
    const uint32_t tk = st->top_k;
    const bool has_shared = (lay->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u;
    G_CPTR(uint16_t) routed = reinterpret_cast<G_CPTR(uint16_t)>(st->routed_out_va);
    G_CPTR(uint16_t) shared = reinterpret_cast<G_CPTR(uint16_t)>(st->shared_out_va);
    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(st->router_wts_va);
    G_PTR(uint16_t) delta = reinterpret_cast<G_PTR(uint16_t)>(st->delta_va);
    G_CPTR(Hix2P2pState) ps = (IsTp && p2p_ar_mode == 1u && st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    const bool do_push_1hop = (IsTp && ps != nullptr && ps->world > 1u);
    const uint32_t rank = do_push_1hop ? ps->rank : 0u;
    const uint32_t world = do_push_1hop ? ps->world : 1u;
    const uint32_t tot_elems = m_tokens * h;
    const uint32_t gid = cta * kThreads + tid;
    const uint32_t gstride = mega_ctas * kThreads;

    if ((h & 7u) == 0u && (((st->routed_out_va | st->shared_out_va | st->delta_va) & 15ull) == 0ull)) {
        const uint32_t h4 = h >> 3;
        const uint32_t tot_u4 = tot_elems >> 3;
        const uint64_t max_u4 = do_push_1hop ? (ps->max_bytes >> 4) : 0ull;
        const uint64_t dst_off4 = do_push_1hop ? ((static_cast<uint64_t>(p2p_seq & 1u) * world + rank) * max_u4) : 0ull;
        G_CPTR(uint4) routed4 = reinterpret_cast<G_CPTR(uint4)>(routed);
        G_CPTR(uint4) shared4 = reinterpret_cast<G_CPTR(uint4)>(shared);
        G_PTR(uint4) delta4 = reinterpret_cast<G_PTR(uint4)>(delta);
        if constexpr (IsTp) {
            if (do_push_1hop &&
                ((ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) == 0u) &&
                (tot_u4 <= gstride)) {
                // Spread self delta write (k=0) and world-1 peer NT pushes (k=1..world-1) across all CTAs
                // so PCIe TX queues saturate in parallel from L2-hot routed4/shared4 instead of stalling 3..15 CTAs.
                const uint32_t flat_n = tot_u4 * world;
                for (uint32_t flat = gid; flat < flat_n; flat += gstride) {
                    const uint32_t k = flat / tot_u4;
                    const uint32_t idx8 = flat - k * tot_u4;
                    const uint32_t m = idx8 / h4;
                    const uint32_t d8 = idx8 - m * h4;
                    G_CPTR(float) mw = wts + static_cast<uint64_t>(m) * tk;
                    float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
                    for (uint32_t s = 0u; s < tk; ++s) {
                        const float w = mw[s];
                        if (w != 0.0f) {
                            const uint4 r4 = routed4[static_cast<uint64_t>(m * tk + s) * h4 + d8];
                            float f0, f1;
                            hix2_unpack_h2_word(r4.x, f0, f1); a[0] = fmaf(w, f0, a[0]); a[1] = fmaf(w, f1, a[1]);
                            hix2_unpack_h2_word(r4.y, f0, f1); a[2] = fmaf(w, f0, a[2]); a[3] = fmaf(w, f1, a[3]);
                            hix2_unpack_h2_word(r4.z, f0, f1); a[4] = fmaf(w, f0, a[4]); a[5] = fmaf(w, f1, a[5]);
                            hix2_unpack_h2_word(r4.w, f0, f1); a[6] = fmaf(w, f0, a[6]); a[7] = fmaf(w, f1, a[7]);
                        }
                    }
                    if (has_shared) {
                        const uint4 s4 = shared4[idx8];
                        float f0, f1;
                        hix2_unpack_h2_word(s4.x, f0, f1); a[0] += f0; a[1] += f1;
                        hix2_unpack_h2_word(s4.y, f0, f1); a[2] += f0; a[3] += f1;
                        hix2_unpack_h2_word(s4.z, f0, f1); a[4] += f0; a[5] += f1;
                        hix2_unpack_h2_word(s4.w, f0, f1); a[6] += f0; a[7] += f1;
                    }
                    const uint4 pk = make_uint4(
                        hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]),
                        hix2_pack_h2_bits(a[4], a[5]), hix2_pack_h2_bits(a[6], a[7]));
                    if (k == 0u) {
                        delta4[idx8] = pk;
                    } else {
                        const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
                        G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                        store_nt_u4(&peer4[idx8], pk);
                    }
                }
                return;
            }
        }
        for (uint32_t idx8 = gid; idx8 < tot_u4; idx8 += gstride) {
            const uint32_t m = idx8 / h4;
            const uint32_t d8 = idx8 - m * h4;
            G_CPTR(float) mw = wts + static_cast<uint64_t>(m) * tk;
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (uint32_t s = 0u; s < tk; ++s) {
                const float w = mw[s];
                if (w != 0.0f) {
                    const uint4 r4 = routed4[static_cast<uint64_t>(m * tk + s) * h4 + d8];
                    float f0, f1;
                    hix2_unpack_h2_word(r4.x, f0, f1); a[0] = fmaf(w, f0, a[0]); a[1] = fmaf(w, f1, a[1]);
                    hix2_unpack_h2_word(r4.y, f0, f1); a[2] = fmaf(w, f0, a[2]); a[3] = fmaf(w, f1, a[3]);
                    hix2_unpack_h2_word(r4.z, f0, f1); a[4] = fmaf(w, f0, a[4]); a[5] = fmaf(w, f1, a[5]);
                    hix2_unpack_h2_word(r4.w, f0, f1); a[6] = fmaf(w, f0, a[6]); a[7] = fmaf(w, f1, a[7]);
                }
            }
            if (has_shared) {
                const uint4 s4 = shared4[idx8];
                float f0, f1;
                hix2_unpack_h2_word(s4.x, f0, f1); a[0] += f0; a[1] += f1;
                hix2_unpack_h2_word(s4.y, f0, f1); a[2] += f0; a[3] += f1;
                hix2_unpack_h2_word(s4.z, f0, f1); a[4] += f0; a[5] += f1;
                hix2_unpack_h2_word(s4.w, f0, f1); a[6] += f0; a[7] += f1;
            }
            const uint4 pk = make_uint4(
                hix2_pack_h2_bits(a[0], a[1]), hix2_pack_h2_bits(a[2], a[3]),
                hix2_pack_h2_bits(a[4], a[5]), hix2_pack_h2_bits(a[6], a[7]));
            delta4[idx8] = pk;
            if constexpr (IsTp) {
                if (do_push_1hop && tot_u4 <= gstride) {
                    if ((ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u) {
                        G_PTR(uint4) self_st4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[rank]) + dst_off4;
                        store_nt_u4(&self_st4[idx8], pk);
                    } else {
                        for (uint32_t k = 1u; k < world; ++k) {
                            const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
                            G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                            store_nt_u4(&peer4[idx8], pk);
                        }
                    }
                }
            }
        }
        if constexpr (IsTp) {
            if (do_push_1hop && tot_u4 > gstride) {
                if ((ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u) {
                    G_PTR(uint4) self_st4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[rank]) + dst_off4;
                    for (uint32_t i = gid; i < tot_u4; i += gstride) store_nt_u4(&self_st4[i], delta4[i]);
                } else {
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
                        G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                        for (uint32_t i = gid; i < tot_u4; i += gstride) store_nt_u4(&peer4[i], delta4[i]);
                    }
                }
            }
        }
        return;
    }

    const uint64_t max_u16 = do_push_1hop ? (ps->max_bytes >> 1) : 0ull;
    const uint64_t dst_off = do_push_1hop ? ((static_cast<uint64_t>(p2p_seq & 1u) * world + rank) * max_u16) : 0ull;
    for (uint32_t idx = gid; idx < tot_elems; idx += gstride) {
        const uint32_t m = idx / h;
        const uint32_t d = idx - m * h;
        G_CPTR(float) mw = wts + static_cast<uint64_t>(m) * tk;
        float acc = 0.0f;
        for (uint32_t s = 0u; s < tk; ++s) {
            const float w = mw[s];
            if (w != 0.0f) {
                acc = fmaf(w, hix2_h_bits2f(routed[static_cast<uint64_t>(m * tk + s) * h + d]), acc);
            }
        }
        if (has_shared) acc += hix2_h_bits2f(shared[idx]);
        const uint16_t hv = hix2_f2h_bits(acc);
        delta[idx] = hv;
        if (do_push_1hop) {
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = ds41_p2p_push_peer_idx(rank, world, k);
                G_PTR(uint16_t) peer = reinterpret_cast<G_PTR(uint16_t)>(ps->peer_stage_va[j]) + dst_off;
                store_nt_u16_scalar(&peer[idx], hv);
            }
        }
    }
}

__device__ __forceinline__ void phase_final_collapse_norm(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t n_out,
    uint32_t m_offset,
    bool has_prev,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_red) {
    const uint32_t h = st->hidden_size;
    const uint32_t hc = st->hc_count;
    const bool w_bf16 = (st->state_flags & HIX2_DS41_ST_FINAL_NORM_BF16) != 0u;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(st->final_norm_va);
    for (uint32_t oi = cta; oi < n_out; oi += mega_ctas) {
        const uint32_t m = m_offset + oi;
        G_CPTR(float) res = reinterpret_cast<G_CPTR(float)>(st->res_va) + static_cast<uint64_t>(m) * hc * h;
        G_CPTR(float) pg = has_prev
            ? (reinterpret_cast<G_CPTR(float)>(st->prev_gates_va) + static_cast<uint64_t>(m) * 24u)
            : nullptr;
        G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(st->final_h_va) + static_cast<uint64_t>(oi) * h;
        float sq = 0.0f;
        for (uint32_t d = tid; d < h; d += kThreads) {
            float v = 0.0f;
            if (pg != nullptr) {
                for (uint32_t s = 0u; s < hc && s < 4u; ++s) v = fmaf(pg[s], res[static_cast<uint64_t>(s) * h + d], v);
            } else {
                v = res[d];
            }
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(block_sum_256_safe(sq, wave, lane, s_red) / static_cast<float>(h) + st->rms_eps);
        for (uint32_t d = tid; d < h; d += kThreads) {
            float v = 0.0f;
            if (pg != nullptr) {
                for (uint32_t s = 0u; s < hc && s < 4u; ++s) v = fmaf(pg[s], res[static_cast<uint64_t>(s) * h + d], v);
            } else {
                v = res[d];
            }
            const float wv = w_bf16 ? hix2_bf16_bits2f(nw[d]) : hix2_h_bits2f(nw[d]);
            out[d] = hix2_f2h_bits(v * inv * wv);
        }
    }
}

template <uint32_t MaxM>
__device__ __forceinline__ void phase_lm_head_dense_top1(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t n_out,
    bool need_full_logits,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    MegaSmem<MaxM>& smem) {
    const uint32_t h = st->hidden_size;
    const uint32_t v_loc = st->head_vocab_local;
    const uint32_t v_off = st->head_vocab_offset;
    const bool w_bf16 = (st->state_flags & HIX2_DS41_ST_HEAD_BF16) != 0u;
    G_CPTR(uint16_t) head_w = reinterpret_cast<G_CPTR(uint16_t)>(st->head_va);
    G_PTR(float) logits_base = reinterpret_cast<G_PTR(float)>(st->logits_va);
    G_PTR(float) av = reinterpret_cast<G_PTR(float)>(st->argmax_val_va);
    G_PTR(uint32_t) ai = reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va);
    const uint32_t k_vec = h & ~7u;
    const uint32_t gw = cta * kWaves + wave;
    const uint32_t tw = mega_ctas * kWaves;

    constexpr uint32_t kTileM = (MaxM <= 4u) ? MaxM : 4u;
    constexpr uint32_t kExtraM = (MaxM > kTileM) ? (MaxM - kTileM) : 0u;
    float bv[kTileM];
    uint32_t bi[kTileM];
    #pragma unroll
    for (uint32_t tm = 0u; tm < kTileM; ++tm) {
        bv[tm] = -__builtin_huge_valf();
        bi[tm] = kSkipEid;
    }
    if constexpr (kExtraM > 0u) {
        if (n_out > kTileM && lane == 0u) {
            #pragma unroll 1
            for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                smem.lm.hi_bv[wave][ex] = -__builtin_huge_valf();
                smem.lm.hi_bi[wave][ex] = kSkipEid;
            }
        }
    }
    // Single pass over head_w[v] for all tokens (oi=0..3 in regs, oi>=4 in LDS acc_hi).
    for (uint32_t v = gw; v < v_loc; v += tw) {
        float acc[kTileM];
        #pragma unroll
        for (uint32_t tm = 0u; tm < kTileM; ++tm) acc[tm] = 0.0f;
        if constexpr (kExtraM > 0u) {
            if (n_out > kTileM) {
                #pragma unroll 1
                for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                    if (kTileM + ex < n_out) smem.lm.acc_hi[wave][ex][lane] = 0.0f;
                }
            }
        }
        G_CPTR(uint16_t) w = head_w + static_cast<uint64_t>(v) * h;
        for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
            const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w + k), kUseSlcMall ? 1u : 0u);
            const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
            #pragma unroll
            for (uint32_t tm = 0u; tm < kTileM; ++tm) {
                if (tm < n_out) {
                    const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(
                        reinterpret_cast<G_CPTR(uint16_t)>(st->final_h_va) + static_cast<uint64_t>(tm) * h + k);
                    const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        if (w_bf16) {
                            float x0, x1;
                            hix2_unpack_h2_word(xp[j], x0, x1);
                            acc[tm] = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), acc[tm]);
                            acc[tm] = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), acc[tm]);
                        } else {
                            acc[tm] = hix2_dot2_u32(xp[j], wp[j], acc[tm]);
                        }
                    }
                }
            }
            if constexpr (kExtraM > 0u) {
                if (n_out > kTileM) {
                    #pragma unroll 1
                    for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                        const uint32_t oi = kTileM + ex;
                        if (oi < n_out) {
                            const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(
                                reinterpret_cast<G_CPTR(uint16_t)>(st->final_h_va) + static_cast<uint64_t>(oi) * h + k);
                            const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
                            float a_ex = smem.lm.acc_hi[wave][ex][lane];
                            #pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                if (w_bf16) {
                                    float x0, x1;
                                    hix2_unpack_h2_word(xp[j], x0, x1);
                                    a_ex = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), a_ex);
                                    a_ex = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), a_ex);
                                } else {
                                    a_ex = hix2_dot2_u32(xp[j], wp[j], a_ex);
                                }
                            }
                            smem.lm.acc_hi[wave][ex][lane] = a_ex;
                        }
                    }
                }
            }
        }
        const uint32_t g_vid = v_off + v;
        #pragma unroll
        for (uint32_t tm = 0u; tm < kTileM; ++tm) {
            if (tm < n_out) {
                const float r = hix2_wave_sum_f32(acc[tm]);
                if (lane == 0u) {
                    if (need_full_logits) logits_base[static_cast<uint64_t>(tm) * v_loc + v] = r;
                    if (r > bv[tm] || (r == bv[tm] && g_vid < bi[tm])) { bv[tm] = r; bi[tm] = g_vid; }
                }
            }
        }
        if constexpr (kExtraM > 0u) {
            if (n_out > kTileM) {
                #pragma unroll 1
                for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                    const uint32_t oi = kTileM + ex;
                    if (oi < n_out) {
                        const float r = hix2_wave_sum_f32(smem.lm.acc_hi[wave][ex][lane]);
                        if (lane == 0u) {
                            if (need_full_logits) logits_base[static_cast<uint64_t>(oi) * v_loc + v] = r;
                            const float cbv = smem.lm.hi_bv[wave][ex];
                            const uint32_t cbi = smem.lm.hi_bi[wave][ex];
                            if (r > cbv || (r == cbv && g_vid < cbi)) {
                                smem.lm.hi_bv[wave][ex] = r;
                                smem.lm.hi_bi[wave][ex] = g_vid;
                            }
                        }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint32_t tm = 0u; tm < kTileM; ++tm) {
        const uint32_t oi = hix2_uniform_u32<false>(tm);
        if (oi < n_out) {
            const float lane_bv = (lane == 0u) ? bv[tm] : -__builtin_huge_valf();
            const uint32_t lane_bi = (lane == 0u) ? bi[tm] : kSkipEid;
            hix2_block_argmax_256(lane_bv, lane_bi, tid, smem.lm.s_val, smem.lm.s_idx);
            if (tid == 0u) {
                av[static_cast<uint64_t>(oi) * mega_ctas + cta] = smem.lm.s_val[0];
                ai[static_cast<uint64_t>(oi) * mega_ctas + cta] = smem.lm.s_idx[0];
            }
            __syncthreads();
        }
    }
    if constexpr (kExtraM > 0u) {
        if (n_out > kTileM) {
            #pragma unroll 1
            for (uint32_t ex = 0u; ex < kExtraM; ++ex) {
                const uint32_t oi = hix2_uniform_u32<false>(kTileM + ex);
                if (oi < n_out) {
                    const float lane_bv = (lane == 0u) ? smem.lm.hi_bv[wave][ex] : -__builtin_huge_valf();
                    const uint32_t lane_bi = (lane == 0u) ? smem.lm.hi_bi[wave][ex] : kSkipEid;
                    hix2_block_argmax_256(lane_bv, lane_bi, tid, smem.lm.s_val, smem.lm.s_idx);
                    if (tid == 0u) {
                        av[static_cast<uint64_t>(oi) * mega_ctas + cta] = smem.lm.s_val[0];
                        ai[static_cast<uint64_t>(oi) * mega_ctas + cta] = smem.lm.s_idx[0];
                    }
                    __syncthreads();
                }
            }
        }
    }
}

} // namespace ds41_mega
