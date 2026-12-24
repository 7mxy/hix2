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
};

template <uint32_t MaxM>
union MegaSmem {
    float red[kWaves];
    struct {
        float proj[25];
        float red[kWaves];
    } mhc;
    struct {
        float red[kWaves][16];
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
#if defined(HIX2_RDNA2)
    typedef uint32_t hix2_u32x4 __attribute__((ext_vector_type(4)));
    hix2_u32x4 vv = { v.x, v.y, v.z, v.w };
    asm volatile("global_store_dwordx4 %0, %1, off slc" :: "v"(p), "v"(vv) : "memory");
#elif defined(HIX2_RDNA3)
    typedef uint32_t hix2_u32x4 __attribute__((ext_vector_type(4)));
    hix2_u32x4 vv = { v.x, v.y, v.z, v.w };
    asm volatile("global_store_b128 %0, %1, off slc" :: "v"(p), "v"(vv) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void store_nt_u16_scalar(G_PTR(uint16_t) p, uint16_t v) {
    const uint32_t vv = static_cast<uint32_t>(v);
#if defined(HIX2_RDNA2)
    asm volatile("global_store_short %0, %1, off slc" :: "v"(p), "v"(vv) : "memory");
#elif defined(HIX2_RDNA3)
    asm volatile("global_store_b16 %0, %1, off slc" :: "v"(p), "v"(vv) : "memory");
#else
    *p = v;
#endif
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
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va);
    const uint64_t tpm = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
    return static_cast<uint64_t>(HIX2_DS41_MEGA_TIMEOUT_MS) * tpm;
}

__device__ __forceinline__ G_CPTR(Hix2Ds41MegaLayerDesc) layer_ptr(G_CPTR(Hix2Ds41MegaState) st, uint32_t li) {
    uint32_t stride = static_cast<uint32_t>(sizeof(Hix2Ds41MegaLayerDesc));
    return reinterpret_cast<G_CPTR(Hix2Ds41MegaLayerDesc)>(
        hix2_uniform_u64<false>(st->layers_va + static_cast<uint64_t>(li) * static_cast<uint64_t>(stride)));
}

__device__ __forceinline__ float block_sum_256_safe(float v, uint32_t wave, uint32_t lane, float* s_red) {
    v = hix2_wave_sum_f32(v);
    if (lane == 0u) s_red[wave] = v;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kWaves; ++w) sum += s_red[w];
    __syncthreads();
    return sum;
}

__device__ __forceinline__ float reduce_max_256(float v, uint32_t wave, uint32_t lane, float* s_red) {
    v = hix2_wave_max_f32(v);
    if (lane == 0u) s_red[wave] = v;
    __syncthreads();
    float mx = s_red[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kWaves; ++w) mx = fmaxf(mx, s_red[w]);
    __syncthreads();
    return mx;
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
            __builtin_amdgcn_s_sleep(1);
            if ((++spins & 0xFFu) == 0u) {
                if ((gpu_wall_clock64() - t0) > timeout_ticks) {
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                    hix2_store_u32_glc(
                        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va) + HIX2_MEGA_ABORT_WORD_OFF,
                        1u);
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
    const uint32_t tot_jobs = m_tokens * 25u;
    for (uint32_t job = cta; job < tot_jobs; job += mega_ctas) {
        const uint32_t m = job / 25u;
        const uint32_t r = job - m * 25u;
        G_CPTR(float) res = reinterpret_cast<G_CPTR(float)>(st->res_va) + static_cast<uint64_t>(m) * dim4;
        float acc = 0.0f;
        if (r == 24u) {
            if (aligned) {
                G_CPTR(float4) r4 = reinterpret_cast<G_CPTR(float4)>(res);
                for (uint32_t i = tid; i < dim4_v4; i += kThreads) {
                    const float4 v = r4[i];
                    acc = fmaf(v.x, v.x, acc);
                    acc = fmaf(v.y, v.y, acc);
                    acc = fmaf(v.z, v.z, acc);
                    acc = fmaf(v.w, v.w, acc);
                }
            } else {
                for (uint32_t c = tid; c < dim4; c += kThreads) {
                    const float v = res[c];
                    acc = fmaf(v, v, acc);
                }
            }
        } else {
            G_CPTR(float) fr = fn + static_cast<uint64_t>(r) * dim4;
            if (aligned) {
                G_CPTR(float4) r4 = reinterpret_cast<G_CPTR(float4)>(res);
                G_CPTR(float4) f4 = reinterpret_cast<G_CPTR(float4)>(fr);
                for (uint32_t i = tid; i < dim4_v4; i += kThreads) {
                    const float4 v = r4[i];
                    const float4 w = f4[i];
                    acc = fmaf(v.x, w.x, acc);
                    acc = fmaf(v.y, w.y, acc);
                    acc = fmaf(v.z, w.z, acc);
                    acc = fmaf(v.w, w.w, acc);
                }
            } else {
                for (uint32_t c = tid; c < dim4; c += kThreads) {
                    acc = fmaf(res[c], fr[c], acc);
                }
            }
        }
        const float sum = block_sum_256_safe(acc, wave, lane, s_red);
        if (tid == 0u) part[static_cast<uint64_t>(m) * 25u + r] = sum;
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
// SINGLE Unified HI2 v6 Wave32 Evaluator (all 39 CIDs instantiated ONCE!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float v6_eval_row_single_site(
    G_CPTR(Hix2Hi2V6Desc) desc,
    uint32_t row,
    G_CPTR(uint32_t) x_u32,
    float x_sc,
    uint32_t lane,
    uint32_t split_k,
    uint32_t split_id,
    bool use_slc) {
    const uint32_t n_kt = desc->k_cols >> 4;
    const uint32_t rt = row >> 4;
    const uint32_t ri = row & 15u;
    const bool is_soa = (desc->flags & HIX2_HI2V6_FLAG_SOA) != 0u;
    const int u_cid = desc->uniform_cid;
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    const bool is_p8 = is_soa && (u_cid == 23) && (desc->blk_scale_va == 0ull);
    const uint32_t fast_nw = (u_cid == 5) ? 22u : ((u_cid == 6) ? 24u : ((u_cid == 17) ? 26u : 0u));
    const bool is_fast_soa = is_soa && !has_cb3 && (fast_nw != 0u) && (desc->n_words == fast_nw);
    float raw = 0.0f;
    if (is_p8) {
        const uint32_t k_per = (split_k > 1u) ? ((n_kt + split_k - 1u) / split_k) : n_kt;
        const uint32_t k0 = split_id * k_per;
        const uint32_t k1 = ((k0 + k_per) < n_kt) ? (k0 + k_per) : n_kt;
        const uint32_t w_base = ri * 4u;
        G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) +
                                 (static_cast<uint64_t>(rt) * 64u) * n_kt;
        int32_t acc = 0;
        for (uint32_t kt = k0 + lane; kt < k1; kt += kWaveSize) {
            const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(x_u32 + kt * 4u);
            uint32_t w0, w1, w2, w3;
            if (kUseSlcMall && use_slc) {
                w0 = __builtin_nontemporal_load(codes + static_cast<uint64_t>(w_base + 0u) * n_kt + kt);
                w1 = __builtin_nontemporal_load(codes + static_cast<uint64_t>(w_base + 1u) * n_kt + kt);
                w2 = __builtin_nontemporal_load(codes + static_cast<uint64_t>(w_base + 2u) * n_kt + kt);
                w3 = __builtin_nontemporal_load(codes + static_cast<uint64_t>(w_base + 3u) * n_kt + kt);
            } else {
                w0 = codes[static_cast<uint64_t>(w_base + 0u) * n_kt + kt];
                w1 = codes[static_cast<uint64_t>(w_base + 1u) * n_kt + kt];
                w2 = codes[static_cast<uint64_t>(w_base + 2u) * n_kt + kt];
                w3 = codes[static_cast<uint64_t>(w_base + 3u) * n_kt + kt];
            }
            acc = sdot4_i8(static_cast<int32_t>(w0), static_cast<int32_t>(x4.x), acc);
            acc = sdot4_i8(static_cast<int32_t>(w1), static_cast<int32_t>(x4.y), acc);
            acc = sdot4_i8(static_cast<int32_t>(w2), static_cast<int32_t>(x4.z), acc);
            acc = sdot4_i8(static_cast<int32_t>(w3), static_cast<int32_t>(x4.w), acc);
        }
        raw = hix2_wave_sum_f32(static_cast<float>(acc));
    } else if (is_fast_soa) {
        // Fast Wave32 parallel-kt SoA decoder for cid in {5, 6, 17} (!has_cb3):
        // every lane decodes row `ri` of its own coalesced `kt` tile (32x parallelism vs
        // the serial 1-tile generic switch). Matches hix2_v6_decode_tile_coop_w32_fn bit-for-bit.
        const uint32_t k_per = (split_k > 1u) ? ((n_kt + split_k - 1u) / split_k) : n_kt;
        const uint32_t k0 = split_id * k_per;
        const uint32_t k1 = ((k0 + k_per) < n_kt) ? (k0 + k_per) : n_kt;
        const int ks = (u_cid == 5) ? 7 : ((u_cid == 6) ? 8 : 9);
        const uint32_t wc = (u_cid == 5) ? 14u : ((u_cid == 6) ? 16u : 18u);
        const int bc = static_cast<int>(wc * 32u);
        const int s0_raw = static_cast<int>(ri * 4u + 1u) * ks - 24;
        const int s0 = (s0_raw < 0) ? (s0_raw + bc) : s0_raw;
        const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
        const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
        const uint32_t wi1 = (wi0 + 1u < wc) ? (wi0 + 1u) : 0u;
        const uint32_t wi2 = (wi0 + 2u < wc) ? (wi0 + 2u) : (wi0 + 2u - wc);
        const uint32_t wif = wc + (ri >> 1);
        const uint32_t fsb = (ri & 1u) * 4u;
        const uint32_t blk_k = desc->blk_k;
        const uint32_t n_blk = (blk_k > 0u) ? (desc->k_cols / blk_k) : 0u;
        const bool has_bs = (desc->blk_scale_va != 0ull) && (blk_k > 0u) && (n_blk > 0u);
        G_CPTR(uint16_t) bs_row = has_bs
            ? (reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) + static_cast<uint64_t>(row) * n_blk)
            : nullptr;
        G_CPTR(uint32_t) codes_rt = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va) +
                                    (static_cast<uint64_t>(rt) * fast_nw) * n_kt;
        auto ld_soa = [&](uint32_t wi, uint32_t kt) __attribute__((always_inline)) -> uint32_t {
            G_CPTR(uint32_t) p = codes_rt + static_cast<uint64_t>(wi) * n_kt + kt;
            return (kUseSlcMall && use_slc) ? __builtin_nontemporal_load(p) : *p;
        };
        float acc_f = 0.0f;
        for (uint32_t kt = k0 + lane; kt < k1; kt += kWaveSize) {
            const uint32_t w0 = ld_soa(wi0, kt);
            const uint32_t w1 = ld_soa(wi1, kt);
            const uint32_t w2 = ld_soa(wi2, kt);
            const uint32_t f_sh = ld_soa(wif, kt) >> fsb;
            int32_t d_kt = 0;
            // Unroll 1 + per-word x load keeps RDNA3 (gfx1100/1102) <= 128 VGPRs with 0v/0s spills.
            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const uint32_t rel = sb0 + static_cast<uint32_t>(p * ks);
                const uint32_t wt = (rel < 32u) ? w0 : w1;
                const uint32_t wb = (rel < 32u) ? w1 : w2;
                const uint32_t sb = rel & 31u;
                const uint32_t x_win = static_cast<uint32_t>(
                    ((static_cast<uint64_t>(wt) << 32) | static_cast<uint64_t>(wb)) >> (40u - sb)) & 0xFFFFFFu;
                const uint32_t k0p = (p == 0) ? kHix2V6U24K0[0]
                    : ((p == 1) ? kHix2V6U24K0[1] : ((p == 2) ? kHix2V6U24K0[2] : kHix2V6U24K0[3]));
                uint32_t q;
                if (u_cid == 5) {
                    const uint32_t fw8 = (f_sh << static_cast<uint32_t>(3 - p)) & 0x08080808u;
                    q = hix2_v6_decode_cid5_k_fw8(x_win, fw8, k0p);
                } else if (u_cid == 6) {
                    const uint32_t fw1 = (f_sh >> static_cast<uint32_t>(p)) & 0x01010101u;
                    q = hix2_v6_decode_cid6_k_fw1(x_win, fw1, k0p);
                } else {
                    // cid=17: fam=3, cb_idx=0, f_bits=1, delta=16, !has_cb3 (va+vb+fw5-16 in [53..203]).
                    const uint32_t a = hix2_v6_umul24(x_win, k0p);
                    const uint32_t ia = (a >> 5) & 0x07070707u;
                    const uint32_t ib = (a >> 1) & 0x07070707u;
                    const uint32_t va = hix2_v_perm_u32(kHix2V6P3Lut[1], kHix2V6P3Lut[0], ia);
                    const uint32_t vb = hix2_v_perm_u32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], ib);
                    const uint32_t fw5 = ((f_sh >> static_cast<uint32_t>(p)) & 0x01010101u) << 5;
                    q = ((va + vb + fw5) - 0x10101010u) ^ 0x80808080u;
                }
                const uint32_t xw = x_u32[kt * 4u + static_cast<uint32_t>(p)];
                d_kt = sdot4_i8(static_cast<int32_t>(q), static_cast<int32_t>(xw), d_kt);
            }
            const float bs = has_bs ? hix2_h_bits2f(bs_row[(kt * 16u) / blk_k]) : 1.0f;
            acc_f = fmaf(static_cast<float>(d_kt), bs, acc_f);
        }
        raw = hix2_wave_sum_f32(acc_f);
    } else if (split_id == 0u) {
        G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
        G_CPTR(uint32_t) tile_off = is_soa ? nullptr : reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
        G_CPTR(uint8_t) tile_cid = is_soa ? nullptr : reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
        const uint32_t blk_k = desc->blk_k;
        const uint32_t n_blk = (blk_k > 0u) ? (desc->k_cols / blk_k) : 0u;
        const bool has_bs = (desc->blk_scale_va != 0ull) && (blk_k > 0u) && (n_blk > 0u);
        G_CPTR(uint16_t) bs_row = has_bs
            ? (reinterpret_cast<G_CPTR(uint16_t)>(desc->blk_scale_va) + static_cast<uint64_t>(row) * n_blk)
            : nullptr;
        const uint32_t nw = desc->n_words;
        const uint32_t tile_stride = is_soa ? n_kt : 1u;
        float acc_f = 0.0f;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            uint32_t q0 = 0u, q1 = 0u;
            const uint32_t tid_tile = rt * n_kt + kt;
            G_CPTR(uint32_t) tp = is_soa
                ? (codes + (static_cast<uint64_t>(rt) * nw) * n_kt + kt)
                : (codes + tile_off[tid_tile]);
            const int cid = is_soa ? u_cid : static_cast<int>(tile_cid[tid_tile]);
            // Single STRIDED=true instantiation (stride=1 for non-SoA) halves decoder I-cache & SGPRs!
            hix2_v6_decode_tile_coop_w32_fn<false, false, true>(
                [&]() __attribute__((always_inline)) { return desc; },
                has_cb3, tp, cid, lane, q0, q1, tile_stride);
            const uint2 xv = *reinterpret_cast<G_CPTR(uint2)>(x_u32 + kt * 4u + (lane & 1u) * 2u);
            int32_t d = sdot4_i8(static_cast<int32_t>(q0), static_cast<int32_t>(xv.x), 0);
            d = sdot4_i8(static_cast<int32_t>(q1), static_cast<int32_t>(xv.y), d);
            const float pair_sum = static_cast<float>(d) + hix2_shfl_xor_f32<1>(static_cast<float>(d));
            if ((lane >> 1) == ri && (lane & 1u) == 0u) {
                const float bs = has_bs ? hix2_h_bits2f(bs_row[(kt * 16u) / blk_k]) : 1.0f;
                acc_f = fmaf(pair_sum, bs, acc_f);
            }
        }
        raw = __shfl(acc_f, static_cast<int>(ri * 2u), kWaveSize);
    }
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const float rs = (apply_rs && desc->row_scale_va != 0ull)
        ? reinterpret_cast<G_CPTR(float)>(desc->row_scale_va)[row]
        : 1.0f;
    return raw * (x_sc * rs);
}

// Unified dispatcher: handles ALL 11 HI2 v6 sites with ONE single `v6_eval_row_single_site` call site!
template <bool IsTp, uint32_t MaxM>
__device__ __forceinline__ void phase_v6_dispatch_site(
    const MegaLoopState& lp,
    MegaSmem<MaxM>& smem) {
    uint32_t tot_jobs = 0u;
    uint32_t sub_iters = 1u; // 2 for RoPE pair or w1+w3 fused, 8 for wo_b uint4 NT P2P push!
    uint32_t split_k = 1u;
    uint32_t row_div = 1u;
    uint32_t row_div2 = 1u;
    uint32_t active_jobs_v = 0u;
    uint32_t eff_loop_n = 1u;
    uint32_t use_slc_u = 0u;
    uint32_t is_lm_top1_u = 0u;

    {
        G_CPTR(Hix2Ds41MegaState) st = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
        const uint32_t site = hix2_uniform_u32<false>(lp.v6_site);
        const uint32_t li = hix2_uniform_u32<false>(lp.layer_idx);
        G_CPTR(Hix2Ds41MegaLayerDesc) lay = (site == kSiteLmHead) ? nullptr : layer_ptr(st, li);
        const uint32_t m_tokens = hix2_uniform_u32<false>(lp.m_tokens);
        const uint32_t pos_start = hix2_uniform_u32<false>(lp.pos_start);
        const uint32_t h = st->hidden_size;
        const uint32_t og = st->o_groups_local;
        const uint32_t o_rank = st->o_lora_rank;
        const uint32_t tk = st->top_k;
        const uint32_t pairs = m_tokens * tk;

        if (site == kSiteQkv) {
            const uint32_t rq = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wq_a_desc_va)->r_total;
            const uint32_t rkv = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wkv_desc_va)->r_total;
            const uint32_t ridx = ((lay->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u && lay->idx_wproj_desc_va != 0ull)
                ? reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->idx_wproj_desc_va)->r_total
                : 0u;
            row_div = rq + rkv + ridx;
            tot_jobs = m_tokens * row_div;
            use_slc_u = 1u;
        } else if (site == kSiteWqB) {
            row_div = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->wq_b_desc_va)->r_total >> 1;
            tot_jobs = m_tokens * row_div;
            sub_iters = 2u;
        } else if (site == kSiteCompPool) {
            row_div = st->head_dim;
            tot_jobs = m_tokens * row_div;
            sub_iters = ((lay->flags & HIX2_DS41_LAY_HAS_WGATE) != 0u && lay->comp_wgate_desc_va != 0ull) ? 2u : 1u;
        } else if (site == kSiteIdxWk) {
            row_div = st->indexer_head_dim;
            tot_jobs = (lay->idx_wk_desc_va != 0ull) ? (lp.comp_new_rows * row_div) : 0u;
        } else if (site == kSiteIdxWqB) {
            const uint32_t ratio = lay->compress_ratio;
            const uint32_t max_c = (ratio > 0u) ? ((pos_start + m_tokens) / ratio) : 0u;
            row_div = (lay->idx_wq_b_desc_va != 0ull)
                ? (reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay->idx_wq_b_desc_va)->r_total >> 1)
                : 1u;
            tot_jobs = (max_c > 0u && lay->idx_wq_b_desc_va != 0ull) ? (m_tokens * row_div) : 0u;
            sub_iters = 2u;
        } else if (site == kSiteWoA) {
            row_div = o_rank;
            row_div2 = og;
            tot_jobs = m_tokens * og * o_rank;
            split_k = 2u;
        } else if (site == kSiteWoB) {
            row_div = h >> 3;
            tot_jobs = m_tokens * row_div;
            sub_iters = 8u;
        } else if (site == kSiteSharedW13) {
            row_div = st->shared_inter_local;
            tot_jobs = ((lay->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u &&
                        lay->shared_w1_desc_va != 0ull && lay->shared_w3_desc_va != 0ull)
                ? (m_tokens * row_div)
                : 0u;
            sub_iters = 2u;
        } else if (site == kSiteMoeW13) {
            row_div = st->moe_inter_local;
            row_div2 = tk;
            tot_jobs = pairs * row_div;
            sub_iters = 2u;
        } else if (site == kSiteMoeW2) {
            row_div = h;
            const uint32_t sh_jobs = ((lay->flags & HIX2_DS41_LAY_SHARED_ACTIVE) != 0u && lay->shared_w2_desc_va != 0ull)
                ? (m_tokens * h)
                : 0u;
            tot_jobs = pairs * h + sh_jobs;
        } else if (site == kSiteLmHead) {
            const uint32_t n_out = hix2_uniform_u32<false>(lp.lm_n_out);
            tot_jobs = n_out * st->head_vocab_local;
            use_slc_u = 1u;
            is_lm_top1_u = 1u;
            eff_loop_n = n_out;
            active_jobs_v = st->head_vocab_local;
        }
        if (is_lm_top1_u == 0u) active_jobs_v = tot_jobs;
    }
    if (row_div == 0u) row_div = 1u;
    if (row_div2 == 0u) row_div2 = 1u;
    const bool use_slc = (use_slc_u != 0u);
    const bool is_lm_top1 = (is_lm_top1_u != 0u);

    const uint32_t cta_l = hix2_uniform_u32<false>(lp.cta);
    const uint32_t mc_l = hix2_uniform_u32<false>(lp.mega_ctas);
    const uint32_t wave_l = static_cast<uint32_t>(threadIdx.x) >> 5;
    const uint32_t job_start = (split_k == 2u) ? (cta_l * 4u + (wave_l >> 1)) : (cta_l * kWaves + wave_l);
    const uint32_t job_step = (split_k == 2u) ? (mc_l * 4u) : (mc_l * kWaves);
    const uint32_t n_iters = (active_jobs_v + job_step - 1u) / job_step;

    for (uint32_t oi = 0u; oi < eff_loop_n; ++oi) {
        float lm_bv = -__builtin_huge_valf();
        uint32_t lm_bi = kSkipEid;

        for (uint32_t it = 0u; it < n_iters; ++it) {
            const uint32_t job = job_start + it * job_step;
            const bool job_ok = (job < active_jobs_v);
            const uint32_t site_i = hix2_uniform_u32<false>(lp.v6_site);
            const uint32_t sp = (split_k == 2u) ? (static_cast<uint32_t>(threadIdx.x >> 5) & 1u) : 0u;
            const uint32_t q0_div = job_ok ? (job / row_div) : 0u;
            const uint32_t r0_div = job_ok ? (job - q0_div * row_div) : 0u;
            const uint32_t q1_div = (job_ok && (site_i == kSiteWoA || site_i == kSiteMoeW13)) ? (q0_div / row_div2) : 0u;
            const uint32_t r1_div = (job_ok && (site_i == kSiteWoA || site_i == kSiteMoeW13)) ? (q0_div - q1_div * row_div2) : 0u;
            uint32_t m_idx = 0u;
            uint32_t sub_idx = 0u;
            uint32_t g_idx = 0u;
            uint32_t r_base = 0u;
            bool skip_ep = false;

            G_CPTR(Hix2Ds41MegaState) st_i = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
            const uint32_t h_i = st_i->hidden_size;
            const uint32_t pairs_i = hix2_uniform_u32<false>(lp.m_tokens) * st_i->top_k;

            if (job_ok && site_i == kSiteMoeW13) {
                r_base = r0_div;
                const uint32_t eid = static_cast<uint32_t>(reinterpret_cast<G_CPTR(int32_t)>(st_i->router_ids_va)[q0_div]);
                skip_ep = (eid == kSkipEid || eid >= st_i->n_experts_local);
                m_idx = q1_div;
                g_idx = eid;
                sub_idx = q0_div;
            } else if (job_ok && site_i == kSiteMoeW2) {
                const uint32_t routed_jobs = pairs_i * h_i;
                if (job < routed_jobs) {
                    r_base = r0_div;
                    const uint32_t eid = static_cast<uint32_t>(reinterpret_cast<G_CPTR(int32_t)>(st_i->router_ids_va)[q0_div]);
                    skip_ep = (eid == kSkipEid || eid >= st_i->n_experts_local);
                    sub_idx = q0_div;
                    g_idx = eid;
                    m_idx = 0u; // routed flag
                } else {
                    m_idx = q0_div - pairs_i;
                    r_base = r0_div;
                    g_idx = 1u; // shared flag encoded via sub_idx = kSkipEid
                    sub_idx = kSkipEid;
                }
            }

            float saved_v0 = 0.0f;
            uint32_t sk_m = 0u, sk_g = 0u, sk_r = 0u;
            for (uint32_t sub = 0u; sub < sub_iters; ++sub) {
                G_CPTR(Hix2Hi2V6Desc) desc = nullptr;
                uint32_t eval_row = 0u;
                G_CPTR(uint32_t) x_u32 = nullptr;
                float x_sc = 1.0f;
                bool active = job_ok && !skip_ep;

                if (active) {
                    G_CPTR(Hix2Ds41MegaState) st_d = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(hix2_uniform_u64<false>(lp.state_va));
                    const uint32_t site_d = hix2_uniform_u32<false>(lp.v6_site);
                    G_CPTR(Hix2Ds41MegaLayerDesc) lay_d = (site_d == kSiteLmHead) ? nullptr : layer_ptr(st_d, hix2_uniform_u32<false>(lp.layer_idx));
                    const uint32_t h_d = st_d->hidden_size;
                    const uint32_t og_d = st_d->o_groups_local;
                    const uint32_t o_rank_d = st_d->o_lora_rank;
                    if (site_d == kSiteQkv) {
                        G_CPTR(Hix2Hi2V6Desc) wq = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wq_a_desc_va);
                        G_CPTR(Hix2Hi2V6Desc) wkv = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wkv_desc_va);
                        const uint32_t rq = wq->r_total;
                        const uint32_t rkv = wkv->r_total;
                        const bool has_idx = (lay_d->flags & HIX2_DS41_LAY_IS_INDEX_SOURCE) != 0u && lay_d->idx_wproj_desc_va != 0ull;
                        const uint32_t ridx = has_idx ? reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->idx_wproj_desc_va)->r_total : 0u;
                        const uint32_t m = q0_div;
                        const uint32_t ri = r0_div;
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(m) * h_d);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[m];
                        if (ri < rq) { desc = wq; eval_row = ri; g_idx = 0u; r_base = m * rq + ri; }
                        else if (ri < rq + rkv) { desc = wkv; eval_row = ri - rq; g_idx = 1u; r_base = m * rkv + eval_row; }
                        else { desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->idx_wproj_desc_va); eval_row = ri - rq - rkv; g_idx = 2u; r_base = m * ridx + eval_row; }
                    } else if (site_d == kSiteWqB || site_d == kSiteIdxWqB) {
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(
                            (site_d == kSiteWqB) ? lay_d->wq_b_desc_va : lay_d->idx_wq_b_desc_va);
                        m_idx = q0_div;
                        r_base = r0_div * 2u;
                        eval_row = r_base + sub;
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_alt_va + static_cast<uint64_t>(m_idx) * st_d->q_lora_rank);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_alt_va)[m_idx];
                    } else if (site_d == kSiteCompPool) {
                        m_idx = q0_div;
                        eval_row = r0_div;
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(
                            (sub == 0u) ? lay_d->comp_wkv_desc_va : lay_d->comp_wgate_desc_va);
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(m_idx) * h_d);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[m_idx];
                    } else if (site_d == kSiteIdxWk) {
                        const uint32_t nr = q0_div;
                        eval_row = r0_div;
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->idx_wk_desc_va);
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(nr) * st_d->head_dim);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[nr];
                    } else if (site_d == kSiteWoA) {
                        sk_r = r0_div;
                        sk_g = r1_div;
                        sk_m = q1_div;
                        const uint32_t xr = sk_m * og_d + sk_g;
                        const uint32_t o_grp_in = (st_d->n_heads_local * st_d->head_dim) / og_d;
                        desc = &reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wo_a_descs_va)[sk_g];
                        eval_row = sk_r;
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(xr) * o_grp_in);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[xr];
                    } else if (site_d == kSiteWoB) {
                        m_idx = q0_div;
                        r_base = r0_div * 8u;
                        eval_row = r_base + sub;
                        const uint32_t o_tot = og_d * o_rank_d;
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->wo_b_desc_va);
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(m_idx) * o_tot);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[m_idx];
                    } else if (site_d == kSiteSharedW13) {
                        m_idx = q0_div;
                        eval_row = r0_div;
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(
                            (sub == 0u) ? lay_d->shared_w1_desc_va : lay_d->shared_w3_desc_va);
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(m_idx) * h_d);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[m_idx];
                    } else if (site_d == kSiteMoeW13) {
                        eval_row = r_base;
                        desc = &reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(
                            (sub == 0u) ? lay_d->moe_w1_descs_va : lay_d->moe_w3_descs_va)[g_idx];
                        if (eval_row >= desc->r_total) {
                            active = false;
                        } else {
                            x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(m_idx) * h_d);
                            x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[m_idx];
                        }
                    } else if (site_d == kSiteMoeW2) {
                        eval_row = r_base;
                        if (sub_idx == kSkipEid) {
                            desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->shared_w2_desc_va);
                            x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_alt_va + static_cast<uint64_t>(m_idx) * st_d->shared_inter_local);
                            x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_alt_va)[m_idx];
                        } else {
                            desc = &reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(lay_d->moe_w2_descs_va)[g_idx];
                            x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(sub_idx) * st_d->moe_inter_local);
                            x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[sub_idx];
                        }
                    } else if (site_d == kSiteLmHead) {
                        desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(st_d->head_desc_va);
                        eval_row = job;
                        x_u32 = reinterpret_cast<G_CPTR(uint32_t)>(st_d->x_i8_va + static_cast<uint64_t>(oi) * h_d);
                        x_sc = reinterpret_cast<G_CPTR(float)>(st_d->x_sc_va)[oi];
                    }
                }

                // Keep active predicate & lane id in VGPRs across the 39-CID decoder so LLVM
                // does not spill SGPR exec masks or loop-invariant masks to v93.
                uint32_t active_u = active ? 1u : 0u;
                asm volatile("" : "+v"(active_u));
                const bool active_e = (active_u != 0u);
                const uint32_t eval_lane = static_cast<uint32_t>(threadIdx.x) & 31u;
                // === THE SINGLE CALL SITE OF v6_eval_row_single_site ===
                const float val = active_e
                    ? v6_eval_row_single_site(desc, eval_row, x_u32, x_sc, eval_lane, split_k, sp, use_slc)
                    : 0.0f;

                // Reload read-only dispatch metadata from LDS/global so LLVM does not pin
                // 20+ SGPRs across the 39-CID decoder loop (keeps 0s spills & sgpr <= 96).
                G_CPTR(Hix2Ds41MegaState) st_e = reinterpret_cast<G_CPTR(Hix2Ds41MegaState)>(
                    hix2_uniform_u64<false>(lp.state_va));
                const uint32_t site_e = hix2_uniform_u32<false>(lp.v6_site);
                const uint32_t li_e = hix2_uniform_u32<false>(lp.layer_idx);
                G_CPTR(Hix2Ds41MegaLayerDesc) lay_e = (site_e == kSiteLmHead)
                    ? nullptr
                    : reinterpret_cast<G_CPTR(Hix2Ds41MegaLayerDesc)>(
                          hix2_uniform_u64<false>(st_e->layers_va + static_cast<uint64_t>(li_e) * sizeof(Hix2Ds41MegaLayerDesc)));
                const uint32_t h_e = st_e->hidden_size;
                const uint32_t og_e = st_e->o_groups_local;
                const uint32_t o_rank_e = st_e->o_lora_rank;
                const uint32_t pos_e = hix2_uniform_u32<false>(lp.pos_start);
                const uint32_t v_loc_e = st_e->head_vocab_local;
                const uint32_t tid_e = static_cast<uint32_t>(threadIdx.x);
                const uint32_t wave_e = tid_e >> 5;
                const uint32_t lane_e = tid_e & 31u;
                const uint32_t pair_wave_e = wave_e >> 1;
                const uint32_t sp_e = (site_e == kSiteWoA) ? (wave_e & 1u) : 0u;

                if (site_e == kSiteWoA) {
                    if (lane_e == 0u) smem.gemv.red[pair_wave_e][sp_e] = val;
                    __syncthreads();
                    if (active_e && sp_e == 0u && lane_e == 0u) {
                        const float sum = smem.gemv.red[pair_wave_e][0] + smem.gemv.red[pair_wave_e][1];
                        reinterpret_cast<G_PTR(uint16_t)>(st_e->grouped_va)[(static_cast<uint64_t>(sk_m) * og_e + sk_g) * o_rank_e + sk_r] =
                            hix2_f2h_bits(sum);
                    }
                    __syncthreads();
                } else if (active_e && site_e == kSiteQkv) {
                    if (lane_e == 0u) {
                        const uint64_t ova = (g_idx == 0u) ? st_e->qr_va : ((g_idx == 1u) ? st_e->kv_va : st_e->w_idx_va);
                        reinterpret_cast<G_PTR(uint16_t)>(ova)[r_base] = hix2_f2h_bits(val);
                    }
                } else if (active_e && (site_e == kSiteWqB || site_e == kSiteIdxWqB)) {
                    if (sub == 0u) {
                        saved_v0 = val;
                    } else if (lane_e == 0u) {
                        const uint32_t d_hd = (site_e == kSiteWqB) ? st_e->head_dim : st_e->indexer_head_dim;
                        const uint32_t rd = st_e->qk_rope_head_dim;
                        const bool comp = (site_e == kSiteIdxWqB) || (lay_e->compress_ratio != 0u);
                        float v0 = saved_v0, v1 = val;
                        const uint32_t d_in_h = r_base % d_hd;
                        if (d_in_h >= d_hd - rd) {
                            const float theta = comp ? st_e->compress_rope_theta : st_e->rope_theta;
                            const uint32_t orig_max = comp ? st_e->rope_compress_orig_max_pos : 0u;
                            const float freq = rope_freq(
                                (d_in_h - (d_hd - rd)) >> 1, rd, theta, orig_max,
                                st_e->rope_compress_factor, st_e->rope_compress_beta_fast, st_e->rope_compress_beta_slow, comp);
                            float s = 0.0f, c = 0.0f;
                            sincosf(static_cast<float>(pos_e + m_idx) * freq, &s, &c);
                            const float o0 = v0 * c - v1 * s;
                            const float o1 = v0 * s + v1 * c;
                            v0 = o0; v1 = o1;
                        }
                        const uint64_t ova = (site_e == kSiteWqB) ? st_e->q_va : st_e->q_idx_va;
                        const uint64_t off = static_cast<uint64_t>(m_idx) * desc->r_total + r_base;
                        reinterpret_cast<G_PTR(uint16_t)>(ova)[off + 0u] = hix2_f2h_bits(v0);
                        reinterpret_cast<G_PTR(uint16_t)>(ova)[off + 1u] = hix2_f2h_bits(v1);
                    }
                } else if (active_e && site_e == kSiteCompPool) {
                    if (lane_e == 0u) {
                        const uint64_t ova = (sub == 0u) ? st_e->comp_kv_tmp_va : st_e->comp_gate_tmp_va;
                        reinterpret_cast<G_PTR(uint16_t)>(ova)[job] = hix2_f2h_bits(val);
                    }
                } else if (active_e && site_e == kSiteIdxWk) {
                    if (lane_e == 0u) {
                        const uint32_t row_start = pos_e / lay_e->compress_ratio;
                        const uint64_t idx_dst = st_e->index_k_vas[lay_e->kv_source_slot] +
                                                 static_cast<uint64_t>(row_start) * st_e->indexer_head_dim * 2ull;
                        reinterpret_cast<G_PTR(uint16_t)>(idx_dst)[job] = hix2_f2h_bits(val);
                    }
                } else if (active_e && site_e == kSiteWoB) {
                    if (lane_e == 0u) smem.gemv.red[wave_e][sub] = val;
                    if (sub == 7u && lane_e == 0u) {
                        const uint4 pk = make_uint4(
                            hix2_pack_h2_bits(smem.gemv.red[wave_e][0], smem.gemv.red[wave_e][1]),
                            hix2_pack_h2_bits(smem.gemv.red[wave_e][2], smem.gemv.red[wave_e][3]),
                            hix2_pack_h2_bits(smem.gemv.red[wave_e][4], smem.gemv.red[wave_e][5]),
                            hix2_pack_h2_bits(smem.gemv.red[wave_e][6], smem.gemv.red[wave_e][7]));
                        reinterpret_cast<G_PTR(uint4)>(st_e->delta_va)[job] = pk;
                        if constexpr (IsTp) {
                            if (lp.p2p_ar1_active != 0u && st_e->p2p_state_va != 0ull) {
                                G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(st_e->p2p_state_va);
                                const uint32_t rank = ps->rank;
                                const uint32_t world = ps->world;
                                const uint64_t max_u4 = ps->max_bytes >> 4;
                                const uint64_t dst_off4 = (static_cast<uint64_t>(lp.p2p_seq_ar1 & 1u) * world + rank) * max_u4;
                                for (uint32_t k = 1u; k < world; ++k) {
                                    const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                                    G_PTR(uint4) peer4 = reinterpret_cast<G_PTR(uint4)>(ps->peer_stage_va[j]) + dst_off4;
                                    store_nt_u4(&peer4[job], pk);
                                }
                            }
                        }
                    }
                } else if (active_e && (site_e == kSiteSharedW13 || site_e == kSiteMoeW13)) {
                    if (sub == 0u) {
                        saved_v0 = val;
                    } else if (lane_e == 0u) {
                        float g = saved_v0, u = val;
                        const float lim = st_e->swiglu_limit;
                        if (lim > 0.0f) {
                            g = fminf(g, lim);
                            u = fminf(fmaxf(u, -lim), lim);
                        }
                        const uint64_t ova = (site_e == kSiteSharedW13) ? st_e->up_buf_va : st_e->gate_buf_va;
                        reinterpret_cast<G_PTR(uint16_t)>(ova)[job] = hix2_f2h_bits(silu_f32(g) * u);
                    }
                } else if (active_e && site_e == kSiteMoeW2) {
                    if (lane_e == 0u) {
                        if (sub_idx == kSkipEid) {
                            reinterpret_cast<G_PTR(uint16_t)>(st_e->shared_out_va)[m_idx * h_e + r_base] = hix2_f2h_bits(val);
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(st_e->routed_out_va)[job] = hix2_f2h_bits(val);
                        }
                    }
                } else if (active_e && site_e == kSiteLmHead && lane_e == 0u) {
                    if (lp.need_full_logits != 0u) {
                        reinterpret_cast<G_PTR(float)>(st_e->logits_va)[static_cast<uint64_t>(oi) * v_loc_e + job] = val;
                    }
                    const uint32_t g_vid = st_e->head_vocab_offset + job;
                    if (val > lm_bv || (val == lm_bv && g_vid < lm_bi)) {
                        lm_bv = val;
                        lm_bi = g_vid;
                    }
                }
            }
        }
        if (is_lm_top1) {
            const uint32_t lm_tid = static_cast<uint32_t>(threadIdx.x);
            const float lane_bv = ((lm_tid & 31u) == 0u) ? lm_bv : -__builtin_huge_valf();
            const uint32_t lane_bi = ((lm_tid & 31u) == 0u) ? lm_bi : kSkipEid;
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
                        q_sc[b] = amax * (1.0f / 127.0f);
                        q_lane_sum[b] = (q0 + q1) + (q2 + q3);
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
                                const float score_v = hix2_wave_sum_f32(d_acc) * st->mla_scale;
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

template <bool IsTp>
__device__ __forceinline__ void phase_ar_mhc_combine_fused(
    G_CPTR(Hix2Ds41MegaState) st,
    uint64_t gates_va,
    uint32_t m_tokens,
    uint32_t p2p_seq,
    bool do_p2p,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid) {
    const uint32_t h = st->hidden_size;
    const uint32_t hc = st->hc_count;
    const uint32_t tot_elems = m_tokens * h;
    G_CPTR(uint16_t) self_d = reinterpret_cast<G_CPTR(uint16_t)>(st->delta_va);
    G_PTR(float) res_base = reinterpret_cast<G_PTR(float)>(st->res_va);
    G_CPTR(float) g_base = reinterpret_cast<G_CPTR(float)>(gates_va);
    G_CPTR(Hix2P2pState) ps = (IsTp && do_p2p && st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    const uint32_t rank = (ps != nullptr) ? ps->rank : 0u;
    const uint32_t world = (ps != nullptr) ? ps->world : 1u;
    const uint64_t max_u16 = (ps != nullptr) ? (ps->max_bytes >> 1) : 0ull;
    G_CPTR(uint16_t) mine = (ps != nullptr)
        ? (reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
           static_cast<uint64_t>(p2p_seq & 1u) * world * max_u16)
        : nullptr;

    const uint32_t gstride = mega_ctas * kThreads;
    for (uint32_t idx = cta * kThreads + tid; idx < tot_elems; idx += gstride) {
        float dv = hix2_h_bits2f(self_d[idx]);
        if (IsTp && ps != nullptr) {
            for (uint32_t j = 0u; j < world; ++j) {
                if (j == rank) continue;
                dv += hix2_h_bits2f(mine[static_cast<uint64_t>(j) * max_u16 + idx]);
            }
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
    const uint32_t tot_jobs = m_tokens * ne;
    const uint32_t gw = cta * kWaves + wave;
    const uint32_t tw = mega_ctas * kWaves;
    for (uint32_t job = gw; job < tot_jobs; job += tw) {
        const uint32_t m = job / ne;
        const uint32_t e = job - m * ne;
        G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(st->norm_out_va) + static_cast<uint64_t>(m) * h;
        G_CPTR(uint16_t) wr = reinterpret_cast<G_CPTR(uint16_t)>(lay->gate_w_va) + static_cast<uint64_t>(e) * h;
        float dot = 0.0f;
        for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
            const float4 xv4 = *reinterpret_cast<G_CPTR(float4)>(x + k);
            const float4 wv4 = *reinterpret_cast<G_CPTR(float4)>(wr + k);
            const uint32_t xp[4] = {
                __builtin_bit_cast(uint32_t, xv4.x), __builtin_bit_cast(uint32_t, xv4.y),
                __builtin_bit_cast(uint32_t, xv4.z), __builtin_bit_cast(uint32_t, xv4.w),
            };
            const uint32_t wp[4] = {
                __builtin_bit_cast(uint32_t, wv4.x), __builtin_bit_cast(uint32_t, wv4.y),
                __builtin_bit_cast(uint32_t, wv4.z), __builtin_bit_cast(uint32_t, wv4.w),
            };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (w_bf16) {
                    float x0, x1;
                    hix2_unpack_h2_word(xp[j], x0, x1);
                    dot = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), dot);
                    dot = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), dot);
                } else {
                    dot = hix2_dot2_u32(xp[j], wp[j], dot);
                }
            }
        }
        dot = hix2_wave_sum_f32(dot);
        if (lane == 0u) {
            const float sc = sqrt_sp ? sqrtf(fmaxf(softplus_f32(dot), 1.0e-30f)) : sigmoid_f32(dot);
            out_sc[job] = sc;
            out_ch[job] = sc + ((bias != nullptr) ? bias[e] : 0.0f);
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
__device__ __forceinline__ void phase_moe_accum_nt_push(
    G_CPTR(Hix2Ds41MegaState) st,
    G_CPTR(Hix2Ds41MegaLayerDesc) lay,
    uint32_t m_tokens,
    uint32_t p2p_seq,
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
    G_CPTR(Hix2P2pState) ps = (IsTp && st->p2p_state_va != 0ull)
        ? reinterpret_cast<G_CPTR(Hix2P2pState)>(st->p2p_state_va)
        : nullptr;
    const bool do_push = (IsTp && ps != nullptr && ps->world > 1u);
    const uint32_t rank = do_push ? ps->rank : 0u;
    const uint32_t world = do_push ? ps->world : 1u;
    const uint64_t max_u16 = do_push ? (ps->max_bytes >> 1) : 0ull;
    const uint64_t dst_off = do_push ? ((static_cast<uint64_t>(p2p_seq & 1u) * world + rank) * max_u16) : 0ull;
    const uint32_t tot_elems = m_tokens * h;
    const uint32_t gstride = mega_ctas * kThreads;
    for (uint32_t idx = cta * kThreads + tid; idx < tot_elems; idx += gstride) {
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
        if (do_push) {
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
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

__device__ __forceinline__ void phase_lm_head_dense_top1(
    G_CPTR(Hix2Ds41MegaState) st,
    uint32_t n_out,
    bool need_full_logits,
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    float* s_val,
    uint32_t* s_idx) {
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

    for (uint32_t oi = 0u; oi < n_out; ++oi) {
        G_CPTR(uint16_t) x_f16 = reinterpret_cast<G_CPTR(uint16_t)>(st->final_h_va) + static_cast<uint64_t>(oi) * h;
        float bv = -__builtin_huge_valf();
        uint32_t bi = kSkipEid;
        for (uint32_t v = gw; v < v_loc; v += tw) {
            float acc = 0.0f;
            G_CPTR(uint16_t) w = head_w + static_cast<uint64_t>(v) * h;
            for (uint32_t k = lane * 8u; k < k_vec; k += 256u) {
                const uint4 x4 = *reinterpret_cast<G_CPTR(uint4)>(x_f16 + k);
                const uint4 w4 = hix2_load_uint4_slc(reinterpret_cast<G_CPTR(uint4)>(w + k), kUseSlcMall ? 1u : 0u);
                const uint32_t xp[4] = { x4.x, x4.y, x4.z, x4.w };
                const uint32_t wp[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (w_bf16) {
                        float x0, x1;
                        hix2_unpack_h2_word(xp[j], x0, x1);
                        acc = fmaf(x0, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] & 0xFFFFu)), acc);
                        acc = fmaf(x1, hix2_bf16_bits2f(static_cast<uint16_t>(wp[j] >> 16)), acc);
                    } else {
                        acc = hix2_dot2_u32(xp[j], wp[j], acc);
                    }
                }
            }
            acc = hix2_wave_sum_f32(acc);
            if (lane == 0u) {
                if (need_full_logits) logits_base[static_cast<uint64_t>(oi) * v_loc + v] = acc;
                const uint32_t g_vid = v_off + v;
                if (acc > bv || (acc == bv && g_vid < bi)) { bv = acc; bi = g_vid; }
            }
        }
        const float lane_bv = (lane == 0u) ? bv : -__builtin_huge_valf();
        const uint32_t lane_bi = (lane == 0u) ? bi : kSkipEid;
        hix2_block_argmax_256(lane_bv, lane_bi, tid, s_val, s_idx);
        if (tid == 0u) {
            av[static_cast<uint64_t>(oi) * mega_ctas + cta] = s_val[0];
            ai[static_cast<uint64_t>(oi) * mega_ctas + cta] = s_idx[0];
        }
        __syncthreads();
    }
}

} // namespace ds41_mega
