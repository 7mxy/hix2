#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_rkv_gqa.h"

// LFM3-Omni-2B HI2-KV standalone attention & QK-prep module (PR 6b).
// Reuses hix2_kir_rkv_gqa.h (shared D=128 GQA header) and hix2_kir_rkv.h (bit-exact encoder).
// Leaves lfm3_block.hip completely untouched.
//
// Supported geometry: head_dim == 128, n_q / n_kv == 4 (GQA=4, 16 Q / 4 KV).
// Storage: separate paged k_cache and v_cache arrays per attention layer (matches lfm3_block.hip).
// All 5 HI2-KV tiers:
//   hi2-8b: K=136 B, V=136 B (pair = 272 B, -46.9% vs fp16, -5.6% vs int8_per32)
//   hi2-6b: K=104 B, V=104 B (pair = 208 B, -59.4% vs fp16, -27.8% vs int8_per32)
//   hi2-5b: K=104 B, V= 72 B (pair = 176 B, -65.6% vs fp16, -38.9% vs int8_per32, asymmetric K6/V4)
//   hi2-4b: K= 72 B, V= 72 B (pair = 144 B, -71.9% vs fp16, -50.0% vs int8_per32)
//   hi4-kv: K= 72 B, V= 72 B (pair = 144 B, -71.9% vs fp16, exact Q8xK4 via 2x kir_dot8_i4 on RDNA2!)

static constexpr uint32_t kLfm3RkvHeadDim = 128u;
static constexpr uint32_t kLfm3RkvGqa = 4u;
static constexpr uint32_t kLfm3RkvTileK = 8u;
static constexpr float kLfm3RkvLn2 = 0.6931471805599453f;
static constexpr float kLfm3RkvAttnScaleL2 = 0.08838834764831845f * hix2_kir::kLog2e;

__device__ __forceinline__ uint64_t lfm3_rkv_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = static_cast<uint64_t>(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * kLfm3RkvHeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

__device__ __forceinline__ int64_t lfm3_rkv_blk_slot(
    G_CPTR(int32_t) __restrict__ block_table,
    uint32_t pos,
    uint32_t page_size,
    uint32_t page_mask) {
    const uint32_t pg = pos / page_size;
    return static_cast<int64_t>(block_table[page_mask ? (pg & page_mask) : pg]) * static_cast<int64_t>(page_size) +
           static_cast<int64_t>(pos % page_size);
}

// ---------------------------------------------------------------------------
// 1. Per-head Q/K RMSNorm + partial half-rotate RoPE + HI2-KV paged commit
//    (+ S4+W32 full / W32 sliding exact-FP16 side-slot).
//    Grid: (M, n_q + n_kv, 1), Block: (32, 1, 1) — K and V share one Wave32 CTA per KV head
//    so tags[pslot] = pos + 1u is strictly race-free with zero cross-CTA sync.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void hix2_lfm3_qk_prep_rkv(Hix2Lfm3QkPrepRkvArgs wa) {
    const Hix2Lfm3QkPrepArgs& a = wa.base;
    if (a.head_dim != kLfm3RkvHeadDim || !hix2_kir::rkv_gqa_valid_mode(wa.kv_mode)) return;

    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (by >= (a.n_q + a.n_kv)) return;

    const bool bd = a.desc_va != 0ull;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? t : 0u);
    const uint32_t start_pos = bd ? dsc->start_pos : a.start_pos;
    const uint32_t pos = bd ? start_pos : (start_pos + t);
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t kHalf = 64u;
    const float neg2_log2_theta_over_hd = (-2.0f / 128.0f) * log2f(a.rope_theta);

    if (by < a.n_q) {
        const uint32_t hh = by;
        G_CPTR(uint16_t) src = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
                               (static_cast<uint64_t>(t) * a.n_q + hh) * 128u;
        G_PTR(uint16_t) dst = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va) +
                              (static_cast<uint64_t>(t) * a.n_q + hh) * 128u;
        G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(a.q_norm_w_va);
        float a0[2], a1[2];
        float sqv = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t i = lane + 32u * j;
            a0[j] = hix2_h_bits2f(src[i]);
            a1[j] = hix2_h_bits2f(src[i + kHalf]);
            sqv += a0[j] * a0[j] + a1[j] * a1[j];
        }
        const float inv = rsqrtf(hix2_wave_sum_f32(sqv) / 128.0f + a.eps);
#pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t i = lane + 32u * j;
            const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
            const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + kHalf]));
            float cs = 1.0f, sn = 0.0f;
            if (i < a.rope_angles) {
                const float freq = exp2f(static_cast<float>(i) * neg2_log2_theta_over_hd);
                sincosf(static_cast<float>(pos) * freq, &sn, &cs);
                cs = hix2_round_f16_f(cs);
                sn = hix2_round_f16_f(sn);
            }
            dst[i] = hix2_f2h_bits(x0 * cs - x1 * sn);
            dst[i + kHalf] = hix2_f2h_bits(x1 * cs + x0 * sn);
        }
        return;
    }

    const uint32_t kh = by - a.n_q;
    const uint64_t kv_off = (static_cast<uint64_t>(t) * a.n_kv + kh) * 128u;
    G_CPTR(uint16_t) k_src = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va) + kv_off;
    G_CPTR(uint16_t) v_src = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va) + kv_off;
    G_CPTR(uint16_t) nw = reinterpret_cast<G_CPTR(uint16_t)>(a.k_norm_w_va);
    G_CPTR(int32_t) bt = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    G_PTR(uint8_t) k_cache = reinterpret_cast<G_PTR(uint8_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_PTR(uint8_t) v_cache = reinterpret_cast<G_PTR(uint8_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);

    float a0[2], a1[2];
    float sqv = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        a0[j] = hix2_h_bits2f(k_src[i]);
        a1[j] = hix2_h_bits2f(k_src[i + kHalf]);
        sqv += a0[j] * a0[j] + a1[j] * a1[j];
    }
    const float inv = rsqrtf(hix2_wave_sum_f32(sqv) / 128.0f + a.eps);

    // Elements k0..k3 map directly to groups g=0..3 ([32*g + lane]).
    float k_f[4];
    uint16_t k_h[4];
    float v_f[4];
    uint16_t v_h[4];
#pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
        const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + kHalf]));
        float cs = 1.0f, sn = 0.0f;
        if (i < a.rope_angles) {
            const float freq = exp2f(static_cast<float>(i) * neg2_log2_theta_over_hd);
            sincosf(static_cast<float>(pos) * freq, &sn, &cs);
            cs = hix2_round_f16_f(cs);
            sn = hix2_round_f16_f(sn);
        }
        k_h[j] = hix2_f2h_bits(x0 * cs - x1 * sn);
        k_h[j + 2u] = hix2_f2h_bits(x1 * cs + x0 * sn);
        k_f[j] = hix2_h_bits2f(k_h[j]);
        k_f[j + 2u] = hix2_h_bits2f(k_h[j + 2u]);
        v_h[j] = v_src[i];
        v_h[j + 2u] = v_src[i + kHalf];
        v_f[j] = hix2_h_bits2f(v_h[j]);
        v_f[j + 2u] = hix2_h_bits2f(v_h[j + 2u]);
    }

    // Guard multi-token prefill against ring slot races: keep [0, sink_rows) and tail win_cap tokens.
    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint64_t)>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const uint32_t end_pos = bd ? (pos + 1u) : (a.start_pos + static_cast<uint32_t>(gridDim.x));
    const uint32_t win_keep_lo = (wa.side_win_cap > 0u && end_pos > wa.side_win_cap) ? (end_pos - wa.side_win_cap) : 0u;
    const bool keep_side = (seq_side_va != 0ull) &&
        ((pos < wa.side_sink_rows) || (wa.side_win_cap > 0u && pos >= win_keep_lo));
    if (keep_side) {
        const uint32_t pslot = (pos < wa.side_sink_rows) ? pos : (wa.side_sink_rows + (pos % wa.side_win_cap));
        const uint64_t n_slots = static_cast<uint64_t>(wa.side_sink_rows + wa.side_win_cap);
        const uint64_t kh_va = seq_side_va + static_cast<uint64_t>(kh) * lfm3_rkv_side_kh_stride(wa.side_sink_rows, wa.side_win_cap);
        G_PTR(uint16_t) sk = reinterpret_cast<G_PTR(uint16_t)>(kh_va + pslot * 128u * 2u);
        G_PTR(uint16_t) sv = reinterpret_cast<G_PTR(uint16_t)>(kh_va + (n_slots + pslot) * 128u * 2u);
#pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            sk[g * 32u + lane] = k_h[g];
            sv[g * 32u + lane] = v_h[g];
        }
        __syncthreads();
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(kh_va + n_slots * 2u * 128u * 2u)[pslot] = pos + 1u;
        }
    }

    const uint32_t k_mode = hix2_kir::rkv_gqa_k_mode(wa.kv_mode);
    const uint32_t v_mode = hix2_kir::rkv_gqa_v_mode(wa.kv_mode);
    const uint32_t rec_k = hix2_kir::rkv_record_bytes(k_mode, 128u);
    const uint32_t rec_v = hix2_kir::rkv_record_bytes(v_mode, 128u);
    const uint64_t rec_idx = static_cast<uint64_t>(lfm3_rkv_blk_slot(bt, pos, a.page_size, a.pad)) * a.n_kv + kh;
    G_PTR(uint8_t) k_rec = k_cache + rec_idx * rec_k;
    G_PTR(uint8_t) v_rec = v_cache + rec_idx * rec_v;

#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        hix2_kir::rkv_encode_group32(hix2_kir::rkv_fwht32_fwd(k_f[g], lane, g), lane, g, 128u, k_mode, k_rec);
        hix2_kir::rkv_encode_group32(hix2_kir::rkv_fwht32_fwd(v_f[g], lane, g), lane, g, 128u, v_mode, v_rec);
    }
}

// ---------------------------------------------------------------------------
// 2. Cooperative GQA=4 Split-KV Rotated Attention (128 threads/CTA, 4x less HBM KV reads)
//    Grid: (n_splits, n_kv, m_tokens), Block: (128, 1, 1)
//    Supports both split-K partial output (matches hix2_lfm3_attn_combine_f16 verbatim)
//    and direct fused sigmoid(gate) epilogue when (n_splits == 1 && partial_va == 0).
// ---------------------------------------------------------------------------
template <uint32_t KBits, uint32_t VBits, bool UseHi4>
__device__ __forceinline__ void lfm3_rkv_attn_split_impl(const Hix2Lfm3AttnRkvArgs& wa) {
    const Hix2Lfm3AttnArgs& a = wa.base;
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t = static_cast<uint32_t>(blockIdx.z);
    if (t >= a.m_tokens || s_idx >= a.n_splits || kv_h >= a.n_kv || a.head_dim != kLfm3RkvHeadDim) return;

    const bool bd = a.desc_va != 0ull;
    G_CPTR(Hix2Lfm3SeqDesc) dsc = reinterpret_cast<G_CPTR(Hix2Lfm3SeqDesc)>(a.desc_va) + (bd ? t : 0u);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t q_h = kv_h * kLfm3RkvGqa + wave;
    const bool direct_out = (a.n_splits == 1u && a.partial_va == 0ull);

    const uint32_t pos = bd ? dsc->start_pos : (a.start_pos + t);
    const uint32_t hi = pos + 1u;
    const uint32_t lo = (a.window != 0u && pos + 1u > a.window) ? (hi - a.window) : 0u;
    const uint32_t span = hi - lo;
    const uint32_t per = (span + a.n_splits - 1u) / a.n_splits;
    const uint32_t p_lo = lo + s_idx * per;
    const uint32_t p_hi_raw = p_lo + per;
    const uint32_t p_hi = (p_hi_raw < hi) ? p_hi_raw : hi;

    if (p_lo >= p_hi) {
        if (direct_out) {
            G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
                                 (static_cast<uint64_t>(t) * a.n_q + q_h) * 128u;
            op[lane * 4u + 0u] = 0u;
            op[lane * 4u + 1u] = 0u;
            op[lane * 4u + 2u] = 0u;
            op[lane * 4u + 3u] = 0u;
        } else {
            G_PTR(float) ps = reinterpret_cast<G_PTR(float)>(a.partial_va) +
                              ((static_cast<uint64_t>(t) * a.n_q + q_h) * a.n_splits + s_idx) * 130u;
            if (lane == 0u) {
                ps[0] = -INFINITY;
                ps[1] = 0.0f;
            }
            ps[2u + lane * 4u + 0u] = 0.0f;
            ps[2u + lane * 4u + 1u] = 0.0f;
            ps[2u + lane * 4u + 2u] = 0.0f;
            ps[2u + lane * 4u + 3u] = 0.0f;
        }
        return;
    }

    constexpr uint32_t kKBytes = (KBits == 8u) ? (128u + 8u) : (KBits == 6u) ? (64u + 32u + 8u) : (64u + 8u);
    constexpr uint32_t kVBytes = (VBits == 8u) ? (128u + 8u) : (VBits == 6u) ? (64u + 32u + 8u) : (64u + 8u);
    constexpr uint32_t kKStride = (kKBytes + 15u) & ~15u;
    constexpr uint32_t kVStride = (kVBytes + 15u) & ~15u;
    constexpr uint32_t kKRowU2 = kKBytes >> 3;
    constexpr uint32_t kVRowU2 = kVBytes >> 3;
    constexpr bool kUseDot8 = UseHi4 && hix2_kir::kTargetArch.has_dot8_i4;
    constexpr float kMidBiasK = 0.5f;
    constexpr float kPVBias = kUseDot8 ? -7.5f : -127.5f;

    __shared__ __align__(16) uint8_t s_k[2][kLfm3RkvTileK][kKStride];
    __shared__ __align__(16) uint8_t s_v[2][kLfm3RkvTileK][kVStride];

    G_CPTR(uint8_t) k_cache = reinterpret_cast<G_CPTR(uint8_t)>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    G_CPTR(uint8_t) v_cache = reinterpret_cast<G_CPTR(uint8_t)>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    G_CPTR(int32_t) bt = reinterpret_cast<G_CPTR(int32_t)>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_mask = a.pad;

    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint64_t)>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const bool has_side = (seq_side_va != 0ull) && (wa.side_sink_rows > 0u || wa.side_win_cap > 0u);
    const uint64_t n_slots = static_cast<uint64_t>(wa.side_sink_rows + wa.side_win_cap);
    const uint64_t side_kh_va = has_side
        ? (seq_side_va + static_cast<uint64_t>(kv_h) * lfm3_rkv_side_kh_stride(wa.side_sink_rows, wa.side_win_cap))
        : 0ull;
    G_CPTR(uint16_t) side_k = has_side ? reinterpret_cast<G_CPTR(uint16_t)>(side_kh_va) : nullptr;
    G_CPTR(uint16_t) side_v = has_side ? reinterpret_cast<G_CPTR(uint16_t)>(side_kh_va + n_slots * 128u * 2u) : nullptr;
    G_CPTR(uint32_t) side_tags = has_side ? reinterpret_cast<G_CPTR(uint32_t)>(side_kh_va + n_slots * 2u * 128u * 2u) : nullptr;

    // Disjoint partition [p_lo, p_hi) = [p_lo, sink_hi) U [sink_hi, win_lo) U [win_lo, p_hi).
    uint32_t sink_hi = p_lo;
    uint32_t win_lo = p_hi;
    if (has_side) {
        const uint32_t s_end = (p_hi < wa.side_sink_rows) ? p_hi : wa.side_sink_rows;
        sink_hi = (s_end > p_lo) ? s_end : p_lo;
        const uint32_t w_raw = (wa.side_win_cap > 0u)
            ? ((hi > wa.side_win_cap) ? (hi - wa.side_win_cap) : 0u)
            : p_hi;
        const uint32_t w_clamped = (w_raw < p_hi) ? w_raw : p_hi;
        win_lo = (w_clamped > sink_hi) ? w_clamped : sink_hi;
    }
    const uint32_t mid_lo = sink_hi;
    const uint32_t mid_hi = has_side ? win_lo : p_hi;

    float qf[4];
    {
        const uint64_t q_off = (static_cast<uint64_t>(t) * a.n_q + q_h) * 128u + lane * 4u;
        const uint2 qv2 = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + q_off);
        hix2_unpack_h2_word(qv2.x, qf[0], qf[1]);
        hix2_unpack_h2_word(qv2.y, qf[2], qf[3]);
    }

    float m_l2 = -1.0e30f;
    float l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float zp_acc = 0.0f;

    // Phase 1: exact-FP16 protected sink + recent-window keys (with cold tag-mismatch fallback).
    if (has_side && (p_lo < sink_hi || win_lo < p_hi)) {
        const uint32_t qp_u0 = hix2_kir::rkv_gqa_pack_h2(qf[0], qf[1]);
        const uint32_t qp_u1 = hix2_kir::rkv_gqa_pack_h2(qf[2], qf[3]);
        auto run_prot_range = [&](uint32_t r0, uint32_t r1) __attribute__((always_inline)) {
            for (uint32_t kp = r0; kp < r1; ++kp) {
                uint32_t pslot = 0u;
                float sc_l2;
                float vf0, vf1, vf2, vf3;
                if (hix2_kir::rkv_prot_slot(kp, side_tags, wa.side_sink_rows, wa.side_win_cap, pslot)) {
                    const uint64_t soff = static_cast<uint64_t>(pslot) * 128u + lane * 4u;
                    const uint2 kp2 = *reinterpret_cast<G_CPTR(uint2)>(side_k + soff);
                    const uint2 vp2 = *reinterpret_cast<G_CPTR(uint2)>(side_v + soff);
                    float dot = 0.0f;
                    dot = hix2_dot2_u32(qp_u0, kp2.x, dot);
                    dot = hix2_dot2_u32(qp_u1, kp2.y, dot);
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kLfm3RkvAttnScaleL2;
                    hix2_unpack_h2_word(vp2.x, vf0, vf1);
                    hix2_unpack_h2_word(vp2.y, vf2, vf3);
                } else {
                    const uint64_t rec_idx = static_cast<uint64_t>(lfm3_rkv_blk_slot(bt, kp, a.page_size, page_mask)) * a.n_kv + kv_h;
                    G_CPTR(uint8_t) k_rec = k_cache + rec_idx * kKBytes;
                    G_CPTR(uint8_t) v_rec = v_cache + rec_idx * kVBytes;
                    uint32_t kw = 0u, vw = 0u;
                    float ksc = 0.0f, vsc = 0.0f;
                    hix2_kir::rkv_decode_x4_i8_global<KBits, 128u>(k_rec, g, tl, kw, ksc);
                    hix2_kir::rkv_decode_x4_i8_global<VBits, 128u>(v_rec, g, tl, vw, vsc);
                    const uint2 kh2 = hix2_kir::rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                    float q_rot[4] = {qf[0], qf[1], qf[2], qf[3]};
                    hix2_kir::rkv_fwht32_fwd_b4(q_rot[0], q_rot[1], q_rot[2], q_rot[3], g, lane);
                    float dot = 0.0f;
                    dot = hix2_dot2_u32(hix2_kir::rkv_gqa_pack_h2(q_rot[0], q_rot[1]), kh2.x, dot);
                    dot = hix2_dot2_u32(hix2_kir::rkv_gqa_pack_h2(q_rot[2], q_rot[3]), kh2.y, dot);
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kLfm3RkvAttnScaleL2;
                    const uint2 vh2 = hix2_kir::rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                    hix2_unpack_h2_word(vh2.x, vf0, vf1);
                    hix2_unpack_h2_word(vh2.y, vf2, vf3);
                    hix2_kir::rkv_fwht32_inv_b4(vf0, vf1, vf2, vf3, g, lane);
                }
                float w;
                if (sc_l2 > m_l2) {
                    const float alpha = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sc_l2) : 0.0f;
                    l_sum *= alpha;
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i] *= alpha;
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = hw_exp2_f32(sc_l2 - m_l2);
                }
                l_sum += w;
                acc[0] = fmaf(w, vf0, acc[0]);
                acc[1] = fmaf(w, vf1, acc[1]);
                acc[2] = fmaf(w, vf2, acc[2]);
                acc[3] = fmaf(w, vf3, acc[3]);
            }
        };
        if (p_lo < sink_hi) run_prot_range(p_lo, sink_hi);
        if (win_lo < p_hi) run_prot_range(win_lo, p_hi);
    }

    // Phase 2: branchless double-buffered rotated KV tile loop over [mid_lo, mid_hi).
    if (mid_lo < mid_hi) {
        uint2 qp = make_uint2(0u, 0u);
        uint32_t q_hi_u32 = 0u, q_lo_u32 = 0u;
        int32_t q_i8 = 0;
        float q_sc = 0.0f, q_bias = 0.0f;

        if (l_sum > 0.0f) {
            hix2_kir::rkv_fwht32_fwd_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
        }
        hix2_kir::rkv_fwht32_fwd_b4(qf[0], qf[1], qf[2], qf[3], g, lane);
        if constexpr (kUseDot8) {
            hix2_kir::rkv_q8_split_b4(qf[0], qf[1], qf[2], qf[3], kLfm3RkvAttnScaleL2, kMidBiasK,
                                      q_hi_u32, q_lo_u32, q_sc, q_bias);
        } else if constexpr (UseHi4) {
            float fsum_unused = 0.0f;
            const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], fsum_unused));
            q_sc = amax * (1.0f / 127.0f) * kLfm3RkvAttnScaleL2;
            q_bias = kMidBiasK * ((qf[0] + qf[1]) + (qf[2] + qf[3])) * kLfm3RkvAttnScaleL2;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            q_i8 = static_cast<int32_t>(hix2_pack_i8x4_from_f(qf[0], qf[1], qf[2], qf[3], inv));
        } else {
            qp.x = hix2_kir::rkv_gqa_pack_h2(qf[0], qf[1]);
            qp.y = hix2_kir::rkv_gqa_pack_h2(qf[2], qf[3]);
        }

        // Cooperative 4-wave load: each wave loads 2 keys (kt = wave, wave + 4).
        auto load_tile = [&](uint32_t buf, uint32_t base) __attribute__((always_inline)) {
#pragma unroll
            for (uint32_t ki = 0u; ki < 2u; ++ki) {
                const uint32_t kt = wave + ki * 4u;
                const uint32_t kp = base + kt;
                if (kp >= mid_hi) continue;
                const uint64_t rec_idx = static_cast<uint64_t>(lfm3_rkv_blk_slot(bt, kp, a.page_size, page_mask)) * a.n_kv + kv_h;
                G_CPTR(uint2) k_src = reinterpret_cast<G_CPTR(uint2)>(k_cache + rec_idx * kKBytes);
                G_CPTR(uint2) v_src = reinterpret_cast<G_CPTR(uint2)>(v_cache + rec_idx * kVBytes);
                if (lane < kKRowU2) {
                    reinterpret_cast<uint2*>(&s_k[buf][kt][0])[lane] = k_src[lane];
                } else if (lane < kKRowU2 + kVRowU2) {
                    reinterpret_cast<uint2*>(&s_v[buf][kt][0])[lane - kKRowU2] = v_src[lane - kKRowU2];
                }
                if constexpr (kKRowU2 + kVRowU2 > 32u) {
                    const uint32_t vt = lane + 32u - kKRowU2;
                    if (vt < kVRowU2) {
                        reinterpret_cast<uint2*>(&s_v[buf][kt][0])[vt] = v_src[vt];
                    }
                }
            }
        };

        load_tile(0u, mid_lo);
        __syncthreads();

        uint32_t cur_buf = 0u;
        for (uint32_t base = mid_lo; base < mid_hi; base += kLfm3RkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kLfm3RkvTileK < mid_hi);
            const uint32_t rem = mid_hi - base;
            const uint32_t tile_n = (rem < kLfm3RkvTileK) ? rem : kLfm3RkvTileK;
            for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                const uint8_t* k_rec = &s_k[cur_buf][kt][0];
                const uint8_t* v_rec = &s_v[cur_buf][kt][0];
                float sc_l2;
                if constexpr (UseHi4) {
                    float d_acc = 0.0f;
                    if constexpr (kUseDot8) {
                        if ((tl & 1u) == 0u) {
                            const uint32_t k_u32 = *reinterpret_cast<const uint32_t*>(k_rec + g * 16u + (tl >> 1) * 4u);
                            const float ksc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(k_rec + 64u)[g]);
                            const int32_t gd = hix2_kir::kir_dot8_i4(q_hi_u32, k_u32, 0) * 16 +
                                               hix2_kir::kir_dot8_i4(q_lo_u32, k_u32, 0);
                            d_acc = ksc * fmaf(q_sc, static_cast<float>(gd), q_bias);
                        }
                    } else {
                        uint32_t kw = 0u;
                        float ksc = 0.0f;
                        hix2_kir::rkv_decode_x4_i8_rec<KBits, 128u>(k_rec, g, tl, kw, ksc);
                        const int32_t gd = hix2_kir::kir_dot4_i8(q_i8, static_cast<int32_t>(kw), 0);
                        d_acc = ksc * fmaf(q_sc, static_cast<float>(gd), q_bias);
                    }
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(d_acc);
                } else {
                    uint32_t kw = 0u;
                    float ksc = 0.0f;
                    hix2_kir::rkv_decode_x4_i8_rec<KBits, 128u>(k_rec, g, tl, kw, ksc);
                    const uint2 kh2 = hix2_kir::rkv_i8x4_to_h2_pair<KBits>(kw, ksc);
                    float dot = 0.0f;
                    dot = hix2_dot2_u32(qp.x, kh2.x, dot);
                    dot = hix2_dot2_u32(qp.y, kh2.y, dot);
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kLfm3RkvAttnScaleL2;
                }

                float w;
                if (sc_l2 > m_l2) {
                    const float alpha = (m_l2 > -1.0e29f) ? hw_exp2_f32(m_l2 - sc_l2) : 0.0f;
                    l_sum *= alpha;
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[i] *= alpha;
                    if constexpr (UseHi4) zp_acc *= alpha;
                    m_l2 = sc_l2;
                    w = 1.0f;
                } else {
                    w = hw_exp2_f32(sc_l2 - m_l2);
                }
                l_sum += w;

                if constexpr (kUseDot8) {
                    const uint16_t pk = *reinterpret_cast<const uint16_t*>(v_rec + g * 16u + tl * 2u);
                    const float vsc = hix2_h_bits2f(reinterpret_cast<const uint16_t*>(v_rec + 64u)[g]);
                    const float w_sc = w * vsc;
                    zp_acc = fmaf(w_sc, kPVBias, zp_acc);
                    const uint32_t ku = static_cast<uint32_t>(pk) ^ 0x8888u;
                    acc[0] = fmaf(w_sc, static_cast<float>(ku & 15u), acc[0]);
                    acc[1] = fmaf(w_sc, static_cast<float>((ku >> 4) & 15u), acc[1]);
                    acc[2] = fmaf(w_sc, static_cast<float>((ku >> 8) & 15u), acc[2]);
                    acc[3] = fmaf(w_sc, static_cast<float>((ku >> 12) & 15u), acc[3]);
                } else if constexpr (UseHi4) {
                    uint32_t vw = 0u;
                    float vsc = 0.0f;
                    hix2_kir::rkv_decode_x4_i8_rec<VBits, 128u>(v_rec, g, tl, vw, vsc);
                    const float w_sc = w * vsc;
                    zp_acc = fmaf(w_sc, kPVBias, zp_acc);
                    const uint32_t vwu = vw ^ 0x80808080u;
                    acc[0] = fmaf(w_sc, static_cast<float>(vwu & 0xFFu), acc[0]);
                    acc[1] = fmaf(w_sc, static_cast<float>((vwu >> 8) & 0xFFu), acc[1]);
                    acc[2] = fmaf(w_sc, static_cast<float>((vwu >> 16) & 0xFFu), acc[2]);
                    acc[3] = fmaf(w_sc, static_cast<float>(vwu >> 24), acc[3]);
                } else {
                    uint32_t vw = 0u;
                    float vsc = 0.0f;
                    hix2_kir::rkv_decode_x4_i8_rec<VBits, 128u>(v_rec, g, tl, vw, vsc);
                    const uint2 vh2 = hix2_kir::rkv_i8x4_to_h2_pair<VBits>(vw, vsc);
                    float v0, v1, v2, v3;
                    hix2_unpack_h2_word(vh2.x, v0, v1);
                    hix2_unpack_h2_word(vh2.y, v2, v3);
                    acc[0] = fmaf(w, v0, acc[0]);
                    acc[1] = fmaf(w, v1, acc[1]);
                    acc[2] = fmaf(w, v2, acc[2]);
                    acc[3] = fmaf(w, v3, acc[3]);
                }
            }
            if (has_next) {
                load_tile(nxt_buf, base + kLfm3RkvTileK);
                __syncthreads();
            }
            cur_buf = nxt_buf;
        }

        if constexpr (UseHi4) {
            acc[0] += zp_acc;
            acc[1] += zp_acc;
            acc[2] += zp_acc;
            acc[3] += zp_acc;
        }
        hix2_kir::rkv_fwht32_inv_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
    }

    if (direct_out) {
        const float gv = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[static_cast<uint64_t>(t) * a.n_q + q_h]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gv * hix2_kir::kLog2e)));
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
                             (static_cast<uint64_t>(t) * a.n_q + q_h) * 128u;
        op[lane * 4u + 0u] = hix2_f2h_bits(hix2_round_f16_f(acc[0] * inv_l) * sg);
        op[lane * 4u + 1u] = hix2_f2h_bits(hix2_round_f16_f(acc[1] * inv_l) * sg);
        op[lane * 4u + 2u] = hix2_f2h_bits(hix2_round_f16_f(acc[2] * inv_l) * sg);
        op[lane * 4u + 3u] = hix2_f2h_bits(hix2_round_f16_f(acc[3] * inv_l) * sg);
        return;
    }

    // Element index (lane * 4 + j) matches hix2_lfm3_attn_combine_f16's read at
    // ps[2 + (d % 32) + 32 * (d / 32)] = ps[2 + d] verbatim.
    G_PTR(float) ps = reinterpret_cast<G_PTR(float)>(a.partial_va) +
                      ((static_cast<uint64_t>(t) * a.n_q + q_h) * a.n_splits + s_idx) * 130u;
    if (lane == 0u) {
        ps[0] = (l_sum > 0.0f) ? (m_l2 * kLfm3RkvLn2) : -INFINITY;
        ps[1] = l_sum;
    }
    ps[2u + lane * 4u + 0u] = acc[0];
    ps[2u + lane * 4u + 1u] = acc[1];
    ps[2u + lane * 4u + 2u] = acc[2];
    ps[2u + lane * 4u + 3u] = acc[3];
}

#define LFM3_RKV_BOUNDS __launch_bounds__(128, 1)

extern "C" __global__ LFM3_RKV_BOUNDS void hix2_lfm3_attn_split_rkv_8b(Hix2Lfm3AttnRkvArgs a) {
    lfm3_rkv_attn_split_impl<8u, 8u, false>(a);
}
extern "C" __global__ LFM3_RKV_BOUNDS void hix2_lfm3_attn_split_rkv_6b(Hix2Lfm3AttnRkvArgs a) {
    lfm3_rkv_attn_split_impl<6u, 6u, false>(a);
}
extern "C" __global__ LFM3_RKV_BOUNDS void hix2_lfm3_attn_split_rkv_5b(Hix2Lfm3AttnRkvArgs a) {
    lfm3_rkv_attn_split_impl<6u, 4u, false>(a);
}
extern "C" __global__ LFM3_RKV_BOUNDS void hix2_lfm3_attn_split_rkv_4b(Hix2Lfm3AttnRkvArgs a) {
    lfm3_rkv_attn_split_impl<4u, 4u, false>(a);
}
extern "C" __global__ LFM3_RKV_BOUNDS void hix2_lfm3_attn_split_rkv_hi4(Hix2Lfm3AttnRkvArgs a) {
    lfm3_rkv_attn_split_impl<4u, 4u, true>(a);
}

// ---------------------------------------------------------------------------
// 3. Tiled BR=8, BC=32 pure-sdot4 HI2-KV / HI4-KV Prefill Attention
//    Grid: (ceil(m_tokens / 8), n_kv, n_splits), Block: (128, 1, 1)
//    Reuses hix2_kir::rkv_gqa_prefill_d128_sdot4_impl (zero duplication).
// ---------------------------------------------------------------------------
template <uint32_t KBits, uint32_t VBits, bool IsSplit>
__device__ __forceinline__ void lfm3_rkv_attn_prefill_impl(const Hix2Lfm3AttnRkvArgs& wa) {
    const Hix2Lfm3AttnArgs& a = wa.base;
    if (a.head_dim != kLfm3RkvHeadDim || a.n_kv == 0u || a.n_q != a.n_kv * kLfm3RkvGqa) return;
    constexpr uint32_t kBr = hix2_kir::kRkvGqaPfRows / kLfm3RkvGqa; // 8 tokens
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * kBr;
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = IsSplit ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t ns = IsSplit ? a.n_splits : 1u;
    if (t0 >= a.m_tokens || kv_h >= a.n_kv || (IsSplit && sp >= ns)) return;

    constexpr uint32_t kKBytes = hix2_kir::rkv_gqa_rec_bytes_d128<KBits>();
    constexpr uint32_t kVBytes = hix2_kir::rkv_gqa_rec_bytes_d128<VBits>();
    G_CPTR(uint8_t) k_cache = reinterpret_cast<G_CPTR(uint8_t)>(a.k_cache_va);
    G_CPTR(uint8_t) v_cache = reinterpret_cast<G_CPTR(uint8_t)>(a.v_cache_va);
    G_CPTR(int32_t) bt = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_PTR(float) partial_base = reinterpret_cast<G_PTR(float)>(a.partial_va);
    const uint32_t page_mask = a.pad;

    auto load_q = [&](uint32_t tq, uint32_t g, uint32_t kg, uint32_t, uint32_t, uint32_t, float qf[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * kLfm3RkvGqa + g;
        G_CPTR(uint4) qp = reinterpret_cast<G_CPTR(uint4)>(
            q_base + (static_cast<uint64_t>(t0 + tq) * a.n_q + h) * kLfm3RkvHeadDim + kg * 16u);
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            const uint4 qv = qp[u];
            hix2_unpack_h2_word(qv.x, qf[u * 8u + 0u], qf[u * 8u + 1u]);
            hix2_unpack_h2_word(qv.y, qf[u * 8u + 2u], qf[u * 8u + 3u]);
            hix2_unpack_h2_word(qv.z, qf[u * 8u + 4u], qf[u * 8u + 5u]);
            hix2_unpack_h2_word(qv.w, qf[u * 8u + 6u], qf[u * 8u + 7u]);
        }
    };

    auto resolve_kv = [&](uint32_t kp, G_CPTR(uint8_t)& k_rec, G_CPTR(uint8_t)& v_rec) __attribute__((always_inline)) {
        const uint64_t rec_idx = static_cast<uint64_t>(lfm3_rkv_blk_slot(bt, kp, a.page_size, page_mask)) * a.n_kv + kv_h;
        k_rec = k_cache + rec_idx * kKBytes;
        v_rec = v_cache + rec_idx * kVBytes;
    };

    auto no_rel = [&](uint32_t, uint32_t, uint32_t) __attribute__((always_inline)) -> float { return 0.0f; };

    auto epilogue = [&](uint32_t tq, uint32_t g, uint32_t kg_e, uint32_t d_off_e, float m_r, float l_r, const float of[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * kLfm3RkvGqa + g;
        const uint32_t tok = t0 + tq;
        if constexpr (!IsSplit) {
            const float gv = hix2_h_bits2f(gate_base[static_cast<uint64_t>(tok) * a.n_q + h]);
            const float sg = hix2_round_f16_f(1.0f / (1.0f + hw_exp2_f32(-gv * hix2_kir::kLog2e)));
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            G_PTR(uint2) op = reinterpret_cast<G_PTR(uint2)>(
                out_base + (static_cast<uint64_t>(tok) * a.n_q + h) * kLfm3RkvHeadDim + d_off_e);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                op[i] = make_uint2(
                    hix2_kir::rkv_gqa_pack_h2(hix2_round_f16_f(of[i * 4 + 0] * inv_l) * sg,
                                              hix2_round_f16_f(of[i * 4 + 1] * inv_l) * sg),
                    hix2_kir::rkv_gqa_pack_h2(hix2_round_f16_f(of[i * 4 + 2] * inv_l) * sg,
                                              hix2_round_f16_f(of[i * 4 + 3] * inv_l) * sg));
            }
        } else {
            // Matches hix2_lfm3_attn_combine_f16 verbatim: ps[0]=m_nat, ps[1]=l_sum, ps[2+d]=acc[d].
            G_PTR(float) ps = partial_base +
                ((static_cast<uint64_t>(tok) * a.n_q + h) * ns + sp) * 130u;
            if (kg_e == 0u) {
                ps[0] = (l_r > 0.0f) ? (m_r * kLfm3RkvLn2) : -INFINITY;
                ps[1] = l_r;
            }
            G_PTR(float4) pd = reinterpret_cast<G_PTR(float4)>(ps + 2u + d_off_e);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pd[i] = make_float4(of[i * 4 + 0], of[i * 4 + 1], of[i * 4 + 2], of[i * 4 + 3]);
            }
        }
    };

    hix2_kir::rkv_gqa_prefill_d128_sdot4_impl<KBits, VBits, IsSplit, false>(
        t0, a.m_tokens, a.start_pos, a.window, kLfm3RkvGqa, sp, ns, kLfm3RkvAttnScaleL2,
        load_q, resolve_kv, no_rel, epilogue);
}

#define DEFINE_LFM3_RKV_PREFILL_PAIR(SUFFIX, KBITS, VBITS)                                        \
    extern "C" __global__ __launch_bounds__(128, 2)                                               \
    void hix2_lfm3_attn_prefill_rkv_##SUFFIX(Hix2Lfm3AttnRkvArgs a) {                             \
        lfm3_rkv_attn_prefill_impl<KBITS, VBITS, false>(a);                                       \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(128, 2)                                               \
    void hix2_lfm3_attn_prefill_split_rkv_##SUFFIX(Hix2Lfm3AttnRkvArgs a) {                       \
        lfm3_rkv_attn_prefill_impl<KBITS, VBITS, true>(a);                                        \
    }

DEFINE_LFM3_RKV_PREFILL_PAIR(8b, 8u, 8u)
DEFINE_LFM3_RKV_PREFILL_PAIR(6b, 6u, 6u)
DEFINE_LFM3_RKV_PREFILL_PAIR(5b, 6u, 4u)
DEFINE_LFM3_RKV_PREFILL_PAIR(4b, 4u, 4u)
DEFINE_LFM3_RKV_PREFILL_PAIR(hi4, 4u, 4u)
#undef DEFINE_LFM3_RKV_PREFILL_PAIR
