#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_rkv_gqa.h"

// Muse-Glimmer-1.5 HI2-KV standalone attention & QK-prep module (PR 6a).
// Reuses hix2_kir_rkv_gqa.h (shared D=128/256/512 GQA header) and hix2_kir_rkv.h (bit-exact encoder).
// Leaves glimmer_ops.hip completely untouched.
//
// Supported geometry: head_dim == 128, n_q % n_kv == 0, (n_q / n_kv) <= 16.
// All 5 HI2-KV tiers:
//   hi2-8b: K=136 B, V=136 B (pair = 272 B, -46.9% vs fp16, -5.6% vs int8_per32)
//   hi2-6b: K=104 B, V=104 B (pair = 208 B, -59.4% vs fp16, -27.8% vs int8_per32)
//   hi2-5b: K=104 B, V= 72 B (pair = 176 B, -65.6% vs fp16, -38.9% vs int8_per32, asymmetric K6/V4)
//   hi2-4b: K= 72 B, V= 72 B (pair = 144 B, -71.9% vs fp16, -50.0% vs int8_per32)
//   hi4-kv: K= 72 B, V= 72 B (pair = 144 B, -71.9% vs fp16, exact Q8xK4 via 2x kir_dot8_i4 on RDNA2!)

static constexpr uint32_t kGlimmerRkvHeadDim = 128u;
static constexpr uint32_t kGlimmerRkvTileK = 8u;
static constexpr uint32_t kGlimmerRkvQPerCta = 8u;
static constexpr float kGlimmerRkvLn2 = 0.6931471805599453f;
static constexpr float kGlimmerRkvAttnScaleL2 = 0.08838834764831845f * hix2_kir::kLog2e;

__device__ __forceinline__ void glimmer_rkv_neox_rope_128(
    uint32_t tid, uint32_t pos, float theta, float& r0, float& r1) {
    if (theta <= 0.0f) return;
    const float freq = powf(theta, -2.0f * static_cast<float>(tid) / 128.0f);
    const float ang = static_cast<float>(pos) * freq;
    float s_a = 0.0f, c_a = 1.0f;
    sincosf(ang, &s_a, &c_a);
    const float nr0 = r0 * c_a - r1 * s_a;
    const float nr1 = r1 * c_a + r0 * s_a;
    r0 = nr0;
    r1 = nr1;
}

__device__ __forceinline__ uint64_t glimmer_rkv_side_kh_stride(uint32_t sink_rows, uint32_t win_cap) {
    const uint64_t n_slots = static_cast<uint64_t>(sink_rows + win_cap);
    const uint64_t raw = n_slots * (2u * kGlimmerRkvHeadDim * 2u + 4u);
    return (raw + 255ull) & ~255ull;
}

// ---------------------------------------------------------------------------
// 1. QK-Norm + q_scale + optional NeoX RoPE + HI2-KV Paged Commit (+ S4+W32/W32 side-slot)
//    Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void hix2_glimmer_qk_prep_rkv(Hix2GlimmerQkPrepRkvArgs wa) {
    const Hix2GlimmerQkPrepArgs& a = wa.base;
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= a.m_tokens || by >= (a.num_q_heads + a.num_kv_heads) || a.head_dim != kGlimmerRkvHeadDim) return;
    if (!hix2_kir::rkv_gqa_valid_mode(a.kv_mode)) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(a.batch_pos_va)[t]
        : (a.pos_start + t);
    const uint32_t rope_pos = (wa.rope_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(wa.rope_pos_va)[t]
        : pos;
    __shared__ float s_red[2];

    if (by < a.num_q_heads) {
        const uint32_t h = by;
        const uint64_t q_off = (static_cast<uint64_t>(t) * a.num_q_heads + h) * 128u;
        G_CPTR(uint16_t) q_in = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + q_off;
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va) + q_off;
        G_CPTR(float) q_nw = reinterpret_cast<G_CPTR(float)>(a.q_norm_w_va);

        const float x0 = hix2_h_bits2f(q_in[idx0]);
        const float x1 = hix2_h_bits2f(q_in[idx1]);
        const float inv_rms = rsqrtf(hix2_kir::block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
        const float w0 = (q_nw != nullptr) ? q_nw[idx0] : 1.0f;
        const float w1 = (q_nw != nullptr) ? q_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0 * a.q_scale;
        float r1 = (x1 * inv_rms) * w1 * a.q_scale;
        glimmer_rkv_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
        return;
    }

    const uint32_t kh = by - a.num_q_heads;
    const uint64_t kv_off = (static_cast<uint64_t>(t) * a.num_kv_heads + kh) * 128u;
    G_CPTR(uint16_t) k_in = reinterpret_cast<G_CPTR(uint16_t)>(a.k_va) + kv_off;
    G_CPTR(uint16_t) v_in = reinterpret_cast<G_CPTR(uint16_t)>(a.v_va) + kv_off;
    G_CPTR(float) k_nw = reinterpret_cast<G_CPTR(float)>(a.k_norm_w_va);
    G_CPTR(uint32_t) bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<G_CPTR(uint64_t)>(a.batch_bt_va)[t])
        : reinterpret_cast<G_CPTR(uint32_t)>(a.block_table_va);

    const float x0 = hix2_h_bits2f(k_in[idx0]);
    const float x1 = hix2_h_bits2f(k_in[idx1]);
    const float inv_rms = rsqrtf(hix2_kir::block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
    const float w0 = (k_nw != nullptr) ? k_nw[idx0] : 1.0f;
    const float w1 = (k_nw != nullptr) ? k_nw[idx1] : 1.0f;
    float r0 = (x0 * inv_rms) * w0;
    float r1 = (x1 * inv_rms) * w1;
    glimmer_rkv_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
    const float v0 = hix2_h_bits2f(v_in[idx0]);
    const float v1 = hix2_h_bits2f(v_in[idx1]);

    // Guard multi-token prefill against ring slot races: keep [0, sink_rows) and tail win_cap tokens.
    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint64_t)>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const uint32_t end_pos = (a.batch_pos_va != 0ull) ? (pos + 1u) : (a.pos_start + a.m_tokens);
    const uint32_t win_keep_lo = (wa.side_win_cap > 0u && end_pos > wa.side_win_cap) ? (end_pos - wa.side_win_cap) : 0u;
    const bool keep_side = (seq_side_va != 0ull) &&
        ((pos < wa.side_sink_rows) || (wa.side_win_cap > 0u && pos >= win_keep_lo));
    if (keep_side) {
        uint32_t pslot = (pos < wa.side_sink_rows) ? pos : (wa.side_sink_rows + (pos % wa.side_win_cap));
        const uint64_t n_slots = static_cast<uint64_t>(wa.side_sink_rows + wa.side_win_cap);
        const uint64_t kh_va = seq_side_va + static_cast<uint64_t>(kh) * glimmer_rkv_side_kh_stride(wa.side_sink_rows, wa.side_win_cap);
        G_PTR(uint16_t) sk = reinterpret_cast<G_PTR(uint16_t)>(kh_va + pslot * 128u * 2u);
        G_PTR(uint16_t) sv = reinterpret_cast<G_PTR(uint16_t)>(kh_va + (n_slots + pslot) * 128u * 2u);
        sk[idx0] = hix2_f2h_bits(r0);
        sk[idx1] = hix2_f2h_bits(r1);
        sv[idx0] = v_in[idx0];
        sv[idx1] = v_in[idx1];
        __syncthreads();
        if (tid == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(kh_va + n_slots * 2u * 128u * 2u)[pslot] = pos + 1u;
        }
    }

    const uint32_t k_mode = hix2_kir::rkv_gqa_k_mode(a.kv_mode);
    const uint32_t v_mode = hix2_kir::rkv_gqa_v_mode(a.kv_mode);
    const uint32_t rec_k = hix2_kir::rkv_record_bytes(k_mode, 128u);
    const uint32_t rec_v = hix2_kir::rkv_record_bytes(v_mode, 128u);

    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window_size;
    const uint32_t eff_pos = (a.window_size != 0u) ? (pos % ring) : pos;
    const uint32_t blk = bt[eff_pos / a.block_size];
    const uint32_t slot = eff_pos % a.block_size;
    const uint64_t pool_recs = static_cast<uint64_t>(a.num_kv_heads) * a.block_size;
    const uint64_t intra_rec = static_cast<uint64_t>(kh) * a.block_size + slot;
    const uint64_t blk_bytes = pool_recs * static_cast<uint64_t>(rec_k + rec_v);
    G_PTR(uint8_t) k_base = reinterpret_cast<G_PTR(uint8_t)>(a.kv_pool_va) + static_cast<uint64_t>(blk) * blk_bytes;
    G_PTR(uint8_t) v_base = k_base + pool_recs * rec_k;
    G_PTR(uint8_t) k_rec = k_base + intra_rec * rec_k;
    G_PTR(uint8_t) v_rec = v_base + intra_rec * rec_v;

    hix2_kir::rkv_encode_group32(hix2_kir::rkv_fwht32_fwd(r0, lane, wave), lane, wave, 128u, k_mode, k_rec);
    hix2_kir::rkv_encode_group32(hix2_kir::rkv_fwht32_fwd(r1, lane, wave + 2u), lane, wave + 2u, 128u, k_mode, k_rec);
    hix2_kir::rkv_encode_group32(hix2_kir::rkv_fwht32_fwd(v0, lane, wave), lane, wave, 128u, v_mode, v_rec);
    hix2_kir::rkv_encode_group32(hix2_kir::rkv_fwht32_fwd(v1, lane, wave + 2u), lane, wave + 2u, 128u, v_mode, v_rec);
}

// ---------------------------------------------------------------------------
// 2. Cooperative 8-Head/CTA Split-KV Rotated Attention (256 threads/CTA, 8x less HBM KV reads)
//    Grid: (n_splits, n_kv * q_ctas_per_kv, m_tokens), Block: (256, 1, 1)
//    Output layout matches hix2_glimmer_attn_combine_f16 verbatim.
// ---------------------------------------------------------------------------
template <uint32_t KBits, uint32_t VBits, bool UseHi4>
__device__ __forceinline__ void glimmer_rkv_attn_split_impl(const Hix2GlimmerAttnRkvArgs& wa) {
    const Hix2GlimmerAttnArgs& a = wa.base;
    const uint32_t s_idx = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t = static_cast<uint32_t>(blockIdx.z);
    if (t >= a.m_tokens || s_idx >= a.n_splits || a.head_dim != kGlimmerRkvHeadDim) return;

    const uint32_t q_ctas = wa.q_ctas_per_kv;
    const uint32_t gqa = wa.gqa_per_kv;
    const uint32_t kv_h = by / q_ctas;
    const uint32_t q_cta = by - kv_h * q_ctas;
    if (kv_h >= a.n_kv) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t q_local = q_cta * kGlimmerRkvQPerCta + wave;
    const uint32_t q_h = kv_h * gqa + q_local;
    const bool active = (q_local < gqa) && (q_h < a.n_q);

    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(a.batch_pos_va)[t]
        : (a.start_pos + t);
    const uint32_t hi = pos + 1u;
    const uint32_t lo = (a.window != 0u && pos >= a.window) ? (hi - a.window) : 0u;
    const uint32_t span = hi - lo;
    const uint32_t per = (span + a.n_splits - 1u) / a.n_splits;
    const uint32_t p_lo = lo + s_idx * per;
    const uint32_t p_hi_raw = p_lo + per;
    const uint32_t p_hi = (p_hi_raw < hi) ? p_hi_raw : hi;

    if (p_lo >= p_hi) {
        if (active) {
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

    __shared__ __align__(16) uint8_t s_k[2][kGlimmerRkvTileK][kKStride];
    __shared__ __align__(16) uint8_t s_v[2][kGlimmerRkvTileK][kVStride];

    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint64_t blk_bytes = pool_recs * static_cast<uint64_t>(kKBytes + kVBytes);
    const uint64_t kh_rec_off = static_cast<uint64_t>(kv_h) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va);
    G_CPTR(uint32_t) bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<G_CPTR(uint64_t)>(a.batch_bt_va)[t])
        : reinterpret_cast<G_CPTR(uint32_t)>(a.block_table_va);

    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint64_t)>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const bool has_side = (seq_side_va != 0ull) && (wa.side_sink_rows > 0u || wa.side_win_cap > 0u);
    const uint64_t n_slots = static_cast<uint64_t>(wa.side_sink_rows + wa.side_win_cap);
    const uint64_t side_kh_va = has_side
        ? (seq_side_va + static_cast<uint64_t>(kv_h) * glimmer_rkv_side_kh_stride(wa.side_sink_rows, wa.side_win_cap))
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

    float qf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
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
    if (active && has_side && (p_lo < sink_hi || win_lo < p_hi)) {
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
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kGlimmerRkvAttnScaleL2;
                    hix2_unpack_h2_word(vp2.x, vf0, vf1);
                    hix2_unpack_h2_word(vp2.y, vf2, vf3);
                } else {
                    const uint32_t eff_p = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t pb = bt[eff_p / a.page_size];
                    const uint32_t ps = eff_p % a.page_size;
                    G_CPTR(uint8_t) k_base = kv_pool + static_cast<uint64_t>(pb) * blk_bytes;
                    G_CPTR(uint8_t) k_rec = k_base + (kh_rec_off + ps) * kKBytes;
                    G_CPTR(uint8_t) v_rec = k_base + pool_recs * kKBytes + (kh_rec_off + ps) * kVBytes;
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
                    sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kGlimmerRkvAttnScaleL2;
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

        if (active) {
            if (l_sum > 0.0f) {
                hix2_kir::rkv_fwht32_fwd_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
            }
            hix2_kir::rkv_fwht32_fwd_b4(qf[0], qf[1], qf[2], qf[3], g, lane);
            if constexpr (kUseDot8) {
                hix2_kir::rkv_q8_split_b4(qf[0], qf[1], qf[2], qf[3], kGlimmerRkvAttnScaleL2, kMidBiasK,
                                          q_hi_u32, q_lo_u32, q_sc, q_bias);
            } else if constexpr (UseHi4) {
                float fsum_unused = 0.0f;
                const float amax = __builtin_bit_cast(float, hix2_group8_absmax_and_sum(qf[0], qf[1], qf[2], qf[3], fsum_unused));
                q_sc = amax * (1.0f / 127.0f) * kGlimmerRkvAttnScaleL2;
                q_bias = kMidBiasK * ((qf[0] + qf[1]) + (qf[2] + qf[3])) * kGlimmerRkvAttnScaleL2;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_i8 = static_cast<int32_t>(hix2_pack_i8x4_from_f(qf[0], qf[1], qf[2], qf[3], inv));
            } else {
                qp.x = hix2_kir::rkv_gqa_pack_h2(qf[0], qf[1]);
                qp.y = hix2_kir::rkv_gqa_pack_h2(qf[2], qf[3]);
            }
        }

        // Cooperative 8-wave load: wave kt loads key base+kt (1 key per wave!).
        auto load_tile = [&](uint32_t buf, uint32_t base) __attribute__((always_inline)) {
            const uint32_t kp = base + wave;
            if (kp >= mid_hi) return;
            const uint32_t eff_p = (a.window != 0u) ? (kp % ring) : kp;
            const uint32_t pb = bt[eff_p / a.page_size];
            const uint32_t ps = eff_p % a.page_size;
            G_CPTR(uint8_t) k_base = kv_pool + static_cast<uint64_t>(pb) * blk_bytes;
            G_CPTR(uint2) k_src = reinterpret_cast<G_CPTR(uint2)>(k_base + (kh_rec_off + ps) * kKBytes);
            G_CPTR(uint2) v_src = reinterpret_cast<G_CPTR(uint2)>(k_base + pool_recs * kKBytes + (kh_rec_off + ps) * kVBytes);
            if (lane < kKRowU2) {
                reinterpret_cast<uint2*>(&s_k[buf][wave][0])[lane] = k_src[lane];
            } else if (lane < kKRowU2 + kVRowU2) {
                reinterpret_cast<uint2*>(&s_v[buf][wave][0])[lane - kKRowU2] = v_src[lane - kKRowU2];
            }
            if constexpr (kKRowU2 + kVRowU2 > 32u) {
                const uint32_t vt = lane + 32u - kKRowU2;
                if (vt < kVRowU2) {
                    reinterpret_cast<uint2*>(&s_v[buf][wave][0])[vt] = v_src[vt];
                }
            }
        };

        load_tile(0u, mid_lo);
        __syncthreads();

        uint32_t cur_buf = 0u;
        for (uint32_t base = mid_lo; base < mid_hi; base += kGlimmerRkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kGlimmerRkvTileK < mid_hi);
            if (active) {
                const uint32_t rem = mid_hi - base;
                const uint32_t tile_n = (rem < kGlimmerRkvTileK) ? rem : kGlimmerRkvTileK;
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
                        sc_l2 = hix2_kir::rkv_wave_sum_asc_f32(dot) * kGlimmerRkvAttnScaleL2;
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
            }
            if (has_next) {
                load_tile(nxt_buf, base + kGlimmerRkvTileK);
                __syncthreads();
            }
            cur_buf = nxt_buf;
        }

        if (active) {
            if constexpr (UseHi4) {
                acc[0] += zp_acc;
                acc[1] += zp_acc;
                acc[2] += zp_acc;
                acc[3] += zp_acc;
            }
            hix2_kir::rkv_fwht32_inv_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
        }
    }

    if (!active) return;

    // Matches hix2_glimmer_attn_combine_f16 verbatim: ps[0]=m_nat, ps[1]=l_sum, ps[2+d]=acc[d].
    G_PTR(float) ps = reinterpret_cast<G_PTR(float)>(a.partial_va) +
                      ((static_cast<uint64_t>(t) * a.n_q + q_h) * a.n_splits + s_idx) * 130u;
    if (lane == 0u) {
        ps[0] = (l_sum > 0.0f) ? (m_l2 * kGlimmerRkvLn2) : -INFINITY;
        ps[1] = l_sum;
    }
    ps[2u + lane * 4u + 0u] = acc[0];
    ps[2u + lane * 4u + 1u] = acc[1];
    ps[2u + lane * 4u + 2u] = acc[2];
    ps[2u + lane * 4u + 3u] = acc[3];
}

#define GLIMMER_RKV_BOUNDS __launch_bounds__(256, 1)

extern "C" __global__ GLIMMER_RKV_BOUNDS void hix2_glimmer_attn_split_rkv_8b(Hix2GlimmerAttnRkvArgs a) {
    glimmer_rkv_attn_split_impl<8u, 8u, false>(a);
}
extern "C" __global__ GLIMMER_RKV_BOUNDS void hix2_glimmer_attn_split_rkv_6b(Hix2GlimmerAttnRkvArgs a) {
    glimmer_rkv_attn_split_impl<6u, 6u, false>(a);
}
extern "C" __global__ GLIMMER_RKV_BOUNDS void hix2_glimmer_attn_split_rkv_5b(Hix2GlimmerAttnRkvArgs a) {
    glimmer_rkv_attn_split_impl<6u, 4u, false>(a);
}
extern "C" __global__ GLIMMER_RKV_BOUNDS void hix2_glimmer_attn_split_rkv_4b(Hix2GlimmerAttnRkvArgs a) {
    glimmer_rkv_attn_split_impl<4u, 4u, false>(a);
}
extern "C" __global__ GLIMMER_RKV_BOUNDS void hix2_glimmer_attn_split_rkv_hi4(Hix2GlimmerAttnRkvArgs a) {
    glimmer_rkv_attn_split_impl<4u, 4u, true>(a);
}

// ---------------------------------------------------------------------------
// 3. Tiled BR=32/gqa, BC=32 pure-sdot4 HI2-KV / HI4-KV Prefill Attention
//    Grid: (ceil(m_tokens / chunk_br), n_kv, n_splits), Block: (128, 1, 1)
//    Reuses hix2_kir::rkv_gqa_prefill_d128_sdot4_impl (zero duplication).
// ---------------------------------------------------------------------------
template <uint32_t KBits, uint32_t VBits, bool IsSplit>
__device__ __forceinline__ void glimmer_rkv_attn_prefill_impl(const Hix2GlimmerAttnRkvArgs& wa) {
    const Hix2GlimmerAttnArgs& a = wa.base;
    if (a.head_dim != kGlimmerRkvHeadDim || a.n_kv == 0u || (a.n_q % a.n_kv) != 0u) return;
    const uint32_t gqa = a.n_q / a.n_kv;
    if (gqa == 0u || gqa > 16u) return;
    const uint32_t chunk_br = hix2_kir::kRkvGqaPfRows / gqa;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * chunk_br;
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = IsSplit ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t ns = IsSplit ? a.n_splits : 1u;
    if (t0 >= a.m_tokens || kv_h >= a.n_kv || (IsSplit && sp >= ns)) return;

    constexpr uint32_t kKBytes = hix2_kir::rkv_gqa_rec_bytes_d128<KBits>();
    constexpr uint32_t kVBytes = hix2_kir::rkv_gqa_rec_bytes_d128<VBits>();
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint64_t blk_bytes = pool_recs * static_cast<uint64_t>(kKBytes + kVBytes);
    const uint64_t v_blk_off = pool_recs * static_cast<uint64_t>(kKBytes);
    const uint64_t kh_rec_off = static_cast<uint64_t>(kv_h) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;
    G_CPTR(uint8_t) kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va);
    G_CPTR(uint32_t) bt = reinterpret_cast<G_CPTR(uint32_t)>(a.block_table_va);
    G_CPTR(uint16_t) q_base = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) gate_base = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) out_base = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_PTR(float) partial_base = reinterpret_cast<G_PTR(float)>(a.partial_va);

    auto load_q = [&](uint32_t tq, uint32_t g, uint32_t kg, uint32_t, uint32_t, uint32_t, float qf[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * gqa + g;
        G_CPTR(uint4) qp = reinterpret_cast<G_CPTR(uint4)>(
            q_base + (static_cast<uint64_t>(t0 + tq) * a.n_q + h) * kGlimmerRkvHeadDim + kg * 16u);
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
        const uint32_t eff_p = (a.window != 0u) ? (kp % ring) : kp;
        const uint32_t pb = bt[eff_p / a.page_size];
        const uint32_t ps = eff_p % a.page_size;
        G_CPTR(uint8_t) blk = kv_pool + static_cast<uint64_t>(pb) * blk_bytes;
        k_rec = blk + (kh_rec_off + ps) * kKBytes;
        v_rec = blk + v_blk_off + (kh_rec_off + ps) * kVBytes;
    };

    auto no_rel = [&](uint32_t, uint32_t, uint32_t) __attribute__((always_inline)) -> float { return 0.0f; };

    auto epilogue = [&](uint32_t tq, uint32_t g, uint32_t kg_e, uint32_t d_off_e, float m_r, float l_r, const float of[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * gqa + g;
        const uint32_t tok = t0 + tq;
        if constexpr (!IsSplit) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            const uint64_t out_off = (static_cast<uint64_t>(tok) * a.n_q + h) * kGlimmerRkvHeadDim + d_off_e;
            G_PTR(uint2) op = reinterpret_cast<G_PTR(uint2)>(out_base + out_off);
            if (gate_base != nullptr) {
                G_CPTR(uint4) gp = reinterpret_cast<G_CPTR(uint4)>(gate_base + out_off);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 g4 = gp[i];
                    float g0, g1, g2, g3;
                    hix2_unpack_h2_word(g4.x, g0, g1);
                    hix2_unpack_h2_word(g4.y, g2, g3);
                    const float r0 = hix2_round_f16_f(of[i * 8 + 0] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g0 * hix2_kir::kLog2e)));
                    const float r1 = hix2_round_f16_f(of[i * 8 + 1] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g1 * hix2_kir::kLog2e)));
                    const float r2 = hix2_round_f16_f(of[i * 8 + 2] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g2 * hix2_kir::kLog2e)));
                    const float r3 = hix2_round_f16_f(of[i * 8 + 3] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g3 * hix2_kir::kLog2e)));
                    op[2 * i] = make_uint2(hix2_kir::rkv_gqa_pack_h2(r0, r1), hix2_kir::rkv_gqa_pack_h2(r2, r3));
                    hix2_unpack_h2_word(g4.z, g0, g1);
                    hix2_unpack_h2_word(g4.w, g2, g3);
                    const float r4 = hix2_round_f16_f(of[i * 8 + 4] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g0 * hix2_kir::kLog2e)));
                    const float r5 = hix2_round_f16_f(of[i * 8 + 5] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g1 * hix2_kir::kLog2e)));
                    const float r6 = hix2_round_f16_f(of[i * 8 + 6] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g2 * hix2_kir::kLog2e)));
                    const float r7 = hix2_round_f16_f(of[i * 8 + 7] * inv_l) * (1.0f / (1.0f + hw_exp2_f32(-g3 * hix2_kir::kLog2e)));
                    op[2 * i + 1] = make_uint2(hix2_kir::rkv_gqa_pack_h2(r4, r5), hix2_kir::rkv_gqa_pack_h2(r6, r7));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    op[i] = make_uint2(
                        hix2_kir::rkv_gqa_pack_h2(of[i * 4 + 0] * inv_l, of[i * 4 + 1] * inv_l),
                        hix2_kir::rkv_gqa_pack_h2(of[i * 4 + 2] * inv_l, of[i * 4 + 3] * inv_l));
                }
            }
        } else {
            // Matches hix2_glimmer_attn_combine_f16 verbatim: ps[0]=m_nat, ps[1]=l_sum, ps[2+d]=acc[d].
            G_PTR(float) ps = partial_base +
                ((static_cast<uint64_t>(tok) * a.n_q + h) * ns + sp) * 130u;
            if (kg_e == 0u) {
                ps[0] = (l_r > 0.0f) ? (m_r * kGlimmerRkvLn2) : -INFINITY;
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
        t0, a.m_tokens, a.start_pos, a.window, gqa, sp, ns, kGlimmerRkvAttnScaleL2,
        load_q, resolve_kv, no_rel, epilogue);
}

#define DEFINE_GLIMMER_RKV_PREFILL_PAIR(SUFFIX, KBITS, VBITS)                                     \
    extern "C" __global__ __launch_bounds__(128, 2)                                               \
    void hix2_glimmer_attn_prefill_rkv_##SUFFIX(Hix2GlimmerAttnRkvArgs a) {                       \
        glimmer_rkv_attn_prefill_impl<KBITS, VBITS, false>(a);                                    \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(128, 2)                                               \
    void hix2_glimmer_attn_prefill_split_rkv_##SUFFIX(Hix2GlimmerAttnRkvArgs a) {                 \
        glimmer_rkv_attn_prefill_impl<KBITS, VBITS, true>(a);                                     \
    }

DEFINE_GLIMMER_RKV_PREFILL_PAIR(8b, 8u, 8u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(6b, 6u, 6u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(5b, 6u, 4u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(4b, 4u, 4u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(hi4, 4u, 4u)
#undef DEFINE_GLIMMER_RKV_PREFILL_PAIR
