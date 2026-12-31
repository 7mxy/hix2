// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 kernels for Muse-Glimmer-1.5 (30B)
// Full symbol & ABI parity with kernels/hip/glimmer/glimmer_ops.hip:
// - Centered/effective-scale FP32->FP16 RMSNorm & fused post-add+pre-next RMSNorm
// - Weightless or weighted per-head QK RMSNorm + q_scale + SWA NeoX RoPE / Global NoPE + Paged KV (FP16 / INT8_PER32)
// - G<=16 GQA Split-K Decode (incl. One-Pass SoloSpec masked) & Combine + Tiled Prefill Attention with sigmoid gate
// - SwiGLU activation, output_multiplier + final_logit_softcapping, FP16 embedding gather
// - Fused RMSNorm/PostAdd/SwiGLU + fq4 dynamic INT8 activation quantizers & DFlash-2 aux pack

#include "hix2_metal_common.h"
#include "hix2_metal_epilogue.h"
#include "hix2_metal_nax.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_rkv_gqa.h"
#include "hix2_metal_tiles.h"

#ifndef HIX2_KV_MODE_FP16
#define HIX2_KV_MODE_FP16 0u
#endif

// Exact mirror of abi/glimmer/hix2_glimmer_abi.h (which includes <stdint.h> unguarded for Metal).
struct Hix2GlimmerRmsNormArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t resid_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps;
    uint32_t pad;
};

struct Hix2GlimmerPostAddRmsNormArgs {
    uint64_t x_va;
    uint64_t w_post_va;
    uint64_t resid_va;
    uint64_t w_next_va;
    uint64_t out_next_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps_post;
    float eps_next;
};

struct Hix2GlimmerQkPrepArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t batch_bt_va;
    uint64_t batch_pos_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window_size;
    uint32_t block_size;
    uint32_t kv_mode;
    float rope_theta;
    float eps;
    float q_scale;
    uint32_t kv_ring_slots;
};

struct Hix2GlimmerAttnArgs {
    uint64_t q_va;
    uint64_t kv_pool_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint64_t block_table_va;
    uint64_t partial_va;
    uint64_t batch_bt_va;
    uint64_t batch_pos_va;
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t window;
    uint32_t m_tokens;
    uint32_t n_splits;
    uint32_t kv_mode;
    uint32_t kv_ring_slots;
};

struct Hix2GlimmerQkPrepOnePassArgs {
    Hix2GlimmerQkPrepArgs base;
    uint64_t rope_pos_va;
    uint64_t pad;
};

struct Hix2GlimmerAttnMaskedArgs {
    Hix2GlimmerAttnArgs base;
    uint64_t intra_mask_va;
    uint64_t rope_pos_va;
};

struct Hix2GlimmerQkPrepRkvArgs {
    Hix2GlimmerQkPrepArgs base;
    uint64_t side_slot_va;
    uint64_t batch_side_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
    uint64_t rope_pos_va;
};

struct Hix2GlimmerAttnRkvArgs {
    Hix2GlimmerAttnArgs base;
    uint64_t side_slot_va;
    uint64_t batch_side_va;
    uint32_t side_sink_rows;
    uint32_t side_win_cap;
    uint32_t gqa_per_kv;
    uint32_t q_ctas_per_kv;
};

struct Hix2GlimmerSwigluArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_va;
    uint64_t n;
};

struct Hix2GlimmerLogitScaleSoftcapArgs {
    uint64_t logits_va;
    uint64_t n_elems;
    float output_multiplier;
    float softcap;
};

struct Hix2GlimmerEmbedGatherArgs {
    uint64_t emb_va;
    uint64_t ids_va;
    uint64_t out_va;
    uint32_t vocab_size;
    uint32_t hidden;
    uint32_t m_tokens;
    uint32_t pad;
};

struct Hix2GlimmerRmsNormQuantArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_gsum_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps;
    uint32_t pad;
};

struct Hix2GlimmerPostAddRmsNormQuantArgs {
    uint64_t x_va;
    uint64_t w_post_va;
    uint64_t resid_va;
    uint64_t w_next_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_gsum_va;
    uint32_t m_tokens;
    uint32_t hidden;
    float eps_post;
    float eps_next;
};

struct Hix2GlimmerSwigluQuantArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t out_gsum_va;
    uint32_t m_tokens;
    uint32_t hidden;
};

struct Hix2GlimmerPackAuxArgs {
    uint64_t src_vas[8];
    uint64_t dst_va;
    uint32_t count;
    uint32_t num_aux;
    uint32_t hidden;
    uint32_t pad;
};

static_assert(sizeof(Hix2GlimmerRmsNormArgs) == 48u, "Hix2GlimmerRmsNormArgs size");
static_assert(sizeof(Hix2GlimmerPostAddRmsNormArgs) == 56u, "Hix2GlimmerPostAddRmsNormArgs size");
static_assert(sizeof(Hix2GlimmerQkPrepArgs) == 128u, "Hix2GlimmerQkPrepArgs size");
static_assert(sizeof(Hix2GlimmerQkPrepOnePassArgs) == 144u, "Hix2GlimmerQkPrepOnePassArgs size");
static_assert(sizeof(Hix2GlimmerAttnArgs) == 104u, "Hix2GlimmerAttnArgs size");
static_assert(sizeof(Hix2GlimmerAttnMaskedArgs) == 120u, "Hix2GlimmerAttnMaskedArgs size");
static_assert(sizeof(Hix2GlimmerSwigluArgs) == 32u, "Hix2GlimmerSwigluArgs size");
static_assert(sizeof(Hix2GlimmerLogitScaleSoftcapArgs) == 24u, "Hix2GlimmerLogitScaleSoftcapArgs size");
static_assert(sizeof(Hix2GlimmerEmbedGatherArgs) == 40u, "Hix2GlimmerEmbedGatherArgs size");
static_assert(sizeof(Hix2GlimmerRmsNormQuantArgs) == 56u, "Hix2GlimmerRmsNormQuantArgs size");
static_assert(sizeof(Hix2GlimmerPostAddRmsNormQuantArgs) == 72u, "Hix2GlimmerPostAddRmsNormQuantArgs size");
static_assert(sizeof(Hix2GlimmerSwigluQuantArgs) == 48u, "Hix2GlimmerSwigluQuantArgs size");
static_assert(sizeof(Hix2GlimmerPackAuxArgs) == 88u, "Hix2GlimmerPackAuxArgs size");

namespace {

static inline float glimmer_sigmoid_f32(float x) {
    return hix2_metal::kir_metal_sigmoid_f32(x);
}

static inline void glimmer_unpack_i8_u32x4(
    uint4 qv,
    float sc,
    float zp,
    thread uint32_t* out_h2 /* 8 words */) {
    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t pk = words[w];
        const int32_t q0 = static_cast<int8_t>(static_cast<uint8_t>(pk & 0xFFu));
        const int32_t q1 = static_cast<int8_t>(static_cast<uint8_t>((pk >> 8) & 0xFFu));
        const int32_t q2 = static_cast<int8_t>(static_cast<uint8_t>((pk >> 16) & 0xFFu));
        const int32_t q3 = static_cast<int8_t>(static_cast<uint8_t>(pk >> 24));
        out_h2[2u * w + 0u] = hix2_pack_h2_bits(static_cast<float>(q0) * sc + zp, static_cast<float>(q1) * sc + zp);
        out_h2[2u * w + 1u] = hix2_pack_h2_bits(static_cast<float>(q2) * sc + zp, static_cast<float>(q3) * sc + zp);
    }
}

static inline void glimmer_fetch_kv_group32_raw(
    device const uint8_t* rec,
    uint32_t grp,
    thread uint32_t& out_meta,
    thread uint4& out_qv0,
    thread uint4& out_qv1) {
    out_meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
    device const uint4* qw4 = reinterpret_cast<device const uint4*>(rec + grp * 32u);
    out_qv0 = qw4[0];
    out_qv1 = qw4[1];
}

static inline void glimmer_dequant_kv_group32_from_raw(
    uint32_t meta,
    uint4 qv0,
    uint4 qv1,
    thread uint32_t* out_h2 /* 16 words */) {
    float sc = 0.0f, zp = 0.0f;
    hix2_unpack_h2_word(meta, sc, zp);
    glimmer_unpack_i8_u32x4(qv0, sc, zp, out_h2);
    glimmer_unpack_i8_u32x4(qv1, sc, zp, out_h2 + 8);
}

static inline void glimmer_kv_quant_group32_write(
    float val,
    uint32_t grp,
    uint32_t lane,
    uint32_t meta_byte_off,
    device uint8_t* rec) {
    const float lo = simd_min(val);
    const float hi = simd_max(val);

    const float zero = 0.5f * (lo + hi);
    const float scale = fmax((hi - lo) * (1.0f / 254.0f), 1.0e-6f);
    const uint32_t meta_word = hix2_pack_h2_bits(scale, zero);
    float s_q = 0.0f, z_q = 0.0f;
    hix2_unpack_h2_word(meta_word, s_q, z_q);
    int32_t qi = static_cast<int32_t>(rint((val - z_q) / s_q));
    qi = clamp(qi, -127, 127);
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));

    const uint32_t base_l = (lane & 7u) * 4u;
    const uint32_t packed4 =
        simd_shuffle(qb, static_cast<ushort>(base_l + 0u)) |
        (simd_shuffle(qb, static_cast<ushort>(base_l + 1u)) << 8) |
        (simd_shuffle(qb, static_cast<ushort>(base_l + 2u)) << 16) |
        (simd_shuffle(qb, static_cast<ushort>(base_l + 3u)) << 24);

    if (lane < 8u) {
        reinterpret_cast<device uint32_t*>(rec + grp * 32u)[lane] = packed4;
    }
    if (lane == 0u) {
        *reinterpret_cast<device uint32_t*>(rec + meta_byte_off + grp * 4u) = meta_word;
    }
}

static inline void glimmer_apply_neox_rope_128(
    uint32_t tid, /* 0..63 */
    uint32_t pos,
    float theta,
    thread float& r0,
    thread float& r1) {
    if (theta <= 0.0f) return;
    const float freq = pow(theta, -2.0f * static_cast<float>(tid) / 128.0f);
    const float ang = static_cast<float>(pos) * freq;
    float c_a = 1.0f;
    const float s_a = sincos(ang, c_a);
    const float nr0 = r0 * c_a - r1 * s_a;
    const float nr1 = r1 * c_a + r0 * s_a;
    r0 = nr0;
    r1 = nr1;
}

static inline uint32_t glimmer_pack_v_pair_lo(uint32_t ev, uint32_t od) {
    return (ev & 0xFFFFu) | ((od & 0xFFFFu) << 16);
}

static inline uint32_t glimmer_pack_v_pair_hi(uint32_t ev, uint32_t od) {
    return (ev >> 16) | (od & 0xFFFF0000u);
}

static inline void glimmer_fq4_unpack_8_f16(uint4 xv, thread float (&out_v)[8]) {
    const uint32_t w[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        hix2_unpack_h2_word(w[i], out_v[i * 2], out_v[i * 2 + 1]);
    }
}

static inline uint32_t glimmer_fq4_pack4_i8(float v0, float v1, float v2, float v3, float inv_sc) {
    const int32_t q0 = clamp(static_cast<int32_t>(rint(v0 * inv_sc)), -127, 127);
    const int32_t q1 = clamp(static_cast<int32_t>(rint(v1 * inv_sc)), -127, 127);
    const int32_t q2 = clamp(static_cast<int32_t>(rint(v2 * inv_sc)), -127, 127);
    const int32_t q3 = clamp(static_cast<int32_t>(rint(v3 * inv_sc)), -127, 127);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

static inline void glimmer_fq4_emit_group256_simd32(
    thread const float (&v)[8],
    float inv_sc,
    uint32_t g,
    uint32_t lane,
    device uint8_t* out_i8,
    device float* out_gsum) {
    const float lsum = (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
    const float gsum = hix2_metal::kir_metal_wave_sum_f32(lsum);
    if (lane == 0u) {
        out_gsum[g] = gsum;
    }
    const uint32_t w0 = glimmer_fq4_pack4_i8(v[0], v[1], v[2], v[3], inv_sc);
    const uint32_t w1 = glimmer_fq4_pack4_i8(v[4], v[5], v[6], v[7], inv_sc);
    reinterpret_cast<device uint2*>(out_i8 + static_cast<uint64_t>(g) * 256u)[lane] = uint2(w0, w1);
}

static inline void glimmer_load_w8(device const float4* w4, uint32_t u4_idx, thread float (&wv)[8]) {
    if (w4 != nullptr) {
        const float4 wa = w4[u4_idx * 2u + 0u];
        const float4 wb = w4[u4_idx * 2u + 1u];
        wv[0] = wa.x; wv[1] = wa.y; wv[2] = wa.z; wv[3] = wa.w;
        wv[4] = wb.x; wv[5] = wb.y; wv[6] = wb.z; wv[7] = wb.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = 1.0f;
    }
}

struct GlimmerAttnSplitSmem {
    uint16_t Qs[16u * 136u];
    uint16_t Ks[32u * 136u];
    uint32_t Vs_p2[16u * 132u];
};
static_assert(sizeof(GlimmerAttnSplitSmem) == 21504u, "GlimmerAttnSplitSmem size");
static_assert(sizeof(GlimmerAttnSplitSmem) <= hix2_metal::kMaxThreadgroupBytes, "GlimmerAttnSplitSmem TG budget");

constant constexpr uint32_t kGTKeys = 32u;
constant constexpr uint32_t kGTHd = 128u;
constant constexpr uint32_t kGQKStride = kGTHd + 8u;
constant constexpr uint32_t kGVtStride = kGTKeys + 2u;
constant constexpr uint32_t kGPStride = kGTKeys + 2u;

struct GlimmerAttnTiledSmem {
    uint16_t Qs[64u * kGQKStride];
    union {
        uint16_t Ks[kGTKeys * kGQKStride];
        uint16_t Vt[kGTHd * kGVtStride];
    } kv;
    uint16_t Ps[64u * kGPStride];
};
static_assert(sizeof(GlimmerAttnTiledSmem) == 30464u, "GlimmerAttnTiledSmem size");
static_assert(sizeof(GlimmerAttnTiledSmem) <= hix2_metal::kMaxThreadgroupBytes, "GlimmerAttnTiledSmem TG budget");

} // namespace

// ---------------------------------------------------------------------------
// 1. RMSNorm: out[t,:] = (resid ? resid[t,:] : 0) + rmsnorm(x[t,:], eps) * w
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_rmsnorm_f16(
    constant Hix2GlimmerRmsNormArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u) return;

    const uint32_t tid = t_id.x;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device const float* w = reinterpret_cast<device const float*>(a.w_va);
    device const uint16_t* resid = reinterpret_cast<device const uint16_t*>(a.resid_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va) + off;
    threadgroup float s_red[8];

    float sq = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq = fma(v, v, sq);
    }
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(a.hidden) + a.eps);

    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wv = (w != nullptr) ? w[h] : 1.0f;
        float y = (hix2_h_bits2f(x[h]) * inv) * wv;
        if (resid != nullptr) {
            y += hix2_h_bits2f(resid[off + h]);
        }
        out[h] = hix2_f2h_bits(y);
    }
}

// ---------------------------------------------------------------------------
// 2. Fused sandwich boundary (non-GLP layers):
//    resid_new = resid + rmsnorm(x, eps_post) * w_post
//    out_next  = rmsnorm(f16(resid_new), eps_next) * w_next
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_post_add_rmsnorm_f16(
    constant Hix2GlimmerPostAddRmsNormArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u) return;

    const uint32_t tid = t_id.x;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va) + off;
    device const float* wp = reinterpret_cast<device const float*>(a.w_post_va);
    device uint16_t* resid = reinterpret_cast<device uint16_t*>(a.resid_va) + off;
    device const float* wn = reinterpret_cast<device const float*>(a.w_next_va);
    device uint16_t* out_next = reinterpret_cast<device uint16_t*>(a.out_next_va) + off;
    threadgroup float s_red[8];

    float sq1 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq1 = fma(v, v, sq1);
    }
    const float inv1 = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq1, tid, s_red) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wp_v = (wp != nullptr) ? wp[h] : 1.0f;
        const float y = hix2_h_bits2f(x[h]) * inv1 * wp_v + hix2_h_bits2f(resid[h]);
        const uint16_t yb = hix2_f2h_bits(y);
        resid[h] = yb;
        const float yf = hix2_h_bits2f(yb);
        sq2 = fma(yf, yf, sq2);
    }
    const float inv2 = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq2, tid, s_red) / static_cast<float>(a.hidden) + a.eps_next);

    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wn_v = (wn != nullptr) ? wn[h] : 1.0f;
        const float n = hix2_h_bits2f(resid[h]) * inv2 * wn_v;
        out_next[h] = hix2_f2h_bits(n);
    }
}

// ---------------------------------------------------------------------------
// 3. QK-Norm + q_scale + optional NeoX RoPE + Paged KV commit (FP16 / INT8_PER32)
//    Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (64, 1, 1)
// ---------------------------------------------------------------------------
template <bool SeparateRopePos>
static inline void glimmer_qk_prep_run(
    constant Hix2GlimmerQkPrepArgs& a,
    uint64_t rope_pos_va,
    uint3 tg_id,
    uint32_t tid,
    threadgroup float* s_red) {
    const uint32_t t = tg_id.x;
    const uint32_t by = tg_id.y;
    if (t >= a.m_tokens || by >= (a.num_q_heads + a.num_kv_heads) || a.head_dim != 128u) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint32_t pos = SeparateRopePos
        ? (a.pos_start + t)
        : ((a.batch_pos_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t]
            : (a.pos_start + t));
    const uint32_t rope_pos = (SeparateRopePos && rope_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(rope_pos_va)[t]
        : pos;

    if (by < a.num_q_heads) {
        const uint32_t h = by;
        const uint64_t q_off = (static_cast<uint64_t>(t) * a.num_q_heads + h) * 128u;
        device const uint16_t* q_in = reinterpret_cast<device const uint16_t*>(a.q_va) + q_off;
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(a.q_out_va) + q_off;
        device const float* q_nw = reinterpret_cast<device const float*>(a.q_norm_w_va);

        const float x0 = hix2_h_bits2f(q_in[idx0]);
        const float x1 = hix2_h_bits2f(q_in[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
        const float w0 = (q_nw != nullptr) ? q_nw[idx0] : 1.0f;
        const float w1 = (q_nw != nullptr) ? q_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0 * a.q_scale;
        float r1 = (x1 * inv_rms) * w1 * a.q_scale;
        glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        const uint32_t kh = by - a.num_q_heads;
        const uint64_t kv_off = (static_cast<uint64_t>(t) * a.num_kv_heads + kh) * 128u;
        device const uint16_t* k_in = reinterpret_cast<device const uint16_t*>(a.k_va) + kv_off;
        device const uint16_t* v_in = reinterpret_cast<device const uint16_t*>(a.v_va) + kv_off;
        device const float* k_nw = reinterpret_cast<device const float*>(a.k_norm_w_va);
        device const uint32_t* bt = (a.batch_bt_va != 0ull)
            ? reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t])
            : reinterpret_cast<device const uint32_t*>(a.block_table_va);

        const float x0 = hix2_h_bits2f(k_in[idx0]);
        const float x1 = hix2_h_bits2f(k_in[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
        const float w0 = (k_nw != nullptr) ? k_nw[idx0] : 1.0f;
        const float w1 = (k_nw != nullptr) ? k_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0;
        float r1 = (x1 * inv_rms) * w1;
        glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);

        const uint32_t eff_pos = (a.window_size != 0u)
            ? (pos % ((a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window_size))
            : pos;
        const uint32_t blk = bt[eff_pos / a.block_size];
        const uint32_t slot = eff_pos % a.block_size;
        const uint64_t pool_recs = static_cast<uint64_t>(a.num_kv_heads) * a.block_size;
        const uint64_t intra_rec = static_cast<uint64_t>(kh) * a.block_size + slot;

        if (a.kv_mode == HIX2_KV_MODE_FP16) {
            const uint64_t pool_stride = pool_recs * 128u;
            const uint64_t dst_off = static_cast<uint64_t>(blk) * 2u * pool_stride + intra_rec * 128u;
            device uint16_t* k_dst = reinterpret_cast<device uint16_t*>(a.kv_pool_va) + dst_off;
            device uint16_t* v_dst = k_dst + pool_stride;
            k_dst[idx0] = hix2_f2h_bits(r0);
            k_dst[idx1] = hix2_f2h_bits(r1);
            v_dst[idx0] = v_in[idx0];
            v_dst[idx1] = v_in[idx1];
        } else {
            constexpr uint64_t kRecBytes = 144ull;
            const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + intra_rec;
            device uint8_t* k_rec = reinterpret_cast<device uint8_t*>(a.kv_pool_va) + k_rec_idx * kRecBytes;
            device uint8_t* v_rec = k_rec + pool_recs * kRecBytes;
            glimmer_kv_quant_group32_write(r0, wave, lane, 128u, k_rec);
            glimmer_kv_quant_group32_write(r1, wave + 2u, lane, 128u, k_rec);
            const float v0 = hix2_h_bits2f(v_in[idx0]);
            const float v1 = hix2_h_bits2f(v_in[idx1]);
            glimmer_kv_quant_group32_write(v0, wave, lane, 128u, v_rec);
            glimmer_kv_quant_group32_write(v1, wave + 2u, lane, 128u, v_rec);
        }
    }
}

kernel void hix2_glimmer_qk_prep_f16(
    constant Hix2GlimmerQkPrepArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[2];
    glimmer_qk_prep_run<false>(a, 0ull, tg_id, t_id.x, s_red);
}

kernel void hix2_glimmer_qk_prep_onepass_f16(
    constant Hix2GlimmerQkPrepOnePassArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[2];
    glimmer_qk_prep_run<true>(a.base, a.rope_pos_va, tg_id, t_id.x, s_red);
}

// ---------------------------------------------------------------------------
// 4. Split-K GQA Decode Attention (supports G <= 16, head_dim = 128, FP16 & INT8_PER32)
//    Grid: (n_splits, n_kv, m_tokens), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template <bool KvInt8, bool HasIntraMask>
static inline void glimmer_attn_split_run(
    constant Hix2GlimmerAttnArgs& a,
    uint64_t intra_mask_va,
    uint64_t rope_pos_va,
    uint3 tg_id,
    uint32_t tid,
    threadgroup GlimmerAttnSplitSmem& sm) {
    const uint32_t split = tg_id.x;
    const uint32_t kvh = tg_id.y;
    const uint32_t t = tg_id.z;
    if (t >= a.m_tokens || kvh >= a.n_kv || split >= a.n_splits || a.head_dim != 128u) return;
    if (HasIntraMask && a.m_tokens > 64u) return;

    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || G > 16u) return;
    const uint32_t n_passes = (G + 7u) / 8u;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t]
        : (a.start_pos + t);
    const uint32_t q_pos = (HasIntraMask && rope_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(rope_pos_va)[t]
        : pos;
    device const int32_t* bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<device const int32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t])
        : reinterpret_cast<device const int32_t*>(a.block_table_va);

    const uint32_t lo = (a.window != 0u && q_pos + 1u > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint32_t end_pos = HasIntraMask ? (a.start_pos + a.m_tokens) : (pos + 1u);
    const uint32_t len = (end_pos > lo) ? (end_pos - lo) : 0u;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(end_pos, c0 + chunk);
    const uint64_t row_mask = (HasIntraMask && intra_mask_va != 0ull)
        ? reinterpret_cast<device const uint64_t*>(intra_mask_va)[t]
        : 0ull;
    const float scale_l2 = rsqrt(128.0f) * HIX2_LOG2E;

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device float* partial = reinterpret_cast<device float*>(a.partial_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;

    for (uint32_t i = tid; i < G * 16u; i += 256u) {
        const uint32_t row = i >> 4;
        const uint32_t ch = i & 15u;
        *reinterpret_cast<threadgroup uint4*>(&sm.Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<device const uint4*>(q + (static_cast<uint64_t>(t) * a.n_q + kvh * G + row) * 128u + ch * 8u);
    }

    float acc[2][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}
    };
    float m_run[2] = { -INFINITY, -INFINITY };
    float l_run[2] = { 0.0f, 0.0f };

    if constexpr (KvInt8) {
        constexpr uint64_t kRecBytes = 144ull;
        const bool is_v = (tid >= 128u);
        const uint32_t id128 = tid & 127u;
        const uint32_t key = id128 >> 2;
        const uint32_t grp = id128 & 3u;
        const bool even_key = ((key & 1u) == 0u);

        uint32_t cur_meta = 0u;
        uint4 cur_qv0 = uint4(0u), cur_qv1 = uint4(0u);
        if (c0 < c1) {
            const uint32_t kp = c0 + key;
            if (kp < c1) {
                const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kvh) * a.page_size + sl;
                device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) +
                    (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                glimmer_fetch_kv_group32_raw(rec, grp, cur_meta, cur_qv0, cur_qv1);
            }
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
            uint32_t words[16];
            glimmer_dequant_kv_group32_from_raw(cur_meta, cur_qv0, cur_qv1, words);

            uint32_t nxt_meta = 0u;
            uint4 nxt_qv0 = uint4(0u), nxt_qv1 = uint4(0u);
            if (tile0 + 32u < c1) {
                const uint32_t kp = tile0 + 32u + key;
                if (kp < c1) {
                    const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kvh) * a.page_size + sl;
                    device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) +
                        (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                    glimmer_fetch_kv_group32_raw(rec, grp, nxt_meta, nxt_qv0, nxt_qv1);
                }
            }

            if (tile0 > c0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_v) {
                threadgroup uint32_t* k_dst = reinterpret_cast<threadgroup uint32_t*>(&sm.Ks[key * 136u + grp * 32u]);
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    k_dst[w] = words[w];
                }
            } else {
                const uint32_t k_pair = key >> 1;
                const uint32_t d_base = grp * 32u + (even_key ? 0u : 16u);
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t send = even_key ? words[8u + w] : words[w];
                    const uint32_t recv = simd_shuffle_xor(send, ushort(4u));
                    const uint32_t ev = even_key ? words[w] : recv;
                    const uint32_t od = even_key ? recv : words[8u + w];
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 0u] = glimmer_pack_v_pair_lo(ev, od);
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 1u] = glimmer_pack_v_pair_hi(ev, od);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t kp = tile0 + lane;
            const bool valid = HasIntraMask
                ? ((kp < c1) && ((kp < a.start_pos) || (((row_mask >> (kp - a.start_pos)) & 1ull) != 0ull)))
                : (kp < c1);
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p >= n_passes) break;
                const uint32_t qh_loc = p * 8u + wave;
                if (qh_loc >= G) continue;
                float s = 0.0f;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&sm.Qs[qh_loc * 136u + c * 8u]);
                    const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&sm.Ks[lane * 136u + c * 8u]);
                    s = hix2_dot_u4_f16(qv, kv, s);
                }
                s = valid ? (s * scale_l2) : -INFINITY;
                const float m_new = fmax(m_run[p], hix2_metal::kir_metal_wave_max_f32(s));
                const bool live = (m_new != -INFINITY);
                const float corr = live ? exp2(m_run[p] - m_new) : 1.0f;
                const float pw = (valid && live) ? exp2(s - m_new) : 0.0f;
                const uint32_t ph = static_cast<uint32_t>(hix2_f2h_bits(pw));
                l_run[p] = l_run[p] * corr + hix2_metal::kir_metal_wave_sum_f32(hix2_h_bits2f(static_cast<uint16_t>(ph)));
                m_run[p] = m_new;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
                const uint32_t ph_peer = simd_shuffle_xor(ph, ushort(1u));
                const uint32_t p_pk = ((lane & 1u) == 0u) ? (ph | (ph_peer << 16)) : 0u;
                for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
                    const uint32_t pp = simd_shuffle(p_pk, static_cast<ushort>(k2 * 2u));
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        acc[p][j] = hix2_dot2_u32(pp, sm.Vs_p2[k2 * 132u + lane + 32u * j], acc[p][j]);
                    }
                }
            }
            cur_meta = nxt_meta;
            cur_qv0 = nxt_qv0;
            cur_qv1 = nxt_qv1;
        }
    } else {
        const uint64_t pool_stride = pool_recs * 128u;
        device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
        const uint32_t pair = tid >> 4;
        const uint32_t ch = tid & 15u;

        uint4 cur_k[2] = {uint4(0u), uint4(0u)};
        uint4 cur_v[2] = {uint4(0u), uint4(0u)};
        if (c0 < c1) {
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t key = pair + 16u * u;
                const uint32_t kp = c0 + key;
                if (kp < c1) {
                    const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * 128u + ch * 8u;
                    cur_k[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off);
                    cur_v[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off + pool_stride);
                }
            }
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
            uint4 nxt_k[2] = {uint4(0u), uint4(0u)};
            uint4 nxt_v[2] = {uint4(0u), uint4(0u)};
            if (tile0 + 32u < c1) {
                #pragma unroll
                for (uint32_t u = 0u; u < 2u; ++u) {
                    const uint32_t key = pair + 16u * u;
                    const uint32_t kp = tile0 + 32u + key;
                    if (kp < c1) {
                        const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                        const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                        const uint32_t sl = eff % a.page_size;
                        const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                            (static_cast<uint64_t>(kvh) * a.page_size + sl) * 128u + ch * 8u;
                        nxt_k[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off);
                        nxt_v[u] = *reinterpret_cast<device const uint4*>(kv_pool + k_off + pool_stride);
                    }
                }
            }

            if (tile0 > c0) threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t key = pair + 16u * u;
                *reinterpret_cast<threadgroup uint4*>(&sm.Ks[key * 136u + ch * 8u]) = cur_k[u];
                const bool ev_k = ((key & 1u) == 0u);
                const uint32_t k_pair = key >> 1;
                const uint32_t d_base = ch * 8u + (ev_k ? 0u : 4u);
                const uint32_t vw[4] = {cur_v[u].x, cur_v[u].y, cur_v[u].z, cur_v[u].w};
                #pragma unroll
                for (uint32_t w = 0u; w < 2u; ++w) {
                    const uint32_t my_w = ev_k ? vw[2u + w] : vw[w];
                    const uint32_t recv = simd_shuffle_xor(my_w, ushort(16u));
                    const uint32_t ev = ev_k ? vw[w] : recv;
                    const uint32_t od = ev_k ? recv : vw[2u + w];
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 0u] = glimmer_pack_v_pair_lo(ev, od);
                    sm.Vs_p2[k_pair * 132u + d_base + 2u * w + 1u] = glimmer_pack_v_pair_hi(ev, od);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint32_t kp = tile0 + lane;
            const bool valid = HasIntraMask
                ? ((kp < c1) && ((kp < a.start_pos) || (((row_mask >> (kp - a.start_pos)) & 1ull) != 0ull)))
                : (kp < c1);
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                if (p >= n_passes) break;
                const uint32_t qh_loc = p * 8u + wave;
                if (qh_loc >= G) continue;
                float s = 0.0f;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&sm.Qs[qh_loc * 136u + c * 8u]);
                    const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&sm.Ks[lane * 136u + c * 8u]);
                    s = hix2_dot_u4_f16(qv, kv, s);
                }
                s = valid ? (s * scale_l2) : -INFINITY;
                const float m_new = fmax(m_run[p], hix2_metal::kir_metal_wave_max_f32(s));
                const bool live = (m_new != -INFINITY);
                const float corr = live ? exp2(m_run[p] - m_new) : 1.0f;
                const float pw = (valid && live) ? exp2(s - m_new) : 0.0f;
                const uint32_t ph = static_cast<uint32_t>(hix2_f2h_bits(pw));
                l_run[p] = l_run[p] * corr + hix2_metal::kir_metal_wave_sum_f32(hix2_h_bits2f(static_cast<uint16_t>(ph)));
                m_run[p] = m_new;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
                const uint32_t ph_peer = simd_shuffle_xor(ph, ushort(1u));
                const uint32_t p_pk = ((lane & 1u) == 0u) ? (ph | (ph_peer << 16)) : 0u;
                for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
                    const uint32_t pp = simd_shuffle(p_pk, static_cast<ushort>(k2 * 2u));
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        acc[p][j] = hix2_dot2_u32(pp, sm.Vs_p2[k2 * 132u + lane + 32u * j], acc[p][j]);
                    }
                }
            }
            cur_k[0] = nxt_k[0]; cur_k[1] = nxt_k[1];
            cur_v[0] = nxt_v[0]; cur_v[1] = nxt_v[1];
        }
    }

    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        if (p >= n_passes) break;
        const uint32_t qh_loc = p * 8u + wave;
        if (qh_loc >= G) continue;
        const uint32_t h = kvh * G + qh_loc;
        if (a.n_splits == 1u && a.partial_va == 0ull) {
            const uint64_t out_off = (static_cast<uint64_t>(t) * a.n_q + h) * 128u;
            device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + out_off;
            device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(a.gate_va);
            const float inv_l = (l_run[p] > 0.0f) ? (1.0f / l_run[p]) : 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t d = lane + 32u * j;
                float val = hix2_round_f16_f(acc[p][j] * inv_l);
                if (gp != nullptr) {
                    const float gl = hix2_h_bits2f(gp[out_off + d]);
                    val *= glimmer_sigmoid_f32(gl);
                }
                op[d] = hix2_f2h_bits(val);
            }
        } else {
            device float* po = partial + ((static_cast<uint64_t>(t) * a.n_q + h) * a.n_splits + split) * 130u;
            if (lane == 0u) {
                po[0] = (m_run[p] == -INFINITY) ? -INFINITY : (m_run[p] * 0.6931471805599453f);
                po[1] = l_run[p];
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                po[2u + lane + 32u * j] = acc[p][j];
            }
        }
    }
}

kernel void hix2_glimmer_attn_split_f16(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<false, false>(a, 0ull, 0ull, tg_id, t_id.x, sm);
}

kernel void hix2_glimmer_attn_split_i8(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<true, false>(a, 0ull, 0ull, tg_id, t_id.x, sm);
}

kernel void hix2_glimmer_attn_split_masked_f16(
    constant Hix2GlimmerAttnMaskedArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<false, true>(a.base, a.intra_mask_va, a.rope_pos_va, tg_id, t_id.x, sm);
}

kernel void hix2_glimmer_attn_split_masked_i8(
    constant Hix2GlimmerAttnMaskedArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    threadgroup GlimmerAttnSplitSmem sm;
    glimmer_attn_split_run<true, true>(a.base, a.intra_mask_va, a.rope_pos_va, tg_id, t_id.x, sm);
}

// ---------------------------------------------------------------------------
// 5. Split-K Attention Combine + Elementwise Sigmoid Gate
//    Grid: (m_tokens, n_q, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_attn_combine_f16(
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t h = tg_id.y;
    if (t >= a.m_tokens || h >= a.n_q || a.head_dim != 128u) return;

    const uint32_t lane = t_id.x;
    const uint32_t ns = a.n_splits;
    device const float* ps = reinterpret_cast<device const float*>(a.partial_va) +
                             (static_cast<uint64_t>(t) * a.n_q + h) * ns * 130u;

    float mx = -INFINITY;
    for (uint32_t s = 0u; s < ns; ++s) {
        mx = fmax(mx, ps[s * 130u]);
    }
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = ps[s * 130u];
        if (ms == -INFINITY) continue;
        const float w = exp2((ms - mx) * HIX2_LOG2E);
        l += w * ps[s * 130u + 1u];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            acc[j] += w * ps[s * 130u + 2u + lane + 32u * j];
        }
    }

    const uint64_t out_off = (static_cast<uint64_t>(t) * a.n_q + h) * 128u;
    device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + out_off;
    device const uint16_t* gp = reinterpret_cast<device const uint16_t*>(a.gate_va);
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t d = lane + 32u * j;
        float val = hix2_round_f16_f(acc[j] * inv_l);
        if (gp != nullptr) {
            const float gl = hix2_h_bits2f(gp[out_off + d]);
            val *= glimmer_sigmoid_f32(gl);
        }
        op[d] = hix2_f2h_bits(val);
    }
}

// ---------------------------------------------------------------------------
// 6. Tiled Prefill & Split-K Verify Attention (SIMD32 DOT2, <= 30 KiB TG mem)
//    Aliases Ks and Vt inside GlimmerAttnTiledSmem union to stay strictly under 32 KiB.
//    Grid: (ceil(M / (64 / G)), n_kv, SplitK ? n_splits : 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template <bool KvInt8, bool SplitK>
static inline void glimmer_attn_tiled_sub64(
    constant Hix2GlimmerAttnArgs& a,
    uint32_t t0,
    uint32_t kvh,
    uint32_t split,
    uint32_t tid,
    threadgroup GlimmerAttnTiledSmem& sm) {
    constexpr uint32_t kTileRows = 64u;
    if (a.head_dim != kGTHd || a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (kTileRows % G) != 0u) return;

    const uint32_t BQ = kTileRows / G;
    const uint32_t M = a.m_tokens;
    if (t0 >= M || kvh >= a.n_kv) return;

    const uint32_t ns = (SplitK && a.n_splits > 1u) ? a.n_splits : 1u;
    if (SplitK && split >= ns) return;

    const uint32_t start_pos = a.start_pos;
    const uint32_t window = a.window;
    const float scale = rsqrt(static_cast<float>(kGTHd));

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* gate = reinterpret_cast<device const uint16_t*>(a.gate_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    device const int32_t* bt = reinterpret_cast<device const int32_t*>(a.block_table_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : window;

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = ((t0 + BQ < M) ? (t0 + BQ) : M) - 1u;
    const uint32_t kv_hi = start_pos + last_tok;
    const uint32_t kv_lo = (window != 0u && first_pos + 1u > window) ? (first_pos + 1u - window) : 0u;

    uint32_t c0 = kv_lo;
    uint32_t c1 = kv_hi + 1u;
    if constexpr (SplitK) {
        const uint32_t len = (kv_hi >= kv_lo) ? (kv_hi - kv_lo + 1u) : 0u;
        uint32_t chunk = (len + ns - 1u) / ns;
        chunk = (chunk + kGTKeys - 1u) & ~(kGTKeys - 1u);
        c0 = kv_lo + split * chunk;
        c1 = min(kv_hi + 1u, c0 + chunk);
    }

    for (uint32_t c = tid; c < kTileRows * 16u; c += 256u) {
        const uint32_t row = c >> 4;
        const uint32_t ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        uint4 v = uint4(0u);
        if (tk < M) {
            v = *reinterpret_cast<device const uint4*>(q + (static_cast<uint64_t>(tk) * a.n_q + hd) * kGTHd + ch * 8u);
        }
        *reinterpret_cast<threadgroup uint4*>(&sm.Qs[row * kGQKStride + ch * 8u]) = v;
    }

    const uint32_t r = tid >> 2;
    const uint32_t g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = (tok < M) && (r < kTileRows);
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kGTKeys) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Stage 1: load K into sm.kv.Ks
        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            const uint32_t key = tid >> 3;
            const uint32_t oct = tid & 7u;
            const uint32_t grp = oct >> 1;
            const uint32_t kp = tile0 + key;
            uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (kp < c1) {
                const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                    static_cast<uint64_t>(kvh) * a.page_size + sl;
                device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) + k_rec_idx * kRecBytes;
                const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
                const uint4 qv = *reinterpret_cast<device const uint4*>(rec + oct * 16u);
                float sc = 0.0f, zp = 0.0f;
                hix2_unpack_h2_word(meta, sc, zp);
                glimmer_unpack_i8_u32x4(qv, sc, zp, words);
            }
            threadgroup uint32_t* k_dst = reinterpret_cast<threadgroup uint32_t*>(&sm.kv.Ks[key * kGQKStride + oct * 16u]);
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                k_dst[w] = words[w];
            }
        } else {
            const uint64_t pool_stride = pool_recs * kGTHd;
            device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
            for (uint32_t c = tid; c < kGTKeys * 16u; c += 256u) {
                const uint32_t key = c >> 4;
                const uint32_t ch = c & 15u;
                const uint32_t kp = tile0 + key;
                uint4 kv = uint4(0u);
                if (kp < c1) {
                    const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * kGTHd + ch * 8u;
                    kv = *reinterpret_cast<device const uint4*>(kv_pool + k_off);
                }
                *reinterpret_cast<threadgroup uint4*>(&sm.kv.Ks[key * kGQKStride + ch * 8u]) = kv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: Q * K^T + online softmax into sm.Ps
        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&sm.Qs[r * kGQKStride + c * 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&sm.kv.Ks[(g + 4u * j) * kGQKStride + c * 8u]);
                s[j] = hix2_dot_u4_f16(qv, kv, s[j]);
            }
        }
        float mx = -INFINITY;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool valid = row_ok && (kp < c1) && (kp <= pos) && (kp >= row_lo);
            s[j] = valid ? (s[j] * scale) : -INFINITY;
            mx = fmax(mx, s[j]);
        }
        mx = fmax(mx, hix2_metal::kir_metal_shfl_xor_f32<1>(mx));
        mx = fmax(mx, hix2_metal::kir_metal_shfl_xor_f32<2>(mx));
        const float m_new = fmax(m_run, mx);
        const bool live = (m_new != -INFINITY);
        const float corr = live ? exp2((m_run - m_new) * HIX2_LOG2E) : 1.0f;
        float lsum = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits(live ? exp2((s[j] - m_new) * HIX2_LOG2E) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            sm.Ps[r * kGPStride + g + 4u * j] = ph;
        }
        lsum += hix2_metal::kir_metal_shfl_xor_f32<1>(lsum);
        lsum += hix2_metal::kir_metal_shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: overwrite union with V^T
        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            const uint32_t key = tid >> 3;
            const uint32_t oct = tid & 7u;
            const uint32_t grp = oct >> 1;
            const uint32_t kp = tile0 + key;
            uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (kp < c1) {
                const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t v_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + pool_recs +
                    static_cast<uint64_t>(kvh) * a.page_size + sl;
                device const uint8_t* rec = reinterpret_cast<device const uint8_t*>(a.kv_pool_va) + v_rec_idx * kRecBytes;
                const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
                const uint4 qv = *reinterpret_cast<device const uint4*>(rec + oct * 16u);
                float sc = 0.0f, zp = 0.0f;
                hix2_unpack_h2_word(meta, sc, zp);
                glimmer_unpack_i8_u32x4(qv, sc, zp, words);
            }
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                sm.kv.Vt[(oct * 16u + 2u * w) * kGVtStride + key] = static_cast<uint16_t>(words[w] & 0xFFFFu);
                sm.kv.Vt[(oct * 16u + 2u * w + 1u) * kGVtStride + key] = static_cast<uint16_t>(words[w] >> 16);
            }
        } else {
            const uint64_t pool_stride = pool_recs * kGTHd;
            device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
            for (uint32_t c = tid; c < kGTKeys * 16u; c += 256u) {
                const uint32_t key = c >> 4;
                const uint32_t ch = c & 15u;
                const uint32_t kp = tile0 + key;
                uint4 vv = uint4(0u);
                if (kp < c1) {
                    const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t v_off = static_cast<uint64_t>(blk) * 2u * pool_stride + pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * kGTHd + ch * 8u;
                    vv = *reinterpret_cast<device const uint4*>(kv_pool + v_off);
                }
                const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t w = vw[i];
                    sm.kv.Vt[(ch * 8u + 2u * i) * kGVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                    sm.kv.Vt[(ch * 8u + 2u * i + 1u) * kGVtStride + key] = static_cast<uint16_t>(w >> 16);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 4: O += P * V
        for (uint32_t i = 0u; i < kGTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<threadgroup const uint32_t*>(&sm.Ps[r * kGPStride + 2u * i]);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<threadgroup const uint32_t*>(&sm.kv.Vt[(g + 4u * j) * kGVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    if constexpr (SplitK) {
        device float* partial = reinterpret_cast<device float*>(a.partial_va);
        device float* po = partial + ((static_cast<uint64_t>(tok) * a.n_q + head) * ns + split) * 130u;
        if (g == 0u) {
            po[0] = m_run;
            po[1] = l_run;
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            po[2u + g + 4u * j] = acc[j];
        }
    } else {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const uint64_t out_off = (static_cast<uint64_t>(tok) * a.n_q + head) * kGTHd;
        device uint16_t* op = out + out_off;
        device const uint16_t* gp = (gate != nullptr) ? (gate + out_off) : nullptr;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t d = g + 4u * j;
            float val = hix2_round_f16_f(acc[j] * inv_l);
            if (gp != nullptr) {
                val *= glimmer_sigmoid_f32(hix2_h_bits2f(gp[d]));
            }
            op[d] = hix2_f2h_bits(val);
        }
    }
}

#if HIX2_METAL_HAS_NAX
template <bool KvInt8, bool SplitK, uint32_t SG>
static inline void glimmer_attn_tiled_nax_sub32(
    constant Hix2GlimmerAttnArgs& a,
    uint32_t t0,
    uint32_t kvh,
    uint32_t split,
    uint32_t tid,
    threadgroup hix2_metal::NaxFa32x32D128Smem& sm) {
    if (a.head_dim != kGTHd || a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (32u % G) != 0u) return;
    constexpr uint32_t THREADS = SG * 32u;
    constexpr uint32_t ROWS_PER_WAVE = 32u / SG;
    constexpr uint32_t PV_CAP = (32u * 128u) / THREADS;

    const uint32_t BQ = 32u / G;
    const uint32_t M = a.m_tokens;
    if (t0 >= M || kvh >= a.n_kv) return;
    const uint32_t ns = (SplitK && a.n_splits > 1u) ? a.n_splits : 1u;
    if (SplitK && split >= ns) return;

    const uint32_t start_pos = a.start_pos;
    const uint32_t window = a.window;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : window;
    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = ((t0 + BQ < M) ? (t0 + BQ) : M) - 1u;
    const uint32_t kv_hi = start_pos + last_tok;
    const uint32_t kv_lo = (window != 0u && first_pos + 1u > window) ? (first_pos + 1u - window) : 0u;
    const uint32_t ntok = min(BQ, M - t0);
    const uint32_t active_rows = ntok * G;

    uint32_t c0 = kv_lo;
    uint32_t c1 = kv_hi + 1u;
    if constexpr (SplitK) {
        const uint32_t len = (kv_hi >= kv_lo) ? (kv_hi - kv_lo + 1u) : 0u;
        uint32_t chunk = (len + ns - 1u) / ns;
        chunk = (chunk + 31u) & ~31u;
        c0 = kv_lo + split * chunk;
        c1 = min(kv_hi + 1u, c0 + chunk);
    }

    device const uint16_t* q_base = reinterpret_cast<device const uint16_t*>(a.q_va);
    for (uint32_t i = tid; i < 32u * 16u; i += THREADS) {
        const uint32_t row = i >> 4;
        const uint32_t ch = i & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t qh = kvh * G + row % G;
        reinterpret_cast<threadgroup uint4*>(sm.tg_q)[i] = (tk < M)
            ? *reinterpret_cast<device const uint4*>(q_base + (uint64_t(tk) * a.n_q + qh) * 128u + ch * 8u)
            : uint4(0u);
    }

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroups<int(SG)>> pv_op;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    auto pv_cT = pv_op.template get_destination_cooperative_tensor<TgMat, TgMat, float>();
    uint8_t pv_lm[PV_CAP];
    #pragma unroll
    for (uint16_t i = 0u; i < PV_CAP; ++i) {
        if (pv_cT.is_valid_element(i)) {
            pv_cT[i] = 0.0f;
            pv_lm[i] = uint8_t(pv_cT.get_multidimensional_index(i)[1]);
        } else {
            pv_lm[i] = 0u;
        }
    }

    const uint64_t pool_recs = uint64_t(a.n_kv) * a.page_size;
    device const int32_t* bt = reinterpret_cast<device const int32_t*>(a.block_table_va);
    const float scale_log2 = rsqrt(128.0f) * HIX2_LOG2E;
    float m_cur[ROWS_PER_WAVE];
    float l_cur[ROWS_PER_WAVE];

    if constexpr (!KvInt8) {
        constexpr uint32_t V_LOADS = (32u * 16u) / THREADS;
        const uint64_t pool_stride = pool_recs * 128u;
        const uint64_t kh_off = uint64_t(kvh) * a.page_size * 128u;
        device const uint16_t* kv_pool = reinterpret_cast<device const uint16_t*>(a.kv_pool_va);
        struct Fp16KvLoader {
            device const uint16_t* kv_pool;
            device const int32_t* bt;
            uint32_t page_size, window, ring;
            uint64_t pool_stride, kh_off;
            threadgroup uint64_t* tg_koff;
            uint64_t koff_r[V_LOADS];
            uint32_t ch_r[V_LOADS];
            bool ok_r[V_LOADS];
            uint4 vreg[V_LOADS];

            inline void resolve_meta(uint32_t k0, uint32_t c1_lim, uint32_t t) {
                if (t < 32u) {
                    const uint32_t kp = k0 + t;
                    uint64_t koff = 0ull;
                    if (kp < c1_lim) {
                        const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                        const uint32_t blk = uint32_t(bt[eff / page_size]);
                        koff = uint64_t(blk) * 2u * pool_stride + kh_off + uint64_t(eff % page_size) * 128u;
                    }
                    tg_koff[t] = koff;
                }
            }
            inline void load_k(uint32_t, uint32_t tile_len, uint32_t t, threadgroup half* dst) {
                #pragma unroll
                for (uint32_t j = 0u; j < V_LOADS; ++j) {
                    const uint32_t idx = t + j * THREADS;
                    const uint32_t kr = idx >> 4;
                    ch_r[j] = idx & 15u;
                    ok_r[j] = (kr < tile_len);
                    koff_r[j] = ok_r[j] ? tg_koff[kr] : 0ull;
                    reinterpret_cast<threadgroup uint4*>(dst)[idx] = ok_r[j]
                        ? *reinterpret_cast<device const uint4*>(kv_pool + koff_r[j] + ch_r[j] * 8u) : uint4(0u);
                }
            }
            inline void prefetch_v(uint32_t) {
                #pragma unroll
                for (uint32_t j = 0u; j < V_LOADS; ++j) {
                    vreg[j] = ok_r[j]
                        ? *reinterpret_cast<device const uint4*>(kv_pool + koff_r[j] + pool_stride + ch_r[j] * 8u) : uint4(0u);
                }
            }
            inline void store_v(uint32_t t, threadgroup half* dst) {
                #pragma unroll
                for (uint32_t j = 0u; j < V_LOADS; ++j) {
                    reinterpret_cast<threadgroup uint4*>(dst)[t + j * THREADS] = vreg[j];
                }
            }
        };
        // Reuse tg_m (128 B) + tg_l (128 B) as tg_koff[32] (256 B) during loop.
        Fp16KvLoader loader{kv_pool, bt, a.page_size, window, ring, pool_stride, kh_off,
                            reinterpret_cast<threadgroup uint64_t*>(sm.tg_m), {}, {}, {}, {}};
        hix2_metal::nax_fa_32x32_d128_loop<SG>(
            c0, c1, t0, M, start_pos, window, G, active_rows, scale_log2, tid,
            sm.tg_q, sm.tg_kv, sm.tg_s, sm.tg_p, sm.tg_alpha, loader, m_cur, l_cur, pv_cT, pv_lm);
    } else {
        constexpr uint64_t kRecBytes = 144ull;
        constexpr uint32_t I8_LOADS = 256u / THREADS; // 1 for SG=8, 2 for SG=4
        device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(a.kv_pool_va);
        struct I8KvLoader {
            device const uint8_t* kv_pool;
            device const int32_t* bt;
            uint32_t page_size, window, ring;
            uint64_t pool_recs, kvh;
            uint64_t v_idx[I8_LOADS];
            bool ok_r[I8_LOADS];
            uint32_t vwords[I8_LOADS][8];

            inline void resolve_meta(uint32_t, uint32_t, uint32_t) {}
            inline void load_k(uint32_t k0, uint32_t tile_len, uint32_t t, threadgroup half* dst) {
                #pragma unroll
                for (uint32_t j = 0u; j < I8_LOADS; ++j) {
                    const uint32_t idx = t + j * THREADS;
                    const uint32_t key = idx >> 3;
                    const uint32_t oct = idx & 7u;
                    const uint32_t grp = oct >> 1;
                    ok_r[j] = (key < tile_len);
                    uint32_t words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    v_idx[j] = 0ull;
                    if (ok_r[j]) {
                        const uint32_t kp = k0 + key;
                        const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                        const uint32_t blk = uint32_t(bt[eff / page_size]);
                        const uint32_t sl = eff % page_size;
                        const uint64_t k_rec_idx = uint64_t(blk) * 2u * pool_recs + kvh * page_size + sl;
                        v_idx[j] = k_rec_idx + pool_recs;
                        device const uint8_t* rec = kv_pool + k_rec_idx * kRecBytes;
                        const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
                        const uint4 qv = *reinterpret_cast<device const uint4*>(rec + oct * 16u);
                        float sc = 0.0f, zp = 0.0f;
                        hix2_unpack_h2_word(meta, sc, zp);
                        glimmer_unpack_i8_u32x4(qv, sc, zp, words);
                    }
                    threadgroup uint32_t* k_dst = reinterpret_cast<threadgroup uint32_t*>(dst + key * 128u + oct * 16u);
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) k_dst[w] = words[w];
                }
            }
            inline void prefetch_v(uint32_t t) {
                #pragma unroll
                for (uint32_t j = 0u; j < I8_LOADS; ++j) {
                    const uint32_t idx = t + j * THREADS;
                    const uint32_t oct = idx & 7u;
                    const uint32_t grp = oct >> 1;
                    if (ok_r[j]) {
                        device const uint8_t* rec = kv_pool + v_idx[j] * kRecBytes;
                        const uint32_t meta = *reinterpret_cast<device const uint32_t*>(rec + 128u + grp * 4u);
                        const uint4 qv = *reinterpret_cast<device const uint4*>(rec + oct * 16u);
                        float sc = 0.0f, zp = 0.0f;
                        hix2_unpack_h2_word(meta, sc, zp);
                        glimmer_unpack_i8_u32x4(qv, sc, zp, vwords[j]);
                    } else {
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) vwords[j][w] = 0u;
                    }
                }
            }
            inline void store_v(uint32_t t, threadgroup half* dst) {
                #pragma unroll
                for (uint32_t j = 0u; j < I8_LOADS; ++j) {
                    const uint32_t idx = t + j * THREADS;
                    const uint32_t key = idx >> 3;
                    const uint32_t oct = idx & 7u;
                    threadgroup uint32_t* v_dst = reinterpret_cast<threadgroup uint32_t*>(dst + key * 128u + oct * 16u);
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) v_dst[w] = vwords[j][w];
                }
            }
        } loader{kv_pool, bt, a.page_size, window, ring, pool_recs, uint64_t(kvh), {}, {}, {}};
        hix2_metal::nax_fa_32x32_d128_loop<SG>(
            c0, c1, t0, M, start_pos, window, G, active_rows, scale_log2, tid,
            sm.tg_q, sm.tg_kv, sm.tg_s, sm.tg_p, sm.tg_alpha, loader, m_cur, l_cur, pv_cT, pv_lm);
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    #pragma unroll
    for (uint32_t g = 0u; g < ROWS_PER_WAVE; ++g) {
        const uint32_t r = wave * ROWS_PER_WAVE + g;
        if (lane == 0u) {
            if constexpr (SplitK) {
                sm.tg_m[r] = (m_cur[g] == -INFINITY) ? -INFINITY : (m_cur[g] * hix2_metal::kNaxFaLn2);
                sm.tg_l[r] = l_cur[g];
            } else {
                sm.tg_alpha[r] = (l_cur[g] > 0.0f) ? (1.0f / l_cur[g]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (SplitK) {
        device float* partial = reinterpret_cast<device float*>(a.partial_va);
        for (uint32_t r = tid; r < active_rows; r += THREADS) {
            const uint32_t tok = t0 + r / G;
            const uint32_t head = kvh * G + r % G;
            device float* po = partial + ((uint64_t(tok) * a.n_q + head) * ns + split) * 130u;
            po[0] = sm.tg_m[r];
            po[1] = sm.tg_l[r];
        }
        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (!pv_cT.is_valid_element(i)) continue;
            auto cd = pv_cT.get_multidimensional_index(i);
            const uint32_t r = uint32_t(cd[1]), d = uint32_t(cd[0]);
            const uint32_t tok = t0 + r / G;
            if (tok >= M) continue;
            const uint32_t head = kvh * G + r % G;
            device float* po = partial + ((uint64_t(tok) * a.n_q + head) * ns + split) * 130u;
            po[2u + d] = pv_cT[i];
        }
    } else {
        device const uint16_t* gate = reinterpret_cast<device const uint16_t*>(a.gate_va);
        device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (!pv_cT.is_valid_element(i)) continue;
            auto cd = pv_cT.get_multidimensional_index(i);
            const uint32_t r = uint32_t(cd[1]), d = uint32_t(cd[0]);
            const uint32_t tok = t0 + r / G;
            if (tok >= M) continue;
            const uint32_t head = kvh * G + r % G;
            const uint64_t off = (uint64_t(tok) * a.n_q + head) * 128u + d;
            float val = hix2_round_f16_f(pv_cT[i] * sm.tg_alpha[r]);
            if (gate != nullptr) val *= glimmer_sigmoid_f32(hix2_h_bits2f(gate[off]));
            out[off] = hix2_f2h_bits(val);
        }
    }
}

template <bool KvInt8, bool SplitK, uint32_t TileRows, uint32_t SG>
static inline void glimmer_attn_tiled_nax_dispatch(
    constant Hix2GlimmerAttnArgs& a,
    uint3 tg_id,
    uint32_t tid,
    threadgroup hix2_metal::NaxFa32x32D128Smem& sm) {
    if (a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (32u % G) != 0u) return;
    const uint32_t bq32 = 32u / G;
    const uint32_t bq64 = bq32 * 2u;
    const uint32_t split = SplitK ? tg_id.z : 0u;
    const uint32_t n_sub = (TileRows == 128u) ? 4u : 2u;
    const uint32_t t_base = tg_id.x * (bq64 * ((TileRows == 128u) ? 2u : 1u));
    for (uint32_t s = 0u; s < n_sub; ++s) {
        const uint32_t t_cur = t_base + s * bq32;
        if (t_cur >= a.m_tokens) break;
        if (s > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_attn_tiled_nax_sub32<KvInt8, SplitK, SG>(a, t_cur, tg_id.y, split, tid, sm);
    }
}
#endif // HIX2_METAL_HAS_NAX

#if !HIX2_METAL_HAS_NAX
template <bool KvInt8, bool SplitK, uint32_t TileRows>
static inline void glimmer_attn_tiled_dispatch(
    constant Hix2GlimmerAttnArgs& a,
    uint3 tg_id,
    uint32_t tid,
    threadgroup GlimmerAttnTiledSmem& sm) {
    if (a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (64u % G) != 0u) return;
    const uint32_t bq64 = 64u / G;
    const uint32_t split = SplitK ? tg_id.z : 0u;
    if constexpr (TileRows == 128u) {
        const uint32_t t_base = tg_id.x * (bq64 * 2u);
        glimmer_attn_tiled_sub64<KvInt8, SplitK>(a, t_base, tg_id.y, split, tid, sm);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        glimmer_attn_tiled_sub64<KvInt8, SplitK>(a, t_base + bq64, tg_id.y, split, tid, sm);
    } else {
        glimmer_attn_tiled_sub64<KvInt8, SplitK>(a, tg_id.x * bq64, tg_id.y, split, tid, sm);
    }
}
#endif // !HIX2_METAL_HAS_NAX

#if HIX2_METAL_HAS_NAX
#define HIX2_GLIMMER_TILED_KERNEL(NAME, KV_I8, SPLIT_K, TILE_ROWS, SG) \
kernel void NAME( \
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint3 t_id [[thread_position_in_threadgroup]]) { \
    threadgroup hix2_metal::NaxFa32x32D128Smem sm; \
    glimmer_attn_tiled_nax_dispatch<KV_I8, SPLIT_K, TILE_ROWS, SG>(a, tg_id, t_id.x, sm); \
}
#else
#define HIX2_GLIMMER_TILED_KERNEL(NAME, KV_I8, SPLIT_K, TILE_ROWS, SG) \
kernel void NAME( \
    constant Hix2GlimmerAttnArgs& a [[buffer(0)]], \
    uint3 tg_id [[threadgroup_position_in_grid]], \
    uint3 t_id [[thread_position_in_threadgroup]]) { \
    threadgroup GlimmerAttnTiledSmem sm; \
    glimmer_attn_tiled_dispatch<KV_I8, SPLIT_K, TILE_ROWS>(a, tg_id, t_id.x, sm); \
}
#endif

HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_f16, false, false, 64u, 4u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_i8, true, false, 64u, 4u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_nowmma_f16, false, false, 64u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_nowmma_i8, true, false, 64u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_f16, false, true, 64u, 4u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_i8, true, true, 64u, 4u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_nowmma_f16, false, true, 64u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_nowmma_i8, true, true, 64u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_bq8_f16, false, false, 128u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_bq8_i8, true, false, 128u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_bq8_f16, false, true, 128u, 8u)
HIX2_GLIMMER_TILED_KERNEL(hix2_glimmer_attn_tiled_split_bq8_i8, true, true, 128u, 8u)

// ---------------------------------------------------------------------------
// 7. SwiGLU: out[i] = silu(gate[i]) * up[i]
//    Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_swiglu_f16(
    constant Hix2GlimmerSwigluArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint64_t i = static_cast<uint64_t>(tg_id.x) * 256ull + t_id.x;
    if (i >= a.n) return;
    const float g = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[i]);
    const float u = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.up_va)[i]);
    const float sg = hix2_metal::kir_metal_silu_f32(g);
    reinterpret_cast<device uint16_t*>(a.out_va)[i] = hix2_f2h_bits(sg * u);
}

// ---------------------------------------------------------------------------
// 8. Final Logit Scaling + Softcapping
//    Grid: (min(ceil(n/256), 4096), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_logit_scale_softcap_f32(
    constant Hix2GlimmerLogitScaleSoftcapArgs& a [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint64_t gid = static_cast<uint64_t>(tg_id.x) * 256ull + t_id.x;
    const uint64_t stride = static_cast<uint64_t>(grid_dim.x) * 256ull;
    device float* logits = reinterpret_cast<device float*>(a.logits_va);
    for (uint64_t i = gid; i < a.n_elems; i += stride) {
        float v = logits[i] * a.output_multiplier;
        if (a.softcap > 0.0f) {
            v = tanh(v / a.softcap) * a.softcap;
        }
        logits[i] = v;
    }
}

// ---------------------------------------------------------------------------
// 9. Dense FP16 Embedding Gather: out[m, d] = emb[ids[m], d]
//    Grid: (m_tokens, ceil(hidden / 256), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_embed_gather_f16(
    constant Hix2GlimmerEmbedGatherArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t m = tg_id.x;
    const uint32_t d = tg_id.y * 256u + t_id.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    const uint32_t tok = reinterpret_cast<device const uint32_t*>(a.ids_va)[m];
    uint16_t v = 0u;
    if (tok < a.vocab_size) {
        v = reinterpret_cast<device const uint16_t*>(a.emb_va)[static_cast<uint64_t>(tok) * a.hidden + d];
    }
    reinterpret_cast<device uint16_t*>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d] = v;
}

// ---------------------------------------------------------------------------
// 10. Fused RMSNorm + fq4 dynamic INT8 activation quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_rmsnorm_quant_fq4(
    constant Hix2GlimmerRmsNormQuantArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = t_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;

    device const uint4* x = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const uint16_t*>(a.x_va) + static_cast<uint64_t>(t) * a.hidden);
    device const float4* w4 = reinterpret_cast<device const float4*>(a.w_va);
    device uint8_t* out_i8 = reinterpret_cast<device uint8_t*>(a.out_i8_va) + static_cast<uint64_t>(t) * a.hidden;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);
    device float* out_gsum = reinterpret_cast<device float*>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    float sq = 0.0f;
    float max_uw = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], wv[8];
        glimmer_fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_load_w8(w4, u4_idx, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq = fma(xv[i], xv[i], sq);
            max_uw = fmax(max_uw, fabs(xv[i] * wv[i]));
        }
    }

    threadgroup float s_sum[8];
    threadgroup float s_max[8];
    const float w_sq = hix2_metal::kir_metal_wave_sum_f32(sq);
    const float w_mx = hix2_metal::kir_metal_wave_max_f32(max_uw);
    if (lane == 0u) {
        s_sum[wave] = w_sq;
        s_max[wave] = w_mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = 0.0f;
    float tot_mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_sq += s_sum[i];
        tot_mx = fmax(tot_mx, s_max[i]);
    }
    const float inv_rms = rsqrt(tot_sq / static_cast<float>(a.hidden) + a.eps);
    const float row_max = tot_mx * inv_rms;
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], wv[8], yv[8];
        glimmer_fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_load_w8(w4, u4_idx, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = hix2_round_f16_f(xv[i] * inv_rms * wv[i]);
        }
        glimmer_fq4_emit_group256_simd32(yv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 11. Fused Post-Add Residual + Next-Norm + fq4 dynamic INT8 quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_post_add_rmsnorm_quant_fq4(
    constant Hix2GlimmerPostAddRmsNormQuantArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = t_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    device const uint4* x = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(a.x_va) + off);
    device uint4* resid = reinterpret_cast<device uint4*>(reinterpret_cast<device uint16_t*>(a.resid_va) + off);
    device const float4* wp4 = reinterpret_cast<device const float4*>(a.w_post_va);
    device const float4* wn4 = reinterpret_cast<device const float4*>(a.w_next_va);
    device uint8_t* out_i8 = reinterpret_cast<device uint8_t*>(a.out_i8_va) + off;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);
    device float* out_gsum = reinterpret_cast<device float*>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    threadgroup float s_sum[8];
    threadgroup float s_max[8];

    float sq1 = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        float xv[8];
        glimmer_fq4_unpack_8_f16(x[g * 32u + lane], xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq1 = fma(xv[i], xv[i], sq1);
    }
    const float inv1 = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq1, tid, s_sum) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    float max_uw2 = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], rv[8], wpv[8], wnv[8];
        glimmer_fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_fq4_unpack_8_f16(resid[u4_idx], rv);
        glimmer_load_w8(wp4, u4_idx, wpv);
        glimmer_load_w8(wn4, u4_idx, wnv);
        uint32_t r_pk[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y0 = hix2_round_f16_f(xv[i * 2 + 0] * inv1 * wpv[i * 2 + 0] + rv[i * 2 + 0]);
            const float y1 = hix2_round_f16_f(xv[i * 2 + 1] * inv1 * wpv[i * 2 + 1] + rv[i * 2 + 1]);
            r_pk[i] = hix2_pack_h2_bits(y0, y1);
            sq2 = fma(y0, y0, fma(y1, y1, sq2));
            max_uw2 = fmax(max_uw2, fmax(fabs(y0 * wnv[i * 2 + 0]), fabs(y1 * wnv[i * 2 + 1])));
        }
        resid[u4_idx] = uint4(r_pk[0], r_pk[1], r_pk[2], r_pk[3]);
    }

    const float w_sq2 = hix2_metal::kir_metal_wave_sum_f32(sq2);
    const float w_mx2 = hix2_metal::kir_metal_wave_max_f32(max_uw2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        s_sum[wave] = w_sq2;
        s_max[wave] = w_mx2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq2 = 0.0f;
    float tot_mx2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_sq2 += s_sum[i];
        tot_mx2 = fmax(tot_mx2, s_max[i]);
    }
    const float inv2 = rsqrt(tot_sq2 / static_cast<float>(a.hidden) + a.eps_next);
    const float row_max = tot_mx2 * inv2;
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float rv[8], wnv[8], yv[8];
        glimmer_fq4_unpack_8_f16(resid[u4_idx], rv);
        glimmer_load_w8(wn4, u4_idx, wnv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = hix2_round_f16_f(rv[i] * inv2 * wnv[i]);
        }
        glimmer_fq4_emit_group256_simd32(yv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 12. Fused SwiGLU + fq4 dynamic INT8 activation quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_swiglu_quant_fq4(
    constant Hix2GlimmerSwigluQuantArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = t_id.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    device const uint4* gp = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(a.gate_va) + off);
    device const uint4* up = reinterpret_cast<device const uint4*>(reinterpret_cast<device const uint16_t*>(a.up_va) + off);
    device uint8_t* out_i8 = reinterpret_cast<device uint8_t*>(a.out_i8_va) + off;
    device float* out_sc = reinterpret_cast<device float*>(a.out_sc_va);
    device float* out_gsum = reinterpret_cast<device float*>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    threadgroup float s_max[8];
    float max_abs = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float gv[8], uv[8];
        glimmer_fq4_unpack_8_f16(gp[u4_idx], gv);
        glimmer_fq4_unpack_8_f16(up[u4_idx], uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float y = hix2_round_f16_f(hix2_metal::kir_metal_silu_f32(gv[i]) * uv[i]);
            max_abs = fmax(max_abs, fabs(y));
        }
    }

    const float w_mx = hix2_metal::kir_metal_wave_max_f32(max_abs);
    if (lane == 0u) s_max[wave] = w_mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) row_max = fmax(row_max, s_max[i]);
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float gv[8], uv[8];
        glimmer_fq4_unpack_8_f16(gp[u4_idx], gv);
        glimmer_fq4_unpack_8_f16(up[u4_idx], uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gv[i] = hix2_round_f16_f(hix2_metal::kir_metal_silu_f32(gv[i]) * uv[i]);
        }
        glimmer_fq4_emit_group256_simd32(gv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 13. Single-launch DFlash-2 Aux Hidden Interleave Pack
//     Grid: (count, num_aux, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
kernel void hix2_glimmer_pack_aux_f16(
    constant Hix2GlimmerPackAuxArgs& a [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 t_id [[thread_position_in_threadgroup]]) {
    const uint32_t t = tg_id.x;
    const uint32_t k_idx = tg_id.y;
    if (t >= a.count || k_idx >= a.num_aux || a.num_aux > 8u) return;

    const uint32_t tid = t_id.x;
    const uint32_t n_u4 = a.hidden >> 3;
    const uint32_t n_u32 = a.hidden >> 1;
    device const uint16_t* src_base = reinterpret_cast<device const uint16_t*>(a.src_vas[k_idx]) +
                                      static_cast<uint64_t>(t) * a.hidden;
    device uint16_t* dst_base = reinterpret_cast<device uint16_t*>(a.dst_va) +
                                static_cast<uint64_t>(t * a.num_aux + k_idx) * a.hidden;

    if ((a.hidden & 7u) == 0u) {
        device const uint4* s4 = reinterpret_cast<device const uint4*>(src_base);
        device uint4* d4 = reinterpret_cast<device uint4*>(dst_base);
        for (uint32_t i = tid; i < n_u4; i += 256u) {
            d4[i] = s4[i];
        }
    } else {
        device const uint32_t* s2 = reinterpret_cast<device const uint32_t*>(src_base);
        device uint32_t* d2 = reinterpret_cast<device uint32_t*>(dst_base);
        for (uint32_t i = tid; i < n_u32; i += 256u) {
            d2[i] = s2[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 14. HI2-KV / HI4-KV Rotated KV-Cache QK-Prep, Split-KV Decode & Tiled Prefill
//     Reuses hix2_metal_rkv_gqa.h (zero duplication across models).
// ---------------------------------------------------------------------------

constant constexpr float kGlimmerRkvAttnScaleL2 = 0.08838834764831845f * HIX2_LOG2E;
constant constexpr uint32_t kGlimmerRkvTileK = 8u;
constant constexpr uint32_t kGlimmerRkvQPerCta = 8u;

kernel void hix2_glimmer_qk_prep_rkv(
    constant Hix2GlimmerQkPrepRkvArgs& wa [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constant Hix2GlimmerQkPrepArgs& a = wa.base;
    const uint32_t t = tg_id.x;
    const uint32_t by = tg_id.y;
    if (t >= a.m_tokens || by >= (a.num_q_heads + a.num_kv_heads) || a.head_dim != 128u) return;
    if (!hix2_metal::rkv_gqa_valid_mode(a.kv_mode)) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t]
        : (a.pos_start + t);
    const uint32_t rope_pos = (wa.rope_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(wa.rope_pos_va)[t]
        : pos;
    threadgroup float s_red[2];

    if (by < a.num_q_heads) {
        const uint32_t h = by;
        const uint64_t q_off = (uint64_t(t) * a.num_q_heads + h) * 128u;
        device const uint16_t* q_in = reinterpret_cast<device const uint16_t*>(a.q_va) + q_off;
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(a.q_out_va) + q_off;
        device const float* q_nw = reinterpret_cast<device const float*>(a.q_norm_w_va);
        const float x0 = hix2_h_bits2f(q_in[idx0]);
        const float x1 = hix2_h_bits2f(q_in[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
        const float w0 = (q_nw != nullptr) ? q_nw[idx0] : 1.0f;
        const float w1 = (q_nw != nullptr) ? q_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0 * a.q_scale;
        float r1 = (x1 * inv_rms) * w1 * a.q_scale;
        glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
        return;
    }

    const uint32_t kh = by - a.num_q_heads;
    const uint64_t kv_off = (uint64_t(t) * a.num_kv_heads + kh) * 128u;
    device const uint16_t* k_in = reinterpret_cast<device const uint16_t*>(a.k_va) + kv_off;
    device const uint16_t* v_in = reinterpret_cast<device const uint16_t*>(a.v_va) + kv_off;
    device const float* k_nw = reinterpret_cast<device const float*>(a.k_norm_w_va);
    device const uint32_t* bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t])
        : reinterpret_cast<device const uint32_t*>(a.block_table_va);

    const float x0 = hix2_h_bits2f(k_in[idx0]);
    const float x1 = hix2_h_bits2f(k_in[idx1]);
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<64>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + a.eps);
    const float w0 = (k_nw != nullptr) ? k_nw[idx0] : 1.0f;
    const float w1 = (k_nw != nullptr) ? k_nw[idx1] : 1.0f;
    float r0 = (x0 * inv_rms) * w0;
    float r1 = (x1 * inv_rms) * w1;
    glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
    const float v0 = hix2_h_bits2f(v_in[idx0]);
    const float v1 = hix2_h_bits2f(v_in[idx1]);

    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<device const uint64_t*>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const uint32_t end_pos = (a.batch_pos_va != 0ull) ? (pos + 1u) : (a.pos_start + a.m_tokens);
    const uint32_t win_keep_lo = (wa.side_win_cap > 0u && end_pos > wa.side_win_cap) ? (end_pos - wa.side_win_cap) : 0u;
    const bool keep_side = (seq_side_va != 0ull) &&
        ((pos < wa.side_sink_rows) || (wa.side_win_cap > 0u && pos >= win_keep_lo));
    if (keep_side) {
        const uint32_t pslot = (pos < wa.side_sink_rows) ? pos : (wa.side_sink_rows + (pos % wa.side_win_cap));
        const uint64_t n_slots = uint64_t(wa.side_sink_rows + wa.side_win_cap);
        const uint64_t kh_va = seq_side_va + uint64_t(kh) * hix2_metal::rkv_gqa_side_kh_stride<128u>(wa.side_sink_rows, wa.side_win_cap);
        device uint16_t* sk = reinterpret_cast<device uint16_t*>(kh_va + pslot * 128u * 2u);
        device uint16_t* sv = reinterpret_cast<device uint16_t*>(kh_va + (n_slots + pslot) * 128u * 2u);
        sk[idx0] = hix2_f2h_bits(r0);
        sk[idx1] = hix2_f2h_bits(r1);
        sv[idx0] = v_in[idx0];
        sv[idx1] = v_in[idx1];
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            reinterpret_cast<device uint32_t*>(kh_va + n_slots * 2u * 128u * 2u)[pslot] = pos + 1u;
        }
    }

    const uint32_t k_mode = hix2_metal::rkv_gqa_k_mode(a.kv_mode);
    const uint32_t v_mode = hix2_metal::rkv_gqa_v_mode(a.kv_mode);
    const uint32_t rec_k = hix2_metal::rkv_record_bytes(k_mode, 128u);
    const uint32_t rec_v = hix2_metal::rkv_record_bytes(v_mode, 128u);
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window_size;
    const uint32_t eff_pos = (a.window_size != 0u) ? (pos % ring) : pos;
    const uint32_t blk = bt[eff_pos / a.block_size];
    const uint32_t slot = eff_pos % a.block_size;
    const uint64_t pool_recs = uint64_t(a.num_kv_heads) * a.block_size;
    const uint64_t intra_rec = uint64_t(kh) * a.block_size + slot;
    const uint64_t blk_bytes = pool_recs * uint64_t(rec_k + rec_v);
    device uint8_t* k_base = reinterpret_cast<device uint8_t*>(a.kv_pool_va) + uint64_t(blk) * blk_bytes;
    device uint8_t* v_base = k_base + pool_recs * rec_k;
    device uint8_t* k_rec = k_base + intra_rec * rec_k;
    device uint8_t* v_rec = v_base + intra_rec * rec_v;

    hix2_metal::rkv_encode_group32(hix2_metal::rkv_fwht32_fwd(r0, lane, wave), lane, wave, 128u, k_mode, k_rec);
    hix2_metal::rkv_encode_group32(hix2_metal::rkv_fwht32_fwd(r1, lane, wave + 2u), lane, wave + 2u, 128u, k_mode, k_rec);
    hix2_metal::rkv_encode_group32(hix2_metal::rkv_fwht32_fwd(v0, lane, wave), lane, wave, 128u, v_mode, v_rec);
    hix2_metal::rkv_encode_group32(hix2_metal::rkv_fwht32_fwd(v1, lane, wave + 2u), lane, wave + 2u, 128u, v_mode, v_rec);
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4>
static inline void glimmer_rkv_attn_split_impl(
    constant Hix2GlimmerAttnRkvArgs& wa,
    uint3 tg_id,
    uint tid,
    threadgroup hix2_metal::RkvGqaD128Lds<KBits, VBits, UseHi4, kGlimmerRkvQPerCta, kGlimmerRkvTileK>& lds) {
    constant Hix2GlimmerAttnArgs& a = wa.base;
    const uint32_t s_idx = tg_id.x;
    const uint32_t by = tg_id.y;
    const uint32_t t = tg_id.z;
    if (t >= a.m_tokens || s_idx >= a.n_splits || a.head_dim != 128u) return;

    const uint32_t q_ctas = wa.q_ctas_per_kv;
    const uint32_t gqa = wa.gqa_per_kv;
    const uint32_t kv_h = by / q_ctas;
    const uint32_t q_cta = by - kv_h * q_ctas;
    if (kv_h >= a.n_kv) return;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 3;
    const uint32_t tl = lane & 7u;
    const uint32_t q_local = q_cta * kGlimmerRkvQPerCta + wave;
    const uint32_t q_h = kv_h * gqa + q_local;
    const bool active = (q_local < gqa) && (q_h < a.n_q);

    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(a.batch_pos_va)[t]
        : (a.start_pos + t);
    const uint32_t hi = pos + 1u;
    const uint32_t lo = (a.window != 0u && pos >= a.window) ? (hi - a.window) : 0u;
    const uint32_t span = hi - lo;
    const uint32_t per = (span + a.n_splits - 1u) / a.n_splits;
    const uint32_t p_lo = lo + s_idx * per;
    const uint32_t p_hi = min(p_lo + per, hi);

    if (p_lo >= p_hi) {
        if (active) {
            device float* ps = reinterpret_cast<device float*>(a.partial_va) +
                ((uint64_t(t) * a.n_q + q_h) * a.n_splits + s_idx) * 130u;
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

    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 128u>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 128u>();
    constexpr uint32_t kKRowU2 = kKBytes >> 3;
    constexpr uint32_t kVRowU2 = kVBytes >> 3;

    const uint64_t pool_recs = uint64_t(a.n_kv) * a.page_size;
    const uint64_t blk_bytes = pool_recs * uint64_t(kKBytes + kVBytes);
    const uint64_t kh_rec_off = uint64_t(kv_h) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;
    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(a.kv_pool_va);
    device const uint32_t* bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<device const uint32_t*>(reinterpret_cast<device const uint64_t*>(a.batch_bt_va)[t])
        : reinterpret_cast<device const uint32_t*>(a.block_table_va);

    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<device const uint64_t*>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const bool has_side = (seq_side_va != 0ull) && (wa.side_sink_rows > 0u || wa.side_win_cap > 0u);
    const uint64_t n_slots = uint64_t(wa.side_sink_rows + wa.side_win_cap);
    const uint64_t side_kh_va = has_side
        ? (seq_side_va + uint64_t(kv_h) * hix2_metal::rkv_gqa_side_kh_stride<128u>(wa.side_sink_rows, wa.side_win_cap))
        : 0ull;
    device const uint16_t* side_k = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va) : nullptr;
    device const uint16_t* side_v = has_side ? reinterpret_cast<device const uint16_t*>(side_kh_va + n_slots * 128u * 2u) : nullptr;
    device const uint32_t* side_tags = has_side ? reinterpret_cast<device const uint32_t*>(side_kh_va + n_slots * 2u * 128u * 2u) : nullptr;

    uint32_t sink_hi = p_lo;
    uint32_t win_lo = p_hi;
    if (has_side) {
        sink_hi = max(p_lo, min(p_hi, wa.side_sink_rows));
        const uint32_t w_raw = (wa.side_win_cap > 0u) ? ((hi > wa.side_win_cap) ? (hi - wa.side_win_cap) : 0u) : p_hi;
        win_lo = max(sink_hi, min(p_hi, w_raw));
    }
    const uint32_t mid_lo = sink_hi;
    const uint32_t mid_hi = has_side ? win_lo : p_hi;

    float qf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const uint64_t q_off = (uint64_t(t) * a.n_q + q_h) * 128u + lane * 4u;
        const float4 qv = hix2_metal::rkv_unpack_u2_f4(
            *reinterpret_cast<device const uint2*>(reinterpret_cast<device const uint16_t*>(a.q_va) + q_off));
        qf[0] = qv.x; qf[1] = qv.y; qf[2] = qv.z; qf[3] = qv.w;
    }

    float m_l2 = -1.0e30f;
    float l_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float zp_acc = 0.0f;

    if (active && has_side && (p_lo < sink_hi || win_lo < p_hi)) {
        const uint32_t qp_u0 = hix2_metal::rkv_gqa_pack_h2(qf[0], qf[1]);
        const uint32_t qp_u1 = hix2_metal::rkv_gqa_pack_h2(qf[2], qf[3]);
        for (uint32_t ph = 0u; ph < 2u; ++ph) {
            const uint32_t r0 = (ph == 0u) ? p_lo : win_lo;
            const uint32_t r1 = (ph == 0u) ? sink_hi : p_hi;
            for (uint32_t kp = r0; kp < r1; ++kp) {
                uint32_t pslot = 0u;
                const bool hit = hix2_metal::rkv_prot_slot(kp, side_tags, wa.side_sink_rows, wa.side_win_cap, pslot);
                device const uint8_t* k_fb = nullptr;
                device const uint8_t* v_fb = nullptr;
                if (!hit) {
                    const uint32_t eff_p = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t pb = bt[eff_p / a.page_size];
                    const uint32_t ps = eff_p % a.page_size;
                    device const uint8_t* k_base = kv_pool + uint64_t(pb) * blk_bytes;
                    k_fb = k_base + (kh_rec_off + ps) * kKBytes;
                    v_fb = k_base + pool_recs * kKBytes + (kh_rec_off + ps) * kVBytes;
                }
                float vf[4];
                const float sc_l2 = hix2_metal::rkv_gqa_prot_or_fallback_b4<KBits, VBits, 128u>(
                    hit, pslot, side_k, side_v, k_fb, v_fb, qp_u0, qp_u1, qf, g, tl, lane, kGlimmerRkvAttnScaleL2, vf);
                const float w = hix2_metal::rkv_gqa_online_softmax_step(sc_l2, m_l2, l_sum, acc, zp_acc, false);
                l_sum += w;
                acc[0] = fma(w, vf[0], acc[0]); acc[1] = fma(w, vf[1], acc[1]);
                acc[2] = fma(w, vf[2], acc[2]); acc[3] = fma(w, vf[3], acc[3]);
            }
        }
    }

    if (mid_lo < mid_hi) {
        uint2 qp = uint2(0u, 0u);
        uint32_t q_i8 = 0u;
        float q_sc = 0.0f, q_bias = 0.0f;
        if (active) {
            if (l_sum > 0.0f) hix2_metal::rkv_fwht32_fwd_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
            hix2_metal::rkv_fwht32_fwd_b4(qf[0], qf[1], qf[2], qf[3], g, lane);
            if constexpr (UseHi4) {
                const float amax = hix2_metal::rkv_gqa_group8_absmax_f32(qf[0], qf[1], qf[2], qf[3]);
                q_sc = amax * (1.0f / 127.0f) * kGlimmerRkvAttnScaleL2;
                q_bias = 0.5f * ((qf[0] + qf[1]) + (qf[2] + qf[3])) * kGlimmerRkvAttnScaleL2;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                q_i8 = hix2_metal::rkv_gqa_pack_i8x4_from_f(qf[0], qf[1], qf[2], qf[3], inv);
            } else {
                qp = uint2(hix2_metal::rkv_gqa_pack_h2(qf[0], qf[1]), hix2_metal::rkv_gqa_pack_h2(qf[2], qf[3]));
            }
        }

        auto load_tile = [&](uint32_t buf, uint32_t base) {
            const uint32_t kp = base + wave;
            if (kp >= mid_hi) return;
            const uint32_t eff_p = (a.window != 0u) ? (kp % ring) : kp;
            const uint32_t pb = bt[eff_p / a.page_size];
            const uint32_t ps = eff_p % a.page_size;
            device const uint8_t* k_base = kv_pool + uint64_t(pb) * blk_bytes;
            device const uint2* k_src = reinterpret_cast<device const uint2*>(k_base + (kh_rec_off + ps) * kKBytes);
            device const uint2* v_src = reinterpret_cast<device const uint2*>(k_base + pool_recs * kKBytes + (kh_rec_off + ps) * kVBytes);
            if (lane < kKRowU2) {
                reinterpret_cast<threadgroup uint2*>(&lds.s_k[buf][wave][0])[lane] = k_src[lane];
            } else if (lane < kKRowU2 + kVRowU2) {
                reinterpret_cast<threadgroup uint2*>(&lds.s_v[buf][wave][0])[lane - kKRowU2] = v_src[lane - kKRowU2];
            }
            if constexpr (kKRowU2 + kVRowU2 > 32u) {
                const uint32_t vt = lane + 32u - kKRowU2;
                if (vt < kVRowU2) {
                    reinterpret_cast<threadgroup uint2*>(&lds.s_v[buf][wave][0])[vt] = v_src[vt];
                }
            }
        };

        load_tile(0u, mid_lo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t cur_buf = 0u;
        for (uint32_t base = mid_lo; base < mid_hi; base += kGlimmerRkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kGlimmerRkvTileK < mid_hi);
            if (active) {
                const uint32_t tile_n = min(mid_hi - base, kGlimmerRkvTileK);
                for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                    const float d_acc = hix2_metal::rkv_gqa_dot_k_rec_tg<KBits, 128u>(
                        &lds.s_k[cur_buf][kt][0], g, tl, qp, q_i8, q_sc, q_bias, UseHi4);
                    const float sc_l2 = UseHi4
                        ? hix2_metal::rkv_wave_sum_asc_f32(d_acc)
                        : (hix2_metal::rkv_wave_sum_asc_f32(d_acc) * kGlimmerRkvAttnScaleL2);
                    const float w = hix2_metal::rkv_gqa_online_softmax_step(sc_l2, m_l2, l_sum, acc, zp_acc, UseHi4);
                    l_sum += w;
                    hix2_metal::rkv_gqa_acc_v_rec_tg<VBits, 128u>(
                        &lds.s_v[cur_buf][kt][0], g, tl, w, UseHi4, acc, zp_acc);
                }
            }
            if (has_next) {
                load_tile(nxt_buf, base + kGlimmerRkvTileK);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            cur_buf = nxt_buf;
        }

        if (active) {
            if constexpr (UseHi4) {
                acc[0] += zp_acc; acc[1] += zp_acc; acc[2] += zp_acc; acc[3] += zp_acc;
            }
            hix2_metal::rkv_fwht32_inv_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
        }
    }

    if (!active) return;
    device float* ps = reinterpret_cast<device float*>(a.partial_va) +
        ((uint64_t(t) * a.n_q + q_h) * a.n_splits + s_idx) * 130u;
    if (lane == 0u) {
        ps[0] = (l_sum > 0.0f) ? (m_l2 * hix2_metal::kRkvGqaLn2) : -INFINITY;
        ps[1] = l_sum;
    }
    ps[2u + lane * 4u + 0u] = acc[0];
    ps[2u + lane * 4u + 1u] = acc[1];
    ps[2u + lane * 4u + 2u] = acc[2];
    ps[2u + lane * 4u + 3u] = acc[3];
}

#define DEFINE_GLIMMER_RKV_SPLIT(SUFFIX, KBITS, VBITS, USE_HI4)                               \
kernel void hix2_glimmer_attn_split_rkv_##SUFFIX(                                             \
    constant Hix2GlimmerAttnRkvArgs& a [[buffer(0)]],                                         \
    uint3 tg_id [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_metal::RkvGqaD128Lds<KBITS, VBITS, USE_HI4, kGlimmerRkvQPerCta, kGlimmerRkvTileK> lds; \
    glimmer_rkv_attn_split_impl<KBITS, VBITS, USE_HI4>(a, tg_id, tid, lds);                   \
}

DEFINE_GLIMMER_RKV_SPLIT(8b,  8u, 8u, false)
DEFINE_GLIMMER_RKV_SPLIT(6b,  6u, 6u, false)
DEFINE_GLIMMER_RKV_SPLIT(5b,  6u, 4u, false)
DEFINE_GLIMMER_RKV_SPLIT(4b,  4u, 4u, false)
DEFINE_GLIMMER_RKV_SPLIT(hi4, 4u, 4u, true)
#undef DEFINE_GLIMMER_RKV_SPLIT

template <uint32_t KBits, uint32_t VBits, bool IsSplit>
static inline void glimmer_rkv_attn_prefill_impl(
    constant Hix2GlimmerAttnRkvArgs& wa,
    uint3 tg_id,
    uint tid,
    threadgroup hix2_metal::RkvGqaPfD128Lds<KBits, VBits, IsSplit>& lds) {
    constant Hix2GlimmerAttnArgs& a = wa.base;
    if (a.head_dim != 128u || a.n_kv == 0u || (a.n_q % a.n_kv) != 0u) return;
    const uint32_t gqa = a.n_q / a.n_kv;
    if (gqa == 0u || gqa > 16u) return;
    const uint32_t chunk_br = hix2_metal::kRkvGqaPfRows / gqa;
    const uint32_t t0 = tg_id.x * chunk_br;
    const uint32_t kv_h = tg_id.y;
    const uint32_t sp = IsSplit ? tg_id.z : 0u;
    const uint32_t ns = IsSplit ? a.n_splits : 1u;
    if (t0 >= a.m_tokens || kv_h >= a.n_kv || (IsSplit && sp >= ns)) return;

    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 128u>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 128u>();
    const uint64_t pool_recs = uint64_t(a.n_kv) * a.page_size;
    const uint64_t blk_bytes = pool_recs * uint64_t(kKBytes + kVBytes);
    const uint64_t v_blk_off = pool_recs * uint64_t(kKBytes);
    const uint64_t kh_rec_off = uint64_t(kv_h) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;
    device const uint8_t* kv_pool = reinterpret_cast<device const uint8_t*>(a.kv_pool_va);
    device const uint32_t* bt = reinterpret_cast<device const uint32_t*>(a.block_table_va);
    device const uint16_t* gate_base = reinterpret_cast<device const uint16_t*>(a.gate_va);
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(a.out_va);
    device float* partial_base = reinterpret_cast<device float*>(a.partial_va);

    auto resolve_kv = [&](uint32_t kp, thread device const uint8_t*& k_rec, thread device const uint8_t*& v_rec) {
        const uint32_t eff_p = (a.window != 0u) ? (kp % ring) : kp;
        const uint32_t pb = bt[eff_p / a.page_size];
        const uint32_t ps = eff_p % a.page_size;
        device const uint8_t* blk = kv_pool + uint64_t(pb) * blk_bytes;
        k_rec = blk + (kh_rec_off + ps) * kKBytes;
        v_rec = blk + v_blk_off + (kh_rec_off + ps) * kVBytes;
    };

    auto store_out = [&](uint32_t tok, uint32_t h, uint32_t lane, float m_r, float l_r, thread const float (&of)[4]) {
        if constexpr (!IsSplit) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            const uint64_t out_off = (uint64_t(tok) * a.n_q + h) * 128u + lane * 4u;
            device uint2* op = reinterpret_cast<device uint2*>(out_base + out_off);
            if (gate_base != nullptr) {
                const float4 gf = hix2_metal::rkv_unpack_u2_f4(*reinterpret_cast<device const uint2*>(gate_base + out_off));
                *op = uint2(
                    hix2_metal::rkv_gqa_pack_h2(hix2_round_f16_f(of[0] * inv_l) * glimmer_sigmoid_f32(gf.x),
                                                hix2_round_f16_f(of[1] * inv_l) * glimmer_sigmoid_f32(gf.y)),
                    hix2_metal::rkv_gqa_pack_h2(hix2_round_f16_f(of[2] * inv_l) * glimmer_sigmoid_f32(gf.z),
                                                hix2_round_f16_f(of[3] * inv_l) * glimmer_sigmoid_f32(gf.w)));
            } else {
                *op = uint2(hix2_metal::rkv_gqa_pack_h2(of[0] * inv_l, of[1] * inv_l),
                            hix2_metal::rkv_gqa_pack_h2(of[2] * inv_l, of[3] * inv_l));
            }
        } else {
            device float* ps = partial_base + ((uint64_t(tok) * a.n_q + h) * ns + sp) * 130u;
            if (lane == 0u) {
                ps[0] = (l_r > 0.0f) ? (m_r * hix2_metal::kRkvGqaLn2) : -INFINITY;
                ps[1] = l_r;
            }
            ps[2u + lane * 4u + 0u] = of[0];
            ps[2u + lane * 4u + 1u] = of[1];
            ps[2u + lane * 4u + 2u] = of[2];
            ps[2u + lane * 4u + 3u] = of[3];
        }
    };

    hix2_metal::rkv_gqa_prefill_d128_impl<KBits, VBits, IsSplit>(
        reinterpret_cast<device const uint16_t*>(a.q_va),
        t0, a.m_tokens, a.n_q, kv_h, gqa, a.start_pos, a.window, sp, ns, kGlimmerRkvAttnScaleL2,
        tid, lds, resolve_kv, store_out);
}

#define DEFINE_GLIMMER_RKV_PREFILL_PAIR(SUFFIX, KBITS, VBITS)                                 \
kernel void hix2_glimmer_attn_prefill_rkv_##SUFFIX(                                           \
    constant Hix2GlimmerAttnRkvArgs& a [[buffer(0)]],                                         \
    uint3 tg_id [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_metal::RkvGqaPfD128Lds<KBITS, VBITS, false> lds;                         \
    glimmer_rkv_attn_prefill_impl<KBITS, VBITS, false>(a, tg_id, tid, lds);                   \
}                                                                                             \
kernel void hix2_glimmer_attn_prefill_split_rkv_##SUFFIX(                                     \
    constant Hix2GlimmerAttnRkvArgs& a [[buffer(0)]],                                         \
    uint3 tg_id [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_metal::RkvGqaPfD128Lds<KBITS, VBITS, true> lds;                          \
    glimmer_rkv_attn_prefill_impl<KBITS, VBITS, true>(a, tg_id, tid, lds);                    \
}

DEFINE_GLIMMER_RKV_PREFILL_PAIR(8b,  8u, 8u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(6b,  6u, 6u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(5b,  6u, 4u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(4b,  4u, 4u)
DEFINE_GLIMMER_RKV_PREFILL_PAIR(hi4, 4u, 4u)
#undef DEFINE_GLIMMER_RKV_PREFILL_PAIR
