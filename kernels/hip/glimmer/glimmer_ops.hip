// HIX2-KIR Wave32 kernels for Muse-Glimmer-1.5 (30B):
// - Centered/effective-scale FP32->FP16 RMSNorm & fused post-add+pre-next RMSNorm
// - Weightless or weighted per-head QK RMSNorm + q_scale + SWA NeoX RoPE / Global NoPE + Paged KV (FP16 / INT8_PER32)
// - G=16 GQA Split-K Decode & Combine + Tiled Prefill Attention with per-element sigmoid gate (FP16 / INT8_PER32)
// - SwiGLU activation & output_multiplier + final_logit_softcapping

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_rkv_gqa.h"
#include "hix2_wmma.h"
#include "hix2_fwht.h"
#include "../quant/hix2_fq4_quant_util.h"

namespace {

using g_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t glimmer_kv_slot(
    G_CPTR(int32_t) bt,
    uint32_t pos,
    uint32_t page_size,
    uint32_t window) {
    const uint32_t eff = (window != 0u) ? (pos % window) : pos;
    return static_cast<uint32_t>(bt[eff / page_size]) * page_size + (eff % page_size);
}

__device__ __forceinline__ uint32_t glimmer_kv_slot_raw(
    G_CPTR(uint32_t) bt,
    uint32_t pos,
    uint32_t page_size,
    uint32_t window) {
    const uint32_t eff = (window != 0u) ? (pos % window) : pos;
    return bt[eff / page_size] * page_size + (eff % page_size);
}

// Compute 1/(1+exp(-x)) stably in fp32.
__device__ __forceinline__ float glimmer_sigmoid_f32(float x) {
    return hix2_kir::sigmoid_f32(x);
}

__device__ __forceinline__ void glimmer_unpack_i8_u32x4(
    g_u32x4 qv,
    float sc,
    float zp,
    uint32_t* out_h2 /* 8 words */) {
    const uint32_t words[4] = {qv[0], qv[1], qv[2], qv[3]};
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        const uint32_t pk = words[w];
        const int32_t q0 = static_cast<int8_t>(static_cast<uint8_t>(pk & 0xFFu));
        const int32_t q1 = static_cast<int8_t>(static_cast<uint8_t>((pk >> 8) & 0xFFu));
        const int32_t q2 = static_cast<int8_t>(static_cast<uint8_t>((pk >> 16) & 0xFFu));
        const int32_t q3 = static_cast<int8_t>(static_cast<uint8_t>(pk >> 24));
        out_h2[2u * w + 0u] = hix2_kir::pack_h2_bits_rtz(static_cast<float>(q0) * sc + zp, static_cast<float>(q1) * sc + zp);
        out_h2[2u * w + 1u] = hix2_kir::pack_h2_bits_rtz(static_cast<float>(q2) * sc + zp, static_cast<float>(q3) * sc + zp);
    }
}

__device__ __forceinline__ void glimmer_fetch_kv_group32_raw(
    G_CPTR(uint8_t) rec,
    uint32_t grp,
    uint32_t& out_meta,
    g_u32x4& out_qv0,
    g_u32x4& out_qv1) {
    out_meta = *reinterpret_cast<G_CPTR(uint32_t)>(rec + 128u + grp * 4u);
    G_CPTR(g_u32x4) qw4 = reinterpret_cast<G_CPTR(g_u32x4)>(rec + grp * 32u);
    out_qv0 = qw4[0];
    out_qv1 = qw4[1];
}

__device__ __forceinline__ void glimmer_dequant_kv_group32_from_raw(
    uint32_t meta,
    g_u32x4 qv0,
    g_u32x4 qv1,
    uint32_t* out_h2 /* 16 words */) {
    float sc = 0.0f, zp = 0.0f;
    hix2_kir::unpack_h2_word(meta, sc, zp);
    glimmer_unpack_i8_u32x4(qv0, sc, zp, out_h2);
    glimmer_unpack_i8_u32x4(qv1, sc, zp, out_h2 + 8);
}

// Decode a group of 32 int8 + (f16 scale, f16 zero) into 16 f16x2 words.
__device__ __forceinline__ void glimmer_dequant_kv_group32(
    G_CPTR(uint8_t) rec,
    uint32_t grp,
    uint32_t* out_h2 /* 16 words */) {
    uint32_t meta = 0u;
    g_u32x4 qv0, qv1;
    glimmer_fetch_kv_group32_raw(rec, grp, meta, qv0, qv1);
    glimmer_dequant_kv_group32_from_raw(meta, qv0, qv1, out_h2);
}

__device__ __forceinline__ void glimmer_apply_neox_rope_128(
    uint32_t tid, /* 0..63 */
    uint32_t pos,
    float theta,
    float& r0,
    float& r1) {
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

} // namespace

// ---------------------------------------------------------------------------
// 1. RMSNorm: out[t,:] = (resid ? resid[t,:] : 0) + rmsnorm(x[t,:], eps) * w
//    w_va holds effective float32 weights (1+w pre-baked if centered), or 0 => 1.0
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_rmsnorm_f16(Hix2GlimmerRmsNormArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;
    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + off;
    G_CPTR(float) w = reinterpret_cast<G_CPTR(float)>(a.w_va);
    G_CPTR(uint16_t) resid = reinterpret_cast<G_CPTR(uint16_t)>(a.resid_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + off;
    __shared__ float s_red[8];

    if ((a.hidden & 7u) == 0u && ((a.x_va | a.out_va | a.resid_va | a.w_va) & 15u) == 0u) {
        const uint32_t n_u4 = a.hidden >> 3;
        G_CPTR(uint4) x4 = reinterpret_cast<G_CPTR(uint4)>(x);
        G_CPTR(uint4) r4 = (resid != nullptr) ? reinterpret_cast<G_CPTR(uint4)>(resid + off) : nullptr;
        G_CPTR(float4) w4 = (w != nullptr) ? reinterpret_cast<G_CPTR(float4)>(w) : nullptr;
        G_PTR(uint4) o4 = reinterpret_cast<G_PTR(uint4)>(out);

        float sq = 0.0f;
        for (uint32_t i = tid; i < n_u4; i += 256u) {
            const uint4 xv4 = x4[i];
            const float2 a0 = __half22float2(__builtin_bit_cast(__half2, xv4.x));
            const float2 a1 = __half22float2(__builtin_bit_cast(__half2, xv4.y));
            const float2 a2 = __half22float2(__builtin_bit_cast(__half2, xv4.z));
            const float2 a3 = __half22float2(__builtin_bit_cast(__half2, xv4.w));
            sq += a0.x * a0.x + a0.y * a0.y + a1.x * a1.x + a1.y * a1.y +
                  a2.x * a2.x + a2.y * a2.y + a3.x * a3.x + a3.y * a3.y;
        }
        const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(a.hidden) + a.eps);

        for (uint32_t i = tid; i < n_u4; i += 256u) {
            const uint4 xv4 = x4[i];
            uint4 rv4 = make_uint4(0u, 0u, 0u, 0u);
            if (r4 != nullptr) rv4 = r4[i];
            float4 wa = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 wb = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (w4 != nullptr) {
                wa = w4[i * 2u + 0u];
                wb = w4[i * 2u + 1u];
            }
            uint32_t pk[4];
            {
                const float2 xv = __half22float2(__builtin_bit_cast(__half2, xv4.x));
                const float2 rv = (r4 != nullptr) ? __half22float2(__builtin_bit_cast(__half2, rv4.x)) : make_float2(0.0f, 0.0f);
                pk[0] = hix2_kir::pack_h2_bits_rn((xv.x * inv) * wa.x + rv.x, (xv.y * inv) * wa.y + rv.y);
            }
            {
                const float2 xv = __half22float2(__builtin_bit_cast(__half2, xv4.y));
                const float2 rv = (r4 != nullptr) ? __half22float2(__builtin_bit_cast(__half2, rv4.y)) : make_float2(0.0f, 0.0f);
                pk[1] = hix2_kir::pack_h2_bits_rn((xv.x * inv) * wa.z + rv.x, (xv.y * inv) * wa.w + rv.y);
            }
            {
                const float2 xv = __half22float2(__builtin_bit_cast(__half2, xv4.z));
                const float2 rv = (r4 != nullptr) ? __half22float2(__builtin_bit_cast(__half2, rv4.z)) : make_float2(0.0f, 0.0f);
                pk[2] = hix2_kir::pack_h2_bits_rn((xv.x * inv) * wb.x + rv.x, (xv.y * inv) * wb.y + rv.y);
            }
            {
                const float2 xv = __half22float2(__builtin_bit_cast(__half2, xv4.w));
                const float2 rv = (r4 != nullptr) ? __half22float2(__builtin_bit_cast(__half2, rv4.w)) : make_float2(0.0f, 0.0f);
                pk[3] = hix2_kir::pack_h2_bits_rn((xv.x * inv) * wb.z + rv.x, (xv.y * inv) * wb.w + rv.y);
            }
            o4[i] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq += v * v;
    }
    const float inv = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_red) / static_cast<float>(a.hidden) + a.eps);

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
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_post_add_rmsnorm_f16(Hix2GlimmerPostAddRmsNormArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;
    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + off;
    G_CPTR(float) wp = reinterpret_cast<G_CPTR(float)>(a.w_post_va);
    G_PTR(uint16_t) resid = reinterpret_cast<G_PTR(uint16_t)>(a.resid_va) + off;
    G_CPTR(float) wn = reinterpret_cast<G_CPTR(float)>(a.w_next_va);
    G_PTR(uint16_t) out_next = reinterpret_cast<G_PTR(uint16_t)>(a.out_next_va) + off;
    __shared__ float s_red[8];

    float sq1 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq1 += v * v;
    }
    const float inv1 = rsqrtf(hix2_kir::block_sum_f32<256>(sq1, tid, s_red) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wp_v = (wp != nullptr) ? wp[h] : 1.0f;
        const float y = hix2_h_bits2f(x[h]) * inv1 * wp_v + hix2_h_bits2f(resid[h]);
        const uint16_t yb = hix2_f2h_bits(y);
        resid[h] = yb;
        const float yf = hix2_h_bits2f(yb);
        sq2 += yf * yf;
    }
    const float inv2 = rsqrtf(hix2_kir::block_sum_f32<256>(sq2, tid, s_red) / static_cast<float>(a.hidden) + a.eps_next);

    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wn_v = (wn != nullptr) ? wn[h] : 1.0f;
        const float n = hix2_h_bits2f(resid[h]) * inv2 * wn_v;
        out_next[h] = hix2_f2h_bits(n);
    }
}

// ---------------------------------------------------------------------------
// 3. QK-Norm + q_scale (3.87) + optional NeoX RoPE + Paged KV commit (FP16 / INT8_PER32)
//    Grid: (m_tokens, num_q_heads + num_kv_heads, 1), Block: (64, 1, 1)
//    head_dim must be 128.
// ---------------------------------------------------------------------------
template <bool SeparateRopePos>
__device__ __forceinline__ void glimmer_qk_prep_run(const Hix2GlimmerQkPrepArgs& a, uint64_t rope_pos_va) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= a.m_tokens || by >= (a.num_q_heads + a.num_kv_heads) || a.head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint32_t pos = SeparateRopePos
        ? (a.pos_start + t)
        : ((a.batch_pos_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint32_t)>(a.batch_pos_va)[t]
            : (a.pos_start + t));
    const uint32_t rope_pos = (SeparateRopePos && rope_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(rope_pos_va)[t]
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
        glimmer_apply_neox_rope_128(tid, rope_pos, a.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
    } else {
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
            G_PTR(uint16_t) k_dst = reinterpret_cast<G_PTR(uint16_t)>(a.kv_pool_va) + dst_off;
            G_PTR(uint16_t) v_dst = k_dst + pool_stride;
            k_dst[idx0] = hix2_f2h_bits(r0);
            k_dst[idx1] = hix2_f2h_bits(r1);
            v_dst[idx0] = v_in[idx0];
            v_dst[idx1] = v_in[idx1];
        } else {
            constexpr uint64_t kRecBytes = 144ull; // 128 i8 + 4 * (f16 scale + f16 zero)
            const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + intra_rec;
            G_PTR(uint8_t) k_rec = reinterpret_cast<G_PTR(uint8_t)>(a.kv_pool_va) + k_rec_idx * kRecBytes;
            G_PTR(uint8_t) v_rec = k_rec + pool_recs * kRecBytes;
            hix2_kv_quant_group32_write(r0, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane), 128u, k_rec);
            hix2_kv_quant_group32_write(r1, static_cast<uint32_t>(wave) + 2u, static_cast<uint32_t>(lane), 128u, k_rec);
            const float v0 = hix2_h_bits2f(v_in[idx0]);
            const float v1 = hix2_h_bits2f(v_in[idx1]);
            hix2_kv_quant_group32_write(v0, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane), 128u, v_rec);
            hix2_kv_quant_group32_write(v1, static_cast<uint32_t>(wave) + 2u, static_cast<uint32_t>(lane), 128u, v_rec);
        }
    }
}

extern "C" __global__ __launch_bounds__(64)
void hix2_glimmer_qk_prep_f16(Hix2GlimmerQkPrepArgs a) {
    glimmer_qk_prep_run<false>(a, 0ull);
}

extern "C" __global__ __launch_bounds__(64)
void hix2_glimmer_qk_prep_onepass_f16(Hix2GlimmerQkPrepOnePassArgs a) {
    glimmer_qk_prep_run<true>(a.base, a.rope_pos_va);
}

// ---------------------------------------------------------------------------
// 4. Split-K GQA Decode Attention (supports G <= 16, head_dim = 128, FP16 & INT8_PER32)
//    Grid: (n_splits, n_kv, m_tokens), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
namespace {

template <bool KvInt8, bool HasIntraMask = false>
__device__ __forceinline__ void glimmer_attn_split_run(const Hix2GlimmerAttnArgs& a, uint64_t intra_mask_va = 0ull, uint64_t rope_pos_va = 0ull) {
    const uint32_t split = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t = static_cast<uint32_t>(blockIdx.z);
    if (t >= a.m_tokens || kvh >= a.n_kv || split >= a.n_splits || a.head_dim != 128u) return;
    if constexpr (HasIntraMask) {
        if (a.m_tokens > 64u) return;
    }

    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || G > 16u) return;
    const uint32_t n_passes = (G + 7u) / 8u; // 1 for G<=8, 2 for G=16

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(a.batch_pos_va)[t]
        : (a.start_pos + t);
    const uint32_t q_pos = (HasIntraMask && rope_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(rope_pos_va)[t]
        : pos;
    G_CPTR(int32_t) bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<G_CPTR(int32_t)>(reinterpret_cast<G_CPTR(uint64_t)>(a.batch_bt_va)[t])
        : reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);

    const uint32_t lo = (a.window != 0u && q_pos + 1u > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint32_t end_pos = HasIntraMask ? (a.start_pos + a.m_tokens) : (pos + 1u);
    const uint32_t len = (end_pos > lo) ? (end_pos - lo) : 0u;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(end_pos, c0 + chunk);
    const uint64_t row_mask = (HasIntraMask && intra_mask_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint64_t)>(intra_mask_va)[t]
        : 0ull;
    const float scale_l2 = rsqrtf(128.0f) * HIX2_LOG2E;

    G_CPTR(uint16_t) q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_PTR(float) partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window;

    __shared__ __attribute__((aligned(16))) uint16_t Qs[16 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];
    __shared__ __attribute__((aligned(16))) uint32_t Vs_p2[16 * 132];

    // Load G x 128 Q heads (G * 16 chunks of 8 halves = 16 bytes)
    for (uint32_t i = tid; i < G * 16u; i += 256u) {
        const uint32_t row = i >> 4;
        const uint32_t ch = i & 15u;
        *reinterpret_cast<g_u32x4*>(&Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<G_CPTR(g_u32x4)>(q + (static_cast<uint64_t>(t) * a.n_q + kvh * G + row) * 128u + ch * 8u);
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

        auto fetch_i8_raw = [&](uint32_t t0, uint32_t& meta, g_u32x4& qv0, g_u32x4& qv1) __attribute__((always_inline)) {
            meta = 0u;
            qv0 = {0u, 0u, 0u, 0u};
            qv1 = {0u, 0u, 0u, 0u};
            const uint32_t kp = t0 + key;
            if (kp < c1) {
                const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kvh) * a.page_size + sl;
                G_CPTR(uint8_t) rec = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va) +
                    (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                glimmer_fetch_kv_group32_raw(rec, grp, meta, qv0, qv1);
            }
        };

        uint32_t cur_meta = 0u;
        g_u32x4 cur_qv0 = {0u, 0u, 0u, 0u}, cur_qv1 = {0u, 0u, 0u, 0u};
        if (c0 < c1) {
            fetch_i8_raw(c0, cur_meta, cur_qv0, cur_qv1);
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
            uint32_t words[16];
            glimmer_dequant_kv_group32_from_raw(cur_meta, cur_qv0, cur_qv1, words);
            uint32_t nxt_meta = 0u;
            g_u32x4 nxt_qv0 = {0u, 0u, 0u, 0u}, nxt_qv1 = {0u, 0u, 0u, 0u};
            if (tile0 + 32u < c1) {
                fetch_i8_raw(tile0 + 32u, nxt_meta, nxt_qv0, nxt_qv1);
            }

            if (tile0 > c0) hix2_kir::kir_lds_barrier();
            if (!is_v) {
                uint32_t* k_dst = reinterpret_cast<uint32_t*>(&Ks[key * 136u + grp * 32u]);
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
                    const uint32_t recv = hix2_kir::shfl_xor_u32<4>(send);
                    const uint32_t ev = even_key ? words[w] : recv;
                    const uint32_t od = even_key ? recv : words[8u + w];
                    const uint32_t p0 = __builtin_amdgcn_perm(od, ev, 0x05040100u);
                    const uint32_t p1 = __builtin_amdgcn_perm(od, ev, 0x07060302u);
                    Vs_p2[k_pair * 132u + d_base + 2u * w + 0u] = p0;
                    Vs_p2[k_pair * 132u + d_base + 2u * w + 1u] = p1;
                }
            }
            hix2_kir::kir_lds_barrier();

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
                #pragma unroll 1
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const g_u32x4 qv = *reinterpret_cast<const g_u32x4*>(&Qs[qh_loc * 136u + c * 8u]);
                    const g_u32x4 kv = *reinterpret_cast<const g_u32x4*>(&Ks[lane * 136u + c * 8u]);
                    s = hix2_kir::kir_dot2_f16(qv[0], kv[0], s);
                    s = hix2_kir::kir_dot2_f16(qv[1], kv[1], s);
                    s = hix2_kir::kir_dot2_f16(qv[2], kv[2], s);
                    s = hix2_kir::kir_dot2_f16(qv[3], kv[3], s);
                }
                s = valid ? (s * scale_l2) : -INFINITY;
                const float m_new = fmaxf(m_run[p], hix2_kir::wave_max_f32(s));
                const bool live = (m_new != -INFINITY);
                const float corr = live ? hw_exp2_f32(m_run[p] - m_new) : 1.0f;
                const float pw = (valid && live) ? hw_exp2_f32(s - m_new) : 0.0f;
                const uint32_t ph = static_cast<uint32_t>(hix2_f2h_bits(pw));
                l_run[p] = l_run[p] * corr + hix2_kir::wave_sum_f32(hix2_h_bits2f(static_cast<uint16_t>(ph)));
                m_run[p] = m_new;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
                const uint32_t ph_peer = hix2_kir::shfl_xor_u32<1>(ph);
                const uint32_t p_pk = ((lane & 1u) == 0u) ? (ph | (ph_peer << 16)) : 0u;
                #pragma unroll 1
                for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
                    const uint32_t pp = __builtin_amdgcn_readlane(p_pk, k2 * 2u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        acc[p][j] = hix2_kir::kir_dot2_f16(pp, Vs_p2[k2 * 132u + lane + 32u * j], acc[p][j]);
                    }
                }
            }
            cur_meta = nxt_meta;
            cur_qv0 = nxt_qv0;
            cur_qv1 = nxt_qv1;
        }
    } else {
        const uint64_t pool_stride = pool_recs * 128u;
        G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_pool_va);
        const uint32_t pair = tid >> 4;
        const uint32_t ch = tid & 15u;

        auto fetch_f16_raw = [&](uint32_t t0, g_u32x4 (&k_out)[2], g_u32x4 (&v_out)[2]) __attribute__((always_inline)) {
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t key = pair + 16u * u;
                k_out[u] = {0u, 0u, 0u, 0u};
                v_out[u] = {0u, 0u, 0u, 0u};
                const uint32_t kp = t0 + key;
                if (kp < c1) {
                    const uint32_t eff = (a.window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * 128u + ch * 8u;
                    k_out[u] = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + k_off);
                    v_out[u] = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + k_off + pool_stride);
                }
            }
        };

        g_u32x4 cur_k[2], cur_v[2];
        if (c0 < c1) {
            fetch_f16_raw(c0, cur_k, cur_v);
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
            g_u32x4 nxt_k[2], nxt_v[2];
            if (tile0 + 32u < c1) {
                fetch_f16_raw(tile0 + 32u, nxt_k, nxt_v);
            }
            if (tile0 > c0) hix2_kir::kir_lds_barrier();
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                const uint32_t key = pair + 16u * u;
                *reinterpret_cast<g_u32x4*>(&Ks[key * 136u + ch * 8u]) = cur_k[u];
                const uint32_t peer_base = key >> 1; // wait: pair=tid>>4, so pair^1 is tid^16
                const bool ev_k = ((key & 1u) == 0u);
                const uint32_t k_pair = key >> 1;
                const uint32_t d_base = ch * 8u + (ev_k ? 0u : 4u);
                #pragma unroll
                for (uint32_t w = 0u; w < 2u; ++w) {
                    const uint32_t my_w = ev_k ? cur_v[u][2u + w] : cur_v[u][w];
                    const uint32_t recv = hix2_kir::shfl_xor_u32<16>(my_w);
                    const uint32_t ev = ev_k ? cur_v[u][w] : recv;
                    const uint32_t od = ev_k ? recv : cur_v[u][2u + w];
                    Vs_p2[k_pair * 132u + d_base + 2u * w + 0u] = __builtin_amdgcn_perm(od, ev, 0x05040100u);
                    Vs_p2[k_pair * 132u + d_base + 2u * w + 1u] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
                }
                (void)peer_base;
            }
            hix2_kir::kir_lds_barrier();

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
                #pragma unroll 1
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const g_u32x4 qv = *reinterpret_cast<const g_u32x4*>(&Qs[qh_loc * 136u + c * 8u]);
                    const g_u32x4 kv = *reinterpret_cast<const g_u32x4*>(&Ks[lane * 136u + c * 8u]);
                    s = hix2_kir::kir_dot2_f16(qv[0], kv[0], s);
                    s = hix2_kir::kir_dot2_f16(qv[1], kv[1], s);
                    s = hix2_kir::kir_dot2_f16(qv[2], kv[2], s);
                    s = hix2_kir::kir_dot2_f16(qv[3], kv[3], s);
                }
                s = valid ? (s * scale_l2) : -INFINITY;
                const float m_new = fmaxf(m_run[p], hix2_kir::wave_max_f32(s));
                const bool live = (m_new != -INFINITY);
                const float corr = live ? hw_exp2_f32(m_run[p] - m_new) : 1.0f;
                const float pw = (valid && live) ? hw_exp2_f32(s - m_new) : 0.0f;
                const uint32_t ph = static_cast<uint32_t>(hix2_f2h_bits(pw));
                l_run[p] = l_run[p] * corr + hix2_kir::wave_sum_f32(hix2_h_bits2f(static_cast<uint16_t>(ph)));
                m_run[p] = m_new;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
                const uint32_t ph_peer = hix2_kir::shfl_xor_u32<1>(ph);
                const uint32_t p_pk = ((lane & 1u) == 0u) ? (ph | (ph_peer << 16)) : 0u;
                #pragma unroll 1
                for (uint32_t k2 = 0u; k2 < 16u; ++k2) {
                    const uint32_t pp = __builtin_amdgcn_readlane(p_pk, k2 * 2u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        acc[p][j] = hix2_kir::kir_dot2_f16(pp, Vs_p2[k2 * 132u + lane + 32u * j], acc[p][j]);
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
            G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + out_off;
            G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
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
            G_PTR(float) po = partial + ((static_cast<uint64_t>(t) * a.n_q + h) * a.n_splits + split) * 130u;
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

} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_split_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_split_run<false, false>(a, 0ull);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_split_i8(Hix2GlimmerAttnArgs a) {
    glimmer_attn_split_run<true, false>(a, 0ull);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_split_masked_f16(Hix2GlimmerAttnMaskedArgs a) {
    glimmer_attn_split_run<false, true>(a.base, a.intra_mask_va, a.rope_pos_va);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_split_masked_i8(Hix2GlimmerAttnMaskedArgs a) {
    glimmer_attn_split_run<true, true>(a.base, a.intra_mask_va, a.rope_pos_va);
}

// ---------------------------------------------------------------------------
// 5. Split-K Attention Combine + Elementwise Sigmoid Gate
//    Grid: (m_tokens, n_q, 1), Block: (32, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(32)
void hix2_glimmer_attn_combine_f16(Hix2GlimmerAttnArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t h = static_cast<uint32_t>(blockIdx.y);
    if (t >= a.m_tokens || h >= a.n_q || a.head_dim != 128u) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t ns = a.n_splits;
    G_CPTR(float) ps = reinterpret_cast<G_CPTR(float)>(a.partial_va) +
                       (static_cast<uint64_t>(t) * a.n_q + h) * ns * 130u;

    float mx = -INFINITY;
    for (uint32_t s = 0u; s < ns; ++s) {
        mx = fmaxf(mx, ps[s * 130u]);
    }
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = ps[s * 130u];
        if (ms == -INFINITY) continue;
        const float w = hw_exp2_f32((ms - mx) * HIX2_LOG2E);
        l += w * ps[s * 130u + 1u];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            acc[j] += w * ps[s * 130u + 2u + lane + 32u * j];
        }
    }

    const uint64_t out_off = (static_cast<uint64_t>(t) * a.n_q + h) * 128u;
    G_PTR(uint16_t) op = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) + out_off;
    G_CPTR(uint16_t) gp = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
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
// 6. Tiled Prefill & Split-K Verify Attention
//    (RDNA3 WMMA 2-CTA/CU shared-KV & high-reuse BQ=8 + RDNA2 Wave32 DOT2)
//    Grid: (ceil(M / (TileRows / G)), n_kv, SplitK ? n_splits : 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
namespace {

constexpr uint32_t kGTKeys = 32u;
constexpr uint32_t kGTHd = 128u;

template <bool KvInt8, bool UseWmma, bool SplitK, uint32_t TileRows = 64u>
__device__ __forceinline__ void glimmer_attn_tiled_run(const Hix2GlimmerAttnArgs& a) {
    if (a.head_dim != kGTHd || a.n_kv == 0u) return;
    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || (TileRows % G) != 0u) return;

    const uint32_t BQ = TileRows / G;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * BQ;
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t M = a.m_tokens;
    if (t0 >= M || kvh >= a.n_kv) return;

    const uint32_t split = SplitK ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t ns = (SplitK && a.n_splits > 1u) ? a.n_splits : 1u;
    if (SplitK && split >= ns) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t start_pos = a.start_pos;
    const uint32_t window = a.window;
    const float scale = rsqrtf(static_cast<float>(kGTHd));

    G_CPTR(uint16_t) q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_CPTR(uint16_t) gate = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va);
    G_PTR(uint16_t) out = reinterpret_cast<G_PTR(uint16_t)>(a.out_va);
    G_CPTR(int32_t) bt = reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint32_t ring = (a.kv_ring_slots != 0u) ? a.kv_ring_slots : window;

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = (t0 + BQ < M ? t0 + BQ : M) - 1u;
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

#if defined(HIX2_RDNA3)
    if constexpr (UseWmma) {
        constexpr uint32_t kWaves = TileRows / 16u;
        constexpr uint32_t kThreads = kWaves * 32u;
        constexpr uint32_t kDV = 40u;
        static_assert(TileRows == 64u || TileRows == 128u, "TileRows must be 64 or 128");
        __shared__ __attribute__((aligned(16))) uint16_t Qs[TileRows * 128u];
        __shared__ __attribute__((aligned(16))) union {
            uint16_t Ks[32u * 128u];
            uint16_t Vt[128u * kDV];
        } KV_lds;
        __shared__ __attribute__((aligned(16))) uint16_t sP[kWaves][16u * kDV];

        for (uint32_t c = tid; c < TileRows * 16u; c += kThreads) {
            const uint32_t row = c >> 4;
            const uint32_t ch = c & 15u;
            const uint32_t tk = t0 + row / G;
            const uint32_t hd = kvh * G + row % G;
            g_u32x4 v = {0u, 0u, 0u, 0u};
            if (tk < M) {
                v = *reinterpret_cast<G_CPTR(g_u32x4)>(q + (static_cast<uint64_t>(tk) * a.n_q + hd) * kGTHd + ch * 8u);
            }
            *reinterpret_cast<g_u32x4*>(&Qs[row * 128u + (ch ^ (row & 7u)) * 8u]) = v;
        }

        const int wave = static_cast<int>(tid >> 5);
        const int lane = static_cast<int>(tid & 31u);
        const uint32_t row_base = static_cast<uint32_t>(wave) * 16u;
        const int lane_rc = lane & 15;
        const int col = hix2_wmma_col(lane);
        const float scale_l2 = scale * HIX2_LOG2E;

        hix2_f32x8 o_acc[8];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        float m_run[8];
        float l_run[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m_run[i] = -INFINITY;
            l_run[i] = 0.0f;
        }

        auto run_qkt = [&](hix2_f32x8 (&s_acc)[2]) __attribute__((always_inline)) {
            s_acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            s_acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint32_t q_row = row_base + static_cast<uint32_t>(lane_rc);
            #pragma nounroll
            for (uint32_t kt = 0u; kt < kGTHd; kt += 16u) {
                const uint32_t ch_lo = kt >> 3;
                const uint32_t ch_hi = ch_lo + 1u;
                const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&Qs[q_row * 128u + (ch_lo ^ (q_row & 7u)) * 8u]);
                const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&Qs[q_row * 128u + (ch_hi ^ (q_row & 7u)) * 8u]);
                const hix2_f16x16 qf = hix2_wmma_pack_f16x16(q_lo, q_hi);
                #pragma unroll
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const uint32_t k_row = ki * 16u + static_cast<uint32_t>(lane_rc);
                    const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&KV_lds.Ks[k_row * 128u + (ch_lo ^ (k_row & 7u)) * 8u]);
                    const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&KV_lds.Ks[k_row * 128u + (ch_hi ^ (k_row & 7u)) * 8u]);
                    s_acc[ki] = hix2_wmma_f32_f16(qf, hix2_wmma_pack_f16x16(k_lo, k_hi), s_acc[ki]);
                }
            }
        };

        auto run_softmax = [&](uint32_t tile0, const hix2_f32x8 (&s_acc)[2]) __attribute__((always_inline)) {
            const uint32_t kp0 = tile0 + static_cast<uint32_t>(col);
            const uint32_t kp1 = kp0 + 16u;
            uint32_t ph_pair[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row_loc = hix2_wmma_row(lane, i);
                const uint32_t rr = row_base + static_cast<uint32_t>(row_loc);
                const uint32_t r_tok = t0 + rr / G;
                const uint32_t r_pos = start_pos + r_tok;
                const uint32_t r_lo = (window != 0u && r_pos + 1u > window) ? (r_pos + 1u - window) : 0u;
                const bool r_ok = (r_tok < M);
                const bool v0 = r_ok && (kp0 < c1) && (kp0 <= r_pos) && (kp0 >= r_lo);
                const bool v1 = r_ok && (kp1 < c1) && (kp1 <= r_pos) && (kp1 >= r_lo);
                const float s0 = v0 ? (s_acc[0][i] * scale_l2) : -INFINITY;
                const float s1 = v1 ? (s_acc[1][i] * scale_l2) : -INFINITY;
                float mx = fmaxf(s0, s1);
                mx = fmaxf(mx, hix2_kir::shfl_xor_f32<1>(mx));
                mx = fmaxf(mx, hix2_kir::shfl_xor_f32<2>(mx));
                mx = fmaxf(mx, hix2_kir::shfl_xor_f32<4>(mx));
                mx = fmaxf(mx, hix2_kir::shfl_xor_f32<8>(mx));

                uint16_t ph0 = 0u;
                uint16_t ph1 = 0u;
                if (mx != -INFINITY) {
                    const float m_new = fmaxf(m_run[i], mx);
                    const float corr = (m_run[i] == -INFINITY) ? 0.0f : hw_exp2_f32(m_run[i] - m_new);
                    const float p0 = v0 ? hw_exp2_f32(s0 - m_new) : 0.0f;
                    const float p1 = v1 ? hw_exp2_f32(s1 - m_new) : 0.0f;
                    ph0 = hix2_f2h_bits(p0);
                    ph1 = hix2_f2h_bits(p1);
                    float ls = hix2_h_bits2f(ph0) + hix2_h_bits2f(ph1);
                    ls += hix2_kir::shfl_xor_f32<1>(ls);
                    ls += hix2_kir::shfl_xor_f32<2>(ls);
                    ls += hix2_kir::shfl_xor_f32<4>(ls);
                    ls += hix2_kir::shfl_xor_f32<8>(ls);
                    l_run[i] = l_run[i] * corr + ls;
                    m_run[i] = m_new;
                    #pragma unroll
                    for (int ni = 0; ni < 8; ++ni) o_acc[ni][i] *= corr;
                }
                ph_pair[i] = static_cast<uint32_t>(ph0) | (static_cast<uint32_t>(ph1) << 16);
            }
            // Flush sP writes after all shfl_xor reductions so ds_swizzle never stalls on lgkmcnt.
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row_loc = hix2_wmma_row(lane, i);
                sP[wave][row_loc * static_cast<int>(kDV) + col] = static_cast<uint16_t>(ph_pair[i]);
                sP[wave][row_loc * static_cast<int>(kDV) + 16 + col] = static_cast<uint16_t>(ph_pair[i] >> 16);
            }
        };

        auto run_pv = [&]() __attribute__((always_inline)) {
            #pragma nounroll
            for (int ki = 0; ki < 2; ++ki) {
                const v4u32 p_lo = *reinterpret_cast<const v4u32*>(&sP[wave][lane_rc * static_cast<int>(kDV) + ki * 16]);
                const v4u32 p_hi = *reinterpret_cast<const v4u32*>(&sP[wave][lane_rc * static_cast<int>(kDV) + ki * 16 + 8]);
                const hix2_f16x16 pf = hix2_wmma_pack_f16x16(p_lo, p_hi);
                #pragma unroll
                for (int ng = 0; ng < 2; ++ng) {
                    v4u32 v_lo[4], v_hi[4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int d_row = (ng * 4 + s) * 16 + lane_rc;
                        v_lo[s] = *reinterpret_cast<const v4u32*>(&KV_lds.Vt[d_row * static_cast<int>(kDV) + ki * 16]);
                        v_hi[s] = *reinterpret_cast<const v4u32*>(&KV_lds.Vt[d_row * static_cast<int>(kDV) + ki * 16 + 8]);
                    }
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        o_acc[ng * 4 + s] = hix2_wmma_f32_f16(pf, hix2_wmma_pack_f16x16(v_lo[s], v_hi[s]), o_acc[ng * 4 + s]);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        };

        auto run_prefetched_tiles = [&](auto& k_buf, auto&& fetch_kv, auto&& store_k, auto&& store_vt) __attribute__((always_inline)) {
            if (c0 < c1) fetch_kv(c0, false, k_buf);
            for (uint32_t tile0 = c0; tile0 < c1; tile0 += kGTKeys) {
                if (tile0 > c0) hix2_kir::kir_lds_barrier();
                store_k(k_buf);
                hix2_kir::kir_lds_barrier();

                __remove_reference_t(decltype(k_buf)) v_buf{};
                fetch_kv(tile0, true, v_buf);

                hix2_f32x8 s_acc[2];
                run_qkt(s_acc);
                run_softmax(tile0, s_acc);

                hix2_kir::kir_lds_barrier();
                store_vt(v_buf);
                hix2_kir::kir_lds_barrier();

                if (tile0 + kGTKeys < c1) fetch_kv(tile0 + kGTKeys, false, k_buf);
                run_pv();
            }
        };

        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            if constexpr (kThreads == 128u) {
                const uint32_t key = tid >> 2;
                const uint32_t grp = tid & 3u;
                const bool even_key = ((key & 1u) == 0u);

                struct Raw128 {
                    uint32_t meta;
                    g_u32x4 qv0;
                    g_u32x4 qv1;
                };
                auto fetch_raw = [&](uint32_t t_base, bool is_v, Raw128& dst) __attribute__((always_inline)) {
                    dst.meta = 0u;
                    dst.qv0 = {0u, 0u, 0u, 0u};
                    dst.qv1 = {0u, 0u, 0u, 0u};
                    const uint32_t kp = t_base + key;
                    if (kp < c1) {
                        const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                        const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                        const uint32_t sl = eff % a.page_size;
                        const uint64_t rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                            static_cast<uint64_t>(kvh) * a.page_size + sl + (is_v ? pool_recs : 0ull);
                        G_CPTR(uint8_t) rec = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va) + rec_idx * kRecBytes;
                        glimmer_fetch_kv_group32_raw(rec, grp, dst.meta, dst.qv0, dst.qv1);
                    }
                };
                auto store_k = [&](const Raw128& src) __attribute__((always_inline)) {
                    uint32_t words[16];
                    glimmer_dequant_kv_group32_from_raw(src.meta, src.qv0, src.qv1, words);
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t ch = grp * 4u + s;
                        const g_u32x4 kw = { words[4u * s + 0u], words[4u * s + 1u], words[4u * s + 2u], words[4u * s + 3u] };
                        *reinterpret_cast<g_u32x4*>(&KV_lds.Ks[key * 128u + (ch ^ (key & 7u)) * 8u]) = kw;
                    }
                };
                auto store_vt = [&](const Raw128& src) __attribute__((always_inline)) {
                    uint32_t words[16];
                    glimmer_dequant_kv_group32_from_raw(src.meta, src.qv0, src.qv1, words);
                    const uint32_t d_base = grp * 32u + (even_key ? 0u : 16u);
                    const uint32_t k_base = key & ~1u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        const uint32_t send = even_key ? words[8u + w] : words[w];
                        const uint32_t recv = hix2_kir::shfl_xor_u32<4>(send);
                        const uint32_t ev = even_key ? words[w] : recv;
                        const uint32_t od = even_key ? recv : words[8u + w];
                        *reinterpret_cast<uint32_t*>(&KV_lds.Vt[(d_base + 2u * w + 0u) * kDV + k_base]) =
                            __builtin_amdgcn_perm(od, ev, 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&KV_lds.Vt[(d_base + 2u * w + 1u) * kDV + k_base]) =
                            __builtin_amdgcn_perm(od, ev, 0x07060302u);
                    }
                };

                Raw128 k_raw{};
                run_prefetched_tiles(k_raw, fetch_raw, store_k, store_vt);
            } else {
                const uint32_t key = tid >> 3;
                const uint32_t oct = tid & 7u;
                const uint32_t grp = oct >> 1;
                const bool even_key = ((key & 1u) == 0u);

                struct Raw256 {
                    uint32_t meta;
                    g_u32x4 qv;
                };
                auto fetch_raw = [&](uint32_t t_base, bool is_v, Raw256& dst) __attribute__((always_inline)) {
                    dst.meta = 0u;
                    dst.qv = {0u, 0u, 0u, 0u};
                    const uint32_t kp = t_base + key;
                    if (kp < c1) {
                        const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                        const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                        const uint32_t sl = eff % a.page_size;
                        const uint64_t rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                            static_cast<uint64_t>(kvh) * a.page_size + sl + (is_v ? pool_recs : 0ull);
                        G_CPTR(uint8_t) rec = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va) + rec_idx * kRecBytes;
                        dst.meta = *reinterpret_cast<G_CPTR(uint32_t)>(rec + 128u + grp * 4u);
                        dst.qv = *reinterpret_cast<G_CPTR(g_u32x4)>(rec + oct * 16u);
                    }
                };
                auto store_k = [&](const Raw256& src) __attribute__((always_inline)) {
                    float sc = 0.0f, zp = 0.0f;
                    hix2_kir::unpack_h2_word(src.meta, sc, zp);
                    uint32_t words[8];
                    glimmer_unpack_i8_u32x4(src.qv, sc, zp, words);
                    #pragma unroll
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t ch = oct * 2u + s;
                        const g_u32x4 kw = { words[4u * s + 0u], words[4u * s + 1u], words[4u * s + 2u], words[4u * s + 3u] };
                        *reinterpret_cast<g_u32x4*>(&KV_lds.Ks[key * 128u + (ch ^ (key & 7u)) * 8u]) = kw;
                    }
                };
                auto store_vt = [&](const Raw256& src) __attribute__((always_inline)) {
                    float sc = 0.0f, zp = 0.0f;
                    hix2_kir::unpack_h2_word(src.meta, sc, zp);
                    uint32_t words[8];
                    glimmer_unpack_i8_u32x4(src.qv, sc, zp, words);
                    const uint32_t d_base = oct * 16u + (even_key ? 0u : 8u);
                    const uint32_t k_base = key & ~1u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; ++w) {
                        const uint32_t send = even_key ? words[4u + w] : words[w];
                        const uint32_t recv = hix2_kir::shfl_xor_u32<8>(send);
                        const uint32_t ev = even_key ? words[w] : recv;
                        const uint32_t od = even_key ? recv : words[4u + w];
                        *reinterpret_cast<uint32_t*>(&KV_lds.Vt[(d_base + 2u * w + 0u) * kDV + k_base]) =
                            __builtin_amdgcn_perm(od, ev, 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&KV_lds.Vt[(d_base + 2u * w + 1u) * kDV + k_base]) =
                            __builtin_amdgcn_perm(od, ev, 0x07060302u);
                    }
                };

                Raw256 k_raw{};
                run_prefetched_tiles(k_raw, fetch_raw, store_k, store_vt);
            }
        } else {
            const uint64_t pool_stride = pool_recs * kGTHd;
            G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_pool_va);
            constexpr uint32_t kPairsPerThr = (kThreads == 128u) ? 2u : 1u;
            const uint32_t pair = tid >> 4;
            const uint32_t ch = tid & 15u;

            struct RawF16 {
                g_u32x4 ev[kPairsPerThr];
                g_u32x4 od[kPairsPerThr];
            };
            auto fetch_f16 = [&](uint32_t t_base, bool is_v, RawF16& dst) __attribute__((always_inline)) {
                const uint64_t plane_off = is_v ? pool_stride : 0ull;
                #pragma unroll
                for (uint32_t p = 0u; p < kPairsPerThr; ++p) {
                    const uint32_t key_e = 2u * pair + p * 16u;
                    const uint32_t key_o = key_e + 1u;
                    dst.ev[p] = {0u, 0u, 0u, 0u};
                    dst.od[p] = {0u, 0u, 0u, 0u};
                    const uint32_t kp_e = t_base + key_e;
                    if (kp_e < c1) {
                        const uint32_t eff_e = (window != 0u) ? (kp_e % ring) : kp_e;
                        const uint32_t blk_e = static_cast<uint32_t>(bt[eff_e / a.page_size]);
                        const uint32_t sl_e = eff_e % a.page_size;
                        const uint64_t off_e = static_cast<uint64_t>(blk_e) * 2u * pool_stride +
                            (static_cast<uint64_t>(kvh) * a.page_size + sl_e) * kGTHd + ch * 8u + plane_off;
                        dst.ev[p] = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + off_e);
                    }
                    const uint32_t kp_o = t_base + key_o;
                    if (kp_o < c1) {
                        const uint32_t eff_o = (window != 0u) ? (kp_o % ring) : kp_o;
                        const uint32_t blk_o = static_cast<uint32_t>(bt[eff_o / a.page_size]);
                        const uint32_t sl_o = eff_o % a.page_size;
                        const uint64_t off_o = static_cast<uint64_t>(blk_o) * 2u * pool_stride +
                            (static_cast<uint64_t>(kvh) * a.page_size + sl_o) * kGTHd + ch * 8u + plane_off;
                        dst.od[p] = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + off_o);
                    }
                }
            };
            auto store_k_f16 = [&](const RawF16& src) __attribute__((always_inline)) {
                #pragma unroll
                for (uint32_t p = 0u; p < kPairsPerThr; ++p) {
                    const uint32_t key_e = 2u * pair + p * 16u;
                    const uint32_t key_o = key_e + 1u;
                    *reinterpret_cast<g_u32x4*>(&KV_lds.Ks[key_e * 128u + (ch ^ (key_e & 7u)) * 8u]) = src.ev[p];
                    *reinterpret_cast<g_u32x4*>(&KV_lds.Ks[key_o * 128u + (ch ^ (key_o & 7u)) * 8u]) = src.od[p];
                }
            };
            auto store_vt_f16 = [&](const RawF16& src) __attribute__((always_inline)) {
                #pragma unroll
                for (uint32_t p = 0u; p < kPairsPerThr; ++p) {
                    const uint32_t k_base = 2u * pair + p * 16u;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t d0 = ch * 8u + 2u * j;
                        *reinterpret_cast<uint32_t*>(&KV_lds.Vt[d0 * kDV + k_base]) =
                            __builtin_amdgcn_perm(src.od[p][j], src.ev[p][j], 0x05040100u);
                        *reinterpret_cast<uint32_t*>(&KV_lds.Vt[(d0 + 1u) * kDV + k_base]) =
                            __builtin_amdgcn_perm(src.od[p][j], src.ev[p][j], 0x07060302u);
                    }
                }
            };

            RawF16 k_raw{};
            run_prefetched_tiles(k_raw, fetch_f16, store_k_f16, store_vt_f16);
        }

        const uint32_t d_col = static_cast<uint32_t>(col);
        G_PTR(float) partial = SplitK ? reinterpret_cast<G_PTR(float)>(a.partial_va) : static_cast<G_PTR(float)>(nullptr);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = row_base + static_cast<uint32_t>(hix2_wmma_row(lane, i));
            const uint32_t r_tok = t0 + rr / G;
            if (r_tok >= M) continue;
            const uint32_t r_head = kvh * G + rr % G;
            if constexpr (SplitK) {
                G_PTR(float) po = partial + ((static_cast<uint64_t>(r_tok) * a.n_q + r_head) * ns + split) * 130u;
                if (d_col == 0u) {
                    po[0] = (m_run[i] == -INFINITY) ? -INFINITY : (m_run[i] * 0.6931471805599453f);
                    po[1] = l_run[i];
                }
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const uint32_t d = static_cast<uint32_t>(ni) * 16u + d_col;
                    po[2u + d] = o_acc[ni][i];
                }
            } else {
                const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
                const uint64_t out_off = (static_cast<uint64_t>(r_tok) * a.n_q + r_head) * kGTHd;
                G_PTR(uint16_t) op = out + out_off;
                G_CPTR(uint16_t) gp = (gate != nullptr) ? (gate + out_off) : static_cast<G_CPTR(uint16_t)>(nullptr);
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const uint32_t d = static_cast<uint32_t>(ni) * 16u + d_col;
                    float val = hix2_round_f16_f(o_acc[ni][i] * inv_l);
                    if (gp != nullptr) {
                        val *= glimmer_sigmoid_f32(hix2_h_bits2f(gp[d]));
                    }
                    op[d] = hix2_f2h_bits(val);
                }
            }
        }
        return;
    }
#endif
    (void)UseWmma;
    constexpr uint32_t kGQKStride = kGTHd + 8u;
    constexpr uint32_t kGVtStride = hix2_kir::kTargetArch.has_wmma_f16 ? (kGTKeys + 8u) : (kGTKeys + 2u);
    constexpr uint32_t kGPStride = hix2_kir::kTargetArch.has_wmma_f16 ? (kGTKeys + 8u) : (kGTKeys + 2u);

    __shared__ __attribute__((aligned(16))) uint16_t Qs[TileRows * kGQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[kGTKeys * kGQKStride];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[kGTHd * kGVtStride];
    __shared__ __attribute__((aligned(16))) uint16_t Ps[TileRows * kGPStride];

    for (uint32_t c = tid; c < TileRows * 16u; c += 256u) {
        const uint32_t row = c >> 4;
        const uint32_t ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        g_u32x4 v = {0u, 0u, 0u, 0u};
        if (tk < M) {
            v = *reinterpret_cast<G_CPTR(g_u32x4)>(q + (static_cast<uint64_t>(tk) * a.n_q + hd) * kGTHd + ch * 8u);
        }
        *reinterpret_cast<g_u32x4*>(&Qs[row * kGQKStride + ch * 8u]) = v;
    }

    const uint32_t r = tid >> 2;
    const uint32_t g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = (tok < M) && (r < TileRows);
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kGTKeys) {
        hix2_kir::kir_lds_barrier();
        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            const bool is_v = (tid >= 128u);
            const uint32_t id128 = tid & 127u;
            const uint32_t key = id128 & 31u;
            const uint32_t grp = id128 >> 5;
            const uint32_t kp = tile0 + key;
            uint32_t words[16] = {0u};
            if (kp < c1) {
                const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                    static_cast<uint64_t>(kvh) * a.page_size + sl;
                G_CPTR(uint8_t) rec = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va) +
                    (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                glimmer_dequant_kv_group32(rec, grp, words);
            }
            if (is_v) {
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    Vt[(grp * 32u + 2u * w) * kGVtStride + key] = static_cast<uint16_t>(words[w] & 0xFFFFu);
                    Vt[(grp * 32u + 2u * w + 1u) * kGVtStride + key] = static_cast<uint16_t>(words[w] >> 16);
                }
            } else {
                uint32_t* k_dst = reinterpret_cast<uint32_t*>(&Ks[key * kGQKStride + grp * 32u]);
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) {
                    k_dst[w] = words[w];
                }
            }
        } else {
            const uint64_t pool_stride = pool_recs * kGTHd;
            G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_pool_va);
            for (uint32_t c = tid; c < kGTKeys * 16u; c += 256u) {
                const uint32_t key = c >> 4;
                const uint32_t ch = c & 15u;
                const uint32_t kp = tile0 + key;
                g_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
                if (kp < c1) {
                    const uint32_t eff = (window != 0u) ? (kp % ring) : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * kGTHd + ch * 8u;
                    kv = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + k_off);
                    vv = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + k_off + pool_stride);
                }
                *reinterpret_cast<g_u32x4*>(&Ks[key * kGQKStride + ch * 8u]) = kv;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t w = vv[i];
                    Vt[(ch * 8u + 2u * i) * kGVtStride + key] = static_cast<uint16_t>(w & 0xFFFFu);
                    Vt[(ch * 8u + 2u * i + 1u) * kGVtStride + key] = static_cast<uint16_t>(w >> 16);
                }
            }
        }
        hix2_kir::kir_lds_barrier();

        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t c = 0u; c < 16u; ++c) {
            const g_u32x4 qv = *reinterpret_cast<const g_u32x4*>(&Qs[r * kGQKStride + c * 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const g_u32x4 kv = *reinterpret_cast<const g_u32x4*>(&Ks[(g + 4u * j) * kGQKStride + c * 8u]);
                s[j] = hix2_kir::kir_dot2_f16(qv[0], kv[0], s[j]);
                s[j] = hix2_kir::kir_dot2_f16(qv[1], kv[1], s[j]);
                s[j] = hix2_kir::kir_dot2_f16(qv[2], kv[2], s[j]);
                s[j] = hix2_kir::kir_dot2_f16(qv[3], kv[3], s[j]);
            }
        }
        float mx = -INFINITY;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool valid = row_ok && (kp < c1) && (kp <= pos) && (kp >= row_lo);
            s[j] = valid ? (s[j] * scale) : -INFINITY;
            mx = fmaxf(mx, s[j]);
        }
        mx = fmaxf(mx, hix2_kir::shfl_xor_f32<1>(mx));
        mx = fmaxf(mx, hix2_kir::shfl_xor_f32<2>(mx));
        const float m_new = fmaxf(m_run, mx);
        const bool live = (m_new != -INFINITY);
        const float corr = live ? hw_exp2_f32((m_run - m_new) * HIX2_LOG2E) : 1.0f;
        float lsum = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits(live ? hw_exp2_f32((s[j] - m_new) * HIX2_LOG2E) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            Ps[r * kGPStride + g + 4u * j] = ph;
        }
        lsum += hix2_kir::shfl_xor_f32<1>(lsum);
        lsum += hix2_kir::shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        hix2_kir::kir_lds_barrier();

        #pragma unroll 1
        for (uint32_t i = 0u; i < kGTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<const uint32_t*>(&Ps[r * kGPStride + 2u * i]);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<const uint32_t*>(&Vt[(g + 4u * j) * kGVtStride + 2u * i]);
                acc[j] = hix2_kir::kir_dot2_f16(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    if constexpr (SplitK) {
        G_PTR(float) partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
        G_PTR(float) po = partial + ((static_cast<uint64_t>(tok) * a.n_q + head) * ns + split) * 130u;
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
        G_PTR(uint16_t) op = out + out_off;
        G_CPTR(uint16_t) gp = (gate != nullptr) ? (gate + out_off) : static_cast<G_CPTR(uint16_t)>(nullptr);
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

} // namespace

static constexpr int kGlimmerTiledWmmaThreads = hix2_kir::kTargetArch.has_wmma_f16 ? 128 : 256;

extern "C" __global__ __launch_bounds__(kGlimmerTiledWmmaThreads)
void hix2_glimmer_attn_tiled_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<false, true, false, 64u>(a);
}

extern "C" __global__ __launch_bounds__(kGlimmerTiledWmmaThreads)
void hix2_glimmer_attn_tiled_i8(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<true, true, false, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_nowmma_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<false, false, false, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_nowmma_i8(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<true, false, false, 64u>(a);
}

extern "C" __global__ __launch_bounds__(kGlimmerTiledWmmaThreads)
void hix2_glimmer_attn_tiled_split_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<false, true, true, 64u>(a);
}

extern "C" __global__ __launch_bounds__(kGlimmerTiledWmmaThreads)
void hix2_glimmer_attn_tiled_split_i8(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<true, true, true, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_split_nowmma_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<false, false, true, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_split_nowmma_i8(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<true, false, true, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_bq8_f16(Hix2GlimmerAttnArgs a) {
    constexpr bool kWmma = hix2_kir::kTargetArch.has_wmma_f16;
    glimmer_attn_tiled_run<false, kWmma, false, kWmma ? 128u : 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_bq8_i8(Hix2GlimmerAttnArgs a) {
    constexpr bool kWmma = hix2_kir::kTargetArch.has_wmma_f16;
    glimmer_attn_tiled_run<true, kWmma, false, kWmma ? 128u : 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_split_bq8_f16(Hix2GlimmerAttnArgs a) {
    constexpr bool kWmma = hix2_kir::kTargetArch.has_wmma_f16;
    glimmer_attn_tiled_run<false, kWmma, true, kWmma ? 128u : 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_split_bq8_i8(Hix2GlimmerAttnArgs a) {
    constexpr bool kWmma = hix2_kir::kTargetArch.has_wmma_f16;
    glimmer_attn_tiled_run<true, kWmma, true, kWmma ? 128u : 64u>(a);
}

// ---------------------------------------------------------------------------
// 6b. Pure-sdot4 INT8-P tiled prefill attention for opted-in INT8_PER32 KV
//     (144 B/rec: 128 i8 + 4x packed (f16 sc, f16 zp), no FWHT-32).
//     Reuses hix2_kir::rkv_gqa_prefill_d128_sdot4_impl with PlainInt8Per32=true.
//     Grid: (ceil(m_tokens / chunk_br), n_kv, n_splits), Block: (128, 1, 1)
//     where chunk_br = 32 / (n_q / n_kv). Never used on lossless FP16 KV.
// ---------------------------------------------------------------------------
template <bool IsSplit>
__device__ __forceinline__ void glimmer_attn_prefill_i8_sdot4_impl(const Hix2GlimmerAttnArgs& a) {
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kRecBytes = 144u;
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kAttnScaleL2 = 0.08838834764831845f * hix2_kir::kLog2e;
    if (a.head_dim != kHeadDim || a.kv_mode != 1u || a.n_kv == 0u || (a.n_q % a.n_kv) != 0u) return;
    const uint32_t gqa = a.n_q / a.n_kv;
    if (gqa == 0u || gqa > 16u) return;
    const uint32_t chunk_br = hix2_kir::kRkvGqaPfRows / gqa;
    const uint32_t t0 = static_cast<uint32_t>(blockIdx.x) * chunk_br;
    const uint32_t kv_h = static_cast<uint32_t>(blockIdx.y);
    const uint32_t sp = IsSplit ? static_cast<uint32_t>(blockIdx.z) : 0u;
    const uint32_t ns = IsSplit ? a.n_splits : 1u;
    if (t0 >= a.m_tokens || kv_h >= a.n_kv || (IsSplit && sp >= ns)) return;

    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;
    const uint64_t blk_bytes = pool_recs * 2ull * kRecBytes;
    const uint64_t v_blk_off = pool_recs * kRecBytes;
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
            q_base + (static_cast<uint64_t>(t0 + tq) * a.n_q + h) * kHeadDim + kg * 16u);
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
        k_rec = blk + (kh_rec_off + ps) * kRecBytes;
        v_rec = blk + v_blk_off + (kh_rec_off + ps) * kRecBytes;
    };

    auto no_rel = [&](uint32_t, uint32_t, uint32_t) __attribute__((always_inline)) -> float { return 0.0f; };

    auto epilogue = [&](uint32_t tq, uint32_t g, uint32_t kg_e, uint32_t d_off_e, float m_r, float l_r, const float of[16]) __attribute__((always_inline)) {
        const uint32_t h = kv_h * gqa + g;
        const uint32_t tok = t0 + tq;
        if constexpr (!IsSplit) {
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            const uint64_t out_off = (static_cast<uint64_t>(tok) * a.n_q + h) * kHeadDim + d_off_e;
            G_PTR(uint2) op = reinterpret_cast<G_PTR(uint2)>(out_base + out_off);
            if (gate_base != nullptr) {
                G_CPTR(uint4) gp = reinterpret_cast<G_CPTR(uint4)>(gate_base + out_off);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint4 g4 = gp[i];
                    float g0, g1, g2, g3;
                    hix2_unpack_h2_word(g4.x, g0, g1);
                    hix2_unpack_h2_word(g4.y, g2, g3);
                    const float r0 = hix2_round_f16_f(of[i * 8 + 0] * inv_l) * glimmer_sigmoid_f32(g0);
                    const float r1 = hix2_round_f16_f(of[i * 8 + 1] * inv_l) * glimmer_sigmoid_f32(g1);
                    const float r2 = hix2_round_f16_f(of[i * 8 + 2] * inv_l) * glimmer_sigmoid_f32(g2);
                    const float r3 = hix2_round_f16_f(of[i * 8 + 3] * inv_l) * glimmer_sigmoid_f32(g3);
                    op[2 * i] = make_uint2(hix2_kir::rkv_gqa_pack_h2(r0, r1), hix2_kir::rkv_gqa_pack_h2(r2, r3));
                    hix2_unpack_h2_word(g4.z, g0, g1);
                    hix2_unpack_h2_word(g4.w, g2, g3);
                    const float r4 = hix2_round_f16_f(of[i * 8 + 4] * inv_l) * glimmer_sigmoid_f32(g0);
                    const float r5 = hix2_round_f16_f(of[i * 8 + 5] * inv_l) * glimmer_sigmoid_f32(g1);
                    const float r6 = hix2_round_f16_f(of[i * 8 + 6] * inv_l) * glimmer_sigmoid_f32(g2);
                    const float r7 = hix2_round_f16_f(of[i * 8 + 7] * inv_l) * glimmer_sigmoid_f32(g3);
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
            G_PTR(float) ps = partial_base +
                ((static_cast<uint64_t>(tok) * a.n_q + h) * ns + sp) * 130u;
            if (kg_e == 0u) {
                ps[0] = (l_r > 0.0f) ? (m_r * kLn2) : -INFINITY;
                ps[1] = l_r;
            }
            G_PTR(float4) pd = reinterpret_cast<G_PTR(float4)>(ps + 2u + d_off_e);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pd[i] = make_float4(of[i * 4 + 0], of[i * 4 + 1], of[i * 4 + 2], of[i * 4 + 3]);
            }
        }
    };

    hix2_kir::rkv_gqa_prefill_d128_sdot4_impl<8u, 8u, IsSplit, false, true>(
        t0, a.m_tokens, a.start_pos, a.window, gqa, sp, ns, kAttnScaleL2,
        load_q, resolve_kv, no_rel, epilogue);
}

extern "C" __global__ __launch_bounds__(128, 2)
void hix2_glimmer_attn_prefill_i8_sdot4(Hix2GlimmerAttnArgs a) {
    glimmer_attn_prefill_i8_sdot4_impl<false>(a);
}

extern "C" __global__ __launch_bounds__(128, 2)
void hix2_glimmer_attn_prefill_split_i8_sdot4(Hix2GlimmerAttnArgs a) {
    glimmer_attn_prefill_i8_sdot4_impl<true>(a);
}

// ---------------------------------------------------------------------------
// 7. SwiGLU: out[i] = silu(gate[i]) * up[i]   Grid: (ceil(n/256), 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_swiglu_f16(Hix2GlimmerSwigluArgs a) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (i >= a.n) return;
    const float g = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va)[i]);
    const float u = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(a.up_va)[i]);
    const float sg = g * glimmer_sigmoid_f32(g);
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[i] = hix2_f2h_bits(sg * u);
}

// ---------------------------------------------------------------------------
// 8. Final Logit Scaling + Softcapping:
//    v = v * output_multiplier;
//    if (softcap > 0) v = softcap * tanhf(v / softcap);
//    Grid: (ceil(min(n, 65535*256)/256), ...), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_logit_scale_softcap_f32(Hix2GlimmerLogitScaleSoftcapArgs a) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256u;
    G_PTR(float) logits = reinterpret_cast<G_PTR(float)>(a.logits_va);
    for (uint64_t i = gid; i < a.n_elems; i += stride) {
        float v = logits[i] * a.output_multiplier;
        if (a.softcap > 0.0f) {
            v = tanhf(v / a.softcap) * a.softcap;
        }
        logits[i] = v;
    }
}

// ---------------------------------------------------------------------------
// 9. Dense FP16 Embedding Gather: out[m, d] = emb[ids[m], d]
//    Grid: (m_tokens, ceil(hidden / 256), 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_embed_gather_f16(Hix2GlimmerEmbedGatherArgs a) {
    const uint32_t m = static_cast<uint32_t>(blockIdx.x);
    const uint32_t d = static_cast<uint32_t>(blockIdx.y) * 256u + static_cast<uint32_t>(threadIdx.x);
    if (m >= a.m_tokens || d >= a.hidden) return;
    const uint32_t tok = reinterpret_cast<G_CPTR(uint32_t)>(a.ids_va)[m];
    uint16_t v = 0u;
    if (tok < a.vocab_size) {
        v = reinterpret_cast<G_CPTR(uint16_t)>(a.emb_va)[static_cast<uint64_t>(tok) * a.hidden + d];
    }
    reinterpret_cast<G_PTR(uint16_t)>(a.out_va)[static_cast<uint64_t>(m) * a.hidden + d] = v;
}

// ---------------------------------------------------------------------------
// 10. Fused RMSNorm + fq4 dynamic INT8 activation quantizer (2 passes, 0 f16 round-trip)
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
namespace {
__device__ __forceinline__ void glimmer_load_w8(G_CPTR(float4) w4, uint32_t u4_idx, float wv[8]) {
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
} // namespace

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_rmsnorm_quant_fq4(Hix2GlimmerRmsNormQuantArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;

    G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(
        reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + static_cast<uint64_t>(t) * a.hidden);
    G_CPTR(float4) w4 = reinterpret_cast<G_CPTR(float4)>(a.w_va);
    G_PTR(uint8_t) out_i8 = reinterpret_cast<G_PTR(uint8_t)>(a.out_i8_va) + static_cast<uint64_t>(t) * a.hidden;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);
    G_PTR(float) out_gsum = reinterpret_cast<G_PTR(float)>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    float sq = 0.0f;
    float max_uw = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], wv[8];
        hix2_kir::fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_load_w8(w4, u4_idx, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq += xv[i] * xv[i];
            max_uw = fmaxf(max_uw, fabsf(xv[i] * wv[i]));
        }
    }

    __shared__ float s_sum[8];
    __shared__ float s_max[8];
    const float w_sq = hix2_kir::wave_sum_f32(sq);
    const float w_mx = hix2_kir::wave_max_f32(max_uw);
    if (lane == 0u) {
        s_sum[wave] = w_sq;
        s_max[wave] = w_mx;
    }
    hix2_kir::kir_lds_barrier();

    float tot_sq = 0.0f;
    float tot_mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_sq += s_sum[i];
        tot_mx = fmaxf(tot_mx, s_max[i]);
    }
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(a.hidden) + a.eps);
    const float row_max = tot_mx * inv_rms;
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], wv[8], yv[8];
        hix2_kir::fq4_unpack_8_f16(x[u4_idx], xv);
        glimmer_load_w8(w4, u4_idx, wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = hix2_round_f16_f(xv[i] * inv_rms * wv[i]);
        }
        hix2_kir::fq4_emit_group256_wave32(yv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 11. Fused Post-Add Residual + Next-Norm + fq4 dynamic INT8 quantizer
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_post_add_rmsnorm_quant_fq4(Hix2GlimmerPostAddRmsNormQuantArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    G_CPTR(uint4) x = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + off);
    G_PTR(uint4) resid = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(a.resid_va) + off);
    G_CPTR(float4) wp4 = reinterpret_cast<G_CPTR(float4)>(a.w_post_va);
    G_CPTR(float4) wn4 = reinterpret_cast<G_CPTR(float4)>(a.w_next_va);
    G_PTR(uint8_t) out_i8 = reinterpret_cast<G_PTR(uint8_t)>(a.out_i8_va) + off;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);
    G_PTR(float) out_gsum = reinterpret_cast<G_PTR(float)>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    __shared__ float s_sum[8];
    __shared__ float s_max[8];

    float sq1 = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        float xv[8];
        hix2_kir::fq4_unpack_8_f16(x[g * 32u + lane], xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq1 += xv[i] * xv[i];
    }
    const float inv1 = rsqrtf(hix2_kir::block_sum_f32<256>(sq1, tid, s_sum) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    float max_uw2 = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float xv[8], rv[8], wpv[8], wnv[8];
        hix2_kir::fq4_unpack_8_f16(x[u4_idx], xv);
        hix2_kir::fq4_unpack_8_f16(resid[u4_idx], rv);
        glimmer_load_w8(wp4, u4_idx, wpv);
        glimmer_load_w8(wn4, u4_idx, wnv);
        uint32_t r_pk[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y0 = hix2_round_f16_f(xv[i * 2 + 0] * inv1 * wpv[i * 2 + 0] + rv[i * 2 + 0]);
            const float y1 = hix2_round_f16_f(xv[i * 2 + 1] * inv1 * wpv[i * 2 + 1] + rv[i * 2 + 1]);
            r_pk[i] = hix2_kir::pack_h2_bits_rn(y0, y1);
            sq2 += y0 * y0 + y1 * y1;
            max_uw2 = fmaxf(max_uw2, fmaxf(fabsf(y0 * wnv[i * 2 + 0]), fabsf(y1 * wnv[i * 2 + 1])));
        }
        resid[u4_idx] = make_uint4(r_pk[0], r_pk[1], r_pk[2], r_pk[3]);
    }

    const float w_sq2 = hix2_kir::wave_sum_f32(sq2);
    const float w_mx2 = hix2_kir::wave_max_f32(max_uw2);
    hix2_kir::kir_lds_barrier();
    if (lane == 0u) {
        s_sum[wave] = w_sq2;
        s_max[wave] = w_mx2;
    }
    hix2_kir::kir_lds_barrier();

    float tot_sq2 = 0.0f;
    float tot_mx2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tot_sq2 += s_sum[i];
        tot_mx2 = fmaxf(tot_mx2, s_max[i]);
    }
    const float inv2 = rsqrtf(tot_sq2 / static_cast<float>(a.hidden) + a.eps_next);
    const float row_max = tot_mx2 * inv2;
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float rv[8], wnv[8], yv[8];
        hix2_kir::fq4_unpack_8_f16(resid[u4_idx], rv);
        glimmer_load_w8(wn4, u4_idx, wnv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yv[i] = hix2_round_f16_f(rv[i] * inv2 * wnv[i]);
        }
        hix2_kir::fq4_emit_group256_wave32(yv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 12. Fused SwiGLU + fq4 dynamic INT8 activation quantizer (0 f16 mlp_hid round-trip)
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_swiglu_quant_fq4(Hix2GlimmerSwigluQuantArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 255u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_groups = a.hidden >> 8;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    G_CPTR(uint4) gp = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + off);
    G_CPTR(uint4) up = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(a.up_va) + off);
    G_PTR(uint8_t) out_i8 = reinterpret_cast<G_PTR(uint8_t)>(a.out_i8_va) + off;
    G_PTR(float) out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);
    G_PTR(float) out_gsum = reinterpret_cast<G_PTR(float)>(a.out_gsum_va) + static_cast<uint64_t>(t) * n_groups;

    __shared__ float s_max[8];
    float max_abs = 0.0f;
    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float gv[8], uv[8];
        hix2_kir::fq4_unpack_8_f16(gp[u4_idx], gv);
        hix2_kir::fq4_unpack_8_f16(up[u4_idx], uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float y = hix2_round_f16_f((gv[i] * glimmer_sigmoid_f32(gv[i])) * uv[i]);
            max_abs = fmaxf(max_abs, fabsf(y));
        }
    }

    const float w_mx = hix2_kir::wave_max_f32(max_abs);
    if (lane == 0u) s_max[wave] = w_mx;
    hix2_kir::kir_lds_barrier();
    float row_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) row_max = fmaxf(row_max, s_max[i]);
    const float row_sc = (row_max > 0.0f) ? (row_max * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0u) {
        out_sc[t] = row_sc;
    }

    for (uint32_t g = wave; g < n_groups; g += 8u) {
        const uint32_t u4_idx = g * 32u + lane;
        float gv[8], uv[8];
        hix2_kir::fq4_unpack_8_f16(gp[u4_idx], gv);
        hix2_kir::fq4_unpack_8_f16(up[u4_idx], uv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gv[i] = hix2_round_f16_f((gv[i] * glimmer_sigmoid_f32(gv[i])) * uv[i]);
        }
        hix2_kir::fq4_emit_group256_wave32(gv, inv_sc, g, lane, out_i8, out_gsum);
    }
}

// ---------------------------------------------------------------------------
// 13. Single-launch DFlash-2 Aux Hidden Interleave Pack:
//     dst[t, k_idx, :] = src_vas[k_idx][t, :]
//     Grid: (count, num_aux, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_pack_aux_f16(Hix2GlimmerPackAuxArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t k_idx = static_cast<uint32_t>(blockIdx.y);
    if (t >= a.count || k_idx >= a.num_aux || a.num_aux > 8u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n_u4 = a.hidden >> 3;
    const uint32_t n_u32 = a.hidden >> 1;
    G_CPTR(uint16_t) src_base = reinterpret_cast<G_CPTR(uint16_t)>(a.src_vas[k_idx]) +
                                static_cast<uint64_t>(t) * a.hidden;
    G_PTR(uint16_t) dst_base = reinterpret_cast<G_PTR(uint16_t)>(a.dst_va) +
                               static_cast<uint64_t>(t * a.num_aux + k_idx) * a.hidden;

    if ((a.hidden & 7u) == 0u) {
        G_CPTR(uint4) s4 = reinterpret_cast<G_CPTR(uint4)>(src_base);
        G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(dst_base);
        for (uint32_t i = tid; i < n_u4; i += 256u) {
            d4[i] = s4[i];
        }
    } else {
        G_CPTR(uint32_t) s2 = reinterpret_cast<G_CPTR(uint32_t)>(src_base);
        G_PTR(uint32_t) d2 = reinterpret_cast<G_PTR(uint32_t)>(dst_base);
        for (uint32_t i = tid; i < n_u32; i += 256u) {
            d2[i] = s2[i];
        }
    }
}

namespace {
__device__ __forceinline__ void glimmer_unpack_h2x2(uint2 pk, float out[4]) {
    out[0] = hix2_h_bits2f(static_cast<uint16_t>(pk.x & 0xFFFFu));
    out[1] = hix2_h_bits2f(static_cast<uint16_t>(pk.x >> 16));
    out[2] = hix2_h_bits2f(static_cast<uint16_t>(pk.y & 0xFFFFu));
    out[3] = hix2_h_bits2f(static_cast<uint16_t>(pk.y >> 16));
}
} // namespace

// ---------------------------------------------------------------------------
// 14. Fused HI2 v7 (FWHT-128 + Rademacher) RMSNorm -> INT8 (1-pass rotated LDS, H <= 8192)
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
//     Reuses Hix2GlimmerRmsNormQuantArgs: pad = seed, out_gsum_va = 0 (unused).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_rmsnorm_fwht_quant_i8(Hix2GlimmerRmsNormQuantArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 127u) != 0u || a.hidden > 8192u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_tiles = a.hidden >> 7;
    const uint32_t seed = a.pad;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    G_CPTR(uint16_t) __restrict__ x = reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + off;
    G_CPTR(float) __restrict__ w = reinterpret_cast<G_CPTR(float)>(a.w_va);
    G_PTR(int8_t) __restrict__ out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + off;
    G_PTR(float) __restrict__ out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_sum[8];
    __shared__ float s_max[8];
    __shared__ float s_rot[8192];

    // Pass 1: RMS sum of squares
    float sq = 0.0f;
    const uint32_t n_u4 = a.hidden >> 3;
    G_CPTR(uint4) __restrict__ x4 = reinterpret_cast<G_CPTR(uint4)>(x);
    for (uint32_t i = tid; i < n_u4; i += 256u) {
        float xv[8];
        hix2_kir::fq4_unpack_8_f16(x4[i], xv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq += xv[j] * xv[j];
    }
    const float inv_rms = rsqrtf(hix2_kir::block_sum_f32<256>(sq, tid, s_sum) / static_cast<float>(a.hidden) + a.eps);

    // Pass 2: norm -> f16 round -> Rademacher -> FWHT-128 -> store rotated floats in LDS
    float am = 0.0f;
    for (uint32_t ti = wave; ti < n_tiles; ti += 8u) {
        const uint32_t bc = (ti << 7) + (lane << 2);
        const uint2 xv_pk = *reinterpret_cast<G_CPTR(uint2)>(x + bc);
        float xv[4];
        glimmer_unpack_h2x2(xv_pk, xv);
        float wv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (w != nullptr) {
            const float4 w4 = *reinterpret_cast<G_CPTR(float4)>(w + bc);
            wv[0] = w4.x; wv[1] = w4.y; wv[2] = w4.z; wv[3] = w4.w;
        }
        float rv[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float y = hix2_round_f16_f(xv[i] * inv_rms * wv[i]);
            rv[i] = hix2_xor_sign(y, hix2_pw_sbit(seed, bc + i));
        }
        hix2_fwht128_wave32_regs(rv, lane);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            s_rot[bc + i] = rv[i];
            am = fmaxf(am, fabsf(rv[i]));
        }
    }

    const float w_mx = hix2_kir::wave_max_f32(am);
    if (lane == 0u) s_max[wave] = w_mx;
    hix2_kir::kir_lds_barrier();
    float tok_am = s_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_max[i]);
    const float inv_sc = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);

    for (uint32_t ti = wave; ti < n_tiles; ti += 8u) {
        const uint32_t bc = (ti << 7) + (lane << 2);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + bc) =
            hix2_pack_i8x4_from_f(s_rot[bc + 0u], s_rot[bc + 1u], s_rot[bc + 2u], s_rot[bc + 3u], inv_sc);
    }
}

// ---------------------------------------------------------------------------
// 15. Fused Post-Add Residual + Next RMSNorm + FWHT-128 -> INT8 (H <= 8192)
//     Grid: (m_tokens, 1, 1), Block: (256, 1, 1).
//     Reuses Hix2GlimmerPostAddRmsNormQuantArgs: out_gsum_va carries seed.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_post_add_rmsnorm_fwht_quant_i8(Hix2GlimmerPostAddRmsNormQuantArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 127u) != 0u || a.hidden > 8192u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_tiles = a.hidden >> 7;
    const uint32_t n_u4 = a.hidden >> 3;
    const uint32_t seed = static_cast<uint32_t>(a.out_gsum_va);
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    G_CPTR(uint4) __restrict__ x4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(uint16_t)>(a.x_va) + off);
    G_PTR(uint4) __restrict__ r4 = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint16_t)>(a.resid_va) + off);
    G_CPTR(float4) __restrict__ wp4 = reinterpret_cast<G_CPTR(float4)>(a.w_post_va);
    G_CPTR(float) __restrict__ wn = reinterpret_cast<G_CPTR(float)>(a.w_next_va);
    G_PTR(int8_t) __restrict__ out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + off;
    G_PTR(float) __restrict__ out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);

    __shared__ float s_sum[8];
    __shared__ float s_max[8];
    __shared__ float s_rot[8192];

    float sq1 = 0.0f;
    for (uint32_t i = tid; i < n_u4; i += 256u) {
        float xv[8];
        hix2_kir::fq4_unpack_8_f16(x4[i], xv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sq1 += xv[j] * xv[j];
    }
    const float inv1 = rsqrtf(hix2_kir::block_sum_f32<256>(sq1, tid, s_sum) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    for (uint32_t i = tid; i < n_u4; i += 256u) {
        float xv[8], rv[8], wpv[8];
        hix2_kir::fq4_unpack_8_f16(x4[i], xv);
        hix2_kir::fq4_unpack_8_f16(r4[i], rv);
        glimmer_load_w8(wp4, i, wpv);
        uint32_t pk[4];
        const uint32_t base_col = i << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y0 = hix2_round_f16_f(xv[j * 2 + 0] * inv1 * wpv[j * 2 + 0] + rv[j * 2 + 0]);
            const float y1 = hix2_round_f16_f(xv[j * 2 + 1] * inv1 * wpv[j * 2 + 1] + rv[j * 2 + 1]);
            pk[j] = hix2_kir::pack_h2_bits_rn(y0, y1);
            s_rot[base_col + static_cast<uint32_t>(j * 2 + 0)] = y0;
            s_rot[base_col + static_cast<uint32_t>(j * 2 + 1)] = y1;
            sq2 += y0 * y0 + y1 * y1;
        }
        r4[i] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    }
    const float inv2 = rsqrtf(hix2_kir::block_sum_f32<256>(sq2, tid, s_sum) / static_cast<float>(a.hidden) + a.eps_next);
    hix2_kir::kir_lds_barrier();

    float am = 0.0f;
    for (uint32_t ti = wave; ti < n_tiles; ti += 8u) {
        const uint32_t bc = (ti << 7) + (lane << 2);
        float rv[4];
        float wv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (wn != nullptr) {
            const float4 w4 = *reinterpret_cast<G_CPTR(float4)>(wn + bc);
            wv[0] = w4.x; wv[1] = w4.y; wv[2] = w4.z; wv[3] = w4.w;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const float y = hix2_round_f16_f(s_rot[bc + i] * inv2 * wv[i]);
            rv[i] = hix2_xor_sign(y, hix2_pw_sbit(seed, bc + i));
        }
        hix2_fwht128_wave32_regs(rv, lane);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            s_rot[bc + i] = rv[i];
            am = fmaxf(am, fabsf(rv[i]));
        }
    }

    const float w_mx = hix2_kir::wave_max_f32(am);
    if (lane == 0u) s_max[wave] = w_mx;
    hix2_kir::kir_lds_barrier();
    float tok_am = s_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) tok_am = fmaxf(tok_am, s_max[i]);
    const float inv_sc = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);

    for (uint32_t ti = wave; ti < n_tiles; ti += 8u) {
        const uint32_t bc = (ti << 7) + (lane << 2);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + bc) =
            hix2_pack_i8x4_from_f(s_rot[bc + 0u], s_rot[bc + 1u], s_rot[bc + 2u], s_rot[bc + 3u], inv_sc);
    }
}

// ---------------------------------------------------------------------------
// 16. Fused SwiGLU + Outlier Strip (8-col capture only!) + FWHT-128 -> INT8
//     Grid: (m_tokens, 1, 1), Block: (1024, 1, 1) (32 waves).
//     1-pass register-resident fast path for hidden <= 20480 (160 tiles <= 5 tiles/wave).
//     Eliminates swiglu + strip_outliers + fwht_quant_i8 (3 launches -> 1, zero 80 KB round-trip).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(1024)
void hix2_glimmer_swiglu_strip_fwht_quant_i8(Hix2GlimmerSwigluFwhtArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    if (t >= a.m_tokens || a.hidden == 0u || (a.hidden & 127u) != 0u || a.k_out > 8u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_tiles = a.hidden >> 7;
    const uint64_t off = static_cast<uint64_t>(t) * a.hidden;

    G_CPTR(uint16_t) __restrict__ gp = reinterpret_cast<G_CPTR(uint16_t)>(a.gate_va) + off;
    G_CPTR(uint16_t) __restrict__ up = reinterpret_cast<G_CPTR(uint16_t)>(a.up_va) + off;
    G_PTR(int8_t) __restrict__ out_i8 = reinterpret_cast<G_PTR(int8_t)>(a.out_i8_va) + off;
    G_PTR(float) __restrict__ out_sc = reinterpret_cast<G_PTR(float)>(a.out_sc_va);
    G_PTR(uint16_t) __restrict__ out_raw = (a.out_raw_va != 0ull) ? (reinterpret_cast<G_PTR(uint16_t)>(a.out_raw_va) + off) : nullptr;
    G_CPTR(uint16_t) __restrict__ out_idx = reinterpret_cast<G_CPTR(uint16_t)>(a.out_idx_va);

    __shared__ uint16_t s_oi[8];
    __shared__ float s_max[32];
    const uint32_t k_out = (out_idx != nullptr) ? a.k_out : 0u;
    if (tid < k_out) {
        const uint32_t col = static_cast<uint32_t>(out_idx[tid]);
        s_oi[tid] = static_cast<uint16_t>(col);
        if (out_raw != nullptr && col < a.hidden) {
            const float g = hix2_h_bits2f(gp[col]);
            const float u = hix2_h_bits2f(up[col]);
            const float y = hix2_round_f16_f((g * glimmer_sigmoid_f32(g)) * u);
            out_raw[col] = static_cast<uint16_t>(hix2_kir::pack_h2_bits_rn(y, 0.0f) & 0xFFFFu);
        }
    }
    hix2_kir::kir_lds_barrier();

    uint32_t oi_u[8];
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        oi_u[j] = (j < k_out) ? static_cast<uint32_t>(s_oi[j]) : 0xFFFFFFFFu;
    }

    auto compute_tile = [&](uint32_t ti, float (&rv)[4]) __attribute__((always_inline)) {
        const uint32_t bc = (ti << 7) + (lane << 2);
        const uint2 gv_pk = *reinterpret_cast<G_CPTR(uint2)>(gp + bc);
        const uint2 uv_pk = *reinterpret_cast<G_CPTR(uint2)>(up + bc);
        float gv[4], uv[4];
        glimmer_unpack_h2x2(gv_pk, gv);
        glimmer_unpack_h2x2(uv_pk, uv);
        bool tile_has_o = false;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            if ((oi_u[j] >> 7) == ti) tile_has_o = true;
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t col = bc + i;
            float y = hix2_round_f16_f((gv[i] * glimmer_sigmoid_f32(gv[i])) * uv[i]);
            if (tile_has_o) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (col == oi_u[j]) y = 0.0f;
                }
            }
            rv[i] = hix2_xor_sign(y, hix2_pw_sbit(a.seed, a.col_off + col));
        }
        hix2_fwht128_wave32_regs(rv, lane);
    };

    float am = 0.0f;
    if (n_tiles <= 160u) {
        float regs[5][4];
        #pragma unroll
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t ti = wave + p * 32u;
            if (ti < n_tiles) {
                compute_tile(ti, regs[p]);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) am = fmaxf(am, fabsf(regs[p][i]));
            }
        }
        const float w_mx = hix2_kir::wave_max_f32(am);
        if (lane == 0u) s_max[wave] = w_mx;
        hix2_kir::kir_lds_barrier();
        float tok_am = s_max[0];
        #pragma unroll
        for (int i = 1; i < 32; ++i) tok_am = fmaxf(tok_am, s_max[i]);
        const float inv_sc = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;
        if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);
        #pragma unroll
        for (uint32_t p = 0u; p < 5u; ++p) {
            const uint32_t ti = wave + p * 32u;
            if (ti < n_tiles) {
                const uint32_t bc = (ti << 7) + (lane << 2);
                *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + bc) =
                    hix2_pack_i8x4_from_f(regs[p][0], regs[p][1], regs[p][2], regs[p][3], inv_sc);
            }
        }
        return;
    }

    for (uint32_t ti = wave; ti < n_tiles; ti += 32u) {
        float rv[4];
        compute_tile(ti, rv);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) am = fmaxf(am, fabsf(rv[i]));
    }
    const float w_mx = hix2_kir::wave_max_f32(am);
    if (lane == 0u) s_max[wave] = w_mx;
    hix2_kir::kir_lds_barrier();
    float tok_am = s_max[0];
    #pragma unroll
    for (int i = 1; i < 32; ++i) tok_am = fmaxf(tok_am, s_max[i]);
    const float inv_sc = (tok_am > 0.0f) ? (127.0f * __builtin_amdgcn_rcpf(tok_am)) : 0.0f;
    if (tid == 0u) out_sc[t] = tok_am * (1.0f / 127.0f);
    for (uint32_t ti = wave; ti < n_tiles; ti += 32u) {
        const uint32_t bc = (ti << 7) + (lane << 2);
        float rv[4];
        compute_tile(ti, rv);
        *reinterpret_cast<G_PTR(uint32_t)>(out_i8 + bc) =
            hix2_pack_i8x4_from_f(rv[0], rv[1], rv[2], rv[3], inv_sc);
    }
}
