// HIX2-KIR Wave32 kernels for Muse-Glimmer-1.5 (30B):
// - Centered/effective-scale FP32->FP16 RMSNorm & fused post-add+pre-next RMSNorm
// - Weightless or weighted per-head QK RMSNorm + q_scale + SWA NeoX RoPE / Global NoPE + Paged KV (FP16 / INT8_PER32)
// - G=16 GQA Split-K Decode & Combine + Tiled Prefill Attention with per-element sigmoid gate (FP16 / INT8_PER32)
// - SwiGLU activation & output_multiplier + final_logit_softcapping

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_wmma.h"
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
    return 1.0f / (1.0f + hw_exp2_f32(-x * HIX2_LOG2E));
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
        out_h2[2u * w + 0u] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(static_cast<float>(q0) * sc + zp, static_cast<float>(q1) * sc + zp));
        out_h2[2u * w + 1u] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(static_cast<float>(q2) * sc + zp, static_cast<float>(q3) * sc + zp));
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
    hix2_unpack_h2_word(meta, sc, zp);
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

    float sq = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[h]);
        sq += v * v;
    }
    const float inv = rsqrtf(hix2_block_sum_256_f32(sq, s_red) / static_cast<float>(a.hidden) + a.eps);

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
    const float inv1 = rsqrtf(hix2_block_sum_256_f32(sq1, s_red) / static_cast<float>(a.hidden) + a.eps_post);

    float sq2 = 0.0f;
    for (uint32_t h = tid; h < a.hidden; h += 256u) {
        const float wp_v = (wp != nullptr) ? wp[h] : 1.0f;
        const float y = hix2_h_bits2f(x[h]) * inv1 * wp_v + hix2_h_bits2f(resid[h]);
        const uint16_t yb = hix2_f2h_bits(y);
        resid[h] = yb;
        const float yf = hix2_h_bits2f(yb);
        sq2 += yf * yf;
    }
    const float inv2 = rsqrtf(hix2_block_sum_256_f32(sq2, s_red) / static_cast<float>(a.hidden) + a.eps_next);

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
extern "C" __global__ __launch_bounds__(64)
void hix2_glimmer_qk_prep_f16(Hix2GlimmerQkPrepArgs a) {
    const uint32_t t = static_cast<uint32_t>(blockIdx.x);
    const uint32_t by = static_cast<uint32_t>(blockIdx.y);
    if (t >= a.m_tokens || by >= (a.num_q_heads + a.num_kv_heads) || a.head_dim != 128u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const int wave = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + 64u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(a.batch_pos_va)[t]
        : (a.pos_start + t);
    __shared__ float s_red[2];

    if (by < a.num_q_heads) {
        const uint32_t h = by;
        const uint64_t q_off = (static_cast<uint64_t>(t) * a.num_q_heads + h) * 128u;
        G_CPTR(uint16_t) q_in = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) + q_off;
        G_PTR(uint16_t) q_out = reinterpret_cast<G_PTR(uint16_t)>(a.q_out_va) + q_off;
        G_CPTR(float) q_nw = reinterpret_cast<G_CPTR(float)>(a.q_norm_w_va);

        const float x0 = hix2_h_bits2f(q_in[idx0]);
        const float x1 = hix2_h_bits2f(q_in[idx1]);
        const float inv_rms = rsqrtf(hix2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + a.eps);
        const float w0 = (q_nw != nullptr) ? q_nw[idx0] : 1.0f;
        const float w1 = (q_nw != nullptr) ? q_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0 * a.q_scale;
        float r1 = (x1 * inv_rms) * w1 * a.q_scale;
        glimmer_apply_neox_rope_128(tid, pos, a.rope_theta, r0, r1);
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
        const float inv_rms = rsqrtf(hix2_block_sum_64_f32(x0 * x0 + x1 * x1, wave, lane, s_red) / 128.0f + a.eps);
        const float w0 = (k_nw != nullptr) ? k_nw[idx0] : 1.0f;
        const float w1 = (k_nw != nullptr) ? k_nw[idx1] : 1.0f;
        float r0 = (x0 * inv_rms) * w0;
        float r1 = (x1 * inv_rms) * w1;
        glimmer_apply_neox_rope_128(tid, pos, a.rope_theta, r0, r1);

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

// ---------------------------------------------------------------------------
// 4. Split-K GQA Decode Attention (supports G <= 16, head_dim = 128, FP16 & INT8_PER32)
//    Grid: (n_splits, n_kv, m_tokens), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
namespace {

template <bool KvInt8>
__device__ __forceinline__ void glimmer_attn_split_run(const Hix2GlimmerAttnArgs& a) {
    const uint32_t split = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kvh = static_cast<uint32_t>(blockIdx.y);
    const uint32_t t = static_cast<uint32_t>(blockIdx.z);
    if (t >= a.m_tokens || kvh >= a.n_kv || split >= a.n_splits || a.head_dim != 128u) return;

    const uint32_t G = a.n_q / a.n_kv;
    if (G == 0u || G > 16u) return;
    const uint32_t n_passes = (G + 7u) / 8u; // 1 for G<=8, 2 for G=16

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t pos = (a.batch_pos_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(a.batch_pos_va)[t]
        : (a.start_pos + t);
    G_CPTR(int32_t) bt = (a.batch_bt_va != 0ull)
        ? reinterpret_cast<G_CPTR(int32_t)>(reinterpret_cast<G_CPTR(uint64_t)>(a.batch_bt_va)[t])
        : reinterpret_cast<G_CPTR(int32_t)>(a.block_table_va);

    const uint32_t lo = (a.window != 0u && pos + 1u > a.window) ? (pos + 1u - a.window) : 0u;
    const uint32_t len = pos + 1u - lo;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(pos + 1u, c0 + chunk);
    const float scale = rsqrtf(128.0f);

    G_CPTR(uint16_t) q = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va);
    G_PTR(float) partial = reinterpret_cast<G_PTR(float)>(a.partial_va);
    const uint64_t pool_recs = static_cast<uint64_t>(a.n_kv) * a.page_size;

    __shared__ __attribute__((aligned(16))) uint16_t Qs[16 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Ks[32 * 136];
    __shared__ __attribute__((aligned(16))) uint16_t Vs[32 * 128];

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

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
        __syncthreads();
        if constexpr (KvInt8) {
            constexpr uint64_t kRecBytes = 144ull;
            // 256 threads = 128 K (key, grp) pairs + 128 V (key, grp) pairs
            const bool is_v = (tid >= 128u);
            const uint32_t id128 = tid & 127u;
            const uint32_t key = id128 >> 2;
            const uint32_t grp = id128 & 3u;
            uint32_t words[16] = {0u};
            if (tile0 + key < c1) {
                const uint32_t kp = tile0 + key;
                const uint32_t eff = (a.window != 0u)
                    ? (kp % ((a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window))
                    : kp;
                const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                const uint32_t sl = eff % a.page_size;
                const uint64_t k_rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs + static_cast<uint64_t>(kvh) * a.page_size + sl;
                G_CPTR(uint8_t) rec = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va) +
                    (k_rec_idx + (is_v ? pool_recs : 0ull)) * kRecBytes;
                glimmer_dequant_kv_group32(rec, grp, words);
            }
            uint32_t* dst_lds = is_v
                ? reinterpret_cast<uint32_t*>(&Vs[key * 128u + grp * 32u])
                : reinterpret_cast<uint32_t*>(&Ks[key * 136u + grp * 32u]);
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) {
                dst_lds[w] = words[w];
            }
        } else {
            const uint64_t pool_stride = pool_recs * 128u;
            G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_pool_va);
            for (uint32_t i = tid; i < 32u * 16u; i += 256u) {
                const uint32_t key = i >> 4;
                const uint32_t ch = i & 15u;
                g_u32x4 kv = {0u, 0u, 0u, 0u}, vv = {0u, 0u, 0u, 0u};
                if (tile0 + key < c1) {
                    const uint32_t kp = tile0 + key;
                    const uint32_t eff = (a.window != 0u)
                        ? (kp % ((a.kv_ring_slots != 0u) ? a.kv_ring_slots : a.window))
                        : kp;
                    const uint32_t blk = static_cast<uint32_t>(bt[eff / a.page_size]);
                    const uint32_t sl = eff % a.page_size;
                    const uint64_t k_off = static_cast<uint64_t>(blk) * 2u * pool_stride +
                        (static_cast<uint64_t>(kvh) * a.page_size + sl) * 128u + ch * 8u;
                    kv = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + k_off);
                    vv = *reinterpret_cast<G_CPTR(g_u32x4)>(kv_pool + k_off + pool_stride);
                }
                *reinterpret_cast<g_u32x4*>(&Ks[key * 136u + ch * 8u]) = kv;
                *reinterpret_cast<g_u32x4*>(&Vs[key * 128u + ch * 8u]) = vv;
            }
        }
        __syncthreads();

        const bool valid = (tile0 + lane) < c1;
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
                s = hix2_dot2_u32(qv[0], kv[0], s);
                s = hix2_dot2_u32(qv[1], kv[1], s);
                s = hix2_dot2_u32(qv[2], kv[2], s);
                s = hix2_dot2_u32(qv[3], kv[3], s);
            }
            s = valid ? (s * scale) : -INFINITY;
            const float m_new = fmaxf(m_run[p], hix2_wave_max_f32(s));
            const bool live = (m_new != -INFINITY);
            const float corr = live ? expf(m_run[p] - m_new) : 1.0f;
            const float pw = (valid && live) ? expf(s - m_new) : 0.0f;
            l_run[p] = l_run[p] * corr + hix2_wave_sum_f32(pw);
            m_run[p] = m_new;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) acc[p][j] *= corr;
            const uint32_t p_u32 = __float_as_uint(pw);
            #pragma unroll 1
            for (uint32_t key = 0u; key < 32u; ++key) {
                const float pk = __uint_as_float(__builtin_amdgcn_readlane(p_u32, key));
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    acc[p][j] += pk * hix2_h_bits2f(Vs[key * 128u + lane + 32u * j]);
                }
            }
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
                po[0] = m_run[p];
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
    glimmer_attn_split_run<false>(a);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_split_i8(Hix2GlimmerAttnArgs a) {
    glimmer_attn_split_run<true>(a);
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
        const float w = expf(ms - mx);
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
        constexpr uint32_t kMPerWave = TileRows / 64u; // 1 for TileRows=64 (BQ=4), 2 for TileRows=128 (BQ=8)
        static_assert(kMPerWave == 1u || kMPerWave == 2u, "TileRows must be 64 or 128");
        __shared__ __attribute__((aligned(16))) uint16_t Qs[TileRows * 128u];
        __shared__ __attribute__((aligned(16))) uint16_t Ks[32u * 128u];
        __shared__ __attribute__((aligned(16))) uint16_t Vt[128u * 32u];
        __shared__ __attribute__((aligned(16))) uint16_t Ps[TileRows * 32u];
        __shared__ float s_mx[TileRows][2];
        __shared__ float s_lsum[TileRows][2];

        for (uint32_t c = tid; c < TileRows * 16u; c += 256u) {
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
        const int wg_m = wave >> 1;
        const int wg_kn = wave & 1;
        const uint32_t row_base = static_cast<uint32_t>(wg_m) * (16u * kMPerWave);
        const uint32_t key_base = static_cast<uint32_t>(wg_kn) * 16u;
        const int lane_rc = lane & 15;

        hix2_f32x8 o_acc[kMPerWave][4];
        float m_run[kMPerWave][8];
        float l_run[kMPerWave][8];
        #pragma unroll
        for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                o_acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                m_run[mi][i] = -INFINITY;
                l_run[mi][i] = 0.0f;
            }
        }

        for (uint32_t tile0 = c0; tile0 < c1; tile0 += kGTKeys) {
            __syncthreads();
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
                    const uint64_t rec_idx = static_cast<uint64_t>(blk) * 2u * pool_recs +
                        static_cast<uint64_t>(kvh) * a.page_size + sl + (is_v ? pool_recs : 0ull);
                    G_CPTR(uint8_t) rec = reinterpret_cast<G_CPTR(uint8_t)>(a.kv_pool_va) + rec_idx * kRecBytes;
                    glimmer_dequant_kv_group32(rec, grp, words);
                }
                if (is_v) {
                    const uint32_t k8 = key >> 3;
                    const uint32_t k_rem = key & 7u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 16u; ++w) {
                        const uint32_t d0 = grp * 32u + 2u * w;
                        const uint32_t d1 = d0 + 1u;
                        Vt[d0 * 32u + (k8 ^ (d0 & 3u)) * 8u + k_rem] = static_cast<uint16_t>(words[w] & 0xFFFFu);
                        Vt[d1 * 32u + (k8 ^ (d1 & 3u)) * 8u + k_rem] = static_cast<uint16_t>(words[w] >> 16);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t ch = grp * 4u + s;
                        const g_u32x4 kw = {
                            words[4u * s + 0u],
                            words[4u * s + 1u],
                            words[4u * s + 2u],
                            words[4u * s + 3u]
                        };
                        *reinterpret_cast<g_u32x4*>(&Ks[key * 128u + (ch ^ (key & 7u)) * 8u]) = kw;
                    }
                }
            } else {
                const uint64_t pool_stride = pool_recs * kGTHd;
                G_CPTR(uint16_t) kv_pool = reinterpret_cast<G_CPTR(uint16_t)>(a.kv_pool_va);
                #pragma unroll
                for (uint32_t it = 0u; it < 2u; ++it) {
                    const uint32_t c = tid + it * 256u;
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
                    *reinterpret_cast<g_u32x4*>(&Ks[key * 128u + (ch ^ (key & 7u)) * 8u]) = kv;
                    const uint32_t k8 = key >> 3;
                    const uint32_t k_rem = key & 7u;
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint32_t w = vv[i];
                        const uint32_t d0 = ch * 8u + 2u * i;
                        const uint32_t d1 = d0 + 1u;
                        Vt[d0 * 32u + (k8 ^ (d0 & 3u)) * 8u + k_rem] = static_cast<uint16_t>(w & 0xFFFFu);
                        Vt[d1 * 32u + (k8 ^ (d1 & 3u)) * 8u + k_rem] = static_cast<uint16_t>(w >> 16);
                    }
                }
            }
            __syncthreads();

            hix2_f32x8 s_acc[kMPerWave];
            #pragma unroll
            for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
                s_acc[mi] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }
            const uint32_t k_row = key_base + static_cast<uint32_t>(lane_rc);
            #pragma unroll 1
            for (uint32_t kt = 0u; kt < kGTHd; kt += 16u) {
                const uint32_t ch_lo = kt >> 3;
                const uint32_t ch_hi = ch_lo + 1u;
                const v4u32 k_lo = *reinterpret_cast<const v4u32*>(&Ks[k_row * 128u + (ch_lo ^ (k_row & 7u)) * 8u]);
                const v4u32 k_hi = *reinterpret_cast<const v4u32*>(&Ks[k_row * 128u + (ch_hi ^ (k_row & 7u)) * 8u]);
                const hix2_f16x16 kb = hix2_wmma_pack_f16x16(k_lo, k_hi);
                #pragma unroll
                for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
                    const uint32_t q_row = row_base + mi * 16u + static_cast<uint32_t>(lane_rc);
                    const v4u32 q_lo = *reinterpret_cast<const v4u32*>(&Qs[q_row * 128u + (ch_lo ^ (q_row & 7u)) * 8u]);
                    const v4u32 q_hi = *reinterpret_cast<const v4u32*>(&Qs[q_row * 128u + (ch_hi ^ (q_row & 7u)) * 8u]);
                    s_acc[mi] = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(q_lo, q_hi), kb, s_acc[mi]);
                }
            }

            const uint32_t col_k = key_base + static_cast<uint32_t>(hix2_wmma_col(lane));
            const uint32_t kp = tile0 + col_k;
            #pragma unroll
            for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t rr = row_base + mi * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
                    const uint32_t r_tok = t0 + rr / G;
                    const uint32_t r_pos = start_pos + r_tok;
                    const uint32_t r_lo = (window != 0u && r_pos + 1u > window) ? (r_pos + 1u - window) : 0u;
                    const bool valid = (r_tok < M) && (kp < c1) && (kp <= r_pos) && (kp >= r_lo);
                    s_acc[mi][i] = valid ? (s_acc[mi][i] * scale) : -INFINITY;
                    float mx = s_acc[mi][i];
                    mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
                    mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
                    mx = fmaxf(mx, hix2_shfl_xor_f32<4>(mx));
                    mx = fmaxf(mx, hix2_shfl_xor_f32<8>(mx));
                    if (lane_rc == 0) s_mx[rr][wg_kn] = mx;
                }
            }
            __syncthreads();

            const uint32_t p_k8 = col_k >> 3;
            const uint32_t p_krem = col_k & 7u;
            #pragma unroll
            for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t rr = row_base + mi * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
                    const float mx = fmaxf(s_mx[rr][0], s_mx[rr][1]);
                    const float m_new = fmaxf(m_run[mi][i], mx);
                    const bool live = (m_new != -INFINITY);
                    const float corr = live ? hw_exp2_f32((m_run[mi][i] - m_new) * HIX2_LOG2E) : 1.0f;
                    const float pw = live ? hw_exp2_f32((s_acc[mi][i] - m_new) * HIX2_LOG2E) : 0.0f;
                    const uint16_t ph = hix2_f2h_bits(pw);
                    Ps[rr * 32u + (p_k8 ^ (rr & 3u)) * 8u + p_krem] = ph;

                    float ls = hix2_h_bits2f(ph);
                    ls += hix2_shfl_xor_f32<1>(ls);
                    ls += hix2_shfl_xor_f32<2>(ls);
                    ls += hix2_shfl_xor_f32<4>(ls);
                    ls += hix2_shfl_xor_f32<8>(ls);
                    if (lane_rc == 0) s_lsum[rr][wg_kn] = ls;

                    s_acc[mi][i] = corr;
                    m_run[mi][i] = m_new;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) o_acc[mi][ni][i] *= corr;
                }
            }
            __syncthreads();

            #pragma unroll
            for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t rr = row_base + mi * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
                    l_run[mi][i] = l_run[mi][i] * s_acc[mi][i] + s_lsum[rr][0] + s_lsum[rr][1];
                }
            }

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t d_row = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u +
                    static_cast<uint32_t>(lane_rc);
                const uint32_t d_sw = d_row & 3u;
                const v4u32 v0_lo = *reinterpret_cast<const v4u32*>(&Vt[d_row * 32u + (0u ^ d_sw) * 8u]);
                const v4u32 v0_hi = *reinterpret_cast<const v4u32*>(&Vt[d_row * 32u + (1u ^ d_sw) * 8u]);
                const v4u32 v1_lo = *reinterpret_cast<const v4u32*>(&Vt[d_row * 32u + (2u ^ d_sw) * 8u]);
                const v4u32 v1_hi = *reinterpret_cast<const v4u32*>(&Vt[d_row * 32u + (3u ^ d_sw) * 8u]);
                const hix2_f16x16 vb0 = hix2_wmma_pack_f16x16(v0_lo, v0_hi);
                const hix2_f16x16 vb1 = hix2_wmma_pack_f16x16(v1_lo, v1_hi);
                #pragma unroll
                for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
                    const uint32_t q_row = row_base + mi * 16u + static_cast<uint32_t>(lane_rc);
                    const uint32_t q_sw = q_row & 3u;
                    const v4u32 p0_lo = *reinterpret_cast<const v4u32*>(&Ps[q_row * 32u + (0u ^ q_sw) * 8u]);
                    const v4u32 p0_hi = *reinterpret_cast<const v4u32*>(&Ps[q_row * 32u + (1u ^ q_sw) * 8u]);
                    const v4u32 p1_lo = *reinterpret_cast<const v4u32*>(&Ps[q_row * 32u + (2u ^ q_sw) * 8u]);
                    const v4u32 p1_hi = *reinterpret_cast<const v4u32*>(&Ps[q_row * 32u + (3u ^ q_sw) * 8u]);
                    o_acc[mi][ni] = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(p0_lo, p0_hi), vb0, o_acc[mi][ni]);
                    o_acc[mi][ni] = hix2_wmma_f32_f16(hix2_wmma_pack_f16x16(p1_lo, p1_hi), vb1, o_acc[mi][ni]);
                }
            }
        }

        const uint32_t d_col = static_cast<uint32_t>(hix2_wmma_col(lane));
        G_PTR(float) partial = SplitK ? reinterpret_cast<G_PTR(float)>(a.partial_va) : static_cast<G_PTR(float)>(nullptr);
        #pragma unroll
        for (uint32_t mi = 0u; mi < kMPerWave; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = row_base + mi * 16u + static_cast<uint32_t>(hix2_wmma_row(lane, i));
                const uint32_t r_tok = t0 + rr / G;
                if (r_tok >= M) continue;
                const uint32_t r_head = kvh * G + rr % G;
                if constexpr (SplitK) {
                    G_PTR(float) po = partial + ((static_cast<uint64_t>(r_tok) * a.n_q + r_head) * ns + split) * 130u;
                    if (wg_kn == 0 && d_col == 0u) {
                        po[0] = m_run[mi][i];
                        po[1] = l_run[mi][i];
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const uint32_t d = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u + d_col;
                        po[2u + d] = o_acc[mi][ni][i];
                    }
                } else {
                    const float inv_l = (l_run[mi][i] > 0.0f) ? (1.0f / l_run[mi][i]) : 0.0f;
                    const uint64_t out_off = (static_cast<uint64_t>(r_tok) * a.n_q + r_head) * kGTHd;
                    G_PTR(uint16_t) op = out + out_off;
                    G_CPTR(uint16_t) gp = (gate != nullptr) ? (gate + out_off) : static_cast<G_CPTR(uint16_t)>(nullptr);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const uint32_t d = (static_cast<uint32_t>(wg_kn) * 4u + static_cast<uint32_t>(ni)) * 16u + d_col;
                        float val = hix2_round_f16_f(o_acc[mi][ni][i] * inv_l);
                        if (gp != nullptr) {
                            val *= glimmer_sigmoid_f32(hix2_h_bits2f(gp[d]));
                        }
                        op[d] = hix2_f2h_bits(val);
                    }
                }
            }
        }
        return;
    }
#endif
    (void)UseWmma;
    constexpr uint32_t kGQKStride = kGTHd + 8u;
#if defined(HIX2_RDNA3)
    constexpr uint32_t kGVtStride = kGTKeys + 8u;
    constexpr uint32_t kGPStride = kGTKeys + 8u;
#else
    constexpr uint32_t kGVtStride = kGTKeys + 2u;
    constexpr uint32_t kGPStride = kGTKeys + 2u;
#endif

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
        __syncthreads();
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
        __syncthreads();

        float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t c = 0u; c < 16u; ++c) {
            const g_u32x4 qv = *reinterpret_cast<const g_u32x4*>(&Qs[r * kGQKStride + c * 8u]);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const g_u32x4 kv = *reinterpret_cast<const g_u32x4*>(&Ks[(g + 4u * j) * kGQKStride + c * 8u]);
                s[j] = hix2_dot2_u32(qv[0], kv[0], s[j]);
                s[j] = hix2_dot2_u32(qv[1], kv[1], s[j]);
                s[j] = hix2_dot2_u32(qv[2], kv[2], s[j]);
                s[j] = hix2_dot2_u32(qv[3], kv[3], s[j]);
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
        mx = fmaxf(mx, hix2_shfl_xor_f32<1>(mx));
        mx = fmaxf(mx, hix2_shfl_xor_f32<2>(mx));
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
        lsum += hix2_shfl_xor_f32<1>(lsum);
        lsum += hix2_shfl_xor_f32<2>(lsum);
        l_run = l_run * corr + lsum;
        m_run = m_new;
        #pragma unroll
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        __syncthreads();

        #pragma unroll 1
        for (uint32_t i = 0u; i < kGTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<const uint32_t*>(&Ps[r * kGPStride + 2u * i]);
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<const uint32_t*>(&Vt[(g + 4u * j) * kGVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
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

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<false, true, false, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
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

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_split_f16(Hix2GlimmerAttnArgs a) {
    glimmer_attn_tiled_run<false, true, true, 64u>(a);
}

extern "C" __global__ __launch_bounds__(256)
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
#if defined(HIX2_RDNA3)
    glimmer_attn_tiled_run<false, true, false, 128u>(a);
#else
    glimmer_attn_tiled_run<false, false, false, 64u>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256)
void hix2_glimmer_attn_tiled_bq8_i8(Hix2GlimmerAttnArgs a) {
#if defined(HIX2_RDNA3)
    glimmer_attn_tiled_run<true, true, false, 128u>(a);
#else
    glimmer_attn_tiled_run<true, false, false, 64u>(a);
#endif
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
    const float w_sq = hix2_wave_sum_f32(sq);
    const float w_mx = hix2_wave_max_f32(max_uw);
    if (lane == 0u) {
        s_sum[wave] = w_sq;
        s_max[wave] = w_mx;
    }
    __syncthreads();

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
    const float inv1 = rsqrtf(hix2_block_sum_256_f32(sq1, s_sum) / static_cast<float>(a.hidden) + a.eps_post);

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
            r_pk[i] = hix2_pack_h2_bits(y0, y1);
            sq2 += y0 * y0 + y1 * y1;
            max_uw2 = fmaxf(max_uw2, fmaxf(fabsf(y0 * wnv[i * 2 + 0]), fabsf(y1 * wnv[i * 2 + 1])));
        }
        resid[u4_idx] = make_uint4(r_pk[0], r_pk[1], r_pk[2], r_pk[3]);
    }

    const float w_sq2 = hix2_wave_sum_f32(sq2);
    const float w_mx2 = hix2_wave_max_f32(max_uw2);
    __syncthreads();
    if (lane == 0u) {
        s_sum[wave] = w_sq2;
        s_max[wave] = w_mx2;
    }
    __syncthreads();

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

    const float w_mx = hix2_wave_max_f32(max_abs);
    if (lane == 0u) s_max[wave] = w_mx;
    __syncthreads();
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
