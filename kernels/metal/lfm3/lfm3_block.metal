#include "hix2_metal_common.h"
#include "hix2_metal_rkv_gqa.h"

// out[t,:] = embed[ids[t],:]      grid=(M), block=(256)
kernel void hix2_lfm3_embed_gather_f16(
    constant Hix2Lfm3EmbedArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const uint32_t* ids = reinterpret_cast<device const uint32_t*>(a.ids_va);
    const uint32_t id = ids[gid.x];
    if ((a.hidden & 7u) == 0u && ((a.embed_va | a.out_va) & 15ull) == 0ull) {
        device const uint4* src4 = reinterpret_cast<device const uint4*>(a.embed_va);
        device uint4* dst4 = reinterpret_cast<device uint4*>(a.out_va);
        const uint32_t v4s = a.hidden >> 3;
        const uint64_t row = uint64_t(id) * v4s;
        const uint64_t o = uint64_t(gid.x) * v4s;
        for (uint32_t i = lid.x; i < v4s; i += 256u) dst4[o + i] = src4[row + i];
        return;
    }
    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.embed_va);
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint64_t row = uint64_t(id) * a.hidden;
    const uint64_t o = uint64_t(gid.x) * a.hidden;
    for (uint32_t i = lid.x; i < a.hidden; i += 256u) dst[o + i] = src[row + i];
}

// out[t,:] = (resid ? resid[t,:] : 0) + round_f16(x[t,:]*inv) * w      grid=(M), block=(256)
kernel void hix2_lfm3_rmsnorm_f16(
    constant Hix2Lfm3RmsNormArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[8];
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va);
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device const uint16_t* resid = reinterpret_cast<device const uint16_t*>(a.resid_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t hidden = a.hidden;
    const uint32_t tid = lid.x;
    const uint64_t off = uint64_t(gid.x) * hidden;

    float sq = 0.0f;
    for (uint32_t h = tid; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq = fma(v, v, sq);
    }
    const float inv = rsqrt(hix2_block_sum_256_f32(sq, s_red, tid) / float(hidden) + a.eps);
    for (uint32_t h = tid; h < hidden; h += 256u) {
        float y = hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv) * hix2_h_bits2f(w[h]);
        if (resid != nullptr) y = hix2_round_f16_f(y) + hix2_h_bits2f(resid[off + h]);
        out[off + h] = hix2_f2h_bits(y);
    }
}

// Fused sandwich boundary: resid += rmsnorm(x)*w_post; out_next = rmsnorm(resid)*w_next.
kernel void hix2_lfm3_post_add_rmsnorm_f16(
    constant Hix2Lfm3PostAddRmsNormArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[8];
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va);
    device const uint16_t* wp = reinterpret_cast<device const uint16_t*>(a.w_post_va);
    device uint16_t* resid = reinterpret_cast<device uint16_t*>(a.resid_va);
    device const uint16_t* wn = reinterpret_cast<device const uint16_t*>(a.w_next_va);
    device uint16_t* out_next = reinterpret_cast<device uint16_t*>(a.out_next_va);
    const uint32_t hidden = a.hidden;
    const uint32_t tid = lid.x;
    const uint64_t off = uint64_t(gid.x) * hidden;

    float sq1 = 0.0f;
    for (uint32_t h = tid; h < hidden; h += 256u) {
        const float v = hix2_h_bits2f(x[off + h]);
        sq1 = fma(v, v, sq1);
    }
    const float inv1 = rsqrt(hix2_block_sum_256_f32(sq1, s_red, tid) / float(hidden) + a.eps);

    float sq2 = 0.0f;
    for (uint32_t h = tid; h < hidden; h += 256u) {
        const float y = hix2_round_f16_f(hix2_round_f16_f(hix2_h_bits2f(x[off + h]) * inv1) * hix2_h_bits2f(wp[h])) + hix2_h_bits2f(resid[off + h]);
        const uint16_t hb = hix2_f2h_bits(y);
        resid[off + h] = hb;
        const float hf = hix2_h_bits2f(hb);
        sq2 = fma(hf, hf, sq2);
    }
    const float inv2 = rsqrt(hix2_block_sum_256_f32(sq2, s_red, tid) / float(hidden) + a.eps);
    for (uint32_t h = tid; h < hidden; h += 256u) {
        const float n = hix2_round_f16_f(hix2_h_bits2f(resid[off + h]) * inv2) * hix2_h_bits2f(wn[h]);
        out_next[off + h] = hix2_f2h_bits(n);
    }
}

kernel void hix2_lfm3_add_f16(
    constant Hix2Lfm3AddArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t i = uint64_t(gid.x) * 256ull + lid.x;
    if (i >= a.n) return;
    device const uint16_t* pa = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint16_t* pb = reinterpret_cast<device const uint16_t*>(a.b_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    out[i] = hix2_f2h_bits(hix2_h_bits2f(pa[i]) + hix2_h_bits2f(pb[i]));
}

kernel void hix2_lfm3_layernorm_f16(
    constant Hix2Lfm3LayerNormArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float s_red[8];
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va);
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device const uint16_t* b = reinterpret_cast<device const uint16_t*>(a.b_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t width = a.width;
    const uint32_t tid = lid.x;
    const uint64_t off = uint64_t(gid.x) * width;

    float sum = 0.0f;
    for (uint32_t h = tid; h < width; h += 256u) sum += hix2_h_bits2f(x[off + h]);
    const float mean = hix2_block_sum_256_f32(sum, s_red, tid) / float(width);
    float sq = 0.0f;
    for (uint32_t h = tid; h < width; h += 256u) {
        const float d = hix2_h_bits2f(x[off + h]) - mean;
        sq = fma(d, d, sq);
    }
    const float inv = rsqrt(hix2_block_sum_256_f32(sq, s_red, tid) / float(width) + a.eps);
    for (uint32_t h = tid; h < width; h += 256u) {
        out[off + h] = hix2_f2h_bits((hix2_h_bits2f(x[off + h]) - mean) * inv * hix2_h_bits2f(w[h]) + hix2_h_bits2f(b[h]));
    }
}

kernel void hix2_lfm3_bias_act_f16(
    constant Hix2Lfm3BiasActArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t i = uint64_t(gid.x) * 256ull + lid.x;
    if (i >= a.n) return;
    device const uint16_t* x = reinterpret_cast<device const uint16_t*>(a.x_va);
    device const uint16_t* bias = reinterpret_cast<device const uint16_t*>(a.bias_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t col = uint32_t(i % a.width);
    float v = hix2_round_f16_f(hix2_h_bits2f(x[i]) + hix2_h_bits2f(bias[col]));
    if (a.act == 1u) v = hix2_gelu_erf(v);
    else if (a.act == 2u) v = hix2_silu_f32(v);
    out[i] = hix2_f2h_bits(v);
}

kernel void hix2_lfm3_swiglu_f16(
    constant Hix2Lfm3SwigluArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t i = uint64_t(gid.x) * 256ull + lid.x;
    if (i >= a.n) return;
    device const uint16_t* pa = reinterpret_cast<device const uint16_t*>(a.a_va);
    device const uint16_t* pb = reinterpret_cast<device const uint16_t*>(a.b_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const float g = hix2_h_bits2f(pa[i]);
    out[i] = hix2_f2h_bits(hix2_silu_f32(g) * hix2_h_bits2f(pb[i]));
}

template <uint32_t KSize>
static inline void lfm3_short_conv_run(
    device const uint16_t* bcx,
    device const uint16_t* w,
    device uint16_t* state,
    device uint16_t* out,
    uint32_t hidden,
    uint32_t m_tokens,
    uint32_t t0,
    uint32_t t1,
    uint32_t update_state,
    uint32_t c) {
    constexpr uint32_t kHist = KSize - 1u;
    const uint64_t row = 3ull * hidden;
    if (update_state == 2u) {
        if (m_tokens == 0u || t0 != 0u) return;
        const uint32_t keep = (m_tokens < kHist) ? (kHist - m_tokens) : 0u;
        uint16_t h_new[kHist];
        for (uint32_t k = 0u; k < kHist; ++k) {
            if (k < keep) {
                h_new[k] = state[uint64_t(c) * kHist + (k + m_tokens)];
            } else {
                const uint32_t src_t = m_tokens - (kHist - k);
                const uint64_t base = uint64_t(src_t) * row;
                const float bv = hix2_h_bits2f(bcx[base + c]);
                const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
                h_new[k] = hix2_f2h_bits(hix2_round_f16_f(bv * xv));
            }
        }
        for (uint32_t k = 0u; k < kHist; ++k) {
            state[uint64_t(c) * kHist + k] = h_new[k];
        }
        return;
    }
    float wk[KSize];
    float h[kHist];
    for (uint32_t k = 0u; k < KSize; ++k) wk[k] = hix2_h_bits2f(w[uint64_t(c) * KSize + k]);
    if (t0 == 0u) {
        for (uint32_t k = 0u; k < kHist; ++k) h[k] = hix2_h_bits2f(state[uint64_t(c) * kHist + k]);
    } else {
        for (uint32_t k = 0u; k < kHist; ++k) {
            const uint64_t base = uint64_t(t0 - kHist + k) * row;
            const float bv = hix2_h_bits2f(bcx[base + c]);
            const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
            h[k] = hix2_round_f16_f(bv * xv);
        }
    }

    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t base = uint64_t(t) * row;
        const float bv = hix2_h_bits2f(bcx[base + c]);
        const float cv = hix2_h_bits2f(bcx[base + hidden + c]);
        const float xv = hix2_h_bits2f(bcx[base + 2ull * hidden + c]);
        const float u = hix2_round_f16_f(bv * xv);
        float acc = wk[kHist] * u;
        for (uint32_t k = 0u; k < kHist; ++k) acc = fma(wk[k], h[k], acc);
        for (uint32_t k = 0u; k + 1u < kHist; ++k) h[k] = h[k + 1u];
        h[kHist - 1u] = u;
        out[uint64_t(t) * hidden + c] = hix2_f2h_bits(cv * hix2_round_f16_f(acc));
    }
    if (update_state != 0u && t1 == m_tokens) {
        for (uint32_t k = 0u; k < kHist; ++k) state[uint64_t(c) * kHist + k] = hix2_f2h_bits(h[k]);
    }
}

kernel void hix2_lfm3_short_conv_f16(
    constant Hix2Lfm3ShortConvArgs& a [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const bool bd = a.desc_va != 0ull;
    const uint32_t sq = bd ? gid.y : 0u;
    device const uint16_t* bcx = reinterpret_cast<device const uint16_t*>(a.bcx_va) + uint64_t(sq) * 3ull * a.hidden;
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device uint16_t* state = reinterpret_cast<device uint16_t*>(
        bd ? reinterpret_cast<device const Hix2Lfm3SeqDesc*>(a.desc_va)[sq].conv_state[a.layer] : a.state_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(sq) * a.hidden;
    const uint32_t c = gid.x * 128u + lid.x;
    if (c >= a.hidden || a.ksize > 8u || a.ksize < 2u) return;

    uint32_t t0 = 0u;
    uint32_t t1 = a.m_tokens;
    if (!bd && grid_dim.y > 1u) {
        t0 = gid.y * 64u;
        if (t0 >= a.m_tokens) return;
        t1 = min(t0 + 64u, a.m_tokens);
    }
    switch (a.ksize) {
        case 2u: lfm3_short_conv_run<2u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
        case 3u: lfm3_short_conv_run<3u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
        case 4u: lfm3_short_conv_run<4u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
        case 5u: lfm3_short_conv_run<5u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
        case 6u: lfm3_short_conv_run<6u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
        case 7u: lfm3_short_conv_run<7u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
        default: lfm3_short_conv_run<8u>(bcx, w, state, out, a.hidden, a.m_tokens, t0, t1, a.update_state, c); break;
    }
}

static inline int32_t lfm3_slot(device const int32_t* block_table, uint32_t pos, uint32_t page_size, uint32_t page_mask = 0u) {
    const uint32_t pg = pos / page_size;
    return block_table[page_mask ? (pg & page_mask) : pg] * int32_t(page_size) + int32_t(pos % page_size);
}

// grid=(M, n_q + 2*n_kv), block=(32)
kernel void hix2_lfm3_qk_prep_f16(
    constant Hix2Lfm3QkPrepArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const bool bd = a.desc_va != 0ull;
    device const Hix2Lfm3SeqDesc* dsc = reinterpret_cast<device const Hix2Lfm3SeqDesc*>(a.desc_va) + (bd ? gid.x : 0u);
    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k = reinterpret_cast<device const uint16_t*>(a.k_va);
    device const uint16_t* v = reinterpret_cast<device const uint16_t*>(a.v_va);
    device const uint16_t* q_norm_w = reinterpret_cast<device const uint16_t*>(a.q_norm_w_va);
    device const uint16_t* k_norm_w = reinterpret_cast<device const uint16_t*>(a.k_norm_w_va);
    device uint16_t* q_out = reinterpret_cast<device uint16_t*>(a.q_out_va);
    device uint16_t* k_cache = reinterpret_cast<device uint16_t*>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    device uint16_t* v_cache = reinterpret_cast<device uint16_t*>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    device const int32_t* block_table = reinterpret_cast<device const int32_t*>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t t = gid.x;
    const uint32_t h = gid.y;
    const uint32_t lane = lid.x;
    const uint32_t pos = bd ? dsc->start_pos : (a.start_pos + t);

    const uint32_t kind = h < a.n_q ? 0u : (h < a.n_q + a.n_kv ? 1u : 2u);
    const uint32_t hh = kind == 0u ? h : (kind == 1u ? h - a.n_q : h - a.n_q - a.n_kv);
    device const uint16_t* src = (kind == 0u ? q : (kind == 1u ? k : v)) +
        (uint64_t(t) * (kind == 0u ? a.n_q : a.n_kv) + hh) * a.head_dim;
    const uint64_t blk_slot = uint64_t(lfm3_slot(block_table, pos, a.page_size, a.pad));
    const uint64_t slot = blk_slot * a.n_kv * a.head_dim + uint64_t(hh) * a.head_dim;

    if (kind == 2u) {
        if ((a.head_dim & 7u) == 0u && (((uint64_t(src) | uint64_t(v_cache + slot)) & 15ull) == 0ull)) {
            const uint32_t nv4 = a.head_dim >> 3;
            for (uint32_t c = lane; c < nv4; c += 32u) {
                reinterpret_cast<device uint4*>(v_cache + slot)[c] = reinterpret_cast<device const uint4*>(src)[c];
            }
            return;
        }
        for (uint32_t d = lane; d < a.head_dim; d += 32u) v_cache[slot + d] = src[d];
        return;
    }

    device const uint16_t* nw = kind == 0u ? q_norm_w : k_norm_w;
    const uint32_t half_d = a.head_dim / 2u;
    float a0[2] = {0.0f, 0.0f};
    float a1[2] = {0.0f, 0.0f};
    float sqv = 0.0f;
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half_d) {
            a0[j] = hix2_h_bits2f(src[i]);
            a1[j] = hix2_h_bits2f(src[i + half_d]);
            sqv = fma(a0[j], a0[j], fma(a1[j], a1[j], sqv));
        }
    }
    const float inv = rsqrt(simd_sum(sqv) / float(a.head_dim) + a.eps);
    const float neg2_log2_theta_over_hd = (-2.0f / float(a.head_dim)) * log2(a.rope_theta);
    device uint16_t* dst = kind == 0u ? (q_out + (uint64_t(t) * a.n_q + hh) * a.head_dim) : (k_cache + slot);
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        if (i < half_d) {
            const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
            const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + half_d]));
            float cs = 1.0f, sn = 0.0f;
            if (i < a.rope_angles) {
                const float freq = exp2(float(i) * neg2_log2_theta_over_hd);
                const float ang = float(pos) * freq;
                sn = sincos(ang, cs);
                cs = hix2_round_f16_f(cs);
                sn = hix2_round_f16_f(sn);
            }
            dst[i] = hix2_f2h_bits(x0 * cs - x1 * sn);
            dst[i + half_d] = hix2_f2h_bits(x1 * cs + x0 * sn);
        }
    }
}

// Decode / small-batch attention, split over keys. grid=(n_splits, n_kv, M), block=(32*G)
kernel void hix2_lfm3_attn_split_f16(
    constant Hix2Lfm3AttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t t = gid.z, kvh = gid.y, split = gid.x;
    const bool bd = a.desc_va != 0ull;
    device const Hix2Lfm3SeqDesc* dsc = reinterpret_cast<device const Hix2Lfm3SeqDesc*>(a.desc_va) + (bd ? t : 0u);
    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k_cache = reinterpret_cast<device const uint16_t*>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    device const uint16_t* v_cache = reinterpret_cast<device const uint16_t*>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    device float* partial = reinterpret_cast<device float*>(a.partial_va);
    device const int32_t* block_table = reinterpret_cast<device const int32_t*>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_size = a.page_size, n_q = a.n_q, n_kv = a.n_kv, hd = a.head_dim, window = a.window;
    const uint32_t G = n_q / n_kv;
    const uint32_t tid = lid.x, wave = tid >> 5, lane = tid & 31u;
    const uint32_t nthr = 32u * G;
    const uint32_t h = kvh * G + wave;
    const uint32_t pos = bd ? dsc->start_pos : (a.start_pos + t);
    const uint32_t lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const uint32_t len = pos + 1u - lo;
    uint32_t chunk = (len + a.n_splits - 1u) / a.n_splits;
    chunk = (chunk + 31u) & ~31u;
    const uint32_t c0 = lo + split * chunk;
    const uint32_t c1 = min(pos + 1u, c0 + chunk);
    const uint32_t epl = hd / 32u;
    const uint32_t cpr = hd / 8u;
    const float scale = rsqrt(float(hd));
    device float* po = partial + ((uint64_t(t) * n_q + h) * a.n_splits + split) * (hd + 2u);

    threadgroup uint16_t Qs[8 * 136];
    threadgroup uint16_t Ks[32 * 136];
    threadgroup uint16_t Vs[32 * 128];

    for (uint32_t i = tid; i < G * cpr; i += nthr) {
        const uint32_t row = i / cpr, ch = i % cpr;
        *reinterpret_cast<threadgroup uint4*>(&Qs[row * 136u + ch * 8u]) =
            *reinterpret_cast<device const uint4*>(q + (uint64_t(t) * n_q + kvh * G + row) * hd + ch * 8u);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -INFINITY, l_run = 0.0f;
    for (uint32_t tile0 = c0; tile0 < c1; tile0 += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = tid; i < 32u * cpr; i += nthr) {
            const uint32_t key = i / cpr, ch = i % cpr;
            uint4 kv = uint4(0u), vv = uint4(0u);
            if (tile0 + key < c1) {
                const uint64_t base = (uint64_t(lfm3_slot(block_table, tile0 + key, page_size, a.pad)) * n_kv + kvh) * hd + ch * 8u;
                kv = *reinterpret_cast<device const uint4*>(k_cache + base);
                vv = *reinterpret_cast<device const uint4*>(v_cache + base);
            }
            *reinterpret_cast<threadgroup uint4*>(&Ks[key * 136u + ch * 8u]) = kv;
            *reinterpret_cast<threadgroup uint4*>(&Vs[key * hd + ch * 8u]) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = 0.0f;
        for (uint32_t c = 0u; c < cpr; ++c) {
            const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&Qs[wave * 136u + c * 8u]);
            const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&Ks[lane * 136u + c * 8u]);
            s = hix2_dot_u4_f16(qv, kv, s);
        }
        const bool valid = tile0 + lane < c1;
        s = valid ? s * scale : -INFINITY;
        const float m_new = max(m_run, simd_max(s));
        const float corr = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        const float p = valid ? exp(s - m_new) : 0.0f;
        l_run = l_run * corr + simd_sum(p);
        m_run = m_new;
        for (uint32_t j = 0u; j < 4u; ++j) acc[j] *= corr;
        for (uint32_t key = 0u; key < 32u; ++key) {
            const float pk = simd_shuffle(p, ushort(key));
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < epl) acc[j] = fma(pk, hix2_h_bits2f(Vs[key * hd + lane + 32u * j]), acc[j]);
            }
        }
    }

    if (a.n_splits == 1u && a.partial_va == 0ull) {
        const float g = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[uint64_t(t) * n_q + h]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + exp(-g)));
        device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + (uint64_t(t) * n_q + h) * hd;
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l_run) * sg);
        }
        return;
    }
    if (lane == 0u) {
        po[0] = m_run;
        po[1] = l_run;
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (j < epl) po[2u + lane + 32u * j] = acc[j];
    }
}

kernel void hix2_lfm3_attn_combine_f16(
    constant Hix2Lfm3AttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const float* partial = reinterpret_cast<device const float*>(a.partial_va);
    device const uint16_t* gate = reinterpret_cast<device const uint16_t*>(a.gate_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t n_q = a.n_q, hd = a.head_dim, ns = a.n_splits;
    const uint32_t t = gid.x, h = gid.y, lane = lid.x;
    const uint32_t epl = hd / 32u;
    device const float* ps = partial + (uint64_t(t) * n_q + h) * ns * (hd + 2u);
    float mx = -INFINITY;
    for (uint32_t s = 0u; s < ns; ++s) mx = max(mx, ps[s * (hd + 2u)]);
    float l = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t s = 0u; s < ns; ++s) {
        const float ms = ps[s * (hd + 2u)];
        if (ms == -INFINITY) continue;
        const float w = exp(ms - mx);
        l += w * ps[s * (hd + 2u) + 1u];
        for (uint32_t j = 0u; j < 4u; ++j) {
            if (j < epl) acc[j] = fma(w, ps[s * (hd + 2u) + 2u + lane + 32u * j], acc[j]);
        }
    }
    const float g = hix2_h_bits2f(gate[uint64_t(t) * n_q + h]);
    const float sg = hix2_round_f16_f(1.0f / (1.0f + exp(-g)));
    device uint16_t* op = out + (uint64_t(t) * n_q + h) * hd;
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (j < epl) op[lane + 32u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] / l) * sg);
    }
}

// Tiled prefill attention: grid=(ceil(M/BQ), n_kv, n_splits), block=(128), head_dim==128, BQ=32/(n_q/n_kv).
// Uses 28,288 B TG memory (within 32 KiB Apple Silicon limit) and 4-lane SIMDgroup shuffles per row.
static inline bool lfm3_d1_valid(
    uint32_t mode,
    uint32_t state_len,
    uint32_t pos,
    uint32_t kp,
    int32_t q_grp,
    int32_t k_grp) {
    if (mode == HIX2_LFM3_D1_MASK_PROMPT) return true;
    if (mode == HIX2_LFM3_D1_MASK_SET) {
        return (pos < state_len) || (kp < state_len) || (q_grp > 0 && q_grp == k_grp);
    }
    return (kp <= pos) || (pos < state_len && kp < state_len);
}

static inline void lfm3_attn_tiled_core(
    constant Hix2Lfm3AttnArgs& a,
    uint3 gid,
    uint3 lid,
    bool SplitK,
    bool D1Mask,
    uint64_t groups_va,
    uint32_t state_len,
    uint32_t d1_mode,
    threadgroup uint16_t* Qs,
    threadgroup uint16_t* Ks,
    threadgroup uint16_t* Vt,
    threadgroup uint16_t* Ps,
    threadgroup int32_t* Kgrp) {
    constexpr uint32_t kTRows = 32u;
    constexpr uint32_t kTKeys = 32u;
    constexpr uint32_t kTHd = 128u;
    constexpr uint32_t kQKStride = kTHd + 8u;
    constexpr uint32_t kVtStride = kTKeys + 2u;
    constexpr uint32_t kPStride = kTKeys + 2u;

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k_cache = reinterpret_cast<device const uint16_t*>(a.k_cache_va);
    device const uint16_t* v_cache = reinterpret_cast<device const uint16_t*>(a.v_cache_va);
    device const uint16_t* gate = reinterpret_cast<device const uint16_t*>(a.gate_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    device const int32_t* block_table = reinterpret_cast<device const int32_t*>(a.block_table_va);
    device const int32_t* groups = reinterpret_cast<device const int32_t*>(groups_va);
    const uint32_t page_size = a.page_size, start_pos = a.start_pos, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t window = a.window, M = a.m_tokens;
    const uint32_t G = n_q / n_kv;
    const uint32_t BQ = kTRows / G;
    const uint32_t t0 = gid.x * BQ;
    const uint32_t kvh = gid.y;
    const uint32_t tid = lid.x;
    const uint32_t r = tid >> 2, g = tid & 3u;
    const uint32_t tok = t0 + r / G;
    const uint32_t head = kvh * G + r % G;
    const bool row_ok = tok < M;
    const uint32_t pos = start_pos + tok;
    const uint32_t row_lo = (window != 0u && pos + 1u > window) ? pos + 1u - window : 0u;
    const int32_t q_grp = (D1Mask && d1_mode == HIX2_LFM3_D1_MASK_SET && row_ok && pos >= state_len) ? groups[pos] : 0;
    const float scale = rsqrt(float(kTHd));

    for (uint32_t c = tid; c < kTRows * 16u; c += 128u) {
        const uint32_t row = c >> 4, ch = c & 15u;
        const uint32_t tk = t0 + row / G;
        const uint32_t hd = kvh * G + row % G;
        uint4 v = uint4(0u);
        if (tk < M) v = *reinterpret_cast<device const uint4*>(q + (uint64_t(tk) * n_q + hd) * kTHd + ch * 8u);
        *reinterpret_cast<threadgroup uint4*>(&Qs[row * kQKStride + ch * 8u]) = v;
    }

    const uint32_t first_pos = start_pos + t0;
    const uint32_t last_tok = min(t0 + BQ, M) - 1u;
    const uint32_t kv_hi = D1Mask ? (start_pos + M - 1u) : (start_pos + last_tok);
    const uint32_t kv_lo = D1Mask ? 0u : ((window != 0u && first_pos + 1u > window) ? first_pos + 1u - window : 0u);
    const uint32_t ns = SplitK ? (a.n_splits > 0u ? a.n_splits : 1u) : 1u;
    const uint32_t split = SplitK ? gid.z : 0u;
    const uint32_t total_keys = kv_hi + 1u - kv_lo;
    const uint32_t c0 = SplitK ? (kv_lo + uint32_t((uint64_t(total_keys) * split) / ns)) : kv_lo;
    const uint32_t c1 = SplitK ? (kv_lo + uint32_t((uint64_t(total_keys) * (split + 1u)) / ns)) : (kv_hi + 1u);

    float acc[32];
    for (int j = 0; j < 32; ++j) acc[j] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    for (uint32_t tile0 = c0; tile0 < c1; tile0 += kTKeys) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t c = tid; c < kTKeys * 16u; c += 128u) {
            const uint32_t key = c >> 4, ch = c & 15u;
            const uint32_t kp = tile0 + key;
            uint4 kv = uint4(0u), vv = uint4(0u);
            if (kp <= kv_hi) {
                const uint64_t base = (uint64_t(lfm3_slot(block_table, kp, page_size, a.pad)) * n_kv + kvh) * kTHd + ch * 8u;
                kv = *reinterpret_cast<device const uint4*>(k_cache + base);
                vv = *reinterpret_cast<device const uint4*>(v_cache + base);
            }
            *reinterpret_cast<threadgroup uint4*>(&Ks[key * kQKStride + ch * 8u]) = kv;
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t w = vv[i];
                Vt[(ch * 8u + 2u * i) * kVtStride + key] = uint16_t(w & 0xFFFFu);
                Vt[(ch * 8u + 2u * i + 1u) * kVtStride + key] = uint16_t(w >> 16);
            }
        }
        if (D1Mask && d1_mode == HIX2_LFM3_D1_MASK_SET && Kgrp != nullptr && tid < kTKeys) {
            const uint32_t kp = tile0 + tid;
            Kgrp[tid] = (kp < c1 && kp >= state_len) ? groups[kp] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[8];
        for (int j = 0; j < 8; ++j) s[j] = 0.0f;
        for (uint32_t c = 0u; c < 16u; ++c) {
            const uint4 qv = *reinterpret_cast<threadgroup const uint4*>(&Qs[r * kQKStride + c * 8u]);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&Ks[(g + 4u * j) * kQKStride + c * 8u]);
                s[j] = hix2_dot_u4_f16(qv, kv, s[j]);
            }
        }
        float mx = -INFINITY;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t kp = tile0 + g + 4u * j;
            const bool mask_ok = D1Mask
                ? lfm3_d1_valid(d1_mode, state_len, pos, kp, q_grp, Kgrp != nullptr ? Kgrp[g + 4u * j] : 0)
                : (kp <= pos && kp >= row_lo);
            const bool valid = row_ok && kp < c1 && mask_ok;
            s[j] = valid ? s[j] * scale : -INFINITY;
            mx = max(mx, s[j]);
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
        const float m_new = max(m_run, mx);
        const bool live = m_new != -INFINITY;
        const float corr = (live && m_run != -INFINITY) ? exp2((m_run - m_new) * HIX2_LOG2E) : (live ? 0.0f : 1.0f);
        float lsum = 0.0f;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint16_t ph = hix2_f2h_bits((live && s[j] != -INFINITY) ? exp2((s[j] - m_new) * HIX2_LOG2E) : 0.0f);
            lsum += hix2_h_bits2f(ph);
            Ps[r * kPStride + g + 4u * j] = ph;
        }
        lsum += simd_shuffle_xor(lsum, ushort(1));
        lsum += simd_shuffle_xor(lsum, ushort(2));
        l_run = l_run * corr + lsum;
        m_run = m_new;
        for (int j = 0; j < 32; ++j) acc[j] *= corr;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t i = 0u; i < kTKeys / 2u; ++i) {
            const uint32_t pp = *reinterpret_cast<threadgroup const uint32_t*>(&Ps[r * kPStride + 2u * i]);
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint32_t vv = *reinterpret_cast<threadgroup const uint32_t*>(&Vt[(g + 4u * j) * kVtStride + 2u * i]);
                acc[j] = hix2_dot2_u32(pp, vv, acc[j]);
            }
        }
    }

    if (!row_ok) return;
    if (SplitK) {
        device float* partial = reinterpret_cast<device float*>(a.partial_va);
        device float* po = partial + ((uint64_t(tok) * n_q + head) * ns + split) * (kTHd + 2u);
        if (g == 0u) {
            po[0] = m_run;
            po[1] = l_run;
        }
        for (uint32_t j = 0u; j < 32u; ++j) po[2u + g + 4u * j] = acc[j];
    } else {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const float gl = hix2_h_bits2f(gate[uint64_t(tok) * n_q + head]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + exp2(-gl * HIX2_LOG2E)));
        device uint16_t* op = out + (uint64_t(tok) * n_q + head) * kTHd;
        for (uint32_t j = 0u; j < 32u; ++j) {
            op[g + 4u * j] = hix2_f2h_bits(hix2_round_f16_f(acc[j] * inv_l) * sg);
        }
    }
}

kernel void hix2_lfm3_attn_tiled_f16(
    constant Hix2Lfm3AttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint16_t Qs[32u * 136u];
    threadgroup uint16_t Ks[32u * 136u];
    threadgroup uint16_t Vt[128u * 34u];
    threadgroup uint16_t Ps[32u * 34u];
    lfm3_attn_tiled_core(a, gid, lid, false, false, 0ull, 0u, 0u, Qs, Ks, Vt, Ps, nullptr);
}

kernel void hix2_lfm3_attn_tiled_split_f16(
    constant Hix2Lfm3AttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint16_t Qs[32u * 136u];
    threadgroup uint16_t Ks[32u * 136u];
    threadgroup uint16_t Vt[128u * 34u];
    threadgroup uint16_t Ps[32u * 34u];
    lfm3_attn_tiled_core(a, gid, lid, true, false, 0ull, 0u, 0u, Qs, Ks, Vt, Ps, nullptr);
}

kernel void hix2_lfm3_attn_d1_f16(
    constant Hix2Lfm3D1AttnArgs& d1 [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint16_t Qs[32u * 136u];
    threadgroup uint16_t Ks[32u * 136u];
    threadgroup uint16_t Vt[128u * 34u];
    threadgroup uint16_t Ps[32u * 34u];
    threadgroup int32_t Kgrp[32u];
    constant Hix2Lfm3AttnArgs& base = *reinterpret_cast<constant const Hix2Lfm3AttnArgs*>(&d1);
    lfm3_attn_tiled_core(base, gid, lid, false, true, d1.groups_va, d1.state_len, d1.mode, Qs, Ks, Vt, Ps, Kgrp);
}

kernel void hix2_lfm3_attn_d1_split_f16(
    constant Hix2Lfm3D1AttnArgs& d1 [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup uint16_t Qs[32u * 136u];
    threadgroup uint16_t Ks[32u * 136u];
    threadgroup uint16_t Vt[128u * 34u];
    threadgroup uint16_t Ps[32u * 34u];
    threadgroup int32_t Kgrp[32u];
    constant Hix2Lfm3AttnArgs& base = *reinterpret_cast<constant const Hix2Lfm3AttnArgs*>(&d1);
    lfm3_attn_tiled_core(base, gid, lid, true, true, d1.groups_va, d1.state_len, d1.mode, Qs, Ks, Vt, Ps, Kgrp);
}

// Fused LFM3 Prefill MLP Up+Gate+SwiGLU GEMM:
//   out[M, N] = silu(round_f16(x[M, K] * W1^T)) * round_f16(x[M, K] * W3^T)
// grid=(ceil(M/64)*ceil(N/64)), block=(128).
// Uses simdgroup_half8x8 + 15,360 B TG memory (BM=64, BN=64, BK=32).
kernel void hix2_lfm3_mlp_swiglu_gemm_64x64(
    constant Hix2Lfm3MlpSwigluGemmArgs& p [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int kStride = BK + 8; // 40 halves

    const int M = int(p.m_tokens);
    const int N = int(p.n_rows);
    const int K = int(p.k_cols);
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int ntm = (M + BM - 1) / BM;
    const int ntn = (N + BN - 1) / BN;
    const int lb = int(gid.x);
    if (lb >= ntm * ntn) return;

    // 8-col rasterization matching HIP schedule
    int tm = 0, tn = 0;
    {
        const int sw = 8;
        const int block_sz = ntm * sw;
        if (ntn <= sw || block_sz == 0) {
            tm = lb / ntn;
            tn = lb - tm * ntn;
        } else {
            const int grp = lb / block_sz;
            const int rem = lb - grp * block_sz;
            const int col_base = grp * sw;
            const int col_w = min(sw, ntn - col_base);
            tm = rem / col_w;
            tn = col_base + (rem - tm * col_w);
        }
    }
    const int m0 = tm * BM;
    const int n0 = tn * BN;

    threadgroup half smem[3 * BM * kStride]; // 3 * 64 * 40 = 7,680 halves = 15,360 B
    threadgroup half* As = smem;
    threadgroup half* W1s = smem + BM * kStride;
    threadgroup half* W3s = smem + 2 * BM * kStride;

    device const half* X_g = reinterpret_cast<device const half*>(p.x_va);
    device const half* W1_g = reinterpret_cast<device const half*>(p.w1_va);
    device const half* W3_g = reinterpret_cast<device const half*>(p.w3_va);
    device half* Out_g = reinterpret_cast<device half*>(p.out_va);

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const int wm = int(wave >> 1);
    const int wn = int(wave & 1u);

    simdgroup_float8x8 acc1[4][4];
    simdgroup_float8x8 acc3[4][4];
    for (int mi = 0; mi < 4; ++mi) {
        for (int ni = 0; ni < 4; ++ni) {
            acc1[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc3[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const int nk = (K + BK - 1) / BK;
    const bool aligned_vec = ((K & 7) == 0) && (((p.x_va | p.w1_va | p.w3_va) & 15ull) == 0ull);
    for (int kt = 0; kt < nk; ++kt) {
        const int k_base = kt * BK;
        const bool k_full = (k_base + BK <= K);
        if (k_full && aligned_vec) {
            constexpr int kVecPerRow = BK / 8; // 4
            constexpr int kTotalVec = BM * kVecPerRow; // 256 -> 2 iters per thread
            for (int v = int(tid); v < kTotalVec; v += 128) {
                const int r = v / kVecPerRow;
                const int c = (v % kVecPerRow) * 8;
                uint4 xa = uint4(0u), b1 = uint4(0u), b3 = uint4(0u);
                if (m0 + r < M) xa = *reinterpret_cast<device const uint4*>(X_g + uint64_t(m0 + r) * K + k_base + c);
                if (n0 + r < N) {
                    b1 = *reinterpret_cast<device const uint4*>(W1_g + uint64_t(n0 + r) * K + k_base + c);
                    b3 = *reinterpret_cast<device const uint4*>(W3_g + uint64_t(n0 + r) * K + k_base + c);
                }
                *reinterpret_cast<threadgroup uint4*>(As + r * kStride + c) = xa;
                *reinterpret_cast<threadgroup uint4*>(W1s + r * kStride + c) = b1;
                *reinterpret_cast<threadgroup uint4*>(W3s + r * kStride + c) = b3;
            }
        } else {
            for (int idx = int(tid); idx < BM * BK; idx += 128) {
                const int r = idx / BK;
                const int c = idx % BK;
                const bool k_ok = (k_base + c < K);
                As[r * kStride + c] = (m0 + r < M && k_ok) ? X_g[uint64_t(m0 + r) * K + k_base + c] : half(0.0f);
                W1s[r * kStride + c] = (n0 + r < N && k_ok) ? W1_g[uint64_t(n0 + r) * K + k_base + c] : half(0.0f);
                W3s[r * kStride + c] = (n0 + r < N && k_ok) ? W3_g[uint64_t(n0 + r) * K + k_base + c] : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < BK / 8; ++ki) {
            simdgroup_half8x8 b1_frag[4];
            simdgroup_half8x8 b3_frag[4];
            for (int ni = 0; ni < 4; ++ni) {
                simdgroup_load(b1_frag[ni], W1s + (wn * 32 + ni * 8) * kStride + ki * 8, kStride, ulong2(0, 0), true);
                simdgroup_load(b3_frag[ni], W3s + (wn * 32 + ni * 8) * kStride + ki * 8, kStride, ulong2(0, 0), true);
            }
            for (int mi = 0; mi < 4; ++mi) {
                simdgroup_half8x8 a_frag;
                simdgroup_load(a_frag, As + (wm * 32 + mi * 8) * kStride + ki * 8, kStride, ulong2(0, 0), false);
                for (int ni = 0; ni < 4; ++ni) {
                    simdgroup_multiply_accumulate(acc1[mi][ni], a_frag, b1_frag[ni], acc1[mi][ni]);
                    simdgroup_multiply_accumulate(acc3[mi][ni], a_frag, b3_frag[ni], acc3[mi][ni]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse smem for per-wave 8x8 output fusion: silu(round_f16(acc1)) * round_f16(acc3)
    threadgroup float* Cs1 = reinterpret_cast<threadgroup float*>(smem) + wave * 128u;
    threadgroup float* Cs3 = Cs1 + 64u;
    const uint32_t lane = tid & 31u;
    for (int mi = 0; mi < 4; ++mi) {
        const int rm = m0 + wm * 32 + mi * 8;
        if (rm >= M) break;
        for (int ni = 0; ni < 4; ++ni) {
            const int cn = n0 + wn * 32 + ni * 8;
            if (cn >= N) break;
            simdgroup_store(acc1[mi][ni], Cs1, 8, ulong2(0, 0), false);
            simdgroup_store(acc3[mi][ni], Cs3, 8, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t idx = lane; idx < 64u; idx += 32u) {
                const int r = int(idx >> 3);
                const int c = int(idx & 7u);
                if (rm + r < M && cn + c < N) {
                    const float g = hix2_round_f16_f(Cs1[idx]);
                    const float v = hix2_round_f16_f(Cs3[idx]);
                    Out_g[uint64_t(rm + r) * N + (cn + c)] = half(hix2_silu_f32(g) * v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Spotlight Prefill-Only Attention Score Extraction (Wave32 SIMDgroup, 0 decode)
// ---------------------------------------------------------------------------

// Compute causal log-sum-exp lse[qi, h] over full KV prefix [0 .. q_pos_start + qi].
// grid = (q_m, n_q, 1), block = (32, 1, 1).
kernel void hix2_lfm3_spotlight_lse_f16(
    constant Hix2Lfm3SpotlightArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t qi = gid.x;
    const uint32_t h = gid.y;
    const uint32_t lane = lid.x;
    const uint32_t hd = a.head_dim;
    if (qi >= a.q_m || h >= a.n_q || hd == 0u || hd > 128u || (hd & 7u) != 0u) return;

    const uint32_t n_q = a.n_q;
    const uint32_t n_kv = a.n_kv;
    const uint32_t kvh = h / (n_q / n_kv);
    const uint32_t cpr = hd >> 3;
    const uint32_t kv_len = a.q_pos_start + qi + 1u;
    const float inv_temp = (a.head_inv_temps_va != 0ull)
        ? reinterpret_cast<device const float*>(a.head_inv_temps_va)[h]
        : 1.0f;
    const float scale = rsqrt(float(hd)) * inv_temp;

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k_cache = reinterpret_cast<device const uint16_t*>(a.k_cache_va);
    device const int32_t* block_table = reinterpret_cast<device const int32_t*>(a.block_table_va);
    device float* lse = reinterpret_cast<device float*>(a.lse_va);

    threadgroup uint4 Qs_u4[16];
    threadgroup uint4 Ks_u4[32 * 17];
    threadgroup uint16_t* Ks = reinterpret_cast<threadgroup uint16_t*>(Ks_u4);

    if (lane < cpr) {
        Qs_u4[lane] = *reinterpret_cast<device const uint4*>(q + (uint64_t(qi) * n_q + h) * hd + lane * 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint32_t tile0 = 0u; tile0 < kv_len; tile0 += 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint32_t i = lane; i < 32u * cpr; i += 32u) {
            const uint32_t key = i / cpr;
            const uint32_t ch = i % cpr;
            uint4 kv = uint4(0u);
            if (tile0 + key < kv_len) {
                const int32_t slot = lfm3_slot(block_table, tile0 + key, a.page_size);
                const uint64_t base = (uint64_t(slot) * n_kv + kvh) * hd + ch * 8u;
                kv = *reinterpret_cast<device const uint4*>(k_cache + base);
            }
            *reinterpret_cast<threadgroup uint4*>(&Ks[key * 136u + ch * 8u]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = 0.0f;
        for (uint32_t c = 0u; c < cpr; ++c) {
            const uint4 qv = Qs_u4[c];
            const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&Ks[lane * 136u + c * 8u]);
            s = hix2_dot_u4_f16(qv, kv, s);
        }
        const bool valid = (tile0 + lane) < kv_len;
        s = valid ? (s * scale) : -INFINITY;
        const float m_new = max(m_run, simd_max(s));
        const float corr = (m_run == -INFINITY) ? 0.0f : exp2((m_run - m_new) * HIX2_LOG2E);
        const float p = valid ? exp2((s - m_new) * HIX2_LOG2E) : 0.0f;
        l_run = l_run * corr + simd_sum(p);
        m_run = m_new;
    }

    if (lane == 0u) {
        lse[uint64_t(qi) * n_q + h] = m_run + log(max(l_run, 1.0e-30f));
    }
}

// Accumulate query->context attention mass into out_scores without atomics.
// If head_weights_va != 0: grid = (ceil(ctx_len/32), 1, 1), weighted sum into out_scores[ctx_len].
// If head_weights_va == 0: grid = (ceil(ctx_len/32), n_q, 1), per-head mass into out_scores[h * ctx_len + kp].
kernel void hix2_lfm3_spotlight_accum_f16(
    constant Hix2Lfm3SpotlightArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t lane = lid.x;
    const uint32_t kp = gid.x * 32u + lane;
    const uint32_t hd = a.head_dim;
    if (hd == 0u || hd > 128u || (hd & 7u) != 0u || a.ctx_len == 0u || a.q_m == 0u) return;

    const bool weighted = (a.head_weights_va != 0ull);
    const uint32_t n_q = a.n_q;
    const uint32_t n_kv = a.n_kv;
    const uint32_t G = n_q / n_kv;
    const uint32_t cpr = hd >> 3;
    const float scale = rsqrt(float(hd));
    const bool valid_k = kp < a.ctx_len;
    const uint32_t k_pos = a.ctx_start + kp;

    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k_cache = reinterpret_cast<device const uint16_t*>(a.k_cache_va);
    device const int32_t* block_table = reinterpret_cast<device const int32_t*>(a.block_table_va);
    device const float* lse = reinterpret_cast<device const float*>(a.lse_va);
    device const float* head_w = reinterpret_cast<device const float*>(a.head_weights_va);
    device const float* head_inv_t = reinterpret_cast<device const float*>(a.head_inv_temps_va);
    device float* out_scores = reinterpret_cast<device float*>(a.out_scores_va);

    threadgroup uint4 Qs_u4[16];
    threadgroup uint4 Ks_u4[32 * 17];
    threadgroup uint16_t* Ks = reinterpret_cast<threadgroup uint16_t*>(Ks_u4);

    const uint32_t kvh0 = weighted ? 0u : (gid.y / G);
    const uint32_t kvh1 = weighted ? n_kv : (kvh0 + 1u);
    const uint32_t h_single = gid.y;
    const int32_t slot = valid_k ? lfm3_slot(block_table, k_pos, a.page_size) : 0;

    float acc = 0.0f;
    for (uint32_t kvh = kvh0; kvh < kvh1; ++kvh) {
        const uint64_t k_base = (uint64_t(slot) * n_kv + kvh) * hd;
        for (uint32_t c = 0u; c < cpr; ++c) {
            uint4 kv = uint4(0u);
            if (valid_k) {
                kv = *reinterpret_cast<device const uint4*>(k_cache + k_base + c * 8u);
            }
            *reinterpret_cast<threadgroup uint4*>(&Ks[lane * 136u + c * 8u]) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t h0 = weighted ? (kvh * G) : h_single;
        const uint32_t h1 = weighted ? ((kvh + 1u) * G) : (h_single + 1u);
        for (uint32_t h = h0; h < h1; ++h) {
            const float w = weighted ? head_w[h] : 1.0f;
            if (w == 0.0f) continue;
            const float eff_scale = (head_inv_t != nullptr) ? (scale * head_inv_t[h]) : scale;

            for (uint32_t qi = 0u; qi < a.q_m; ++qi) {
                if (lane < cpr) {
                    Qs_u4[lane] = *reinterpret_cast<device const uint4*>(q + (uint64_t(qi) * n_q + h) * hd + lane * 8u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float s = 0.0f;
                for (uint32_t c = 0u; c < cpr; ++c) {
                    const uint4 qv = Qs_u4[c];
                    const uint4 kv = *reinterpret_cast<threadgroup const uint4*>(&Ks[lane * 136u + c * 8u]);
                    s = hix2_dot_u4_f16(qv, kv, s);
                }
                if (valid_k && k_pos <= (a.q_pos_start + qi)) {
                    const float lse_val = lse[uint64_t(qi) * n_q + h];
                    const float p = exp2((s * eff_scale - lse_val) * HIX2_LOG2E);
                    acc += p * w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (valid_k) {
        const uint64_t out_off = weighted ? uint64_t(kp) : (uint64_t(h_single) * a.ctx_len + kp);
        out_scores[out_off] += acc * a.inv_q_total;
    }
}

// ---------------------------------------------------------------------------
// HI2-KV / HI4-KV Rotated KV-Cache QK-Prep, Split-KV Decode & Tiled Prefill
// Reuses hix2_metal_rkv_gqa.h (zero duplication across models).
// ---------------------------------------------------------------------------

constant constexpr uint32_t kLfm3RkvGqa = 4u;
constant constexpr uint32_t kLfm3RkvTileK = 8u;
constant constexpr float kLfm3RkvAttnScaleL2 = 0.08838834764831845f * HIX2_LOG2E;

kernel void hix2_lfm3_qk_prep_rkv(
    constant Hix2Lfm3QkPrepRkvArgs& wa [[buffer(0)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    constant Hix2Lfm3QkPrepArgs& a = wa.base;
    if (a.head_dim != 128u || !hix2_metal::rkv_gqa_valid_mode(wa.kv_mode)) return;

    const uint32_t t = tg_id.x;
    const uint32_t by = tg_id.y;
    if (by >= (a.n_q + a.n_kv)) return;

    const bool bd = a.desc_va != 0ull;
    device const Hix2Lfm3SeqDesc* dsc = reinterpret_cast<device const Hix2Lfm3SeqDesc*>(a.desc_va) + (bd ? t : 0u);
    const uint32_t pos = bd ? dsc->start_pos : (a.start_pos + t);
    constexpr uint32_t kHalf = 64u;
    const float neg2_log2_theta_over_hd = (-2.0f / 128.0f) * log2(a.rope_theta);

    if (by < a.n_q) {
        const uint32_t hh = by;
        device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.q_va) + (uint64_t(t) * a.n_q + hh) * 128u;
        device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.q_out_va) + (uint64_t(t) * a.n_q + hh) * 128u;
        device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(a.q_norm_w_va);
        float a0[2], a1[2], sqv = 0.0f;
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t i = lane + 32u * j;
            a0[j] = hix2_h_bits2f(src[i]);
            a1[j] = hix2_h_bits2f(src[i + kHalf]);
            sqv = fma(a0[j], a0[j], fma(a1[j], a1[j], sqv));
        }
        const float inv = rsqrt(simd_sum(sqv) / 128.0f + a.eps);
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t i = lane + 32u * j;
            const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
            const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + kHalf]));
            float cs = 1.0f, sn = 0.0f;
            if (i < a.rope_angles) {
                const float freq = exp2(float(i) * neg2_log2_theta_over_hd);
                sn = sincos(float(pos) * freq, cs);
                cs = hix2_round_f16_f(cs);
                sn = hix2_round_f16_f(sn);
            }
            dst[i] = hix2_f2h_bits(x0 * cs - x1 * sn);
            dst[i + kHalf] = hix2_f2h_bits(x1 * cs + x0 * sn);
        }
        return;
    }

    const uint32_t kh = by - a.n_q;
    const uint64_t kv_off = (uint64_t(t) * a.n_kv + kh) * 128u;
    device const uint16_t* k_src = reinterpret_cast<device const uint16_t*>(a.k_va) + kv_off;
    device const uint16_t* v_src = reinterpret_cast<device const uint16_t*>(a.v_va) + kv_off;
    device const uint16_t* nw = reinterpret_cast<device const uint16_t*>(a.k_norm_w_va);
    device const int32_t* bt = reinterpret_cast<device const int32_t*>(bd ? dsc->block_table : a.block_table_va);
    device uint8_t* k_cache = reinterpret_cast<device uint8_t*>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    device uint8_t* v_cache = reinterpret_cast<device uint8_t*>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);

    float a0[2], a1[2], sqv = 0.0f;
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        a0[j] = hix2_h_bits2f(k_src[i]);
        a1[j] = hix2_h_bits2f(k_src[i + kHalf]);
        sqv = fma(a0[j], a0[j], fma(a1[j], a1[j], sqv));
    }
    const float inv = rsqrt(simd_sum(sqv) / 128.0f + a.eps);
    float k_f[4], v_f[4];
    uint16_t k_h[4], v_h[4];
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t i = lane + 32u * j;
        const float x0 = hix2_round_f16_f(hix2_round_f16_f(a0[j] * inv) * hix2_h_bits2f(nw[i]));
        const float x1 = hix2_round_f16_f(hix2_round_f16_f(a1[j] * inv) * hix2_h_bits2f(nw[i + kHalf]));
        float cs = 1.0f, sn = 0.0f;
        if (i < a.rope_angles) {
            const float freq = exp2(float(i) * neg2_log2_theta_over_hd);
            sn = sincos(float(pos) * freq, cs);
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

    const uint64_t seq_side_va = (wa.batch_side_va != 0ull)
        ? reinterpret_cast<device const uint64_t*>(wa.batch_side_va)[t]
        : wa.side_slot_va;
    const uint32_t end_pos = bd ? (pos + 1u) : (a.start_pos + grid.x);
    const uint32_t win_keep_lo = (wa.side_win_cap > 0u && end_pos > wa.side_win_cap) ? (end_pos - wa.side_win_cap) : 0u;
    const bool keep_side = (seq_side_va != 0ull) &&
        ((pos < wa.side_sink_rows) || (wa.side_win_cap > 0u && pos >= win_keep_lo));
    if (keep_side) {
        const uint32_t pslot = (pos < wa.side_sink_rows) ? pos : (wa.side_sink_rows + (pos % wa.side_win_cap));
        const uint64_t n_slots = uint64_t(wa.side_sink_rows + wa.side_win_cap);
        const uint64_t kh_va = seq_side_va + uint64_t(kh) * hix2_metal::rkv_gqa_side_kh_stride<128u>(wa.side_sink_rows, wa.side_win_cap);
        device uint16_t* sk = reinterpret_cast<device uint16_t*>(kh_va + pslot * 128u * 2u);
        device uint16_t* sv = reinterpret_cast<device uint16_t*>(kh_va + (n_slots + pslot) * 128u * 2u);
        for (uint32_t g = 0u; g < 4u; ++g) {
            sk[g * 32u + lane] = k_h[g];
            sv[g * 32u + lane] = v_h[g];
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (lane == 0u) {
            reinterpret_cast<device uint32_t*>(kh_va + n_slots * 2u * 128u * 2u)[pslot] = pos + 1u;
        }
    }

    const uint32_t k_mode = hix2_metal::rkv_gqa_k_mode(wa.kv_mode);
    const uint32_t v_mode = hix2_metal::rkv_gqa_v_mode(wa.kv_mode);
    const uint32_t rec_k = hix2_metal::rkv_record_bytes(k_mode, 128u);
    const uint32_t rec_v = hix2_metal::rkv_record_bytes(v_mode, 128u);
    const uint64_t rec_idx = uint64_t(lfm3_slot(bt, pos, a.page_size, a.pad)) * a.n_kv + kh;
    device uint8_t* k_rec = k_cache + rec_idx * rec_k;
    device uint8_t* v_rec = v_cache + rec_idx * rec_v;
    for (uint32_t g = 0u; g < 4u; ++g) {
        hix2_metal::rkv_encode_group32(hix2_metal::rkv_fwht32_fwd(k_f[g], lane, g), lane, g, 128u, k_mode, k_rec);
        hix2_metal::rkv_encode_group32(hix2_metal::rkv_fwht32_fwd(v_f[g], lane, g), lane, g, 128u, v_mode, v_rec);
    }
}

template <uint32_t KBits, uint32_t VBits, bool UseHi4>
static inline void lfm3_rkv_attn_split_impl(
    constant Hix2Lfm3AttnRkvArgs& wa,
    uint3 tg_id,
    uint tid,
    threadgroup hix2_metal::RkvGqaD128Lds<KBits, VBits, UseHi4, kLfm3RkvGqa, kLfm3RkvTileK>& lds) {
    constant Hix2Lfm3AttnArgs& a = wa.base;
    const uint32_t s_idx = tg_id.x;
    const uint32_t kv_h = tg_id.y;
    const uint32_t t = tg_id.z;
    if (t >= a.m_tokens || s_idx >= a.n_splits || kv_h >= a.n_kv || a.head_dim != 128u) return;

    const bool bd = a.desc_va != 0ull;
    device const Hix2Lfm3SeqDesc* dsc = reinterpret_cast<device const Hix2Lfm3SeqDesc*>(a.desc_va) + (bd ? t : 0u);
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
    const uint32_t p_hi = min(p_lo + per, hi);

    if (p_lo >= p_hi) {
        if (direct_out) {
            device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + (uint64_t(t) * a.n_q + q_h) * 128u;
            op[lane * 4u + 0u] = 0u; op[lane * 4u + 1u] = 0u;
            op[lane * 4u + 2u] = 0u; op[lane * 4u + 3u] = 0u;
        } else {
            device float* ps = reinterpret_cast<device float*>(a.partial_va) +
                ((uint64_t(t) * a.n_q + q_h) * a.n_splits + s_idx) * 130u;
            if (lane == 0u) { ps[0] = -INFINITY; ps[1] = 0.0f; }
            ps[2u + lane * 4u + 0u] = 0.0f; ps[2u + lane * 4u + 1u] = 0.0f;
            ps[2u + lane * 4u + 2u] = 0.0f; ps[2u + lane * 4u + 3u] = 0.0f;
        }
        return;
    }

    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 128u>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 128u>();
    constexpr uint32_t kKRowU2 = kKBytes >> 3;
    constexpr uint32_t kVRowU2 = kVBytes >> 3;

    device const uint8_t* k_cache = reinterpret_cast<device const uint8_t*>(bd ? dsc->k_cache[a.layer] : a.k_cache_va);
    device const uint8_t* v_cache = reinterpret_cast<device const uint8_t*>(bd ? dsc->v_cache[a.layer] : a.v_cache_va);
    device const int32_t* bt = reinterpret_cast<device const int32_t*>(bd ? dsc->block_table : a.block_table_va);
    const uint32_t page_mask = a.pad;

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

    uint32_t sink_hi = p_lo, win_lo = p_hi;
    if (has_side) {
        sink_hi = max(p_lo, min(p_hi, wa.side_sink_rows));
        const uint32_t w_raw = (wa.side_win_cap > 0u) ? ((hi > wa.side_win_cap) ? (hi - wa.side_win_cap) : 0u) : p_hi;
        win_lo = max(sink_hi, min(p_hi, w_raw));
    }
    const uint32_t mid_lo = sink_hi;
    const uint32_t mid_hi = has_side ? win_lo : p_hi;

    const uint64_t q_off = (uint64_t(t) * a.n_q + q_h) * 128u + lane * 4u;
    const float4 qv = hix2_metal::rkv_unpack_u2_f4(
        *reinterpret_cast<device const uint2*>(reinterpret_cast<device const uint16_t*>(a.q_va) + q_off));
    float qf[4] = { qv.x, qv.y, qv.z, qv.w };
    float m_l2 = -1.0e30f, l_sum = 0.0f, acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}, zp_acc = 0.0f;

    if (has_side && (p_lo < sink_hi || win_lo < p_hi)) {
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
                    const uint64_t rec_idx = uint64_t(lfm3_slot(bt, kp, a.page_size, page_mask)) * a.n_kv + kv_h;
                    k_fb = k_cache + rec_idx * kKBytes;
                    v_fb = v_cache + rec_idx * kVBytes;
                }
                float vf[4];
                const float sc_l2 = hix2_metal::rkv_gqa_prot_or_fallback_b4<KBits, VBits, 128u>(
                    hit, pslot, side_k, side_v, k_fb, v_fb, qp_u0, qp_u1, qf, g, tl, lane, kLfm3RkvAttnScaleL2, vf);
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
        if (l_sum > 0.0f) hix2_metal::rkv_fwht32_fwd_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
        hix2_metal::rkv_fwht32_fwd_b4(qf[0], qf[1], qf[2], qf[3], g, lane);
        if constexpr (UseHi4) {
            const float amax = hix2_metal::rkv_gqa_group8_absmax_f32(qf[0], qf[1], qf[2], qf[3]);
            q_sc = amax * (1.0f / 127.0f) * kLfm3RkvAttnScaleL2;
            q_bias = 0.5f * ((qf[0] + qf[1]) + (qf[2] + qf[3])) * kLfm3RkvAttnScaleL2;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            q_i8 = hix2_metal::rkv_gqa_pack_i8x4_from_f(qf[0], qf[1], qf[2], qf[3], inv);
        } else {
            qp = uint2(hix2_metal::rkv_gqa_pack_h2(qf[0], qf[1]), hix2_metal::rkv_gqa_pack_h2(qf[2], qf[3]));
        }

        auto load_tile = [&](uint32_t buf, uint32_t base) {
            for (uint32_t ki = 0u; ki < 2u; ++ki) {
                const uint32_t kt = wave + ki * 4u;
                const uint32_t kp = base + kt;
                if (kp >= mid_hi) continue;
                const uint64_t rec_idx = uint64_t(lfm3_slot(bt, kp, a.page_size, page_mask)) * a.n_kv + kv_h;
                device const uint2* k_src = reinterpret_cast<device const uint2*>(k_cache + rec_idx * kKBytes);
                device const uint2* v_src = reinterpret_cast<device const uint2*>(v_cache + rec_idx * kVBytes);
                if (lane < kKRowU2) {
                    reinterpret_cast<threadgroup uint2*>(&lds.s_k[buf][kt][0])[lane] = k_src[lane];
                } else if (lane < kKRowU2 + kVRowU2) {
                    reinterpret_cast<threadgroup uint2*>(&lds.s_v[buf][kt][0])[lane - kKRowU2] = v_src[lane - kKRowU2];
                }
                if constexpr (kKRowU2 + kVRowU2 > 32u) {
                    const uint32_t vt = lane + 32u - kKRowU2;
                    if (vt < kVRowU2) {
                        reinterpret_cast<threadgroup uint2*>(&lds.s_v[buf][kt][0])[vt] = v_src[vt];
                    }
                }
            }
        };

        load_tile(0u, mid_lo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t cur_buf = 0u;
        for (uint32_t base = mid_lo; base < mid_hi; base += kLfm3RkvTileK) {
            const uint32_t nxt_buf = cur_buf ^ 1u;
            const bool has_next = (base + kLfm3RkvTileK < mid_hi);
            const uint32_t tile_n = min(mid_hi - base, kLfm3RkvTileK);
            for (uint32_t kt = 0u; kt < tile_n; ++kt) {
                const float d_acc = hix2_metal::rkv_gqa_dot_k_rec_tg<KBits, 128u>(
                    &lds.s_k[cur_buf][kt][0], g, tl, qp, q_i8, q_sc, q_bias, UseHi4);
                const float sc_l2 = UseHi4
                    ? hix2_metal::rkv_wave_sum_asc_f32(d_acc)
                    : (hix2_metal::rkv_wave_sum_asc_f32(d_acc) * kLfm3RkvAttnScaleL2);
                const float w = hix2_metal::rkv_gqa_online_softmax_step(sc_l2, m_l2, l_sum, acc, zp_acc, UseHi4);
                l_sum += w;
                hix2_metal::rkv_gqa_acc_v_rec_tg<VBits, 128u>(
                    &lds.s_v[cur_buf][kt][0], g, tl, w, UseHi4, acc, zp_acc);
            }
            if (has_next) {
                load_tile(nxt_buf, base + kLfm3RkvTileK);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            cur_buf = nxt_buf;
        }

        if constexpr (UseHi4) {
            acc[0] += zp_acc; acc[1] += zp_acc; acc[2] += zp_acc; acc[3] += zp_acc;
        }
        hix2_metal::rkv_fwht32_inv_b4(acc[0], acc[1], acc[2], acc[3], g, lane);
    }

    if (direct_out) {
        const float gv = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[uint64_t(t) * a.n_q + q_h]);
        const float sg = hix2_round_f16_f(1.0f / (1.0f + exp(-gv)));
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device uint16_t* op = reinterpret_cast<device uint16_t*>(a.out_va) + (uint64_t(t) * a.n_q + q_h) * 128u;
        op[lane * 4u + 0u] = hix2_f2h_bits(hix2_round_f16_f(acc[0] * inv_l) * sg);
        op[lane * 4u + 1u] = hix2_f2h_bits(hix2_round_f16_f(acc[1] * inv_l) * sg);
        op[lane * 4u + 2u] = hix2_f2h_bits(hix2_round_f16_f(acc[2] * inv_l) * sg);
        op[lane * 4u + 3u] = hix2_f2h_bits(hix2_round_f16_f(acc[3] * inv_l) * sg);
        return;
    }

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

#define DEFINE_LFM3_RKV_SPLIT(SUFFIX, KBITS, VBITS, USE_HI4)                                  \
kernel void hix2_lfm3_attn_split_rkv_##SUFFIX(                                                \
    constant Hix2Lfm3AttnRkvArgs& a [[buffer(0)]],                                            \
    uint3 tg_id [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_metal::RkvGqaD128Lds<KBITS, VBITS, USE_HI4, kLfm3RkvGqa, kLfm3RkvTileK> lds; \
    lfm3_rkv_attn_split_impl<KBITS, VBITS, USE_HI4>(a, tg_id, tid, lds);                      \
}

DEFINE_LFM3_RKV_SPLIT(8b,  8u, 8u, false)
DEFINE_LFM3_RKV_SPLIT(6b,  6u, 6u, false)
DEFINE_LFM3_RKV_SPLIT(5b,  6u, 4u, false)
DEFINE_LFM3_RKV_SPLIT(4b,  4u, 4u, false)
DEFINE_LFM3_RKV_SPLIT(hi4, 4u, 4u, true)
#undef DEFINE_LFM3_RKV_SPLIT

template <uint32_t KBits, uint32_t VBits, bool IsSplit>
static inline void lfm3_rkv_attn_prefill_impl(
    constant Hix2Lfm3AttnRkvArgs& wa,
    uint3 tg_id,
    uint tid,
    threadgroup hix2_metal::RkvGqaPfD128Lds<KBits, VBits, IsSplit>& lds) {
    constant Hix2Lfm3AttnArgs& a = wa.base;
    if (a.head_dim != 128u || a.n_kv == 0u || a.n_q != a.n_kv * kLfm3RkvGqa) return;
    constexpr uint32_t kBr = hix2_metal::kRkvGqaPfRows / kLfm3RkvGqa;
    const uint32_t t0 = tg_id.x * kBr;
    const uint32_t kv_h = tg_id.y;
    const uint32_t sp = IsSplit ? tg_id.z : 0u;
    const uint32_t ns = IsSplit ? a.n_splits : 1u;
    if (t0 >= a.m_tokens || kv_h >= a.n_kv || (IsSplit && sp >= ns)) return;

    constexpr uint32_t kKBytes = hix2_metal::rkv_gqa_rec_bytes<KBits, 128u>();
    constexpr uint32_t kVBytes = hix2_metal::rkv_gqa_rec_bytes<VBits, 128u>();
    device const uint8_t* k_cache = reinterpret_cast<device const uint8_t*>(a.k_cache_va);
    device const uint8_t* v_cache = reinterpret_cast<device const uint8_t*>(a.v_cache_va);
    device const int32_t* bt = reinterpret_cast<device const int32_t*>(a.block_table_va);
    device const uint16_t* gate_base = reinterpret_cast<device const uint16_t*>(a.gate_va);
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(a.out_va);
    device float* partial_base = reinterpret_cast<device float*>(a.partial_va);
    const uint32_t page_mask = a.pad;

    auto resolve_kv = [&](uint32_t kp, thread device const uint8_t*& k_rec, thread device const uint8_t*& v_rec) {
        const uint64_t rec_idx = uint64_t(lfm3_slot(bt, kp, a.page_size, page_mask)) * a.n_kv + kv_h;
        k_rec = k_cache + rec_idx * kKBytes;
        v_rec = v_cache + rec_idx * kVBytes;
    };

    auto store_out = [&](uint32_t tok, uint32_t h, uint32_t lane, float m_r, float l_r, thread const float (&of)[4]) {
        if constexpr (!IsSplit) {
            const float gv = hix2_h_bits2f(gate_base[uint64_t(tok) * a.n_q + h]);
            const float sg = hix2_round_f16_f(1.0f / (1.0f + exp(-gv)));
            const float inv_l = (l_r > 0.0f) ? (1.0f / l_r) : 0.0f;
            device uint16_t* op = out_base + (uint64_t(tok) * a.n_q + h) * 128u + lane * 4u;
            op[0] = hix2_f2h_bits(hix2_round_f16_f(of[0] * inv_l) * sg);
            op[1] = hix2_f2h_bits(hix2_round_f16_f(of[1] * inv_l) * sg);
            op[2] = hix2_f2h_bits(hix2_round_f16_f(of[2] * inv_l) * sg);
            op[3] = hix2_f2h_bits(hix2_round_f16_f(of[3] * inv_l) * sg);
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
        t0, a.m_tokens, a.n_q, kv_h, kLfm3RkvGqa, a.start_pos, a.window, sp, ns, kLfm3RkvAttnScaleL2,
        tid, lds, resolve_kv, store_out);
}

#define DEFINE_LFM3_RKV_PREFILL_PAIR(SUFFIX, KBITS, VBITS)                                    \
kernel void hix2_lfm3_attn_prefill_rkv_##SUFFIX(                                              \
    constant Hix2Lfm3AttnRkvArgs& a [[buffer(0)]],                                            \
    uint3 tg_id [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_metal::RkvGqaPfD128Lds<KBITS, VBITS, false> lds;                         \
    lfm3_rkv_attn_prefill_impl<KBITS, VBITS, false>(a, tg_id, tid, lds);                      \
}                                                                                             \
kernel void hix2_lfm3_attn_prefill_split_rkv_##SUFFIX(                                        \
    constant Hix2Lfm3AttnRkvArgs& a [[buffer(0)]],                                            \
    uint3 tg_id [[threadgroup_position_in_grid]],                                             \
    uint tid [[thread_index_in_threadgroup]]) {                                               \
    threadgroup hix2_metal::RkvGqaPfD128Lds<KBITS, VBITS, true> lds;                          \
    lfm3_rkv_attn_prefill_impl<KBITS, VBITS, true>(a, tg_id, tid, lds);                       \
}

DEFINE_LFM3_RKV_PREFILL_PAIR(8b,  8u, 8u)
DEFINE_LFM3_RKV_PREFILL_PAIR(6b,  6u, 6u)
DEFINE_LFM3_RKV_PREFILL_PAIR(5b,  6u, 4u)
DEFINE_LFM3_RKV_PREFILL_PAIR(4b,  4u, 4u)
DEFINE_LFM3_RKV_PREFILL_PAIR(hi4, 4u, 4u)
#undef DEFINE_LFM3_RKV_PREFILL_PAIR
