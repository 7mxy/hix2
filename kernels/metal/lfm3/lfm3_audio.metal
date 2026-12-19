#include "hix2_metal_common.h"

kernel void hix2_lfm3_mel_f16(
    constant Hix2Lfm3MelArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float frame[512];
    threadgroup float pw[256];
    threadgroup float colv[512];
    device const float* pcm = reinterpret_cast<device const float*>(a.pcm_va) + uint64_t(gid.x) * a.hop;
    device const float* dft = reinterpret_cast<device const float*>(a.dft_va);
    device const float* fb = reinterpret_cast<device const float*>(a.fb_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t tid = lid.x, win = a.win, nb = a.n_bins, nm = a.n_mels;
    for (uint32_t i = tid; i < win; i += 256u) frame[i] = pcm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float re0 = 0.0f, re1 = 0.0f;
    const uint32_t c0 = tid, c1 = tid + 256u, ncol = 2u * nb;
    for (uint32_t i = 0u; i < win; ++i) {
        const float x = frame[i];
        if (c0 < ncol) re0 = fma(x, dft[uint64_t(i) * ncol + c0], re0);
        if (c1 < ncol) re1 = fma(x, dft[uint64_t(i) * ncol + c1], re1);
    }
    colv[c0] = re0;
    colv[c1] = re1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t b = tid; b < nb; b += 256u) {
        const float cr = colv[b], ci = colv[nb + b];
        pw[b] = cr * cr + ci * ci;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t m = tid; m < nm; m += 256u) {
        float acc = 0.0f;
        device const float* row = fb + uint64_t(m) * nb;
        for (uint32_t b = 0u; b < nb; ++b) acc = fma(row[b], pw[b], acc);
        const float v = (log10(max(acc, 1e-12f)) + 4.0f) * 0.25f;
        out[uint64_t(gid.x) * nm + m] = hix2_f2h_bits(v);
    }
}

kernel void hix2_lfm3_ds_in_f16(
    constant Hix2Lfm3DsInArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const uint16_t* in = reinterpret_cast<device const uint16_t*>(a.in_va);
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device const uint16_t* bias = reinterpret_cast<device const uint16_t*>(a.b_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t c = lid.x, pix = gid.x;
    if (c >= a.channels) return;
    const uint32_t oh = pix / a.out_w, ow = pix - oh * a.out_w;
    float acc = hix2_h_bits2f(bias[c]);
    for (int kh = 0; kh < 3; ++kh) {
        for (int kw = 0; kw < 3; ++kw) {
            const int ih = int(oh) * 2 - 1 + kh, iw = int(ow) * 2 - 1 + kw;
            if (ih < 0 || iw < 0 || ih >= int(a.in_h) || iw >= int(a.in_w)) continue;
            acc = fma(hix2_h_bits2f(w[c * 9u + kh * 3 + kw]), hix2_h_bits2f(in[uint64_t(iw) * a.in_h + ih]), acc);
        }
    }
    acc = hix2_round_f16_f(acc);
    out[uint64_t(pix) * a.channels + c] = hix2_f2h_bits(acc / (1.0f + exp(-acc)));
}

kernel void hix2_lfm3_ds_dw_f16(
    constant Hix2Lfm3DsDwArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const uint16_t* in = reinterpret_cast<device const uint16_t*>(a.in_va);
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device const uint16_t* bias = reinterpret_cast<device const uint16_t*>(a.b_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t c = lid.x, pix = gid.x;
    if (c >= a.channels) return;
    const uint32_t oh = pix / a.out_w, ow = pix - oh * a.out_w;
    float acc = hix2_h_bits2f(bias[c]);
    for (int kh = 0; kh < 3; ++kh) {
        for (int kw = 0; kw < 3; ++kw) {
            const int ih = int(oh) * 2 - 1 + kh, iw = int(ow) * 2 - 1 + kw;
            if (ih < 0 || iw < 0 || ih >= int(a.in_h) || iw >= int(a.in_w)) continue;
            acc = fma(hix2_h_bits2f(w[c * 9u + kh * 3 + kw]), hix2_h_bits2f(in[(uint64_t(ih) * a.in_w + iw) * a.channels + c]), acc);
        }
    }
    out[uint64_t(pix) * a.channels + c] = hix2_f2h_bits(acc);
}

kernel void hix2_lfm3_ds_flatten_f16(
    constant Hix2Lfm3DsFlattenArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t i = uint64_t(gid.x) * 256ull + lid.x;
    const uint64_t row = uint64_t(a.channels) * a.h;
    if (i >= row * a.w) return;
    const uint32_t t = uint32_t(i / row), r = uint32_t(i - uint64_t(t) * row);
    const uint32_t c = r / a.h, m = r - c * a.h;
    reinterpret_cast<device uint16_t*>(a.out_va)[i] =
        reinterpret_cast<device const uint16_t*>(a.in_va)[(uint64_t(m) * a.w + t) * a.channels + c];
}

template <uint32_t Per>
static inline void lfm3_aqk_prep_run(
    device uint16_t* p,
    device const uint16_t* w,
    uint32_t lane,
    uint32_t tok,
    float eps,
    float rope_theta) {
    constexpr uint32_t hd = Per * 32u;
    const float inv_hd = 1.0f / float(hd);
    const float tok_f = float(tok);
    const float neg_log2_theta = -log2(rope_theta);
    const float scale = 2.0f * inv_hd;

    auto rot_freq = [&](uint32_t fi, float nv, float other) -> uint16_t {
        const float ang = tok_f * exp2(neg_log2_theta * (float(fi) * scale));
        float cs = 0.0f;
        const float sn = sincos(ang, cs);
        return hix2_f2h_bits(nv * cs + other * sn);
    };

    if (Per == 1u) {
        const float x0 = hix2_h_bits2f(p[lane]);
        const float inv = rsqrt(simd_sum(x0 * x0) * inv_hd + eps);
        const float nv0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
        const float peer = simd_shuffle_xor(nv0, ushort(16));
        const float other = (lane < 16u) ? -peer : peer;
        p[lane] = rot_freq(lane & 15u, nv0, other);
    } else if (Per == 2u) {
        const float x0 = hix2_h_bits2f(p[lane]);
        const float x1 = hix2_h_bits2f(p[lane + 32u]);
        const float inv = rsqrt(simd_sum(x0 * x0 + x1 * x1) * inv_hd + eps);
        const float nv0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
        const float nv1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
        const float ang = tok_f * exp2(neg_log2_theta * (float(lane) * scale));
        float cs = 0.0f;
        const float sn = sincos(ang, cs);
        p[lane] = hix2_f2h_bits(nv0 * cs - nv1 * sn);
        p[lane + 32u] = hix2_f2h_bits(nv1 * cs + nv0 * sn);
    } else {
        const float x0 = hix2_h_bits2f(p[lane]);
        const float x1 = hix2_h_bits2f(p[lane + 32u]);
        const float x2 = hix2_h_bits2f(p[lane + 64u]);
        const float inv = rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2) * inv_hd + eps);
        const float nv0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
        const float nv1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
        const float nv2 = hix2_round_f16_f(hix2_round_f16_f(x2 * inv) * hix2_h_bits2f(w[lane + 64u]));
        const float s0 = simd_shuffle_xor(nv0, ushort(16));
        const float s1 = simd_shuffle_xor(nv1, ushort(16));
        const float s2 = simd_shuffle_xor(nv2, ushort(16));
        const uint16_t r0 = rot_freq(lane, nv0, (lane < 16u) ? -s1 : -s2);
        const uint16_t r1 = rot_freq((lane < 16u) ? (lane + 32u) : (lane - 16u), nv1, (lane < 16u) ? -s2 : s0);
        const uint16_t r2 = rot_freq(lane + 16u, nv2, (lane < 16u) ? s0 : s1);
        p[lane] = r0;
        p[lane + 32u] = r1;
        p[lane + 64u] = r2;
    }
}

kernel void hix2_lfm3_aqk_prep_f16(
    constant Hix2Lfm3AQkPrepArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tok = gid.x, hh = gid.y, lane = lid.x;
    const bool is_q = hh < a.n_q;
    const uint32_t nh = is_q ? a.n_q : a.n_kv, h = is_q ? hh : hh - a.n_q;
    const uint32_t per = a.head_dim / 32u;
    device uint16_t* p = reinterpret_cast<device uint16_t*>(is_q ? a.q_va : a.k_va) + (uint64_t(tok) * nh + h) * a.head_dim;
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(is_q ? a.q_norm_w_va : a.k_norm_w_va);
    if (per == 1u) lfm3_aqk_prep_run<1u>(p, w, lane, tok, a.eps, a.rope_theta);
    else if (per == 2u) lfm3_aqk_prep_run<2u>(p, w, lane, tok, a.eps, a.rope_theta);
    else if (per == 3u) lfm3_aqk_prep_run<3u>(p, w, lane, tok, a.eps, a.rope_theta);
}

kernel void hix2_lfm3_aattn_f16(
    constant Hix2Lfm3AAttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k = reinterpret_cast<device const uint16_t*>(a.k_va);
    device const uint16_t* v = reinterpret_cast<device const uint16_t*>(a.v_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t t = gid.x, h = gid.y, lane = lid.x;
    const uint32_t hd = a.head_dim, per = hd / 32u;
    const uint32_t kvh = h / (a.n_q / a.n_kv);
    const bool causal = a.causal != 0u;
    const int base = causal ? int(t) - int(a.window) + 1 : 0;
    const uint32_t span = causal ? a.window : a.tokens;
    const int kpos = base + int(lane);
    const bool valid = lane < span && kpos >= 0 && kpos < int(a.tokens);
    float s = -INFINITY;
    if (valid) {
        device const uint16_t* qp = q + (uint64_t(t) * a.n_q + h) * hd;
        device const uint16_t* kp = k + (uint64_t(kpos) * a.n_kv + kvh) * hd;
        float acc = 0.0f;
        if ((hd & 1u) == 0u) {
            device const uint32_t* q2 = reinterpret_cast<device const uint32_t*>(qp);
            device const uint32_t* k2 = reinterpret_cast<device const uint32_t*>(kp);
            for (uint32_t d = 0u; d < (hd >> 1); ++d) acc = hix2_dot2_u32(q2[d], k2[d], acc);
        } else {
            for (uint32_t d = 0u; d < hd; ++d) acc = fma(hix2_h_bits2f(qp[d]), hix2_h_bits2f(kp[d]), acc);
        }
        s = acc * rsqrt(float(hd));
    }
    const float mx = simd_max(s);
    float p = valid ? exp2((s - mx) * HIX2_LOG2E) : 0.0f;
    const float sum = simd_sum(p);
    p = hix2_round_f16_f(p / sum);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float pj = simd_shuffle(p, ushort(j));
        const int kj = base + int(j);
        if (kj < 0 || kj >= int(a.tokens) || j >= span) continue;
        device const uint16_t* vp = v + (uint64_t(kj) * a.n_kv + kvh) * hd;
        o0 = fma(pj, hix2_h_bits2f(vp[lane]), o0);
        if (per > 1u) o1 = fma(pj, hix2_h_bits2f(vp[lane + 32u]), o1);
        if (per > 2u) o2 = fma(pj, hix2_h_bits2f(vp[lane + 64u]), o2);
    }
    float g = 1.0f;
    if (a.gate_va != 0ull) {
        const float gl = hix2_h_bits2f(reinterpret_cast<device const uint16_t*>(a.gate_va)[uint64_t(t) * a.n_q + h]);
        g = hix2_round_f16_f(1.0f / (1.0f + exp2(-gl * HIX2_LOG2E)));
    }
    device uint16_t* op = out + (uint64_t(t) * a.n_q + h) * hd;
    op[lane] = hix2_f2h_bits(o0 * g);
    if (per > 1u) op[lane + 32u] = hix2_f2h_bits(o1 * g);
    if (per > 2u) op[lane + 64u] = hix2_f2h_bits(o2 * g);
}

kernel void hix2_lfm3_repeat_rows_f16(
    constant Hix2Lfm3RepeatRowsArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint64_t i = uint64_t(gid.x) * 256ull + lid.x;
    const uint64_t total = uint64_t(a.rows) * a.rep * a.cols;
    if (i >= total) return;
    const uint64_t row = i / a.cols, c = i - row * a.cols;
    reinterpret_cast<device uint16_t*>(a.out_va)[i] =
        reinterpret_cast<device const uint16_t*>(a.in_va)[(row / a.rep) * a.cols + c];
}

kernel void hix2_lfm3_depth_z_f16(
    constant Hix2Lfm3DepthZArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t k = gid.x;
    const int32_t code = reinterpret_cast<device const int32_t*>(a.codes_va)[k];
    device const uint16_t* src = code < 0 ? reinterpret_cast<device const uint16_t*>(a.mask_va)
                                          : reinterpret_cast<device const uint16_t*>(a.emb_va[k]) + uint64_t(code) * a.width;
    device const uint16_t* s = reinterpret_cast<device const uint16_t*>(a.s_va) + uint64_t(k) * a.width;
    device uint16_t* o = reinterpret_cast<device uint16_t*>(a.out_va) + uint64_t(k) * a.width;
    for (uint32_t i = lid.x; i < a.width; i += 256u) {
        o[i] = hix2_f2h_bits(hix2_h_bits2f(s[i]) + hix2_h_bits2f(src[i]));
    }
}

kernel void hix2_lfm3_codebook_sum_f16(
    constant Hix2Lfm3CodebookSumArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t i = gid.x * 256u + lid.x;
    if (i >= a.hidden) return;
    device const int32_t* codes = reinterpret_cast<device const int32_t*>(a.codes_va);
    device const uint16_t* tab = reinterpret_cast<device const uint16_t*>(a.table_va);
    float acc = 0.0f;
    for (uint32_t k = 0u; k < a.n; ++k) {
        acc += hix2_h_bits2f(tab[(uint64_t(codes[k]) + uint64_t(a.vocab) * k) * a.hidden + i]);
    }
    reinterpret_cast<device uint16_t*>(a.out_va)[i] = hix2_f2h_bits(acc);
}
