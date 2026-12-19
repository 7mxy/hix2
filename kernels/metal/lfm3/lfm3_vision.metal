#include "hix2_metal_common.h"

static inline void lfm3v_yx(uint32_t t, uint32_t grid_w, thread uint32_t& y, thread uint32_t& x) {
    const uint32_t blk = t >> 2;
    const uint32_t r = t & 3u;
    const uint32_t bw = grid_w >> 1;
    y = ((blk / bw) << 1) + (r >> 1);
    x = ((blk % bw) << 1) + (r & 1u);
}

static inline uint32_t lfm3v_token(uint32_t y, uint32_t x, uint32_t grid_w) {
    return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1u) << 1) + (x & 1u);
}

kernel void hix2_lfm3_vconv_f16(
    constant Hix2Lfm3VConvArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const uint16_t* bcx = reinterpret_cast<device const uint16_t*>(a.bcx_va);
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(a.w_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t ch = a.channels, tok = gid.x;
    const uint32_t c0 = lid.x * 8u;
    if (c0 >= ch) return;
    const uint32_t frame = tok / a.tokens_per_frame, tf = tok % a.tokens_per_frame;
    const uint64_t fbase = uint64_t(frame) * a.tokens_per_frame;
    uint32_t y = 0u, x = 0u;
    lfm3v_yx(tf, a.grid_w, y, x);
    float acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int yy = int(y) + dy, xx = int(x) + dx;
            if (yy < 0 || xx < 0 || yy >= int(a.grid_h) || xx >= int(a.grid_w)) continue;
            const uint64_t row = (fbase + lfm3v_token(uint32_t(yy), uint32_t(xx), a.grid_w)) * 3ull * ch;
            const uint4 bv = *reinterpret_cast<device const uint4*>(bcx + row + c0);
            const uint4 xv = *reinterpret_cast<device const uint4*>(bcx + row + 2ull * ch + c0);
            const int tap = (dy + 1) * 3 + (dx + 1);
            for (int i = 0; i < 4; ++i) {
                float b0, b1, x0, x1;
                hix2_unpack_h2_word(bv[i], b0, b1);
                hix2_unpack_h2_word(xv[i], x0, x1);
                acc[2 * i] = fma(hix2_h_bits2f(w[uint64_t(c0 + 2 * i) * 9u + tap]), hix2_round_f16_f(b0 * x0), acc[2 * i]);
                acc[2 * i + 1] = fma(hix2_h_bits2f(w[uint64_t(c0 + 2 * i + 1) * 9u + tap]), hix2_round_f16_f(b1 * x1), acc[2 * i + 1]);
            }
        }
    }
    const uint64_t crow = uint64_t(tok) * 3ull * ch + ch;
    const uint4 cv = *reinterpret_cast<device const uint4*>(bcx + crow + c0);
    uint4 ov;
    for (int i = 0; i < 4; ++i) {
        float c0f, c1f;
        hix2_unpack_h2_word(cv[i], c0f, c1f);
        ov[i] = hix2_pack_h2_bits(c0f * hix2_round_f16_f(acc[2 * i]), c1f * hix2_round_f16_f(acc[2 * i + 1]));
    }
    *reinterpret_cast<device uint4*>(out + uint64_t(tok) * ch + c0) = ov;
}

kernel void hix2_lfm3_vqk_prep_f16(
    constant Hix2Lfm3VQkPrepArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t tok = gid.x, hh = gid.y, lane = lid.x;
    const bool is_q = hh < a.n_q;
    const uint32_t nh = is_q ? a.n_q : a.n_kv, h = is_q ? hh : hh - a.n_q;
    device uint16_t* p = reinterpret_cast<device uint16_t*>(is_q ? a.q_va : a.k_va) + (uint64_t(tok) * nh + h) * 64u;
    device const uint16_t* w = reinterpret_cast<device const uint16_t*>(is_q ? a.q_norm_w_va : a.k_norm_w_va);
    const float x0 = hix2_h_bits2f(p[lane]), x1 = hix2_h_bits2f(p[lane + 32u]);
    const float inv = rsqrt(simd_sum(x0 * x0 + x1 * x1) / 64.0f + a.eps);
    const float n0 = hix2_round_f16_f(hix2_round_f16_f(x0 * inv) * hix2_h_bits2f(w[lane]));
    const float n1 = hix2_round_f16_f(hix2_round_f16_f(x1 * inv) * hix2_h_bits2f(w[lane + 32u]));
    uint32_t y = 0u, x = 0u;
    lfm3v_yx(tok % a.tokens_per_frame, a.grid_w, y, x);
    const float pos = float(lane < 16u ? y : x);
    const uint32_t k = (lane < 16u) ? lane : (lane - 16u);
    const float inv_freq = 1.0f / pow(a.rope_theta, float(2u * k) / 32.0f);
    float cs = 0.0f;
    const float sn = sincos(pos * inv_freq, cs);
    p[lane] = hix2_f2h_bits(n0 * cs - n1 * sn);
    p[lane + 32u] = hix2_f2h_bits(n1 * cs + n0 * sn);
}

// Bidirectional GQA attention inside each frame, head_dim == 64.
// grid=(ceil(T/128), n_q, frames), block=(128).
// Uses kBQ=64, kBKV=32 -> sQ(9216B) + sK(4608B) + sV(4096B) + sP(2304B) = 20,224 B <= 32 KiB.
kernel void hix2_lfm3_vattn_f16(
    constant Hix2Lfm3VAttnArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    device const uint16_t* q = reinterpret_cast<device const uint16_t*>(a.q_va);
    device const uint16_t* k = reinterpret_cast<device const uint16_t*>(a.k_va);
    device const uint16_t* v = reinterpret_cast<device const uint16_t*>(a.v_va);
    device uint16_t* out = reinterpret_cast<device uint16_t*>(a.out_va);
    const uint32_t T = a.tokens_per_frame, n_q = a.n_q, n_kv = a.n_kv;
    const uint32_t tid = lid.x, h = gid.y, kvh = h / (n_q / n_kv);
    const uint64_t fbase = uint64_t(gid.z) * T;
    const uint32_t q_blk0 = gid.x * 128u;
    constexpr float kScale = 0.125f;

    constexpr uint32_t kBQ = 64u;
    constexpr uint32_t kBKV = 32u;
    constexpr uint32_t kQStride = 36u; // u32
    constexpr uint32_t kKStride = 36u; // u32
    constexpr uint32_t kPStride = 18u; // u32
    constexpr uint32_t kVStride = 64u; // u32 (16 pairs of keys)
    threadgroup uint32_t sQ[kBQ * kQStride];
    threadgroup uint32_t sK[kBKV * kKStride];
    threadgroup uint32_t sV[16u * kVStride];
    threadgroup uint32_t sP[kBQ * kPStride];

    const uint32_t tx = tid & 7u, ty = tid >> 3;

    for (uint32_t q_off = 0u; q_off < 128u; q_off += kBQ) {
        if (q_blk0 + q_off >= T) break;
        for (uint32_t vi = 0u; vi < 4u; ++vi) {
            const uint32_t c = tid + vi * 128u, row = c >> 3, cc = c & 7u;
            uint4 qv = uint4(0u);
            if (q_blk0 + q_off + row < T) {
                qv = *reinterpret_cast<device const uint4*>(
                    q + ((fbase + q_blk0 + q_off + row) * n_q + h) * 64u + cc * 8u);
            }
            *reinterpret_cast<threadgroup uint4*>(&sQ[row * kQStride + cc * 4u]) = qv;
        }

        float o[4][8], m[4], l[4];
        for (int i = 0; i < 4; ++i) {
            m[i] = -INFINITY;
            l[i] = 0.0f;
            for (int j = 0; j < 8; ++j) o[i][j] = 0.0f;
        }

        for (uint32_t tile0 = 0u; tile0 < T; tile0 += kBKV) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint32_t vi = 0u; vi < 2u; ++vi) {
                const uint32_t c = tid + vi * 128u, row = c >> 3, cc = c & 7u;
                uint4 kv = uint4(0u);
                if (tile0 + row < T) {
                    kv = *reinterpret_cast<device const uint4*>(
                        k + ((fbase + tile0 + row) * n_kv + kvh) * 64u + cc * 8u);
                }
                *reinterpret_cast<threadgroup uint4*>(&sK[row * kKStride + cc * 4u]) = kv;
            }
            {
                const uint32_t tp = tid >> 3, cc = tid & 7u;
                uint4 va = uint4(0u), vb = uint4(0u);
                if (tile0 + 2u * tp < T) {
                    va = *reinterpret_cast<device const uint4*>(
                        v + ((fbase + tile0 + 2u * tp) * n_kv + kvh) * 64u + cc * 8u);
                }
                if (tile0 + 2u * tp + 1u < T) {
                    vb = *reinterpret_cast<device const uint4*>(
                        v + ((fbase + tile0 + 2u * tp + 1u) * n_kv + kvh) * 64u + cc * 8u);
                }
                const uint4 lo4 = uint4(
                    (va.x & 0xFFFFu) | ((vb.x & 0xFFFFu) << 16),
                    (va.x >> 16) | (vb.x & 0xFFFF0000u),
                    (va.y & 0xFFFFu) | ((vb.y & 0xFFFFu) << 16),
                    (va.y >> 16) | (vb.y & 0xFFFF0000u));
                const uint4 hi4 = uint4(
                    (va.z & 0xFFFFu) | ((vb.z & 0xFFFFu) << 16),
                    (va.z >> 16) | (vb.z & 0xFFFF0000u),
                    (va.w & 0xFFFFu) | ((vb.w & 0xFFFFu) << 16),
                    (va.w >> 16) | (vb.w & 0xFFFF0000u));
                *reinterpret_cast<threadgroup uint4*>(&sV[tp * kVStride + cc * 8u]) = lo4;
                *reinterpret_cast<threadgroup uint4*>(&sV[tp * kVStride + cc * 8u + 4u]) = hi4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float s[4][4];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;

            for (uint32_t kk = 0u; kk < 16u; ++kk) {
                uint2 qa[4];
                for (int i = 0; i < 4; ++i) {
                    qa[i] = *reinterpret_cast<threadgroup const uint2*>(&sQ[(ty + 16u * uint32_t(i)) * kQStride + 2u * kk]);
                }
                for (int j = 0; j < 4; ++j) {
                    const uint2 kb = *reinterpret_cast<threadgroup const uint2*>(
                        &sK[(2u * tx + 16u * uint32_t(j >> 1) + uint32_t(j & 1)) * kKStride + 2u * kk]);
                    for (int i = 0; i < 4; ++i) {
                        s[i][j] = hix2_dot2_u32(qa[i].y, kb.y, hix2_dot2_u32(qa[i].x, kb.x, s[i][j]));
                    }
                }
            }

            const uint32_t kcol0 = tile0 + 2u * tx;
            for (int i = 0; i < 4; ++i) {
                float mx = -INFINITY;
                for (int j = 0; j < 4; ++j) {
                    const bool valid = (kcol0 + 16u * uint32_t(j >> 1) + uint32_t(j & 1)) < T;
                    s[i][j] = valid ? (s[i][j] * kScale) : -INFINITY;
                    mx = max(mx, s[i][j]);
                }
                mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
                mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
                mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
                const float m_new = max(m[i], mx);
                const float corr = (m[i] == -INFINITY) ? 0.0f : exp2((m[i] - m_new) * HIX2_LOG2E);
                float rs = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float p = (s[i][j] == -INFINITY) ? 0.0f : hix2_round_f16_f(exp2((s[i][j] - m_new) * HIX2_LOG2E));
                    s[i][j] = p;
                    rs += p;
                }
                l[i] = l[i] * corr + rs;
                m[i] = m_new;
                for (int j = 0; j < 8; ++j) o[i][j] *= corr;
                for (int u = 0; u < 2; ++u) {
                    sP[(ty + 16u * uint32_t(i)) * kPStride + tx + 8u * uint32_t(u)] =
                        hix2_pack_h2_bits(s[i][2 * u], s[i][2 * u + 1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint32_t t2 = 0u; t2 < 8u; ++t2) {
                uint2 pa[4];
                for (int i = 0; i < 4; ++i) {
                    pa[i] = *reinterpret_cast<threadgroup const uint2*>(&sP[(ty + 16u * uint32_t(i)) * kPStride + 2u * t2]);
                }
                for (int tt = 0; tt < 2; ++tt) {
                    for (int u = 0; u < 4; ++u) {
                        const uint2 vv = *reinterpret_cast<threadgroup const uint2*>(&sV[(2u * t2 + uint32_t(tt)) * kVStride + 2u * tx + 16u * uint32_t(u)]);
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t pk = (tt != 0) ? pa[i].y : pa[i].x;
                            o[i][2 * u] = hix2_dot2_u32(pk, vv.x, o[i][2 * u]);
                            o[i][2 * u + 1] = hix2_dot2_u32(pk, vv.y, o[i][2 * u + 1]);
                        }
                    }
                }
            }
        }

        for (int i = 0; i < 4; ++i) {
            float lt = l[i];
            lt += simd_shuffle_xor(lt, ushort(1));
            lt += simd_shuffle_xor(lt, ushort(2));
            lt += simd_shuffle_xor(lt, ushort(4));
            const float inv = 1.0f / lt;
            const uint32_t qi = q_blk0 + q_off + ty + 16u * uint32_t(i);
            if (qi < T) {
                device uint32_t* dst = reinterpret_cast<device uint32_t*>(
                    out + ((fbase + qi) * n_q + h) * 64u + 2u * tx);
                for (int u = 0; u < 4; ++u) {
                    dst[8u * uint32_t(u)] = hix2_pack_h2_bits(o[i][2 * u] * inv, o[i][2 * u + 1] * inv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline uint32_t lfm3p_clamp_u8(float v) {
    return uint32_t(clamp(round(v), 0.0f, 255.0f));
}

kernel void hix2_lfm3_nv12_to_rgb(
    constant Hix2Lfm3Nv12ToRgbArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t i = gid.x * 256u + lid.x;
    if (i >= a.width * a.height) return;
    const uint32_t y = i / a.width;
    const uint32_t x = i - y * a.width;
    device const uint8_t* yp = reinterpret_cast<device const uint8_t*>(a.y_va);
    device uint8_t* out = reinterpret_cast<device uint8_t*>(a.rgb_va) + uint64_t(i) * 3ull;
    const float yy = float(yp[uint64_t(y) * a.y_pitch + x]);
    if (a.is_gray != 0u) {
        const uint8_t g = uint8_t(lfm3p_clamp_u8(yy));
        out[0] = g;
        out[1] = g;
        out[2] = g;
        return;
    }
    device const uint8_t* uvp = reinterpret_cast<device const uint8_t*>(a.uv_va) + uint64_t(y >> 1) * a.uv_pitch + (x & ~1u);
    const float cb = float(uvp[0]) - 128.0f;
    const float cr = float(uvp[1]) - 128.0f;
    out[0] = uint8_t(lfm3p_clamp_u8(yy + 1.402f * cr));
    out[1] = uint8_t(lfm3p_clamp_u8(yy - 0.344136f * cb - 0.714136f * cr));
    out[2] = uint8_t(lfm3p_clamp_u8(yy + 1.772f * cb));
}

struct df64 {
    float hi;
    float lo;
};

static inline df64 df_make(float x) { return {x, 0.0f}; }

static inline df64 df_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

static inline df64 df_neg(df64 a) { return {-a.hi, -a.lo}; }

static inline df64 df_add(df64 a, df64 b) {
    df64 s = df_two_sum(a.hi, b.hi);
    df64 t = df_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = df_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return df_two_sum(s.hi, s.lo);
}

static inline df64 df_sub(df64 a, df64 b) {
    return df_add(a, df_neg(b));
}

static inline df64 df_mul(df64 a, df64 b) {
    const float p = a.hi * b.hi;
    const float e = fma(a.hi, b.hi, -p);
    return df_two_sum(p, e + fma(a.hi, b.lo, a.lo * b.hi));
}

static inline df64 df_div(df64 a, df64 b) {
    const float q1 = a.hi / b.hi;
    const df64 r = df_sub(a, df_mul(b, df_make(q1)));
    const float q2 = r.hi / b.hi;
    return df_two_sum(q1, q2);
}

static inline float df_to_f32(df64 a) { return a.hi + a.lo; }

static inline df64 lfm3p_cubic_df(df64 x) {
    const df64 t = (x.hi < 0.0f || (x.hi == 0.0f && x.lo < 0.0f)) ? df_neg(x) : x;
    const float tf = df_to_f32(t);
    if (tf < 1.0f) {
        df64 p = df_sub(df_mul(df_make(1.5f), t), df_make(2.5f));
        p = df_mul(p, t);
        p = df_mul(p, t);
        return df_add(p, df_make(1.0f));
    }
    if (tf < 2.0f) {
        df64 p = df_add(df_mul(df_make(-0.5f), t), df_make(2.5f));
        p = df_sub(df_mul(p, t), df_make(4.0f));
        p = df_mul(p, t);
        return df_add(p, df_make(2.0f));
    }
    return df_make(0.0f);
}

static inline void lfm3p_taps(
    uint32_t i,
    uint32_t in_n,
    uint32_t out_n,
    thread int& x0,
    thread int& n,
    thread df64& center,
    thread df64& inv_fscale,
    thread df64& inv_sum) {
    const df64 scale = df_div(df_make(float(in_n)), df_make(float(out_n)));
    const df64 fscale = (df_to_f32(scale) > 1.0f) ? scale : df_make(1.0f);
    inv_fscale = df_div(df_make(1.0f), fscale);
    center = df_mul(df_make(float(i) + 0.5f), scale);
    const df64 support = df_mul(df_make(2.0f), fscale);
    x0 = max(int(df_to_f32(df_sub(center, support)) + 0.5f), 0);
    const int x1 = min(int(df_to_f32(df_add(center, support)) + 0.5f), int(in_n));
    n = x1 - x0;
    df64 sum = df_make(0.0f);
    for (int j = 0; j < n; ++j) {
        const df64 d = df_mul(df_sub(df_make(float(x0 + j) + 0.5f), center), inv_fscale);
        sum = df_add(sum, lfm3p_cubic_df(d));
    }
    inv_sum = df_div(df_make(1.0f), sum);
}

kernel void hix2_lfm3_resize_h(
    constant Hix2Lfm3ResizeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr int kCachedTaps = 12;
    threadgroup df64 s_w[128][kCachedTaps];
    const uint32_t id = gid.x * 128u + lid.x;
    if (id >= a.out_w * a.in_h) return;
    const uint32_t y = id / a.out_w, ox = id - y * a.out_w;
    int x0 = 0, n = 0;
    df64 center = df_make(0.0f), inv_fscale = df_make(1.0f), inv_sum = df_make(1.0f);
    const df64 scale = df_div(df_make(float(a.in_w)), df_make(float(a.out_w)));
    const df64 fscale = (df_to_f32(scale) > 1.0f) ? scale : df_make(1.0f);
    inv_fscale = df_div(df_make(1.0f), fscale);
    center = df_mul(df_make(float(ox) + 0.5f), scale);
    const df64 support = df_mul(df_make(2.0f), fscale);
    x0 = max(int(df_to_f32(df_sub(center, support)) + 0.5f), 0);
    const int x1 = min(int(df_to_f32(df_add(center, support)) + 0.5f), int(a.in_w));
    n = x1 - x0;
    df64 sum = df_make(0.0f);
    for (int j = 0; j < n; ++j) {
        const df64 w_raw = lfm3p_cubic_df(df_mul(df_sub(df_make(float(x0 + j) + 0.5f), center), inv_fscale));
        if (j < kCachedTaps) s_w[lid.x][j] = w_raw;
        sum = df_add(sum, w_raw);
    }
    inv_sum = df_div(df_make(1.0f), sum);
    device const uint8_t* row = reinterpret_cast<device const uint8_t*>(a.src_va) + uint64_t(y) * a.in_w * 3ull;
    df64 acc0 = df_make(0.0f), acc1 = df_make(0.0f), acc2 = df_make(0.0f);
    for (int j = 0; j < n; ++j) {
        const df64 w_raw = (j < kCachedTaps)
            ? s_w[lid.x][j]
            : lfm3p_cubic_df(df_mul(df_sub(df_make(float(x0 + j) + 0.5f), center), inv_fscale));
        const df64 w = df_mul(w_raw, inv_sum);
        device const uint8_t* p = row + uint64_t(x0 + j) * 3ull;
        acc0 = df_add(acc0, df_mul(w, df_make(float(p[0]))));
        acc1 = df_add(acc1, df_mul(w, df_make(float(p[1]))));
        acc2 = df_add(acc2, df_mul(w, df_make(float(p[2]))));
    }
    device uint8_t* o = reinterpret_cast<device uint8_t*>(a.dst_va) + (uint64_t(y) * a.out_w + ox) * 3ull;
    o[0] = uint8_t(lfm3p_clamp_u8(df_to_f32(acc0)));
    o[1] = uint8_t(lfm3p_clamp_u8(df_to_f32(acc1)));
    o[2] = uint8_t(lfm3p_clamp_u8(df_to_f32(acc2)));
}

kernel void hix2_lfm3_resize_v_patchify(
    constant Hix2Lfm3ResizeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr int kMaxCachedVTaps = 64;
    threadgroup df64 s_w[2][kMaxCachedVTaps];
    threadgroup int s_y0[2];
    threadgroup int s_n[2];

    const uint32_t total = a.out_w * a.out_h;
    const uint32_t id0 = gid.x * 128u;
    const uint32_t id_end = min(id0 + 127u, total - 1u);
    const uint32_t oy0 = (id0 < total) ? (id0 / a.out_w) : 0u;
    const uint32_t oy_end = (id0 < total) ? (id_end / a.out_w) : 0u;
    const bool use_cache = (id0 < total) && (oy_end - oy0 <= 1u);

    if (use_cache) {
        const uint32_t half_idx = lid.x >> 6;
        const uint32_t j = lid.x & 63u;
        const uint32_t r = oy0 + half_idx;
        if (r <= oy_end) {
            int r_y0 = 0, r_n = 0;
            df64 center = df_make(0.0f), inv_fscale = df_make(1.0f), inv_sum = df_make(1.0f);
            lfm3p_taps(r, a.in_h, a.out_h, r_y0, r_n, center, inv_fscale, inv_sum);
            if (j == 0u) {
                s_y0[half_idx] = r_y0;
                s_n[half_idx] = r_n;
            }
            if (int(j) < r_n) {
                const df64 w = lfm3p_cubic_df(df_mul(df_sub(df_make(float(r_y0 + int(j)) + 0.5f), center), inv_fscale));
                s_w[half_idx][j] = df_mul(w, inv_sum);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t id = id0 + lid.x;
    if (id >= total) return;
    const uint32_t oy = id / a.out_w, ox = id - oy * a.out_w;
    device const uint8_t* col = reinterpret_cast<device const uint8_t*>(a.src_va) + uint64_t(ox) * 3ull;
    df64 acc0 = df_make(0.0f), acc1 = df_make(0.0f), acc2 = df_make(0.0f);
    if (use_cache && s_n[oy - oy0] <= kMaxCachedVTaps) {
        const uint32_t slot = oy - oy0;
        const int y0 = s_y0[slot];
        const int n = s_n[slot];
        for (int j = 0; j < n; ++j) {
            const df64 w = s_w[slot][j];
            device const uint8_t* p = col + uint64_t(y0 + j) * a.out_w * 3ull;
            acc0 = df_add(acc0, df_mul(w, df_make(float(p[0]))));
            acc1 = df_add(acc1, df_mul(w, df_make(float(p[1]))));
            acc2 = df_add(acc2, df_mul(w, df_make(float(p[2]))));
        }
    } else {
        int y0 = 0, n = 0;
        df64 center = df_make(0.0f), inv_fscale = df_make(1.0f), inv_sum = df_make(1.0f);
        lfm3p_taps(oy, a.in_h, a.out_h, y0, n, center, inv_fscale, inv_sum);
        for (int j = 0; j < n; ++j) {
            const df64 w_raw = lfm3p_cubic_df(df_mul(df_sub(df_make(float(y0 + j) + 0.5f), center), inv_fscale));
            const df64 w = df_mul(w_raw, inv_sum);
            device const uint8_t* p = col + uint64_t(y0 + j) * a.out_w * 3ull;
            acc0 = df_add(acc0, df_mul(w, df_make(float(p[0]))));
            acc1 = df_add(acc1, df_mul(w, df_make(float(p[1]))));
            acc2 = df_add(acc2, df_mul(w, df_make(float(p[2]))));
        }
    }
    const uint32_t tok = lfm3v_token(oy >> 4, ox >> 4, a.out_w >> 4);
    device half* row = reinterpret_cast<device half*>(a.dst_va) + uint64_t(tok) * 1536ull + ((oy & 15u) << 4) + (ox & 15u);
    const half h0 = half(float(lfm3p_clamp_u8(df_to_f32(acc0))) * (1.0f / 127.5f) - 1.0f);
    const half h1 = half(float(lfm3p_clamp_u8(df_to_f32(acc1))) * (1.0f / 127.5f) - 1.0f);
    const half h2 = half(float(lfm3p_clamp_u8(df_to_f32(acc2))) * (1.0f / 127.5f) - 1.0f);
    if (a.t_mode != 2u) { row[0] = h0; row[512] = h1; row[1024] = h2; }
    if (a.t_mode != 1u) { row[256] = h0; row[768] = h1; row[1280] = h2; }
}
