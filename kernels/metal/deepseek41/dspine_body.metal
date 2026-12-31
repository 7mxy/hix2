// Metal 4 / Metal 3.2 SIMD32 mirror of kernels/hip/deepseek41/dspine_body.hip.
// Native DSpine2 b8 reference path. All reductions and residuals stay FP32.
#include <metal_stdlib>
using namespace metal;

#include "../common/hix2_metal_common.h"
#include "../common/hix2_metal_reduce.h"

struct D7Op {
    uint64_t o;
    uint64_t x;
    uint64_t w;
    uint64_t z;
    uint64_t p;
    uint64_t q;
    uint64_t r;
    uint64_t s;
    uint32_t n;
    uint32_t k;
    uint32_t m;
    uint32_t flag;
};

namespace {

constant constexpr int kD7D = 5120;
constant constexpr int kD7B = 8;
constant constexpr int kD7T = 256;

static inline float d7_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float d7_silu_f32(float x) {
    return x * d7_sigmoid_f32(x);
}

static inline float d7_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

static inline float d7_dot2_f16(uint32_t x_bits, uint32_t w_bits, float acc) {
    const half2 xh = as_type<half2>(x_bits);
    const half2 wh = as_type<half2>(w_bits);
    return fma(float(xh.x), float(wh.x), fma(float(xh.y), float(wh.y), acc));
}

static inline float d7_dot_u4_split_f16(uint4 x, uint4 w, float acc) {
    float s0 = acc;
    float s1 = 0.0f;
    s0 = d7_dot2_f16(x.x, w.x, s0);
    s1 = d7_dot2_f16(x.y, w.y, s1);
    s0 = d7_dot2_f16(x.z, w.z, s0);
    s1 = d7_dot2_f16(x.w, w.w, s1);
    return s0 + s1;
}

static inline uint32_t d7_mxfp4_dequant_pair_f16(uint32_t b) {
    const half2 k2p14 = as_type<half2>(0x74007400u);
    const uint32_t h2 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                        ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
    return as_type<uint32_t>(as_type<half2>(h2) * k2p14);
}

static inline float d7_square(device const float* x, uint32_t k, uint32_t tid, threadgroup float* tmp) {
    float s = 0.0f;
    for (uint32_t j = tid; j < k; j += kD7T) s = fma(x[j], x[j], s);
    return hix2_metal::kir_metal_block_sum_f32<kD7T>(s, tid, tmp) / float(k);
}

static inline float d7_dot_f32(device const float* x, device const float* w, uint32_t k, uint32_t lane) {
    float s = 0.0f;
    for (uint32_t j = lane; j < k; j += 32u) s = fma(x[j], w[j], s);
    return hix2_metal::kir_metal_wave_sum_f32(s);
}

template <int BlockThreads>
static inline void d7_body_block_argmax(
    thread float& best_val,
    thread uint32_t& best_idx,
    uint32_t tid,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx) {
    constexpr int kNumWaves = BlockThreads / 32;
    hix2_metal::kir_metal_wave_argmax_32(best_val, best_idx);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bv = s_val[0];
    uint32_t bi = s_idx[0];
    for (int w = 1; w < kNumWaves; ++w) {
        const float ov = s_val[w];
        const uint32_t oi = s_idx[w];
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    best_val = bv;
    best_idx = bi;
}

template <uint32_t M>
static inline void d7_project(constant D7Op& a, uint32_t r, uint32_t lane) {
    const uint32_t start = (a.flag != 0u) ? (r / a.flag) * a.k : 0u;
    const uint32_t stride = (a.flag != 0u) ? (a.n / a.flag) * a.k : a.k;
    device const half* w = reinterpret_cast<device const half*>(a.w) + uint64_t(r) * a.k;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device float* o = reinterpret_cast<device float*>(a.o);

    float v[M];
    #pragma unroll
    for (uint32_t t = 0u; t < M; ++t) v[t] = 0.0f;

    const uint32_t k4 = a.k >> 2;
    device const uint2* w2 = reinterpret_cast<device const uint2*>(w);
    for (uint32_t j = lane; j < k4; j += 32u) {
        const uint2 pair = w2[j];
        const half2 lo_h = as_type<half2>(pair.x);
        const half2 hi_h = as_type<half2>(pair.y);
        const float lo = float(lo_h.x), hi = float(lo_h.y);
        const float lo2 = float(hi_h.x), hi2 = float(hi_h.y);
        #pragma unroll
        for (uint32_t t = 0u; t < M; ++t) {
            const float4 z = *reinterpret_cast<device const float4*>(x + uint64_t(t) * stride + start + j * 4u);
            v[t] = fma(lo, z.x, v[t]);
            v[t] = fma(hi, z.y, v[t]);
            v[t] = fma(lo2, z.z, v[t]);
            v[t] = fma(hi2, z.w, v[t]);
        }
    }
    #pragma unroll
    for (uint32_t t = 0u; t < M; ++t) {
        const float y = hix2_metal::kir_metal_wave_sum_f32(v[t]);
        if (lane == 0u) o[uint64_t(t) * a.n + r] = y;
    }
}

} // namespace

#define D7_OP(name)                                                               \
kernel void d7_##name(                                                            \
    constant D7Op& a [[buffer(0)]],                                               \
    uint3 bg [[threadgroup_position_in_grid]],                                    \
    uint3 tg [[thread_position_in_threadgroup]])

D7_OP(linear) {
    const uint32_t tid = tg.x;
    const uint32_t r = (bg.x * kD7T + tid) >> 5;
    const uint32_t lane = tid & 31u;
    if (a.m == 8u) d7_project<8u>(a, r, lane);
    else if (a.m == 7u) d7_project<7u>(a, r, lane);
    else d7_project<1u>(a, r, lane);
}

D7_OP(norm) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t r = bg.x;
    const uint32_t tid = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(r) * a.k;
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device float* o = reinterpret_cast<device float*>(a.o) + uint64_t(r) * a.k;
    const float inv = rsqrt(d7_square(x, a.k, tid, tmp) + 1.0e-20f);
    for (uint32_t j = tid; j < a.k; j += kD7T) o[j] = x[j] * inv * w[j];
}

D7_OP(init_norm) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t t = bg.x;
    const uint32_t tid = tg.x;
    device const uint32_t* ids = reinterpret_cast<device const uint32_t*>(a.z);
    device const half* embed = reinterpret_cast<device const half*>(a.p) + uint64_t(ids[0]) * kD7D;
    device const float* ax = reinterpret_cast<device const float*>(a.x);
    device const float* w = reinterpret_cast<device const float*>((t & 1u) ? a.w : a.q) + uint64_t(t >> 1) * kD7D;
    device float* o = reinterpret_cast<device float*>(a.o) + uint64_t(t) * kD7D;
    float v = 0.0f;
    for (int j = static_cast<int>(tid); j < kD7D; j += kD7T) {
        const float x = (t & 1u) ? ax[j] : static_cast<float>(embed[j]);
        v = fma(x, x, v);
    }
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<kD7T>(v, tid, tmp) / float(kD7D) + 1.0e-20f);
    for (int j = static_cast<int>(tid); j < kD7D; j += kD7T) {
        const float x = (t & 1u) ? ax[j] : static_cast<float>(embed[j]);
        o[j] = x * inv * w[j];
    }
}

D7_OP(slots) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t t = bg.x;
    const uint32_t tid = tg.x;
    device const uint32_t* ids = reinterpret_cast<device const uint32_t*>(a.z);
    device const half* embed = reinterpret_cast<device const half*>(a.p) + uint64_t(ids[0]) * kD7D;
    device const float* ax = reinterpret_cast<device const float*>(a.x);
    device const float* aw = reinterpret_cast<device const float*>(a.w);
    device const float* aq = reinterpret_cast<device const float*>(a.q);
    device const float* ar = reinterpret_cast<device const float*>(a.r);
    device const float* as_ = reinterpret_cast<device const float*>(a.s);
    device float* o = reinterpret_cast<device float*>(a.o);
    float v = 0.0f;
    float h = 0.0f;
    for (int j = static_cast<int>(tid); j < kD7D; j += kD7T) {
        const float e = static_cast<float>(embed[j]);
        const float y = e + ax[j] * aw[j];
        v = fma(e, e, v);
        h = fma(y, y, h);
    }
    const float er = sqrt(fmax(hix2_metal::kir_metal_block_sum_f32<kD7T>(v, tid, tmp) / float(kD7D), 1.0e-6f));
    const float hr = sqrt(fmax(hix2_metal::kir_metal_block_sum_f32<kD7T>(h, tid, tmp) / float(kD7D), 1.0e-6f));
    for (int j = static_cast<int>(tid); j < kD7D; j += kD7T) {
        const int off = (static_cast<int>(t) - 1) * kD7D + j;
        const float y = (t != 0u) ? (aq[j] + hr * ar[off] + er * as_[off]) : (static_cast<float>(embed[j]) + ax[j] * aw[j]);
        for (int i = 0; i < 4; ++i) o[(t * 4u + i) * kD7D + j] = y;
    }
}

D7_OP(swiglu) {
    const uint32_t j = bg.x * kD7T + tg.x;
    if (j >= a.n) return;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device float* o = reinterpret_cast<device float*>(a.o);
    float g = x[j];
    float u = (w != nullptr) ? w[j] : 1.0f;
    if (a.flag != 0u) {
        g = fmin(10.0f, g);
        u = fmin(10.0f, fmax(-10.0f, u));
    }
    o[j] = d7_silu_f32(g) * u;
}

D7_OP(mhc_dot) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t t = bg.x / 24u;
    const uint32_t i = bg.x % 24u;
    const uint32_t tid = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * (4 * kD7D);
    device const float* w = reinterpret_cast<device const float*>(a.w) + uint64_t(i) * (4 * kD7D);
    device const float* z = reinterpret_cast<device const float*>(a.z);
    device const float* p = reinterpret_cast<device const float*>(a.p);
    device float* o = reinterpret_cast<device float*>(a.o);
    float v = 0.0f;
    float h = 0.0f;
    for (uint32_t j = tid; j < uint32_t(4 * kD7D); j += kD7T) {
        const float y = x[j];
        v = fma(w[j], y, v);
        h = fma(y, y, h);
    }
    const float sv = hix2_metal::kir_metal_block_sum_f32<kD7T>(v, tid, tmp);
    const float sh = hix2_metal::kir_metal_block_sum_f32<kD7T>(h, tid, tmp);
    const float y = sv * rsqrt(sh / float(4 * kD7D) + 1.0e-20f);
    if (tid == 0u) o[t * 24u + i] = y * z[(i < 4u) ? 0u : ((i < 8u) ? 1u : 2u)] + p[i];
}

D7_OP(mhc_mix) {
    threadgroup float mat[16];
    threadgroup float tmp[16];
    const uint32_t t = bg.x;
    const uint32_t i = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * 24u;
    device float* out = reinterpret_cast<device float*>(a.o) + uint64_t(t) * 24u;
    if (i < 4u) {
        out[i] = d7_sigmoid_f32(x[i]) + 1.0e-6f;
        out[i + 4u] = d7_sigmoid_f32(x[i + 4u]) * 2.0f;
    }
    if (i < 16u) {
        const uint32_t r = i & 12u;
        const float m = fmax(fmax(x[r + 8u], x[r + 9u]), fmax(x[r + 10u], x[r + 11u]));
        mat[i] = exp(x[i + 8u] - m);
    }
    for (int it = 0; it < 20; ++it) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < 16u) {
            const uint32_t r = i & 12u;
            const float d = mat[r] + mat[r + 1u] + mat[r + 2u] + mat[r + 3u];
            tmp[i] = (it != 0) ? (mat[i] / (d + 1.0e-6f)) : (mat[i] / d + 1.0e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < 16u) {
            const uint32_t j = i & 3u;
            mat[i] = tmp[i] / (tmp[j] + tmp[j + 4u] + tmp[j + 8u] + tmp[j + 12u] + 1.0e-6f);
        }
    }
    if (i < 16u) out[i + 8u] = mat[i];
}

D7_OP(collapse) {
    const uint32_t u = bg.x * kD7T + tg.x;
    const uint32_t t = u / uint32_t(kD7D);
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * (4 * kD7D) + (u % uint32_t(kD7D));
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device float* o = reinterpret_cast<device float*>(a.o);
    if (w == nullptr) {
        o[u] = x[0];
        return;
    }
    device const float* p = w + uint64_t(t) * 24u;
    o[u] = p[0] * x[0] + p[1] * x[kD7D] + p[2] * x[2 * kD7D] + p[3] * x[3 * kD7D];
}

D7_OP(post) {
    const uint32_t u = bg.x * kD7T + tg.x;
    const uint32_t t = u / uint32_t(kD7D);
    const uint32_t c = u % uint32_t(kD7D);
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * (4 * kD7D) + c;
    device const float* p = reinterpret_cast<device const float*>(a.w) + uint64_t(t) * 24u;
    device const float* z = reinterpret_cast<device const float*>(a.z);
    device float* o = reinterpret_cast<device float*>(a.o);
    const float v[4] = { x[0], x[kD7D], x[2 * kD7D], x[3 * kD7D] };
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        float y = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) y += v[j] * p[8u + 4u * j + i];
        o[(t * 4u + i) * uint32_t(kD7D) + c] = y + p[i + 4u] * z[u];
    }
}

D7_OP(route) {
    threadgroup float v[128];
    threadgroup float s[128];
    threadgroup float val[kD7T / 32];
    threadgroup uint32_t id[kD7T / 32];
    threadgroup uint32_t pick[3];
    const uint32_t t = bg.x;
    const uint32_t i = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device const float* w = reinterpret_cast<device const float*>(a.w);
    if (i < 128u) {
        s[i] = sqrt(d7_softplus_f32(x[t * 128u + i]));
        v[i] = s[i] + w[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < 3; ++j) {
        uint32_t r = i;
        float best = (i < 128u) ? v[i] : -INFINITY;
        d7_body_block_argmax<kD7T>(best, r, i, val, id);
        if (i == 0u) {
            pick[j] = r;
            v[r] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i < 3u) {
        device uint32_t* o_u32 = reinterpret_cast<device uint32_t*>(a.o);
        device float* o_f32 = reinterpret_cast<device float*>(a.o);
        o_u32[t * 3u + i] = pick[i];
        o_f32[24u + t * 3u + i] = 1.5f * s[pick[i]] / (s[pick[0]] + s[pick[1]] + s[pick[2]]);
    }
}

D7_OP(expert) {
    threadgroup uint32_t pairs[256];
    const uint32_t t = bg.y;
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    device const uint32_t* pids = reinterpret_cast<device const uint32_t*>(a.p);
    const uint32_t e = pids[t] - (a.flag & 255u);
    if (e >= (a.flag >> 8)) return;
    const uint32_t r = (bg.x * kD7T + tid) >> 5;
    pairs[tid] = d7_mxfp4_dequant_pair_f16(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t / a.m) * a.k;
    device const uint32_t* w = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const uint8_t*>(a.w) + (uint64_t(e) * a.n + r) * (a.k >> 1));
    device const uint8_t* scale = reinterpret_cast<device const uint8_t*>(a.z) + (uint64_t(e) * a.n + r) * (a.k >> 5);
    device float* o = reinterpret_cast<device float*>(a.o);

    float s = 0.0f;
    const uint32_t k8 = a.k >> 3;
    for (uint32_t j = lane; j < k8; j += 32u) {
        const uint32_t b = w[j];
        const float f = as_type<float>(uint32_t(scale[j >> 2]) << 23);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t pair = pairs[(b >> (8 * l)) & 255u];
            const half2 ph = as_type<half2>(pair);
            s = fma(f * float(ph.x), x[j * 8u + l * 2], s);
            s = fma(f * float(ph.y), x[j * 8u + l * 2 + 1], s);
        }
    }
    const float y = hix2_metal::kir_metal_wave_sum_f32(s);
    if (lane == 0u) o[uint64_t(t) * a.n + r] = y;
}

D7_OP(combine) {
    const uint32_t i = bg.x * kD7T + tg.x;
    const uint32_t t = i / uint32_t(kD7D);
    device const float* z = reinterpret_cast<device const float*>(a.z);
    device float* o = reinterpret_cast<device float*>(a.o);
    if (t == 7u) {
        o[i] = z[i];
        return;
    }
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * (3 * kD7D) + (i % uint32_t(kD7D));
    device const float* s = reinterpret_cast<device const float*>(a.w) + 24u + uint64_t(t) * 3u;
    o[i] = x[0] * s[0] + x[kD7D] * s[1] + x[2 * kD7D] * s[2] + z[i];
}

D7_OP(rope) {
    const uint32_t i = bg.x * kD7T + tg.x;
    const uint32_t r = i >> 9;
    const uint32_t j = i & 511u;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device float* o = reinterpret_cast<device float*>(a.o);
    float y = x[i];
    if (j >= 448u) {
        device const float* f = w + uint64_t(r / a.m) * 64u + ((j - 448u) & ~1u);
        const float s = ((j & 1u) ? 1.0f : -1.0f) * ((a.flag != 0u) ? -f[1] : f[1]);
        y = y * f[0] + s * x[i ^ 1u];
    }
    if (a.m == 1u) {
        const float v = fmax(hix2_metal::kir_metal_wave_max_f32(fabs(y)), 1.0e-4f) / 448.0f;
        const float scale = as_type<float>((as_type<uint32_t>(v) + 0x7FFFFFu) & 0x7F800000u);
        const float b = fmax(-448.0f, fmin(y / scale, 448.0f));
        const float quantum = as_type<float>((as_type<uint32_t>(fmax(fabs(b), 0.015625f)) & 0x7F800000u) - (3u << 23));
        y = rint(b / quantum) * quantum * scale;
    }
    o[i] = y;
}

D7_OP(att_score) {
    const uint32_t r = bg.y * 8u;
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const uint32_t i = (bg.x * kD7T + tid) >> 5;
    device const float* w = (i < 128u)
        ? (reinterpret_cast<device const float*>(a.w) + uint64_t(i) * 512u)
        : ((i < 896u)
            ? (reinterpret_cast<device const float*>(a.z) + uint64_t(i - 128u) * 512u)
            : (reinterpret_cast<device const float*>(a.p) + uint64_t(i - 896u) * 512u));
    device const uint32_t* q = reinterpret_cast<device const uint32_t*>(a.q);
    const bool valid = (i < 128u + q[0] || i >= 896u) && (i <= 896u + (r >> 4));
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device float* o = reinterpret_cast<device float*>(a.o);
    float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t col = lane; col < 512u; col += 32u) {
        const float y = w[col];
        #pragma unroll
        for (int t = 0; t < 8; ++t) v[t] = fma(y, x[uint64_t(r + t) * 512u + col], v[t]);
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float s = hix2_metal::kir_metal_wave_sum_f32(v[t]) * 0.04419417382415922f;
        if (lane == 0u) o[uint64_t(r + t) * 904u + i] = valid ? s : -INFINITY;
    }
}

D7_OP(att_prob) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t r = bg.x;
    const uint32_t tid = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(r) * 904u;
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device float* o = reinterpret_cast<device float*>(a.o) + uint64_t(r) * 904u;
    const float bias = w[r & 15u];
    float m = bias;
    for (uint32_t j = tid; j < 904u; j += kD7T) m = fmax(m, x[j]);
    m = hix2_metal::kir_metal_block_max_f32<kD7T>(m, tid, tmp);
    float s = 0.0f;
    for (uint32_t j = tid; j < 904u; j += kD7T) s += exp(x[j] - m);
    const float z = hix2_metal::kir_metal_block_sum_f32<kD7T>(s, tid, tmp) + exp(bias - m);
    for (uint32_t j = tid; j < 904u; j += kD7T) o[j] = exp(x[j] - m) / z;
}

D7_OP(att_value) {
    const uint32_t r = bg.y * 2u;
    const uint32_t i = bg.x * kD7T + tg.x;
    if (r >= 128u) return;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(r) * 904u;
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device const float* z = reinterpret_cast<device const float*>(a.z);
    device const float* p_val = reinterpret_cast<device const float*>(a.p);
    device float* o = reinterpret_cast<device float*>(a.o);
    float p = 0.0f;
    float q = 0.0f;
    for (int j = 0; j < 128; ++j) {
        const float v = w[uint64_t(j) * 512u + i];
        p = fma(x[j], v, p);
        q = fma(x[904 + j], v, q);
    }
    for (int j = 0; j < 768; ++j) {
        const float v = z[uint64_t(j) * 512u + i];
        p = fma(x[128 + j], v, p);
        q = fma(x[1032 + j], v, q);
    }
    for (int j = 0; j < 8; ++j) {
        const float v = p_val[uint64_t(j) * 512u + i];
        p = fma(x[896 + j], v, p);
        q = fma(x[1800 + j], v, q);
    }
    o[uint64_t(r) * 512u + i] = p;
    o[uint64_t(r + 1u) * 512u + i] = q;
}

D7_OP(core_pack) {
    const uint32_t i = (bg.x * kD7T + tg.x) * 2u;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device const float* p = reinterpret_cast<device const float*>(a.p);
    device const float* q = reinterpret_cast<device const float*>(a.q);
    device uint32_t* out = reinterpret_cast<device uint32_t*>(a.o);
    const float scale = q[a.flag];
    const uint32_t lo = as_type<uint16_t>(half(x[i] + scale * p[i]));
    const uint32_t hi = as_type<uint16_t>(half(x[i + 1u] + scale * p[i + 1u]));
    out[i >> 1] = lo | (hi << 16);
}

D7_OP(core) {
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const uint32_t i = (bg.x * kD7T + tid) >> 5;
    const uint32_t k8 = kD7D / 8;
    device const uint4* w = reinterpret_cast<device const uint4*>(a.w) + uint64_t(i) * k8;
    device const uint4* x = reinterpret_cast<device const uint4*>(a.x);
    device float* o = reinterpret_cast<device float*>(a.o);
    float v[7] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t j = lane; j < k8; j += 32u) {
        const uint4 y = w[j];
        #pragma unroll
        for (int t = 0; t < 7; ++t) v[t] = d7_dot_u4_split_f16(x[uint64_t(t) * k8 + j], y, v[t]);
    }
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        const float y = hix2_metal::kir_metal_wave_sum_f32(v[t]);
        if (lane == 0u) o[uint64_t(t) * 8192u + i] = static_cast<float>(half(y));
    }
}

D7_OP(core_out) {
    const uint32_t i = bg.x * kD7T + tg.x;
    const uint32_t j = (i / 2048u) * 8192u + (i % 2048u);
    reinterpret_cast<device float*>(a.o)[j] = reinterpret_cast<device const float*>(a.x)[j];
}

D7_OP(soft_tokens) {
    const uint32_t t = bg.x;
    const uint32_t tid = tg.x;
    device float* o = reinterpret_cast<device float*>(a.o);
    if (t == 0u) {
        device const uint32_t* ids = reinterpret_cast<device const uint32_t*>(a.z);
        device const half* e = reinterpret_cast<device const half*>(a.p) + uint64_t(ids[0]) * kD7D;
        for (int i = static_cast<int>(tid); i < kD7D; i += kD7T) o[i] = static_cast<float>(e[i]);
        return;
    }
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t - 1u) * 8192u;
    device const float* q = reinterpret_cast<device const float*>(a.q);
    device const half* w = reinterpret_cast<device const half*>(a.w);
    threadgroup float tmp[kD7T / 32];
    threadgroup float val[16];
    threadgroup uint32_t inds[kD7T / 32];
    threadgroup uint32_t tok[16];
    const float beta = 0.5f + 11.5f * d7_sigmoid_f32(q[a.flag]);
    float scores[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) scores[j] = x[tid + j * kD7T];
    for (int j = 0; j < 16; ++j) {
        float best = -INFINITY;
        uint32_t index = tid;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            if (scores[k] > best) {
                best = scores[k];
                index = tid + k * kD7T;
            }
        }
        d7_body_block_argmax<kD7T>(best, index, tid, tmp, inds);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            if (index == tid + k * kD7T) scores[k] = -INFINITY;
        }
        if (tid == 0u) {
            tok[j] = index;
            val[j] = best * beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float den = 0.0f;
    for (int j = 0; j < 16; ++j) den += exp(val[j] - val[0]);
    for (int i = static_cast<int>(tid); i < kD7D; i += kD7T) {
        float y = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float prob = static_cast<float>(half(exp(val[j] - val[0]) / den));
            y += prob * static_cast<float>(w[uint64_t(tok[j]) * kD7D + i]);
        }
        o[uint64_t(t) * kD7D + i] = y;
    }
}

D7_OP(message) {
    threadgroup float prob[8];
    const uint32_t t = bg.x;
    const uint32_t h = bg.y;
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    device const float* query = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * 512u + uint64_t(h) * 64u;
    device const float* w = reinterpret_cast<device const float*>(a.w) + uint64_t(wave) * 512u + uint64_t(h) * 64u;
    device const float* z = reinterpret_cast<device const float*>(a.z);
    device const float* p = reinterpret_cast<device const float*>(a.p);
    device float* o = reinterpret_cast<device float*>(a.o);
    const float score = d7_dot_f32(query, w, 64u, lane) * 0.125f;
    constexpr float slopes[8] = { 0.0f, 0.0f, 0.25f, 0.5f, 1.0f, 1.5f, 2.5f, 4.0f };
    if (lane == 0u) prob[wave] = score - slopes[h] * float(static_cast<int>(t) - static_cast<int>(wave));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 64u) return;
    float maximum = prob[0];
    for (uint32_t i = 1u; i <= t; ++i) maximum = fmax(maximum, prob[i]);
    float y = 0.0f;
    float s = 0.0f;
    for (uint32_t i = 0u; i <= t; ++i) {
        const float pv = exp(prob[i] - maximum);
        y += z[uint64_t(i) * 512u + uint64_t(h) * 64u + tid] * pv;
        s += pv;
    }
    const uint32_t j = t * 512u + h * 64u + tid;
    o[j] = y / s + ((a.flag != 0u) ? (d7_sigmoid_f32(p[h * 64u + tid]) * o[j]) : 0.0f);
}

D7_OP(lift) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t t = bg.x + 1u;
    const uint32_t tid = tg.x;
    device const float* p = reinterpret_cast<device const float*>(a.w) + uint64_t(t) * 24u;
    device const float* ax = reinterpret_cast<device const float*>(a.x);
    device const float* az = reinterpret_cast<device const float*>(a.z);
    device const float* ap = reinterpret_cast<device const float*>(a.p);
    device float* o = reinterpret_cast<device float*>(a.o);
    const float scale = sqrt(fmax(d7_square(ax + uint64_t(t) * kD7D, kD7D, tid, tmp), 1.0e-6f)) * ap[a.flag];
    const float d = fmax(p[0] + p[1] + p[2] + p[3], 1.0e-6f);
    for (uint32_t j = tid; j < uint32_t(kD7D); j += kD7T) {
        const float x = ax[uint64_t(t) * kD7D + j];
        const float delta = ((x + scale * az[uint64_t(t) * kD7D + j]) - x) / d;
        for (int i = 0; i < 4; ++i) o[(t * 4u + i) * uint32_t(kD7D) + j] += delta;
    }
}

D7_OP(expert_in) {
    const uint32_t i = bg.x * kD7T + tg.x;
    if (a.n != 0u && i >= a.n) return;
    reinterpret_cast<device float*>(a.o)[i] = reinterpret_cast<device const float*>(a.x)[i];
}

D7_OP(expert_out) {
    const uint32_t i = bg.x * kD7T + tg.x;
    device const uint32_t* pids = reinterpret_cast<device const uint32_t*>(a.p);
    if (pids[i / uint32_t(kD7D)] - (a.flag & 255u) < (a.flag >> 8)) {
        reinterpret_cast<device float*>(a.o)[i] = reinterpret_cast<device const float*>(a.x)[i];
    }
}

D7_OP(att_reduce) {
    const uint32_t i = bg.x * kD7T + tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    float y = x[i];
    #pragma unroll
    for (int r = 1; r < 4; ++r) y += x[uint64_t(r) * uint32_t(kD7B * kD7D) + i];
    reinterpret_cast<device float*>(a.o)[i] = y;
}

D7_OP(target_norm) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t t = bg.x;
    const uint32_t tid = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * (4 * kD7D);
    device const float* g = reinterpret_cast<device const float*>(a.z) + uint64_t(t) * 24u;
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device float* o = reinterpret_cast<device float*>(a.o);
    constexpr uint32_t kItems = kD7D / kD7T;
    float v[kItems];
    float h = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < kItems; ++i) {
        const uint32_t j = tid + kD7T * i;
        float y = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) y += x[k * uint32_t(kD7D) + j] * ((a.flag == 4u) ? g[k] : 0.25f);
        v[i] = y;
        h = fma(y, y, h);
    }
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<kD7T>(h, tid, tmp) / float(kD7D) + 1.0e-20f);
    #pragma unroll
    for (uint32_t i = 0u; i < kItems; ++i) {
        const uint32_t j = tid + kD7T * i;
        o[uint64_t(t) * a.k + j] = v[i] * inv * w[j];
    }
}

D7_OP(target_gate) {
    const uint32_t i = bg.x * kD7T + tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x);
    device const float* w = reinterpret_cast<device const float*>(a.w);
    device const float* z = reinterpret_cast<device const float*>(a.z);
    reinterpret_cast<device float*>(a.o)[i] = d7_silu_f32(x[i]) * d7_sigmoid_f32(w[i] + z[i & 1023u]);
}

D7_OP(target_sum) {
    const uint32_t i = bg.x * kD7T + tg.x;
    reinterpret_cast<device float*>(a.o)[i] =
        reinterpret_cast<device const float*>(a.x)[i] + reinterpret_cast<device const float*>(a.w)[i];
}

D7_OP(hybrid) {
    threadgroup float tmp[kD7T / 32];
    const uint32_t t = bg.x;
    const uint32_t tid = tg.x;
    device const float* x = reinterpret_cast<device const float*>(a.x) + uint64_t(t) * 512u;
    device const float* f = reinterpret_cast<device const float*>(a.z) + uint64_t(t) * 64u;
    device const half* w = reinterpret_cast<device const half*>(a.p) + uint64_t(t) * 512u;
    device const float* aw = reinterpret_cast<device const float*>(a.w);
    device const float* aq = reinterpret_cast<device const float*>(a.q);
    device float* o = reinterpret_cast<device float*>(a.o);
    const float inv = rsqrt(d7_square(x, 512u, tid, tmp) + 1.0e-20f);
    const uint32_t j = tid * 2u;
    float u = x[j] * inv * aw[j] * aq[j];
    float v = x[j + 1u] * inv * aw[j + 1u] * aq[j + 1u];
    if (j >= 448u) {
        const float c = f[j - 448u];
        const float s = f[j - 447u];
        const float tmp_v = u * c - v * s;
        v = v * c + u * s;
        u = tmp_v;
    }
    o[uint64_t(t) * 512u + j] = u + static_cast<float>(w[j]);
    o[uint64_t(t) * 512u + j + 1u] = v + static_cast<float>(w[j + 1u]);
}

D7_OP(union) {
    threadgroup atomic_uint table[2048];
    threadgroup atomic_uint first[2048];
    threadgroup uint32_t scan[kD7T];
    const uint32_t t = tg.x;
    uint32_t id[4];
    uint32_t slot[4];
    for (uint32_t i = t; i < 2048u; i += kD7T) {
        atomic_store_explicit(&table[i], ~0u, memory_order_relaxed);
        atomic_store_explicit(&first[i], ~0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint32_t* ax = reinterpret_cast<device const uint32_t*>(a.x);
    device const uint32_t* aw = reinterpret_cast<device const uint32_t*>(a.w);
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t i = t * 4u + j;
        const uint32_t v = (i < 512u) ? ax[i] : aw[i - 512u];
        id[j] = v;
        uint32_t h = (v * 2654435761u) >> 21;
        if (v < a.n) {
            for (;;) {
                uint32_t expected = ~0u;
                if (atomic_compare_exchange_weak_explicit(
                        &table[h], &expected, v, memory_order_relaxed, memory_order_relaxed)) {
                    break;
                }
                if (expected == v) break;
                h = (h + 1u) & 2047u;
            }
            atomic_fetch_min_explicit(&first[h], i, memory_order_relaxed);
        }
        slot[j] = h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t n = 0u;
    bool keep[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        keep[j] = (id[j] < a.n) && (atomic_load_explicit(&first[slot[j]], memory_order_relaxed) == t * 4u + j);
        n += keep[j] ? 1u : 0u;
    }
    scan[t] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint32_t step = 1u; step < uint32_t(kD7T); step <<= 1) {
        const uint32_t y = scan[t] + ((t >= step) ? scan[t - step] : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[t] = y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device uint32_t* out = reinterpret_cast<device uint32_t*>(a.o);
    if (t == 0u) out[0] = (scan[kD7T - 1] < 768u) ? scan[kD7T - 1] : 768u;
    uint32_t pos = scan[t] - n;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        if (keep[j] && pos < 768u) out[++pos] = id[j];
    }
}

D7_OP(global_kv) {
    const uint32_t i = bg.x * kD7T + tg.x;
    const uint32_t r = i >> 9;
    device const uint32_t* indices = reinterpret_cast<device const uint32_t*>(a.x);
    device const half* w = reinterpret_cast<device const half*>(a.w);
    reinterpret_cast<device float*>(a.o)[i] =
        (r < indices[0]) ? static_cast<float>(w[uint64_t(indices[1u + r]) * 512u + (i & 511u)]) : 0.0f;
}
