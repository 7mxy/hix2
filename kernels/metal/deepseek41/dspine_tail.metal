// Metal 4 / Metal 3.2 SIMD32 mirror of kernels/hip/deepseek41/dspine_tail.hip.
// DSpine2 b8 greedy correction tail. Slot zero is protected.
#include <metal_stdlib>
using namespace metal;

#include "../common/hix2_metal_common.h"
#include "../common/hix2_metal_reduce.h"

struct D7TailArgs {
    uint64_t base;
    uint64_t hn;
    uint64_t en;
    uint64_t scale;
    uint64_t embed;
    uint64_t head;
    uint64_t gate;
    uint64_t up;
    uint64_t down;
    uint64_t shortlist;
    uint64_t ids;
    uint64_t norm;
    uint64_t gu;
    uint64_t act;
    uint64_t corr;
    uint64_t scores;
    uint64_t proj;
    uint32_t step;
};

namespace {

constant constexpr int kD7D = 5120;
constant constexpr int kD7K = 1024;
constant constexpr int kD7T = 256;

static inline float d7_silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

template <typename Scalar>
static inline void d7_normalize(
    device const Scalar* x,
    device const float* w,
    device float* out,
    uint32_t t,
    threadgroup float* buf) {
    float sum = 0.0f;
    for (int i = static_cast<int>(t); i < kD7D; i += kD7T) {
        const float v = static_cast<float>(x[i]);
        sum = fma(v, v, sum);
    }
    const float inv = rsqrt(hix2_metal::kir_metal_block_sum_f32<kD7T>(sum, t, buf) / float(kD7D) + 1.0e-20f);
    for (int i = static_cast<int>(t); i < kD7D; i += kD7T) {
        out[i] = static_cast<float>(x[i]) * inv * w[i];
    }
}

static inline float d7_dot_h(device const half* w, device const float* x, uint32_t lane) {
    float sum = 0.0f;
    for (int i = static_cast<int>(lane); i < kD7D; i += 32) {
        sum = fma(static_cast<float>(w[i]), x[i], sum);
    }
    return hix2_metal::kir_metal_wave_sum_f32(sum);
}

template <int BlockThreads>
static inline void d7_tail_block_argmax(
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

} // namespace

kernel void d7_hnorm(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    threadgroup float buf[kD7T / 32];
    const int j = static_cast<int>(bg.x);
    device const float* base = reinterpret_cast<device const float*>(a.base);
    device const float* hn = reinterpret_cast<device const float*>(a.hn);
    device float* norm = reinterpret_cast<device float*>(a.norm);
    d7_normalize(base + (j + 1) * kD7D, hn, norm + j * kD7D, tg.x, buf);
}

kernel void d7_hoist(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const int r = static_cast<int>((bg.x * kD7T + tid) >> 5);
    device const half* gate = reinterpret_cast<device const half*>(a.gate);
    device const half* up = reinterpret_cast<device const half*>(a.up);
    device const float* norm = reinterpret_cast<device const float*>(a.norm);
    device float* gu = reinterpret_cast<device float*>(a.gu);
    device const half* w = ((r < kD7D) ? gate : up) + uint64_t(r % kD7D) * (2 * kD7D);

    float v[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = static_cast<int>(lane); i < kD7D; i += 32) {
        const float wi = static_cast<float>(w[i]);
        #pragma unroll
        for (int j = 0; j < 6; ++j) {
            v[j] = fma(wi, norm[j * kD7D + i], v[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const float sum = hix2_metal::kir_metal_wave_sum_f32(v[j]);
        if (lane == 0u) gu[2 * j * kD7D + r] = sum;
    }
}

kernel void d7_enorm(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    threadgroup float buf[kD7T / 32];
    device const uint32_t* shortlist = reinterpret_cast<device const uint32_t*>(a.shortlist);
    device uint32_t* ids = reinterpret_cast<device uint32_t*>(a.ids);
    device const half* embed = reinterpret_cast<device const half*>(a.embed);
    device const float* en = reinterpret_cast<device const float*>(a.en);
    device float* norm = reinterpret_cast<device float*>(a.norm);
    const uint32_t previous = (a.step == 1u) ? shortlist[0] : ids[a.step - 1u];
    if (a.step == 1u && tg.x == 0u) ids[0] = previous;
    d7_normalize(embed + uint64_t(previous) * kD7D, en, norm, tg.x, buf);
}

kernel void d7_gate(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const int r = static_cast<int>((bg.x * kD7T + tid) >> 5);
    const uint64_t off = uint64_t(a.step - 1u) * (2 * kD7D) + uint64_t(r);
    device const float* gu = reinterpret_cast<device const float*>(a.gu);
    device const half* gate = reinterpret_cast<device const half*>(a.gate);
    device const half* up = reinterpret_cast<device const half*>(a.up);
    device const float* norm = reinterpret_cast<device const float*>(a.norm);
    device float* act = reinterpret_cast<device float*>(a.act);
    const float g = gu[off] + d7_dot_h(gate + uint64_t(r) * (2 * kD7D) + kD7D, norm, lane);
    const float u = gu[off + kD7D] + d7_dot_h(up + uint64_t(r) * (2 * kD7D) + kD7D, norm, lane);
    if (lane == 0u) act[r] = d7_silu_f32(g) * u;
}

kernel void d7_lookup(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const uint32_t i = bg.x * kD7T + tg.x;
    const uint64_t off = uint64_t(a.step - 1u) * (2 * kD7D) + uint64_t(i);
    device const uint32_t* shortlist = reinterpret_cast<device const uint32_t*>(a.shortlist);
    device uint32_t* ids = reinterpret_cast<device uint32_t*>(a.ids);
    device const float* proj = reinterpret_cast<device const float*>(a.proj);
    device const float* gu = reinterpret_cast<device const float*>(a.gu);
    device float* act = reinterpret_cast<device float*>(a.act);
    const uint32_t previous = (a.step == 1u) ? shortlist[0] : ids[a.step - 1u];
    if (a.step == 1u && i == 0u) ids[0] = previous;
    device const float* row = proj + uint64_t(previous) * (2 * kD7D);
    const float g = gu[off] + row[i];
    const float u = gu[off + kD7D] + row[kD7D + i];
    act[i] = d7_silu_f32(g) * u;
}

kernel void d7_down(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const int r = static_cast<int>((bg.x * kD7T + tid) >> 5);
    device const half* down = reinterpret_cast<device const half*>(a.down);
    device const float* act = reinterpret_cast<device const float*>(a.act);
    device const float* base = reinterpret_cast<device const float*>(a.base);
    device const float* scale = reinterpret_cast<device const float*>(a.scale);
    device float* corr = reinterpret_cast<device float*>(a.corr);
    const float y = d7_dot_h(down + uint64_t(r) * kD7D, act, lane);
    if (lane == 0u) corr[r] = base[uint64_t(a.step) * kD7D + r] + (*scale) * y;
}

kernel void d7_rescale(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    threadgroup float buf[kD7T / 32];
    const uint32_t t = tg.x;
    device const float* base = reinterpret_cast<device const float*>(a.base);
    device float* corr = reinterpret_cast<device float*>(a.corr);
    float b = 0.0f;
    float c = 0.0f;
    for (int i = static_cast<int>(t); i < kD7D; i += kD7T) {
        const float x = base[uint64_t(a.step) * kD7D + i];
        const float y = corr[i];
        b = fma(x, x, b);
        c = fma(y, y, c);
    }
    const float rb = sqrt(fmax(hix2_metal::kir_metal_block_sum_f32<kD7T>(b, t, buf) / float(kD7D), 1.0e-8f));
    const float rc = sqrt(fmax(hix2_metal::kir_metal_block_sum_f32<kD7T>(c, t, buf) / float(kD7D), 1.0e-8f));
    const float s = rb / rc;
    for (int i = static_cast<int>(t); i < kD7D; i += kD7T) {
        corr[i] *= s;
    }
}

kernel void d7_score(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    const uint32_t tid = tg.x;
    const uint32_t lane = tid & 31u;
    const int r = static_cast<int>((bg.x * kD7T + tid) >> 5);
    device const uint32_t* shortlist = reinterpret_cast<device const uint32_t*>(a.shortlist);
    device const half* head = reinterpret_cast<device const half*>(a.head);
    device const float* corr = reinterpret_cast<device const float*>(a.corr);
    device float* scores = reinterpret_cast<device float*>(a.scores);
    const uint32_t tok = shortlist[uint64_t(a.step) * kD7K + r];
    const float y = d7_dot_h(head + uint64_t(tok) * kD7D, corr, lane);
    if (lane == 0u) scores[r] = y;
}

kernel void d7_pick(
    constant D7TailArgs& a [[buffer(0)]],
    uint3 tg [[thread_position_in_threadgroup]]) {
    threadgroup float vals[kD7T / 32];
    threadgroup uint32_t indices[kD7T / 32];
    const uint32_t t = tg.x;
    device const float* scores = reinterpret_cast<device const float*>(a.scores);
    device const uint32_t* shortlist = reinterpret_cast<device const uint32_t*>(a.shortlist);
    device uint32_t* ids = reinterpret_cast<device uint32_t*>(a.ids);
    uint32_t best = t;
    float val = scores[best];
    for (uint32_t i = t + kD7T; i < uint32_t(kD7K); i += kD7T) {
        if (scores[i] > val) {
            best = i;
            val = scores[i];
        }
    }
    d7_tail_block_argmax<kD7T>(val, best, t, vals, indices);
    if (t == 0u) ids[a.step] = shortlist[uint64_t(a.step) * kD7K + best];
}
