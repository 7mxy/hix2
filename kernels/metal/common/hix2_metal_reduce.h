#pragma once
// HIX2-KIR-METAL: Wave32 / SIMD32 Reduction Mirror.
//
// Design baseline: HIX2-KIR Roadmap 10K Phase 1 (zero-conflict shared Metal header).
// Mirrors kernels/hip/common/hix2_kir_reduce.h for Apple Silicon SIMDgroups (32 lanes).

#include <metal_stdlib>

namespace hix2_metal {

constant constexpr int kReduceSimdWidth = 32;

// ---------------------------------------------------------------------------
// SIMD32 Shuffles & Butterfly Reductions
// ---------------------------------------------------------------------------
template <ushort Mask>
static inline float kir_metal_shfl_xor_f32(float v) {
    static_assert(Mask >= 1 && Mask < kReduceSimdWidth && ((Mask & (Mask - 1)) == 0), "Mask must be pow2 < 32");
    return metal::simd_shuffle_xor(v, Mask);
}

template <ushort Mask>
static inline uint32_t kir_metal_shfl_xor_u32(uint32_t v) {
    static_assert(Mask >= 1 && Mask < kReduceSimdWidth && ((Mask & (Mask - 1)) == 0), "Mask must be pow2 < 32");
    return metal::simd_shuffle_xor(v, Mask);
}

template <ushort Mask>
static inline int32_t kir_metal_shfl_xor_i32(int32_t v) {
    static_assert(Mask >= 1 && Mask < kReduceSimdWidth && ((Mask & (Mask - 1)) == 0), "Mask must be pow2 < 32");
    return metal::simd_shuffle_xor(v, Mask);
}

static inline float kir_metal_wave_sum_f32(float v) {
    return metal::simd_sum(v);
}

static inline int32_t kir_metal_wave_sum_i32(int32_t v) {
    return metal::simd_sum(v);
}

static inline void kir_metal_wave_sum2_f32(thread float& a, thread float& b) {
    a = metal::simd_sum(a);
    b = metal::simd_sum(b);
}

static inline void kir_metal_wave_sum4_f32(
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3) {
    a0 = metal::simd_sum(a0);
    a1 = metal::simd_sum(a1);
    a2 = metal::simd_sum(a2);
    a3 = metal::simd_sum(a3);
}

static inline float kir_metal_wave_max_f32(float v) {
    return metal::simd_max(v);
}

static inline void kir_metal_wave_argmax_32(thread float& best_val, thread uint32_t& best_idx) {
    for (ushort m = 16u; m >= 1u; m >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_val, m);
        const uint32_t oi = metal::simd_shuffle_xor(best_idx, m);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Block Reductions (32/64/128/256/288/512/1024 threads)
//   s_red must hold at least BlockThreads / 32 floats.
// ---------------------------------------------------------------------------
template <int BlockThreads>
static inline float kir_metal_block_sum_f32(float v, uint32_t tid, threadgroup float* s_red) {
    static_assert(
        BlockThreads >= kReduceSimdWidth && BlockThreads <= 1024 && (BlockThreads % kReduceSimdWidth == 0),
        "BlockThreads must be a multiple of 32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kReduceSimdWidth;
    v = kir_metal_wave_sum_f32(v);
    if (kNumWaves == 1) {
        (void)tid;
        (void)s_red;
        return v;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) s_red[wave] = v;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (int w = 0; w < kNumWaves; ++w) sum += s_red[w];
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return sum;
}

template <int BlockThreads>
static inline float kir_metal_block_max_f32(float v, uint32_t tid, threadgroup float* s_red) {
    static_assert(
        BlockThreads >= kReduceSimdWidth && BlockThreads <= 1024 && (BlockThreads % kReduceSimdWidth == 0),
        "BlockThreads must be a multiple of 32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kReduceSimdWidth;
    v = kir_metal_wave_max_f32(v);
    if (kNumWaves == 1) {
        (void)tid;
        (void)s_red;
        return v;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) s_red[wave] = v;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float best = s_red[0];
    for (int w = 1; w < kNumWaves; ++w) best = metal::fmax(best, s_red[w]);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    return best;
}

template <int BlockThreads>
static inline void kir_metal_block_argmax(
    thread float& best_val,
    thread uint32_t& best_idx,
    uint32_t tid,
    threadgroup float* s_val,
    threadgroup uint32_t* s_idx) {
    static_assert(
        BlockThreads >= kReduceSimdWidth && BlockThreads <= 1024 && (BlockThreads % kReduceSimdWidth == 0),
        "BlockThreads must be a multiple of 32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kReduceSimdWidth;
    kir_metal_wave_argmax_32(best_val, best_idx);
    if (kNumWaves == 1) {
        (void)tid;
        (void)s_val;
        (void)s_idx;
        return;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float gb = s_val[0];
    uint32_t gi = s_idx[0];
    for (int w = 1; w < kNumWaves; ++w) {
        const float ov = s_val[w];
        const uint32_t oi = s_idx[w];
        if (ov > gb || (ov == gb && oi < gi)) {
            gb = ov;
            gi = oi;
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    best_val = gb;
    best_idx = gi;
}

template <int BlockThreads>
static inline uint32_t kir_metal_block_exc_scan_u32(
    uint32_t val,
    uint32_t tid,
    threadgroup uint32_t* s_wave_scratch,
    thread uint32_t* out_total) {
    static_assert(
        BlockThreads >= kReduceSimdWidth && BlockThreads <= 1024 && (BlockThreads % kReduceSimdWidth == 0),
        "BlockThreads must be a multiple of 32 in [32, 1024]");
    constexpr int kNumWaves = BlockThreads / kReduceSimdWidth;
    const uint32_t w_exc = metal::simd_prefix_exclusive_sum(val);
    if (kNumWaves == 1) {
        (void)tid;
        (void)s_wave_scratch;
        if (out_total != nullptr) *out_total = metal::simd_sum(val);
        return w_exc;
    }
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (lane == 31u) s_wave_scratch[wave] = w_exc + val;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint32_t base = 0u;
    uint32_t total = 0u;
    for (uint32_t w = 0u; w < uint32_t(kNumWaves); ++w) {
        const uint32_t wt = s_wave_scratch[w];
        if (w < wave) base += wt;
        total += wt;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (out_total != nullptr) *out_total = total;
    return base + w_exc;
}

} // namespace hix2_metal
