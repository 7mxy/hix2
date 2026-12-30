// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Reusable exact float4 FMA dot-product & split-K TG reduction
// primitives for FITQ 2.0 Wave32 GEMV / multi-row / grouped kernels on Apple Silicon.
// Zero native sdot4 required; mathematically bit-exact to int32 accumulation because
// |prod| <= 255*127 = 32385, 32 terms/lane <= 1.04M << 2^24, total <= 4.15M << 2^24.
#pragma once

#include <metal_stdlib>
using namespace metal;

namespace hix2_metal {

template <bool NeedsXor80>
static inline void kir_metal_fitq2_unpack_q_f4(
    thread const uint32_t (&q)[4],
    thread float4& qf0,
    thread float4& qf1,
    thread float4& qf2,
    thread float4& qf3) {
    if constexpr (NeedsXor80) {
        qf0 = float4(as_type<char4>(q[0]));
        qf1 = float4(as_type<char4>(q[1]));
        qf2 = float4(as_type<char4>(q[2]));
        qf3 = float4(as_type<char4>(q[3]));
    } else {
        qf0 = float4(as_type<uchar4>(q[0]));
        qf1 = float4(as_type<uchar4>(q[1]));
        qf2 = float4(as_type<uchar4>(q[2]));
        qf3 = float4(as_type<uchar4>(q[3]));
    }
}

static inline float4 kir_metal_fitq2_fma16_u4(
    float4 qf0,
    float4 qf1,
    float4 qf2,
    float4 qf3,
    uint4 xv,
    float4 acc) {
    acc = fma(qf0, float4(as_type<char4>(xv.x)), acc);
    acc = fma(qf1, float4(as_type<char4>(xv.y)), acc);
    acc = fma(qf2, float4(as_type<char4>(xv.z)), acc);
    acc = fma(qf3, float4(as_type<char4>(xv.w)), acc);
    return acc;
}

static inline float kir_metal_fitq2_blk_contrib_f4(
    float4 blk_acc,
    float shift_c,
    float unit,
    float x_sc,
    int32_t x_sum) {
    const float dot_f = (blk_acc.x + blk_acc.y) + (blk_acc.z + blk_acc.w);
    return (dot_f + shift_c * float(x_sum)) * (unit * x_sc);
}

// Exact 16-bit integer dot-product path for unsigned low-bit codecs (!NeedsXor80, q in [0, 42]).
// Even at x == -128, 4 * 42 * 128 = 21,504 << 32,767, so one kt (4 words) can never overflow short4.
// Avoids 32x byte->f32 conversions and beats float4 FMA by +12%..+19% on AGXMetalG17X.
static inline void kir_metal_fitq2_unpack_q_s16(
    thread const uint32_t (&q)[4],
    thread short4& qs0,
    thread short4& qs1,
    thread short4& qs2,
    thread short4& qs3) {
    qs0 = short4(as_type<uchar4>(q[0]));
    qs1 = short4(as_type<uchar4>(q[1]));
    qs2 = short4(as_type<uchar4>(q[2]));
    qs3 = short4(as_type<uchar4>(q[3]));
}

static inline int32_t kir_metal_fitq2_dot16_s16_u4(
    short4 qs0,
    short4 qs1,
    short4 qs2,
    short4 qs3,
    uint4 xv) {
    short4 s = qs0 * short4(as_type<char4>(xv.x));
    s += qs1 * short4(as_type<char4>(xv.y));
    s += qs2 * short4(as_type<char4>(xv.z));
    s += qs3 * short4(as_type<char4>(xv.w));
    return (int32_t(s.x) + int32_t(s.y)) + (int32_t(s.z) + int32_t(s.w));
}

static inline float kir_metal_fitq2_blk_contrib_i32(
    int32_t dot_i,
    float shift_c,
    float unit,
    float x_sc,
    int32_t x_sum) {
    return (float(dot_i) + shift_c * float(x_sum)) * (unit * x_sc);
}

template <uint32_t CtaSk, uint32_t WhCount>
static inline void kir_metal_fitq2_splitk_store_tg(
    threadgroup float* tg_red,
    uint32_t m,
    uint32_t sk_part,
    uint32_t whalf,
    uint32_t lane,
    float acc_f32) {
    tg_red[((m * (CtaSk - 1u) + (sk_part - 1u)) * WhCount + whalf) * 32u + lane] = acc_f32;
}

template <uint32_t CtaSk, uint32_t WhCount>
static inline float kir_metal_fitq2_splitk_sum_tg(
    threadgroup const float* tg_red,
    uint32_t m,
    uint32_t whalf,
    uint32_t lane,
    float acc_f32) {
    float tot = acc_f32;
    #pragma unroll
    for (uint32_t s = 0u; s < CtaSk - 1u; ++s) {
        tot += tg_red[((m * (CtaSk - 1u) + s) * WhCount + whalf) * 32u + lane];
    }
    return tot;
}

// Self-resetting modulo-4 atomic last-TG 128-element FWHT unrotation.
// Each 128-row output block is written by exactly 4 t2_sk8 TGs (32 rows/TG); the 4th
// arrival performs the in-place FWHT + output sign flip with zero extra dispatch or barrier.
template <typename LoadVec4Fn, typename ApplySignFn, typename StoreVec4Fn>
static inline void kir_metal_fitq2_atomic_unrot128_wave0(
    device atomic_uint* ctr,
    uint32_t ctr_idx,
    uint32_t lane,
    LoadVec4Fn load4_fn,
    ApplySignFn apply_sign_fn,
    StoreVec4Fn store4_fn) {
    simdgroup_barrier(mem_flags::mem_device);
    uint32_t is_last = 0u;
    if (lane == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint32_t old = atomic_fetch_add_explicit(&ctr[ctr_idx], 1u, memory_order_relaxed);
        is_last = ((old & 3u) == 3u) ? 1u : 0u;
        if (is_last) atomic_store_explicit(&ctr[ctr_idx], 0u, memory_order_relaxed);
    }
    if (simd_broadcast(is_last, 0) != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        float v[4];
        load4_fn(v);
        hix2_metal::kir_metal_fwht_block_simd_regs(v, lane, 128u);
        apply_sign_fn(v);
        store4_fn(v);
    }
}

// Deterministic self-resetting modulo-`sk` last-TG split-K reduction for small-M NAX GEMV.
// Each threadgroup stores its fixed `sp` slice into `partial[(sp * m + lm) * r_total + n0 + ln]`
// via `device atomic_uint*` (`memory_order_relaxed`) so `AGXMetalG17X` never reads stale L1 cache
// lines on the last-arriving TG. The last arriving TG (old + 1 == sk) sums `sp = 0..sk-1` in fixed
// order, multiplies by `eff_scale[col]`, stores to `out_va`, and optionally triggers modulo-4
// `unrot128` via `wave 0`.
template <typename StoreElemFn, typename UnrotWave0Fn>
static inline void kir_metal_fitq2_nax8_gsk_reduce_unrot(
    device atomic_uint* partial_u,
    device atomic_uint* ctr,
    device const float* eff_scale,
    uint32_t b32,
    uint32_t n0,
    uint32_t m_tokens,
    uint32_t r_total,
    uint32_t sk,
    uint32_t tid,
    threadgroup uint32_t& s_last,
    bool do_unrot128,
    StoreElemFn store_elem_fn,
    UnrotWave0Fn unrot_wave0_fn) {
    // Wait for BOTH simdgroups (tid 0..63) to finish writing `partial_u` before tid 0 signals arrival.
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) {
        const uint32_t old = atomic_fetch_add_explicit(&ctr[b32], 1u, memory_order_relaxed);
        const bool last = (old + 1u == sk);
        if (last) atomic_store_explicit(&ctr[b32], 0u, memory_order_relaxed);
        s_last = last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint32_t total_elems = m_tokens * 32u;
    const uint64_t plane_stride = uint64_t(m_tokens) * uint64_t(r_total);
    for (uint32_t i = tid; i < total_elems; i += 64u) {
        const uint32_t lm = i >> 5;
        const uint32_t ln = i & 31u;
        const uint32_t col = n0 + ln;
        if (col < r_total) {
            float sum = 0.0f;
            const uint64_t base_off = uint64_t(lm) * uint64_t(r_total) + col;
            for (uint32_t s = 0u; s < sk; ++s) {
                const uint32_t bits = atomic_load_explicit(&partial_u[uint64_t(s) * plane_stride + base_off], memory_order_relaxed);
                sum += as_type<float>(bits);
            }
            store_elem_fn(lm, col, sum * eff_scale[col]);
        }
    }
    if (do_unrot128) {
        // Ensure BOTH simdgroups' out_va writes are visible to device scope before wave 0 signals unrot128.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid < 32u) {
            unrot_wave0_fn(tid);
        }
    }
}

} // namespace hix2_metal
