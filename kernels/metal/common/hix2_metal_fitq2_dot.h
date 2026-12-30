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

} // namespace hix2_metal
