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

// Same exact 16-bit integer dot-product reading pre-unpacked threadgroup short4 activations
// (eliminates redundant per-row char4->short4 unpacks when 16 row threads share xi[kt]).
static inline int32_t kir_metal_fitq2_dot16_s16_tgx(
    short4 qs0,
    short4 qs1,
    short4 qs2,
    short4 qs3,
    threadgroup const short4* x_tg4) {
    short4 s = qs0 * x_tg4[0];
    s += qs1 * x_tg4[1];
    s += qs2 * x_tg4[2];
    s += qs3 * x_tg4[3];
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

// Self-resetting modulo-`Mod` atomic last-TG 128-element FWHT unrotation.
// Each 128-row output block is written by `Mod` TGs (e.g. 4 for t2 32-row/TG, 8 for t1 16-row/TG);
// the last arrival performs the in-place FWHT + output sign flip with zero extra dispatch or barrier.
template <uint32_t Mod, typename LoadVec4Fn, typename ApplySignFn, typename StoreVec4Fn>
static inline void kir_metal_fitq2_atomic_unrot128_wave0_mod(
    device atomic_uint* ctr,
    uint32_t ctr_idx,
    uint32_t lane,
    LoadVec4Fn load4_fn,
    ApplySignFn apply_sign_fn,
    StoreVec4Fn store4_fn) {
    static_assert((Mod & (Mod - 1u)) == 0u && Mod >= 1u, "Mod must be a power of 2");
    simdgroup_barrier(mem_flags::mem_device);
    uint32_t is_last = 0u;
    if (lane == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint32_t old = atomic_fetch_add_explicit(&ctr[ctr_idx], 1u, memory_order_relaxed);
        constexpr uint32_t kMask = Mod - 1u;
        is_last = ((old & kMask) == kMask) ? 1u : 0u;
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

template <uint32_t Mod, typename LoadVec4Fn, typename ApplySignFn, typename StoreVec4Fn>
static inline void kir_metal_fitq2_atomic_unrot128_multi_wave0_mod(
    device atomic_uint* ctr,
    uint32_t ctr_idx,
    uint32_t count,
    uint32_t lane,
    LoadVec4Fn load4_fn,
    ApplySignFn apply_sign_fn,
    StoreVec4Fn store4_fn) {
    static_assert((Mod & (Mod - 1u)) == 0u && Mod >= 1u, "Mod must be a power of 2");
    simdgroup_barrier(mem_flags::mem_device);
    uint32_t is_last = 0u;
    if (lane == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint32_t old = atomic_fetch_add_explicit(&ctr[ctr_idx], 1u, memory_order_relaxed);
        constexpr uint32_t kMask = Mod - 1u;
        is_last = ((old & kMask) == kMask) ? 1u : 0u;
        if (is_last) atomic_store_explicit(&ctr[ctr_idx], 0u, memory_order_relaxed);
    }
    if (simd_broadcast(is_last, 0) != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint32_t m = 0u; m < count; ++m) {
            float v[4];
            load4_fn(m, v);
            hix2_metal::kir_metal_fwht_block_simd_regs(v, lane, 128u);
            apply_sign_fn(v);
            store4_fn(m, v);
        }
    }
}

template <typename LoadVec4Fn, typename ApplySignFn, typename StoreVec4Fn>
static inline void kir_metal_fitq2_atomic_unrot128_wave0(
    device atomic_uint* ctr,
    uint32_t ctr_idx,
    uint32_t lane,
    LoadVec4Fn load4_fn,
    ApplySignFn apply_sign_fn,
    StoreVec4Fn store4_fn) {
    kir_metal_fitq2_atomic_unrot128_wave0_mod<4u>(
        ctr, ctr_idx, lane, load4_fn, apply_sign_fn, store4_fn);
}

// Deterministic self-resetting modulo-`sk` last-TG split-K reduction for small-M NAX GEMV.
// Each threadgroup stores its fixed `sp` slice into `partial[(sp * m + lm) * r_total + n0 + ln]`
// via `device atomic_uint*` (`memory_order_relaxed`) so `AGXMetalG17X` never reads stale L1 cache
// lines on the last-arriving TG. The last arriving TG (old + 1 == sk) sums `sp = 0..sk-1` in fixed
// order, multiplies by `eff_scale[col]`, stores to `out_va`, and optionally triggers modulo-4
// `unrot128` via `wave 0`.
template <uint32_t Threads = 64u, typename StoreElemFn, typename UnrotWave0Fn>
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
    // Wait for all threads writing `partial_u` before tid 0 signals arrival.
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
    for (uint32_t i = tid; i < total_elems; i += Threads) {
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

// High-occupancy M=1 16-row/TG dense GEMV (`t1_sk8`: WAVES=4 / 128t, `t1_sk16`: WAVES=8 / 256t).
// Doubles TG count vs t2_sk8 for 64-core M5U occupancy, with coherent atomic_uint* FP16 handoff
// and modulo-8 self-resetting FWHT unrot128 when `FusedUnrot128` is enabled.
template <
    uint32_t WAVES,
    bool UseS16,
    bool FusedUnrot128,
    typename DecodeFn,
    typename UnpackF4Fn,
    typename BlkContribI32Fn,
    typename BlkContribF4Fn,
    typename LoadVec4Fn,
    typename ApplyOutSignFn,
    typename StoreElemFn,
    typename StoreVec4Fn>
static inline void kir_metal_fitq2_gemv_a8_t1(
    uint64_t out_va,
    uint64_t ctr_va,
    uint32_t out_stride,
    uint32_t out_f32,
    uint32_t r_total,
    uint32_t k_cols,
    uint32_t tile_r,
    uint32_t pid,
    uint32_t tid,
    device const uint4* xi_v4,
    device const float* xsc_row,
    device const int32_t* xsum_row,
    device const float* eff_scale,
    threadgroup float* tg_red,
    DecodeFn decode_fn,
    UnpackF4Fn unpack_f4_fn,
    BlkContribI32Fn blk_contrib_i32_fn,
    BlkContribF4Fn blk_contrib_f4_fn,
    LoadVec4Fn load_vec4_fn,
    ApplyOutSignFn apply_out_sign_fn,
    StoreElemFn store_elem_fn,
    StoreVec4Fn store_vec4_fn) {
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane & 15u;
    const uint32_t kh = lane >> 4;
    const uint32_t half_base = lane & 16u;
    const uint32_t skp = wave * 2u + kh;
    constexpr uint32_t SK = WAVES * 2u;
    const uint32_t col = tile_r * 16u + r;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;

    float acc_f32 = 0.0f;
    for (uint32_t kb = skp; kb < k_blk; kb += SK) {
        const uint32_t kt_begin = kb * 8u;
        const uint32_t kt_end = ((kt_begin + 8u) < k_tiles) ? (kt_begin + 8u) : k_tiles;
        if constexpr (UseS16) {
            int32_t blk_i = 0;
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                decode_fn(kt, r, half_base, q);
                short4 qs0, qs1, qs2, qs3;
                kir_metal_fitq2_unpack_q_s16(q, qs0, qs1, qs2, qs3);
                blk_i += kir_metal_fitq2_dot16_s16_u4(qs0, qs1, qs2, qs3, xi_v4[kt]);
            }
            acc_f32 += blk_contrib_i32_fn(blk_i, xsc_row[kb], xsum_row[kb]);
        } else {
            float4 blk_acc = float4(0.0f);
            for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
                uint32_t q[4];
                decode_fn(kt, r, half_base, q);
                float4 qf0, qf1, qf2, qf3;
                unpack_f4_fn(q, qf0, qf1, qf2, qf3);
                blk_acc = kir_metal_fitq2_fma16_u4(qf0, qf1, qf2, qf3, xi_v4[kt], blk_acc);
            }
            acc_f32 += blk_contrib_f4_fn(blk_acc, xsc_row[kb], xsum_row[kb]);
        }
    }

    acc_f32 += simd_shuffle_xor(acc_f32, static_cast<ushort>(16u));
    if (wave > 0u && kh == 0u) tg_red[(wave - 1u) * 16u + r] = acc_f32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave == 0u) {
        if (kh == 0u) {
            float tot = acc_f32;
            #pragma unroll
            for (uint32_t s = 0u; s < WAVES - 1u; ++s) tot += tg_red[s * 16u + r];
            const float out_v = (col < out_stride) ? (tot * eff_scale[col]) : 0.0f;
            if constexpr (FusedUnrot128) {
                // On AGXMetalG17X, non-atomic 32B/TG half stores sharing a 64B cacheline with sibling t1 TGs
                // are not coherent across atomic_thread_fence(seq_cst); route FP16 through atomic_uint*.
                const float out_nbr = simd_shuffle_xor(out_v, static_cast<ushort>(1u));
                if (!out_f32) {
                    if ((lane & 1u) == 0u && col + 1u < out_stride) {
                        const uint32_t packed = as_type<uint32_t>(half2(half(out_v), half(out_nbr)));
                        const uint64_t idx_u32 = (uint64_t(pid) * out_stride + col) >> 1;
                        atomic_store_explicit(reinterpret_cast<device atomic_uint*>(out_va) + idx_u32, packed, memory_order_relaxed);
                    }
                } else if (col < out_stride) {
                    store_elem_fn(uint64_t(pid) * out_stride + col, out_v);
                }
            } else if (col < out_stride) {
                store_elem_fn(uint64_t(pid) * out_stride + col, out_v);
            }
        }
        if constexpr (FusedUnrot128) {
            const uint32_t n_b128 = r_total >> 7;
            const uint32_t b128 = tile_r >> 3;
            const uint32_t col_u = b128 * 128u + lane * 4u;
            const uint64_t off_u = uint64_t(pid) * out_stride + col_u;
            kir_metal_fitq2_atomic_unrot128_wave0_mod<8u>(
                reinterpret_cast<device atomic_uint*>(ctr_va),
                pid * n_b128 + b128,
                lane,
                [&](thread float (&v)[4]) {
                    if (!out_f32) {
                        device atomic_uint* o_u32 = reinterpret_cast<device atomic_uint*>(out_va) + (off_u >> 1);
                        const half2 h0 = as_type<half2>(atomic_load_explicit(o_u32 + 0u, memory_order_relaxed));
                        const half2 h1 = as_type<half2>(atomic_load_explicit(o_u32 + 1u, memory_order_relaxed));
                        v[0] = float(h0.x); v[1] = float(h0.y); v[2] = float(h1.x); v[3] = float(h1.y);
                    } else {
                        load_vec4_fn(off_u, v);
                    }
                },
                [&](thread float (&v)[4]) { apply_out_sign_fn(col_u, v); },
                [&](thread const float (&v)[4]) { store_vec4_fn(off_u, v); });
        }
    }
}

/// Extract a 32-bit bit window across `(hi << 32) | lo` via a single 64-bit shift
/// (replaces cross-lane `simd_shuffle` + `alignbit` on Apple Silicon; 1.47-1.54x on M5U).
static inline uint32_t kir_metal_fitq2_extract_pair64(uint32_t hi, uint32_t lo, uint32_t rshift) {
    return static_cast<uint32_t>(((uint64_t(hi) << 32) | lo) >> rshift);
}

/// Direct L1 broadcast read of two packed tile words + 64-bit window extract.
static inline uint32_t kir_metal_fitq2_extract_tile_l1(
    device const uint32_t* tile_ptr,
    uint32_t idx_hi,
    uint32_t idx_lo,
    uint32_t rshift) {
    return kir_metal_fitq2_extract_pair64(tile_ptr[idx_hi], tile_ptr[idx_lo], rshift);
}

} // namespace hix2_metal
