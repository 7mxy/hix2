#pragma once
// HIX2-KIR-METAL: Fast Walsh-Hadamard Transform, Rademacher sign flips & int8 packing.
// Mirrors kernels/hip/common/hix2_fwht.h for Apple Silicon SIMDgroups (32 lanes).

#include "hix2_metal_common.h"
#include "hix2_metal_reduce.h"
#include "hix2_metal_tiles.h"

namespace hix2_metal {

constant constexpr uint32_t kKirFwhtHashMul = 2654435761u;

static inline uint32_t kir_metal_pw_sbit(uint32_t idx, uint32_t seed) {
    return ((seed ^ idx) * kKirFwhtHashMul) & 0x80000000u;
}

static inline float kir_metal_pw_sign_f32(uint32_t idx, uint32_t seed) {
    return as_type<float>(0x3F800000u | kir_metal_pw_sbit(idx, seed));
}

static inline float kir_metal_xor_sign_f32(float v, uint32_t sbit) {
    return as_type<float>(as_type<uint32_t>(v) ^ sbit);
}

static inline int32_t kir_metal_dot_i8x4(uint32_t w, uint32_t x, int32_t acc) {
    return hix2_dot_i8x4_s16(w, x, acc);
}

static inline uint32_t kir_metal_pack_i8x4(float v0, float v1, float v2, float v3, float inv) {
    const int q0 = metal::clamp(int(metal::rint(v0 * inv)), -127, 127);
    const int q1 = metal::clamp(int(metal::rint(v1 * inv)), -127, 127);
    const int q2 = metal::clamp(int(metal::rint(v2 * inv)), -127, 127);
    const int q3 = metal::clamp(int(metal::rint(v3 * inv)), -127, 127);
    return (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(int8_t(q3))) << 24);
}

template <ushort Mask>
static inline void kir_metal_fwht_bfly_step(
    uint32_t lane,
    thread float& x0,
    thread float& x1,
    thread float& x2,
    thread float& x3) {
    const bool hi = (lane & uint32_t(Mask)) != 0u;
    const float p0 = kir_metal_shfl_xor_f32<Mask>(x0);
    const float p1 = kir_metal_shfl_xor_f32<Mask>(x1);
    const float p2 = kir_metal_shfl_xor_f32<Mask>(x2);
    const float p3 = kir_metal_shfl_xor_f32<Mask>(x3);
    x0 = hi ? (p0 - x0) : (x0 + p0);
    x1 = hi ? (p1 - x1) : (x1 + p1);
    x2 = hi ? (p2 - x2) : (x2 + p2);
    x3 = hi ? (p3 - x3) : (x3 + p3);
}

/// Unnormalized in-register 128-point FWHT across one SIMD32 group (4 elements/lane).
static inline void kir_metal_fwht128_reg(
    uint32_t lane,
    thread float& x0,
    thread float& x1,
    thread float& x2,
    thread float& x3) {
    const float t0 = x0 + x1;
    const float t1 = x0 - x1;
    const float t2 = x2 + x3;
    const float t3 = x2 - x3;
    x0 = t0 + t2;
    x1 = t1 + t3;
    x2 = t0 - t2;
    x3 = t1 - t3;
    kir_metal_fwht_bfly_step<1u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<2u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<4u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<8u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<16u>(lane, x0, x1, x2, x3);
}

/// Orthonormal in-register 128-point FWHT (scales by 1 / sqrt(128)).
static inline void kir_metal_fwht128_norm_reg(
    uint32_t lane,
    thread float& x0,
    thread float& x1,
    thread float& x2,
    thread float& x3) {
    kir_metal_fwht128_reg(lane, x0, x1, x2, x3);
    const float inv_sqrt128 = 1.0f / metal::sqrt(128.0f);
    x0 *= inv_sqrt128;
    x1 *= inv_sqrt128;
    x2 *= inv_sqrt128;
    x3 *= inv_sqrt128;
}

/// Orthonormal in-register 128-point FWHT matching lanes-first butterfly order.
static inline void kir_metal_fwht128_norm_lanes_first_reg(
    uint32_t lane,
    thread float& x0,
    thread float& x1,
    thread float& x2,
    thread float& x3,
    float inv_sqrt128) {
    kir_metal_fwht_bfly_step<1u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<2u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<4u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<8u>(lane, x0, x1, x2, x3);
    kir_metal_fwht_bfly_step<16u>(lane, x0, x1, x2, x3);
    const float t0 = x0 + x1;
    const float t1 = x0 - x1;
    const float t2 = x2 + x3;
    const float t3 = x2 - x3;
    x0 = (t0 + t2) * inv_sqrt128;
    x1 = (t1 + t3) * inv_sqrt128;
    x2 = (t0 - t2) * inv_sqrt128;
    x3 = (t1 - t3) * inv_sqrt128;
}

/// Variable-width orthonormal in-register FWHT across SIMD32 for rot_b in {1,2,4,8,16,32,64,128}.
static inline void kir_metal_fwht_block_simd_regs(
    thread float (&a)[4],
    uint32_t lane,
    uint32_t rot_b) {
    if (rot_b <= 1u) return;
    const float t0 = a[0] + a[1];
    const float t1 = a[0] - a[1];
    const float t2 = a[2] + a[3];
    const float t3 = a[2] - a[3];
    if (rot_b == 2u) {
        constexpr float inv_sqrt2 = 0.7071067811865475f;
        a[0] = t0 * inv_sqrt2;
        a[1] = t1 * inv_sqrt2;
        a[2] = t2 * inv_sqrt2;
        a[3] = t3 * inv_sqrt2;
        return;
    }
    a[0] = t0 + t2;
    a[1] = t1 + t3;
    a[2] = t0 - t2;
    a[3] = t1 - t3;
    if (rot_b >= 8u) kir_metal_fwht_bfly_step<1u>(lane, a[0], a[1], a[2], a[3]);
    if (rot_b >= 16u) kir_metal_fwht_bfly_step<2u>(lane, a[0], a[1], a[2], a[3]);
    if (rot_b >= 32u) kir_metal_fwht_bfly_step<4u>(lane, a[0], a[1], a[2], a[3]);
    if (rot_b >= 64u) kir_metal_fwht_bfly_step<8u>(lane, a[0], a[1], a[2], a[3]);
    if (rot_b >= 128u) kir_metal_fwht_bfly_step<16u>(lane, a[0], a[1], a[2], a[3]);
    const float inv_sqrt = metal::rsqrt(float(rot_b));
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] *= inv_sqrt;
}

/// In-place threadgroup FWHT for power-of-2 block lengths (e.g. rot_in = 256 / 512).
template <int BlockThreads, int MaxCols>
static inline void kir_metal_fwht_tg_inplace(
    thread const KirMetalStView<float, 1, MaxCols>& tile,
    uint32_t len,
    uint32_t tid) {
    for (uint32_t span = 1u; span < len; span <<= 1) {
        for (uint32_t k = tid; k < (len >> 1); k += uint32_t(BlockThreads)) {
            const uint32_t i0 = (k / span) * (span * 2u) + (k & (span - 1u));
            const uint32_t i1 = i0 + span;
            const float a0 = tile.load_elem(0, int(i0));
            const float b0 = tile.load_elem(0, int(i1));
            tile.store_elem(0, int(i0), a0 + b0);
            tile.store_elem(0, int(i1), a0 - b0);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
}

/// Orthonormal in-place chunked threadgroup FWHT for arbitrary chunk_elems / rot_in.
template <int BlockThreads>
static inline void kir_metal_fwht_tg_norm_inplace(
    threadgroup float* tg_buf,
    uint32_t chunk_elems,
    uint32_t rot_in,
    uint32_t tid) {
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint32_t max_rot = (rot_in <= chunk_elems) ? rot_in : chunk_elems;
    const uint32_t half_n = chunk_elems >> 1;
    for (uint32_t step = 1u; step < max_rot; step <<= 1u) {
        const uint32_t low_mask = step - 1u;
        for (uint32_t p = tid; p < half_n; p += uint32_t(BlockThreads)) {
            const uint32_t j = p & low_mask;
            const uint32_t i0 = ((p & ~low_mask) << 1) | j;
            const uint32_t i1 = i0 | step;
            const float a = tg_buf[i0];
            const float b = tg_buf[i1];
            tg_buf[i0] = a + b;
            tg_buf[i1] = a - b;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    const float inv_sqrt = metal::rsqrt(float(max_rot));
    for (uint32_t i = tid; i < chunk_elems; i += uint32_t(BlockThreads)) {
        tg_buf[i] *= inv_sqrt;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

/// Fused single-SIMD32 128-point FWHT + symmetric int8 activation quantization (block=128).
/// Matches `fitq2_quant_a8_blk128` bit-for-bit for `rot_in == 128` (`out_i8`, `out_sc`, `out_sum`).
static inline void kir_metal_fitq2_fwht128_quant_wave(
    thread float (&v)[4],
    device const uint32_t* sig,
    device uint32_t* out_w,
    device float* out_sc,
    device int32_t* out_sum,
    uint32_t kb,
    uint32_t lane) {
    const uint32_t col = kb * 128u + lane * 4u;
    if (sig != nullptr) {
        const uint32_t sw = sig[col >> 5];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (((sw >> ((col + i) & 31u)) & 1u) != 0u) v[i] = -v[i];
        }
    }
    kir_metal_fwht_block_simd_regs(v, lane, 128u);
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) amax = metal::fmax(amax, metal::fabs(v[i]));
    amax = metal::simd_max(amax);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q[4];
    int32_t s = 0;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const int32_t qi = metal::clamp(int32_t(metal::rint(v[i] * inv_sc)), -127, 127);
        q[i] = int8_t(qi);
        s += qi;
    }
    out_w[col >> 2] = as_type<uint32_t>(char4(q[0], q[1], q[2], q[3]));
    const int32_t s_tot = metal::simd_sum(s);
    if (lane == 0u) {
        out_sc[kb] = sc;
        out_sum[kb] = s_tot;
    }
}

/// Fused whole-row FWHT-128 + symmetric per-row int8 quantization reading via coherent
/// `device atomic_uint*` (for multi-TG producer handoff on Apple Silicon / AGXMetalG17X).
/// Matches `hix2_v5_fwht_quant_i8` bit-for-bit for `rot_in == 128`, `inv_col_scale == nullptr`,
/// `swiglu_mode == NONE`, and `k_cols <= 6144` (`BlockThreads == 128`).
template <int BlockThreads>
static inline void kir_metal_v5_fwht128_row_quant_i8_atomic(
    device atomic_uint* x_u32,
    device int8_t* out_i8,
    device float* out_sc,
    uint32_t k_cols,
    uint32_t col_off,
    uint32_t seed,
    uint32_t tid,
    threadgroup float* s_red) {
    constexpr uint32_t n_waves = uint32_t(BlockThreads) >> 5;
    constexpr uint32_t max_tiles_per_wave = (48u + n_waves - 1u) / n_waves;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tiles = k_cols >> 7;
    const float fwht128_norm = 1.0f / metal::sqrt(128.0f);

    float4 rot_cache[max_tiles_per_wave];
    float local_am = 0.0f;
    uint32_t ti = 0u;
    for (uint32_t t = wave; t < tiles; t += n_waves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        const uint32_t woff = col0 >> 1;
        const half2 h0 = as_type<half2>(metal::atomic_load_explicit(x_u32 + woff + 0u, metal::memory_order_relaxed));
        const half2 h1 = as_type<half2>(metal::atomic_load_explicit(x_u32 + woff + 1u, metal::memory_order_relaxed));
        float f0 = float(h0.x) * kir_metal_pw_sign_f32(col_off + col0 + 0u, seed);
        float f1 = float(h0.y) * kir_metal_pw_sign_f32(col_off + col0 + 1u, seed);
        float f2 = float(h1.x) * kir_metal_pw_sign_f32(col_off + col0 + 2u, seed);
        float f3 = float(h1.y) * kir_metal_pw_sign_f32(col_off + col0 + 3u, seed);
        kir_metal_fwht128_reg(lane, f0, f1, f2, f3);
        const float4 rv = float4(f0 * fwht128_norm, f1 * fwht128_norm, f2 * fwht128_norm, f3 * fwht128_norm);
        rot_cache[ti++] = rv;
        local_am = metal::fmax(local_am, metal::fmax(metal::fmax(metal::fabs(rv.x), metal::fabs(rv.y)),
                                                     metal::fmax(metal::fabs(rv.z), metal::fabs(rv.w))));
    }

    const float tok_am = kir_metal_block_max_f32<BlockThreads>(local_am, tid, s_red);
    const float inv = (tok_am > 0.0f) ? (127.0f / tok_am) : 0.0f;
    if (tid == 0u) *out_sc = tok_am * (1.0f / 127.0f);

    ti = 0u;
    for (uint32_t t = wave; t < tiles; t += n_waves) {
        const uint32_t col0 = t * 128u + lane * 4u;
        const float4 rv = rot_cache[ti++];
        *reinterpret_cast<device uint32_t*>(out_i8 + col0) = kir_metal_pack_i8x4(rv.x, rv.y, rv.z, rv.w, inv);
    }
}

} // namespace hix2_metal
