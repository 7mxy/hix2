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

} // namespace hix2_metal
