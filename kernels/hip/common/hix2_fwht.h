#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"

__device__ __forceinline__ uint32_t hix2_pw_sbit(uint32_t seed, uint32_t idx) {
    return ((seed ^ idx) * HIX2_HASH_MUL) & 0x80000000u;
}

__device__ __forceinline__ float hix2_xor_sign(float v, uint32_t sbit) {
    return __uint_as_float(__float_as_uint(v) ^ sbit);
}

__device__ __forceinline__ float hix2_apply_sign_word(float v, uint32_t word, uint32_t idx) {
    return hix2_xor_sign(v, ((word >> (idx & 31u)) & 1u) << 31);
}

__device__ __forceinline__ float hix2_rademacher_sign(uint32_t seed, uint32_t idx) {
    const uint32_t h = (seed ^ idx) * HIX2_HASH_MUL;
    return __builtin_bit_cast(float, 0x3F800000u | (h & 0x80000000u));
}

// Bit-exact 1-mul Rademacher sign application for 8 contiguous elements when (bc & 7u) == 0u.
// Since (bc & 7u) == 0u, (seed ^ (bc + i)) = (seed ^ bc) + (((seed & 7u) ^ i) - (seed & 7u)) mod 2^32.
__device__ __forceinline__ void hix2_apply_rademacher8_aligned(float (&a)[8], uint32_t seed, uint32_t bc) {
    const uint32_t s_lo = seed & 7u;
    const uint32_t h0 = (seed ^ bc) * HIX2_HASH_MUL;
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t delta = ((s_lo ^ i) - s_lo) * HIX2_HASH_MUL;
        a[i] = hix2_xor_sign(a[i], (h0 + delta) & 0x80000000u);
    }
}

template <int Mask>
__device__ __forceinline__ float hix2_fwht_bfly_lane_f32(float a, uint32_t lane) {
    if constexpr (HIX2_IS_RDNA && (Mask == 1 || Mask == 2)) {
        const uint32_t sign = ((lane & static_cast<uint32_t>(Mask)) != 0u) ? 0x80000000u : 0u;
        const float s = __uint_as_float(__float_as_uint(a) ^ sign);
        if constexpr (Mask == 1) return hw_bfly_add_dpp_q1_f32(a, s);
        return hw_bfly_add_dpp_q2_f32(a, s);
    }
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    const float p = hix2_shfl_xor_f32<Mask>(a);
    return hi ? (p - a) : (a + p);
}

template <int Mask>
__device__ __forceinline__ void hix2_fwht_bfly_step(float (&a)[4], uint32_t lane) {
    if constexpr (HIX2_IS_RDNA && (Mask == 1 || Mask == 2)) {
        a[0] = hix2_fwht_bfly_lane_f32<Mask>(a[0], lane);
        a[1] = hix2_fwht_bfly_lane_f32<Mask>(a[1], lane);
        a[2] = hix2_fwht_bfly_lane_f32<Mask>(a[2], lane);
        a[3] = hix2_fwht_bfly_lane_f32<Mask>(a[3], lane);
        return;
    }
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    const float p0 = hix2_shfl_xor_f32<Mask>(a[0]);
    const float p1 = hix2_shfl_xor_f32<Mask>(a[1]);
    const float p2 = hix2_shfl_xor_f32<Mask>(a[2]);
    const float p3 = hix2_shfl_xor_f32<Mask>(a[3]);
    a[0] = hi ? (p0 - a[0]) : (a[0] + p0);
    a[1] = hi ? (p1 - a[1]) : (a[1] + p1);
    a[2] = hi ? (p2 - a[2]) : (a[2] + p2);
    a[3] = hi ? (p3 - a[3]) : (a[3] + p3);
}

__device__ __forceinline__ void hix2_fwht128_wave32_regs(float (&a)[4], uint32_t lane) {
    const float x0 = a[0] + a[1];
    const float x1 = a[0] - a[1];
    const float x2 = a[2] + a[3];
    const float x3 = a[2] - a[3];
    a[0] = x0 + x2;
    a[1] = x1 + x3;
    a[2] = x0 - x2;
    a[3] = x1 - x3;

    hix2_fwht_bfly_step<1>(a, lane);
    hix2_fwht_bfly_step<2>(a, lane);
    hix2_fwht_bfly_step<4>(a, lane);
    hix2_fwht_bfly_step<8>(a, lane);
    hix2_fwht_bfly_step<16>(a, lane);

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] *= inv_sqrt128;
    }
}

__device__ __forceinline__ void hix2_fwht128_wave32(
    float v0, float v1, float v2, float v3, int lane,
    float& r0, float& r1, float& r2, float& r3) {
    float a[4] = { v0, v1, v2, v3 };
    hix2_fwht128_wave32_regs(a, static_cast<uint32_t>(lane));
    r0 = a[0];
    r1 = a[1];
    r2 = a[2];
    r3 = a[3];
}

// In-register Wave32 Hadamard transform for any power-of-two block rot_b in [1..128].
// Lane `lane` holds elements [4*lane + 0 .. 4*lane + 3] of a 128-element strip.
__device__ __forceinline__ void hix2_fwht_block_wave32_regs(
    float (&a)[4], uint32_t lane, uint32_t rot_b) {
    if (rot_b <= 1u) return;
    if (rot_b == 128u) {
        hix2_fwht128_wave32_regs(a, lane);
        return;
    }
    const float t0 = a[0] + a[1];
    const float t1 = a[0] - a[1];
    const float t2 = a[2] + a[3];
    const float t3 = a[2] - a[3];
    if (rot_b == 2u) {
        a[0] = t0 * hix2_kir::kInvSqrt2;
        a[1] = t1 * hix2_kir::kInvSqrt2;
        a[2] = t2 * hix2_kir::kInvSqrt2;
        a[3] = t3 * hix2_kir::kInvSqrt2;
        return;
    }
    a[0] = t0 + t2;
    a[1] = t1 + t3;
    a[2] = t0 - t2;
    a[3] = t1 - t3;
    if (rot_b >= 8u) hix2_fwht_bfly_step<1>(a, lane);
    if (rot_b >= 16u) hix2_fwht_bfly_step<2>(a, lane);
    if (rot_b >= 32u) hix2_fwht_bfly_step<4>(a, lane);
    if (rot_b >= 64u) hix2_fwht_bfly_step<8>(a, lane);
    const float inv_sqrt = rsqrtf(static_cast<float>(rot_b));
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] *= inv_sqrt;
}

template <int Mask>
__device__ __forceinline__ void hix2_fwht_bfly8_step(float (&a)[8], uint32_t lane) {
    if constexpr (HIX2_IS_RDNA && (Mask == 1 || Mask == 2)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = hix2_fwht_bfly_lane_f32<Mask>(a[i], lane);
        }
        return;
    }
    const bool hi = (lane & static_cast<uint32_t>(Mask)) != 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p = hix2_shfl_xor_f32<Mask>(a[i]);
        a[i] = hi ? (p - a[i]) : (a[i] + p);
    }
}

// Dual-tile Wave32 FWHT-128: lanes 0..15 transform tile A, lanes 16..31 transform tile B.
// Bit-for-bit identical butterfly tree order to hix2_fwht128_wave32_regs.
__device__ __forceinline__ void hix2_fwht128_dualtile_regs(float (&a)[8], uint32_t lane) {
    const float t0 = a[0] + a[1], t1 = a[0] - a[1];
    const float t2 = a[2] + a[3], t3 = a[2] - a[3];
    const float t4 = a[4] + a[5], t5 = a[4] - a[5];
    const float t6 = a[6] + a[7], t7 = a[6] - a[7];

    const float u0 = t0 + t2, u1 = t1 + t3;
    const float u2 = t0 - t2, u3 = t1 - t3;
    const float u4 = t4 + t6, u5 = t5 + t7;
    const float u6 = t4 - t6, u7 = t5 - t7;

    a[0] = u0 + u4; a[1] = u1 + u5; a[2] = u2 + u6; a[3] = u3 + u7;
    a[4] = u0 - u4; a[5] = u1 - u5; a[6] = u2 - u6; a[7] = u3 - u7;

    hix2_fwht_bfly8_step<1>(a, lane);
    hix2_fwht_bfly8_step<2>(a, lane);
    hix2_fwht_bfly8_step<4>(a, lane);
    hix2_fwht_bfly8_step<8>(a, lane);

    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) a[i] *= inv_sqrt128;
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    float* lds_fwht_flat) {
    hix2_fwht128_wave32_regs(a, lane);
    if (rot_in >= 256u) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht_flat[wave * 128u + lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        hix2_kir::kir_lds_barrier();
        const uint32_t p1 = wave ^ 1u;
        const bool hi1 = (wave & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht_flat[p1 * 128u + lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi1 ? (pv - a[i]) : (a[i] + pv)) * hix2_kir::kInvSqrt2;
        }
    }
    if (rot_in == 512u) {
        hix2_kir::kir_lds_barrier();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_fwht_flat[wave * 128u + lane * 4u + static_cast<uint32_t>(i)] = a[i];
        }
        hix2_kir::kir_lds_barrier();
        const uint32_t p2 = wave ^ 2u;
        const bool hi2 = (wave & 2u) != 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pv = lds_fwht_flat[p2 * 128u + lane * 4u + static_cast<uint32_t>(i)];
            a[i] = (hi2 ? (pv - a[i]) : (a[i] + pv)) * hix2_kir::kInvSqrt2;
        }
    }
    if (rot_in >= 256u) {
        hix2_kir::kir_lds_barrier();
    }
}

__device__ __forceinline__ void hix2_fwht_rot_in_256_512(
    float (&a)[4], uint32_t wave, uint32_t lane, uint32_t rot_in, float (*lds_fwht)[128]) {
    hix2_fwht_rot_in_256_512(a, wave, lane, rot_in, &lds_fwht[0][0]);
}

__device__ __forceinline__ void hix2_fwht_rot_256_512_vec(
    float (&a)[4],
    uint32_t wave,
    uint32_t lane,
    uint32_t rot_in,
    float (*lds_fwht)[8][128],
    uint32_t& lds_buf) {
    if (rot_in <= 1u) return;
    hix2_fwht128_wave32_regs(a, lane);
    if (rot_in >= 256u) {
        const uint32_t b0 = lds_buf;
        *reinterpret_cast<float4*>(&lds_fwht[b0][wave][lane * 4u]) = make_float4(a[0], a[1], a[2], a[3]);
        hix2_kir::kir_lds_barrier();
        const float4 pv4 = *reinterpret_cast<const float4*>(&lds_fwht[b0][wave ^ 1u][lane * 4u]);
        const float pv[4] = { pv4.x, pv4.y, pv4.z, pv4.w };
        const bool hi1 = (wave & 1u) != 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = (hi1 ? (pv[i] - a[i]) : (a[i] + pv[i])) * hix2_kir::kInvSqrt2;
        }
        if (rot_in == 512u) {
            const uint32_t b1 = b0 ^ 1u;
            *reinterpret_cast<float4*>(&lds_fwht[b1][wave][lane * 4u]) = make_float4(a[0], a[1], a[2], a[3]);
            hix2_kir::kir_lds_barrier();
            const float4 pv5 = *reinterpret_cast<const float4*>(&lds_fwht[b1][wave ^ 2u][lane * 4u]);
            const float pv2[4] = { pv5.x, pv5.y, pv5.z, pv5.w };
            const bool hi2 = (wave & 2u) != 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = (hi2 ? (pv2[i] - a[i]) : (a[i] + pv2[i])) * hix2_kir::kInvSqrt2;
            }
        } else {
            lds_buf = b0 ^ 1u;
        }
    }
}

// In-LDS FWHT over chunk_elems (up to 4096) with power-of-two block rot_in in [2..4096].
// Precondition: 256 threads in CTA; rot_in divides chunk_elems.
__device__ __forceinline__ void hix2_lds_fwht_chunk(
    float* lds_buf, uint32_t chunk_elems, uint32_t rot_in, uint32_t tid) {
    hix2_kir::kir_lds_barrier();
    const uint32_t max_rot = (rot_in <= chunk_elems) ? rot_in : chunk_elems;
    const uint32_t half_n = chunk_elems >> 1;
    for (uint32_t step = 1u; step < max_rot; step <<= 1u) {
        const uint32_t low_mask = step - 1u;
        for (uint32_t p = tid; p < half_n; p += 256u) {
            const uint32_t j = p & low_mask;
            const uint32_t i0 = ((p & ~low_mask) << 1) | j;
            const uint32_t i1 = i0 | step;
            const float a = lds_buf[i0];
            const float b = lds_buf[i1];
            lds_buf[i0] = a + b;
            lds_buf[i1] = a - b;
        }
        hix2_kir::kir_lds_barrier();
    }
    const float inv_sqrt = rsqrtf(static_cast<float>(max_rot));
    for (uint32_t i = tid; i < chunk_elems; i += 256u) {
        lds_buf[i] *= inv_sqrt;
    }
    hix2_kir::kir_lds_barrier();
}
