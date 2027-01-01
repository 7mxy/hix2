#pragma once
// HIX2-KIR Unified Rotated KV-Cache Primitives (HI2-KV: hi2-8b, hi2-6b, hi2-5b, hi2-4b, hi4-kv).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch
// #ifdefs, zero LDS, zero scratch, Wave32 in-register FWHT-32 with fixed
// splitmix64 Rademacher signs ("HI2KV001"). Bit-identical to kernels/metal/common/hix2_metal_rkv.h
// and the Zig CPU oracle in src/mem/kv_pager.zig.
//
// Clean-room design informed by opengfx1030/vllm-rdna PR #238 and opengfx1030/radiance PR #1
// (Apache-2.0), plus hix2's canonical HI4 midrise bias trick (hix2_hi4_codec.h).

#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"

#include <stdint.h>

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "HI2-KV FWHT-32 requires Wave32 target");

inline constexpr uint32_t kRkvThreads = 128u; // 4 Wave32 groups per CTA
inline constexpr uint64_t kRkvSignSeed = 0x4849324B56303031ull; // "HI2KV001"
inline constexpr float kRkvInvSqrt32 = 0.17677669529663689f;

__host__ __device__ __forceinline__ uint32_t rkv_sign_word(uint32_t group_idx) {
    uint64_t x = kRkvSignSeed + static_cast<uint64_t>(group_idx + 1u) * 0x9e3779b97f4a7c15ull;
    uint64_t z = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<uint32_t>(z & 0xFFFFFFFFull);
}

__device__ __forceinline__ float rkv_flip_sign(float v, uint32_t sign_word, uint32_t lane) {
    const uint32_t sbit = ((sign_word >> lane) & 1u) << 31;
    return __uint_as_float(__float_as_uint(v) ^ sbit);
}

__device__ __forceinline__ float rkv_fwht32_butterfly(float x, uint32_t lane) {
    float p = shfl_xor_f32<1>(x);
    x = ((lane & 1u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<2>(x);
    x = ((lane & 2u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<4>(x);
    x = ((lane & 4u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<8>(x);
    x = ((lane & 8u) != 0u) ? (p - x) : (x + p);
    p = shfl_xor_f32<16>(x);
    x = ((lane & 16u) != 0u) ? (p - x) : (x + p);
    return x * kRkvInvSqrt32;
}

__device__ __forceinline__ float rkv_fwht32_fwd(float x, uint32_t lane, uint32_t group_idx) {
    x = rkv_flip_sign(x, rkv_sign_word(group_idx), lane);
    return rkv_fwht32_butterfly(x, lane);
}

__device__ __forceinline__ float rkv_fwht32_inv(float y, uint32_t lane, uint32_t group_idx) {
    y = rkv_fwht32_butterfly(y, lane);
    return rkv_flip_sign(y, rkv_sign_word(group_idx), lane);
}

__device__ __forceinline__ float rkv_wave_max_f32(float v) {
    v = fmaxf(v, shfl_xor_f32<1>(v));
    v = fmaxf(v, shfl_xor_f32<2>(v));
    v = fmaxf(v, shfl_xor_f32<4>(v));
    v = fmaxf(v, shfl_xor_f32<8>(v));
    v = fmaxf(v, shfl_xor_f32<16>(v));
    return v;
}

__device__ __forceinline__ float rkv_wave_sum_asc_f32(float v) {
    // Same <1,2,4,8,16> reduction order as the shuffle ladder above (bit-exact),
    // lowered via direct DPP16 ALU ops + v_permlanex16_b32 (zero LDS).
    return hix2_wave_sum_f32(v);
}

__device__ __forceinline__ uint32_t rkv_hi2_byte(uint32_t e) {
    return 4u * (e >> 4) + ((e & 7u) >> 1);
}

__device__ __forceinline__ uint32_t rkv_hi2_shift(uint32_t e) {
    return 4u * ((e >> 3) & 1u) + 2u * (e & 1u);
}

__device__ __forceinline__ uint32_t rkv_wave_or_u32(uint32_t v) {
    v |= shfl_xor_u32<1>(v);
    v |= shfl_xor_u32<2>(v);
    v |= shfl_xor_u32<4>(v);
    v |= shfl_xor_u32<8>(v);
    v |= shfl_xor_u32<16>(v);
    return v;
}

__device__ __forceinline__ uint16_t rkv_choose_midrise_scale_f16(
    float y, uint32_t bits, float& out_s, float& out_inv) {
    const float cmin = -static_cast<float>(1u << (bits - 1u));
    const float cmax = static_cast<float>((1u << (bits - 1u)) - 1u);
    const float half_top = cmax + 0.5f;
    const float smax = 65504.0f / half_top;
    const float am = rkv_wave_max_f32(fabsf(y));

    float mults[4];
    if (bits == 4u) {
        mults[0] = 1.00f; mults[1] = 0.90f; mults[2] = 0.80f; mults[3] = 0.72f;
    } else if (bits == 5u) {
        mults[0] = 1.00f; mults[1] = 0.94f; mults[2] = 0.88f; mults[3] = 0.82f;
    } else {
        mults[0] = 1.00f; mults[1] = 0.96f; mults[2] = 0.92f; mults[3] = 0.88f;
    }

    float best_e = 0.0f;
    float best_s = 0.0f;
    uint16_t best_h = 0u;
    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const float sf = fminf(am * (mults[c] / half_top), smax);
        const uint16_t sh = hix2_f2h_bits(sf);
        const float s = hix2_h_bits2f(sh);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        float d = -y;
        if (s > 0.0f) {
            const float q = fminf(fmaxf(floorf(y * inv), cmin), cmax);
            d = fmaf(q + 0.5f, s, -y);
        }
        const float e = rkv_wave_sum_asc_f32(d * d);
        if (c == 0 || e < best_e) {
            best_e = e;
            best_s = s;
            best_h = sh;
        }
    }
    out_s = best_s;
    out_inv = (best_s > 0.0f) ? (1.0f / best_s) : 0.0f;
    return best_h;
}

__device__ __forceinline__ uint32_t rkv_mode_bits(uint32_t kv_mode) {
    switch (kv_mode) {
        case HIX2_KV_MODE_HI2_8B: return 8u;
        case HIX2_KV_MODE_HI2_6B: return 6u;
        case HIX2_KV_MODE_HI2_5B: return 5u;
        case HIX2_KV_MODE_HI2_4B:
        case HIX2_KV_MODE_HI4_KV: return 4u;
        default: return 0u;
    }
}

__device__ __forceinline__ uint32_t rkv_record_bytes(uint32_t kv_mode, uint32_t head_dim) {
    const uint32_t bits = rkv_mode_bits(kv_mode);
    const uint32_t n_groups = head_dim >> 5;
    if (bits == 8u) return head_dim + 2u * n_groups;
    if (bits == 6u) return (head_dim >> 1) + (head_dim >> 2) + 2u * n_groups;
    if (bits == 5u) return (head_dim >> 1) + (head_dim >> 3) + 2u * n_groups;
    if (bits == 4u) return (head_dim >> 1) + 2u * n_groups;
    return 0u;
}

// Encode one 32-channel rotated group in a Wave32 (1 channel/lane) into `row_ptr`.
// Requires `head_dim` to be a positive multiple of 64 (even group count) so [hi2]/[hi1] are 4B-aligned.
__device__ __forceinline__ void rkv_encode_group32(
    float y, uint32_t lane, uint32_t group_idx, uint32_t head_dim,
    uint32_t kv_mode, G_PTR(uint8_t) row_ptr) {
    const uint32_t bits = rkv_mode_bits(kv_mode);
    const uint32_t n_groups = head_dim >> 5;
    if (bits == 8u) {
        const float am = rkv_wave_max_f32(fabsf(y));
        const float sf = fminf(fmaxf(am * (1.0f / 127.0f), 1.0e-8f), 65504.0f / 127.0f);
        const uint16_t sh = hix2_f2h_bits(sf);
        const float s = hix2_h_bits2f(sh);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        const int q = min(127, max(-127, static_cast<int>(rintf(y * inv))));
        row_ptr[group_idx * 32u + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint16_t)>(row_ptr + head_dim)[group_idx] = sh;
        }
        return;
    }

    float s = 0.0f;
    float inv = 0.0f;
    const uint16_t sh = rkv_choose_midrise_scale_f16(y, bits, s, inv);
    const float cmin = -static_cast<float>(1u << (bits - 1u));
    const float cmax = static_cast<float>((1u << (bits - 1u)) - 1u);
    const int q = (s > 0.0f) ? static_cast<int>(fminf(fmaxf(floorf(y * inv), cmin), cmax)) : 0;
    const uint32_t uq = static_cast<uint32_t>(q);

    // Pack low 4 nibbles: even lane in bits 0..3, odd lane in bits 4..7.
    const uint32_t even_n = __shfl(uq & 15u, static_cast<int>((lane & 15u) * 2u), 32);
    const uint32_t odd_n = __shfl(uq & 15u, static_cast<int>((lane & 15u) * 2u + 1u), 32);
    if (lane < 16u) {
        row_ptr[group_idx * 16u + lane] = static_cast<uint8_t>(even_n | (odd_n << 4));
    }

    const uint32_t lo_bytes = head_dim >> 1;
    uint32_t scale_off = lo_bytes;
    if (bits == 6u) {
        // Planar [hi2]: 2 x uint32 per 32 channels (16 channels/word).
        const uint32_t half = lane >> 4;
        const uint32_t e16 = lane & 15u;
        const uint32_t contrib = ((uq >> 4) & 3u) << rkv_hi2_shift(e16);
        const uint32_t byte_in_word = rkv_hi2_byte(e16);
        uint32_t w0 = (half == 0u && byte_in_word < 4u) ? (contrib << (byte_in_word * 8u)) : 0u;
        uint32_t w1 = (half == 1u && byte_in_word < 4u) ? (contrib << (byte_in_word * 8u)) : 0u;
        w0 = rkv_wave_or_u32(w0);
        w1 = rkv_wave_or_u32(w1);
        if (lane == 0u) {
            G_PTR(uint32_t) hp = reinterpret_cast<G_PTR(uint32_t)>(row_ptr + lo_bytes) + group_idx * 2u;
            hp[0] = w0;
            hp[1] = w1;
        }
        scale_off = lo_bytes + (head_dim >> 2);
    } else if (bits == 5u) {
        // Planar [hi1]: 1 x uint32 per 32 channels (bit `lane` = bit 4 of channel `lane`).
        const uint32_t mask = rkv_wave_or_u32(((uq >> 4) & 1u) << lane);
        if (lane == 0u) {
            reinterpret_cast<G_PTR(uint32_t)>(row_ptr + lo_bytes)[group_idx] = mask;
        }
        scale_off = lo_bytes + (head_dim >> 3);
    }
    if (lane == 0u) {
        reinterpret_cast<G_PTR(uint16_t)>(row_ptr + scale_off)[group_idx] = sh;
    }
}

// Decode one 32-channel rotated group in a Wave32 (1 channel/lane) from `row_ptr`.
// Requires `head_dim` to be a positive multiple of 64 (even group count) so [hi2]/[hi1] are 4B-aligned.
__device__ __forceinline__ float rkv_decode_group32(
    uint32_t lane, uint32_t group_idx, uint32_t head_dim,
    uint32_t kv_mode, G_CPTR(uint8_t) row_ptr) {
    const uint32_t bits = rkv_mode_bits(kv_mode);
    if (bits == 8u) {
        const int q = static_cast<int>(static_cast<int8_t>(row_ptr[group_idx * 32u + lane]));
        const uint16_t sh = reinterpret_cast<G_CPTR(uint16_t)>(row_ptr + head_dim)[group_idx];
        return static_cast<float>(q) * hix2_h_bits2f(sh);
    }
    const uint32_t lo_bytes = head_dim >> 1;
    const uint8_t packed = row_ptr[group_idx * 16u + (lane >> 1)];
    uint32_t u = ((lane & 1u) != 0u) ? (static_cast<uint32_t>(packed) >> 4) : (static_cast<uint32_t>(packed) & 15u);
    int q = 0;
    uint32_t scale_off = lo_bytes;
    if (bits == 6u) {
        const uint32_t half = lane >> 4;
        const uint32_t e16 = lane & 15u;
        const uint32_t hi_word = reinterpret_cast<G_CPTR(uint32_t)>(row_ptr + lo_bytes)[group_idx * 2u + half];
        const uint32_t hb = (hi_word >> (rkv_hi2_byte(e16) * 8u + rkv_hi2_shift(e16))) & 3u;
        u |= (hb << 4);
        q = (u >= 32u) ? (static_cast<int>(u) - 64) : static_cast<int>(u);
        scale_off = lo_bytes + (head_dim >> 2);
    } else if (bits == 5u) {
        const uint32_t mask = reinterpret_cast<G_CPTR(uint32_t)>(row_ptr + lo_bytes)[group_idx];
        u |= (((mask >> lane) & 1u) << 4);
        q = (u >= 16u) ? (static_cast<int>(u) - 32) : static_cast<int>(u);
        scale_off = lo_bytes + (head_dim >> 3);
    } else {
        q = (u >= 8u) ? (static_cast<int>(u) - 16) : static_cast<int>(u);
    }
    const uint16_t sh = reinterpret_cast<G_CPTR(uint16_t)>(row_ptr + scale_off)[group_idx];
    return (static_cast<float>(q) + 0.5f) * hix2_h_bits2f(sh);
}

// Canonical HI4 midrise bias helper for online Q8 x K4 (`sdot4`) dot product over one 32-ch group:
//   dot = s_q * s_k * sum(q_i * k_i) + (0.5 * s_q * sum(q_i)) * s_k
__device__ __forceinline__ float rkv_hi4_q8_dot_group32(
    const uint32_t (&q_i8x4)[8], float s_q, float bias_q,
    const uint32_t (&k_i8x4)[8], float s_k) {
    int32_t acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc = kir_dot4_i8(static_cast<int32_t>(q_i8x4[i]), static_cast<int32_t>(k_i8x4[i]), acc);
    }
    return fmaf(static_cast<float>(acc) * s_q + bias_q, s_k, 0.0f);
}

// Standalone round-trip body: grid = (ceil((n_heads * (head_dim/32)) / 4), 1, 1), block = (128, 1, 1).
__device__ __forceinline__ void rkv_encode_roundtrip_body(const Hix2RkvRoundtripArgs& a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (a.head_dim == 0u || (a.head_dim & 63u) != 0u) return;
    const uint32_t groups_per_head = a.head_dim >> 5;
    const uint32_t total_groups = a.n_heads * groups_per_head;
    if (wave >= total_groups) return;
    if (rkv_mode_bits(a.kv_mode) == 0u) return;

    const uint32_t head = wave / groups_per_head;
    const uint32_t g = wave - head * groups_per_head;
    const uint32_t rec_bytes = rkv_record_bytes(a.kv_mode, a.head_dim);
    const uint64_t elem_off = static_cast<uint64_t>(head) * a.head_dim + static_cast<uint64_t>(g) * 32u + lane;
    G_PTR(uint8_t) row_ptr = reinterpret_cast<G_PTR(uint8_t)>(a.packed_va) + static_cast<uint64_t>(head) * rec_bytes;

    const float x = reinterpret_cast<G_CPTR(float)>(a.in_va)[elem_off];
    const float y = rkv_fwht32_fwd(x, lane, g);
    rkv_encode_group32(y, lane, g, a.head_dim, a.kv_mode, row_ptr);
    __threadfence_block();
    const float y_hat = rkv_decode_group32(lane, g, a.head_dim, a.kv_mode, row_ptr);
    reinterpret_cast<G_PTR(float)>(a.out_va)[elem_off] = rkv_fwht32_inv(y_hat, lane, g);
}

} // namespace hix2_kir
