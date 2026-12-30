#pragma once
// HIX2-KIR-METAL: Unified Rotated KV-Cache (HI2-KV: hi2-8b, hi2-6b, hi2-5b, hi2-4b, hi4-kv).
// Bit-identical mirror of kernels/hip/common/hix2_kir_rkv.h for Apple Silicon SIMD32 / Metal 3.2 & 4.0.

#include "hix2_metal_common.h"

namespace hix2_metal {

constant constexpr uint64_t kRkvSignSeed = 0x4849324B56303031ull; // "HI2KV001"
constant constexpr float kRkvInvSqrt32 = 0.17677669529663689f;

constant constexpr uint32_t kRkvModeHi2_8b = 3u;
constant constexpr uint32_t kRkvModeHi2_6b = 4u;
constant constexpr uint32_t kRkvModeHi2_5b = 5u;
constant constexpr uint32_t kRkvModeHi2_4b = 6u;
constant constexpr uint32_t kRkvModeHi4Kv = 7u;

static inline uint32_t rkv_sign_word(uint32_t group_idx) {
    const uint64_t x = kRkvSignSeed + uint64_t(group_idx + 1u) * 0x9e3779b97f4a7c15ull;
    uint64_t z = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return uint32_t(z & 0xFFFFFFFFull);
}

static inline float rkv_flip_sign(float v, uint32_t sign_word, uint32_t lane) {
    const uint32_t sbit = ((sign_word >> lane) & 1u) << 31;
    return as_type<float>(as_type<uint32_t>(v) ^ sbit);
}

static inline float rkv_fwht32_butterfly(float x, uint32_t lane) {
    float p = metal::simd_shuffle_xor(x, ushort(1u));
    x = ((lane & 1u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(2u));
    x = ((lane & 2u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(4u));
    x = ((lane & 4u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(8u));
    x = ((lane & 8u) != 0u) ? (p - x) : (x + p);
    p = metal::simd_shuffle_xor(x, ushort(16u));
    x = ((lane & 16u) != 0u) ? (p - x) : (x + p);
    return x * kRkvInvSqrt32;
}

static inline float rkv_fwht32_fwd(float x, uint32_t lane, uint32_t group_idx) {
    return rkv_fwht32_butterfly(rkv_flip_sign(x, rkv_sign_word(group_idx), lane), lane);
}

static inline float rkv_fwht32_inv(float y, uint32_t lane, uint32_t group_idx) {
    return rkv_flip_sign(rkv_fwht32_butterfly(y, lane), rkv_sign_word(group_idx), lane);
}

static inline float rkv_wave_max_f32(float v) {
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(1u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(2u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(4u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(8u)));
    v = metal::max(v, metal::simd_shuffle_xor(v, ushort(16u)));
    return v;
}

static inline float rkv_wave_sum_asc_f32(float v) {
    v += metal::simd_shuffle_xor(v, ushort(1u));
    v += metal::simd_shuffle_xor(v, ushort(2u));
    v += metal::simd_shuffle_xor(v, ushort(4u));
    v += metal::simd_shuffle_xor(v, ushort(8u));
    v += metal::simd_shuffle_xor(v, ushort(16u));
    return v;
}

static inline uint32_t rkv_wave_or_u32(uint32_t v) {
    v |= metal::simd_shuffle_xor(v, ushort(1u));
    v |= metal::simd_shuffle_xor(v, ushort(2u));
    v |= metal::simd_shuffle_xor(v, ushort(4u));
    v |= metal::simd_shuffle_xor(v, ushort(8u));
    v |= metal::simd_shuffle_xor(v, ushort(16u));
    return v;
}

static inline uint32_t rkv_hi2_byte(uint32_t e) {
    return 4u * (e >> 4) + ((e & 7u) >> 1);
}

static inline uint32_t rkv_hi2_shift(uint32_t e) {
    return 4u * ((e >> 3) & 1u) + 2u * (e & 1u);
}

static inline uint32_t rkv_mode_bits(uint32_t kv_mode) {
    switch (kv_mode) {
        case kRkvModeHi2_8b: return 8u;
        case kRkvModeHi2_6b: return 6u;
        case kRkvModeHi2_5b: return 5u;
        case kRkvModeHi2_4b:
        case kRkvModeHi4Kv:  return 4u;
        default:             return 0u;
    }
}

static inline uint32_t rkv_record_bytes(uint32_t kv_mode, uint32_t head_dim) {
    const uint32_t bits = rkv_mode_bits(kv_mode);
    const uint32_t n_groups = head_dim >> 5;
    if (bits == 8u) return head_dim + 2u * n_groups;
    if (bits == 6u) return (head_dim >> 1) + (head_dim >> 2) + 2u * n_groups;
    if (bits == 5u) return (head_dim >> 1) + (head_dim >> 3) + 2u * n_groups;
    if (bits == 4u) return (head_dim >> 1) + 2u * n_groups;
    return 0u;
}

static inline uint16_t rkv_choose_midrise_scale_f16(
    float y, uint32_t bits, thread float& out_s, thread float& out_inv) {
    const float cmin = -float(1u << (bits - 1u));
    const float cmax = float((1u << (bits - 1u)) - 1u);
    const float half_top = cmax + 0.5f;
    const float smax = 65504.0f / half_top;
    const float am = rkv_wave_max_f32(metal::abs(y));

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
    for (int c = 0; c < 4; ++c) {
        const float sf = metal::min(am * (mults[c] / half_top), smax);
        const half h = half(sf);
        const uint16_t sh = as_type<uint16_t>(h);
        const float s = float(h);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        float d = -y;
        if (s > 0.0f) {
            const float q = metal::clamp(metal::floor(y * inv), cmin, cmax);
            d = metal::fma(q + 0.5f, s, -y);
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

// Requires `head_dim` to be a positive multiple of 64 (even g32 count) so [hi2]/[hi1] are 4B-aligned.
static inline void rkv_encode_group32(
    float y, uint32_t lane, uint32_t group_idx, uint32_t head_dim,
    uint32_t kv_mode, device uint8_t* row_ptr) {
    const uint32_t bits = rkv_mode_bits(kv_mode);
    if (bits == 8u) {
        const float am = rkv_wave_max_f32(metal::abs(y));
        const float sf = metal::min(metal::max(am * (1.0f / 127.0f), 1.0e-8f), 65504.0f / 127.0f);
        const half h = half(sf);
        const uint16_t sh = as_type<uint16_t>(h);
        const float s = float(h);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        const int q = metal::clamp(int(metal::rint(y * inv)), -127, 127);
        row_ptr[group_idx * 32u + lane] = uint8_t(int8_t(q));
        if (lane == 0u) {
            reinterpret_cast<device uint16_t*>(row_ptr + head_dim)[group_idx] = sh;
        }
        return;
    }

    float s = 0.0f;
    float inv = 0.0f;
    const uint16_t sh = rkv_choose_midrise_scale_f16(y, bits, s, inv);
    const float cmin = -float(1u << (bits - 1u));
    const float cmax = float((1u << (bits - 1u)) - 1u);
    const int q = (s > 0.0f) ? int(metal::clamp(metal::floor(y * inv), cmin, cmax)) : 0;
    const uint32_t uq = uint32_t(q);

    const uint32_t even_n = metal::simd_shuffle(uq & 15u, ushort((lane & 15u) * 2u));
    const uint32_t odd_n = metal::simd_shuffle(uq & 15u, ushort((lane & 15u) * 2u + 1u));
    if (lane < 16u) {
        row_ptr[group_idx * 16u + lane] = uint8_t(even_n | (odd_n << 4));
    }

    const uint32_t lo_bytes = head_dim >> 1;
    uint32_t scale_off = lo_bytes;
    if (bits == 6u) {
        const uint32_t hidx = lane >> 4;
        const uint32_t e16 = lane & 15u;
        const uint32_t contrib = ((uq >> 4) & 3u) << rkv_hi2_shift(e16);
        const uint32_t biw = rkv_hi2_byte(e16);
        uint32_t w0 = (hidx == 0u && biw < 4u) ? (contrib << (biw * 8u)) : 0u;
        uint32_t w1 = (hidx == 1u && biw < 4u) ? (contrib << (biw * 8u)) : 0u;
        w0 = rkv_wave_or_u32(w0);
        w1 = rkv_wave_or_u32(w1);
        if (lane == 0u) {
            device uint32_t* hp = reinterpret_cast<device uint32_t*>(row_ptr + lo_bytes) + group_idx * 2u;
            hp[0] = w0;
            hp[1] = w1;
        }
        scale_off = lo_bytes + (head_dim >> 2);
    } else if (bits == 5u) {
        const uint32_t mask = rkv_wave_or_u32(((uq >> 4) & 1u) << lane);
        if (lane == 0u) {
            reinterpret_cast<device uint32_t*>(row_ptr + lo_bytes)[group_idx] = mask;
        }
        scale_off = lo_bytes + (head_dim >> 3);
    }
    if (lane == 0u) {
        reinterpret_cast<device uint16_t*>(row_ptr + scale_off)[group_idx] = sh;
    }
}

// Requires `head_dim` to be a positive multiple of 64 (even g32 count) so [hi2]/[hi1] are 4B-aligned.
static inline float rkv_decode_group32(
    uint32_t lane, uint32_t group_idx, uint32_t head_dim,
    uint32_t kv_mode, device const uint8_t* row_ptr) {
    const uint32_t bits = rkv_mode_bits(kv_mode);
    if (bits == 8u) {
        const int q = int(int8_t(row_ptr[group_idx * 32u + lane]));
        const uint16_t sh = reinterpret_cast<device const uint16_t*>(row_ptr + head_dim)[group_idx];
        return float(q) * float(as_type<half>(sh));
    }
    const uint32_t lo_bytes = head_dim >> 1;
    const uint8_t packed = row_ptr[group_idx * 16u + (lane >> 1)];
    uint32_t u = ((lane & 1u) != 0u) ? (uint32_t(packed) >> 4) : (uint32_t(packed) & 15u);
    int q = 0;
    uint32_t scale_off = lo_bytes;
    if (bits == 6u) {
        const uint32_t hidx = lane >> 4;
        const uint32_t e16 = lane & 15u;
        const uint32_t hi_word = reinterpret_cast<device const uint32_t*>(row_ptr + lo_bytes)[group_idx * 2u + hidx];
        const uint32_t hb = (hi_word >> (rkv_hi2_byte(e16) * 8u + rkv_hi2_shift(e16))) & 3u;
        u |= (hb << 4);
        q = (u >= 32u) ? (int(u) - 64) : int(u);
        scale_off = lo_bytes + (head_dim >> 2);
    } else if (bits == 5u) {
        const uint32_t mask = reinterpret_cast<device const uint32_t*>(row_ptr + lo_bytes)[group_idx];
        u |= (((mask >> lane) & 1u) << 4);
        q = (u >= 16u) ? (int(u) - 32) : int(u);
        scale_off = lo_bytes + (head_dim >> 3);
    } else {
        q = (u >= 8u) ? (int(u) - 16) : int(u);
    }
    const uint16_t sh = reinterpret_cast<device const uint16_t*>(row_ptr + scale_off)[group_idx];
    return (float(q) + 0.5f) * float(as_type<half>(sh));
}

// Canonical HI4 midrise bias helper for online Q8 x K4 dot product over one 32-ch group:
//   dot = (s_q * sum(q_i * k_i) + 0.5 * s_q * sum(q_i)) * s_k
static inline float rkv_hi4_q8_dot_group32(
    thread const uint32_t (&q_i8x4)[8], float s_q, float bias_q,
    thread const uint32_t (&k_i8x4)[8], float s_k) {
    int32_t acc = 0;
    for (int i = 0; i < 8; ++i) {
        acc = hix2_dot_i8x4_s16(q_i8x4[i], k_i8x4[i], acc);
    }
    return metal::fma(float(acc) * s_q + bias_q, s_k, 0.0f);
}

} // namespace hix2_metal
