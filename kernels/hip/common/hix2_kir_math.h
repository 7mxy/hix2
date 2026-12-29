#pragma once
// HIX2-KIR Unified Scalar Math, Microfloat Decoders & Non-Temporal Load/Store Primitives.
//
// Design baseline: HIX2-KIR Roadmap 10K Phase 1 (zero-conflict shared header).
// Consolidates duplicated per-model helpers (e4m3/ue8m0, sigmoid/softplus/silu,
// v_cvt_pkrtz_f16_f32 packing, and address_space(1) NT loads/stores) under hix2_kir::.

#include "hix2_rdna.h"
#include "hix2_arch_spec.h"

#include <stdint.h>

namespace hix2_kir {

inline constexpr float kLog2e = 1.44269504088896340736f;
inline constexpr float kInvSqrt2 = 0.70710678118654752440f;

using kir_f32x4 = float __attribute__((ext_vector_type(4)));
using kir_u32x4_vec = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bits_to_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint32_t f32_to_bits(float f) {
    return __builtin_bit_cast(uint32_t, f);
}

// Funnel shift right: ({hi, lo} >> (shift & 31)). Maps to v_alignbit_b32 on RDNA.
__device__ __forceinline__ uint32_t kir_alignbit_u32(uint32_t hi, uint32_t lo, uint32_t shift) {
#if defined(HIX2_RDNA)
    return __builtin_amdgcn_alignbit(hi, lo, shift);
#else
    return static_cast<uint32_t>((static_cast<uint64_t>(hi) << 32 | static_cast<uint64_t>(lo)) >> (shift & 31u));
#endif
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t b) {
#if defined(__HIPCC__) || defined(HIX2_RDNA)
    return static_cast<float>(__builtin_bit_cast(_Float16, b));
#else
    const uint32_t sign = static_cast<uint32_t>(b & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(b) & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return bits_to_f32(sign);
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        return bits_to_f32(sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13));
    }
    if (exp == 31u) {
        return bits_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
#endif
}

__device__ __forceinline__ uint16_t f32_to_f16_bits_rn(float v) {
#if defined(__HIPCC__) || defined(HIX2_RDNA)
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v));
#else
    const uint32_t x = f32_to_bits(v);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_ulp = 1u << (shift - 1u);
        const uint32_t rounded = (mant + half_ulp - 1u + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
#endif
}

// ---------------------------------------------------------------------------
// FP16x2 Packing (RN portable + RTZ hardware v_cvt_pkrtz_f16_f32 on RDNA)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t pack_h2_bits_rn(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_f16_bits_rn(lo)) |
           (static_cast<uint32_t>(f32_to_f16_bits_rn(hi)) << 16);
}

__device__ __forceinline__ uint32_t pack_h2_bits_rtz(float lo, float hi) {
#if defined(HIX2_RDNA)
    uint32_t packed;
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2" : "=v"(packed) : "v"(lo), "v"(hi));
    return packed;
#else
    return pack_h2_bits_rn(lo, hi);
#endif
}

__device__ __forceinline__ void unpack_h2_word(uint32_t word, float& lo, float& hi) {
    lo = f16_bits_to_f32(static_cast<uint16_t>(word & 0xFFFFu));
    hi = f16_bits_to_f32(static_cast<uint16_t>(word >> 16));
}

// ---------------------------------------------------------------------------
// OCP Microfloat Decoders (UE8M0 & FP8 E4M3FN)
// ---------------------------------------------------------------------------
// Exact OCP UE8M0 -> f32: 0xFF -> qNaN, 0x00 -> 2^-127 (or 0.0f in KvZeroMode), else 2^(e-127).
template <bool KvZeroMode = false>
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0xFFu) return bits_to_f32(0x7FC00000u);
    if (e == 0u) return KvZeroMode ? 0.0f : bits_to_f32(0x00400000u);
    return bits_to_f32(static_cast<uint32_t>(e) << 23);
}

// OCP FP8 E4M3FN byte -> fp16 bits scaled by 2^-8, preserving NaN encodings (0x7F / 0xFF).
__device__ __forceinline__ uint16_t e4m3_to_raw_h16(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 8;
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    return static_cast<uint16_t>((mag == 0x7Fu) ? (sign | 0x7E00u) : (sign | (mag << 7)));
}

// OCP FP8 E4M3FN pair -> packed fp16x2 scaled by 2^-8, preserving NaN (0x7F / 0xFF).
__device__ __forceinline__ uint32_t e4m3x2_to_raw_h2(uint8_t b0, uint8_t b1) {
    return static_cast<uint32_t>(e4m3_to_raw_h16(b0)) |
           (static_cast<uint32_t>(e4m3_to_raw_h16(b1)) << 16);
}

__device__ __forceinline__ void e4m3x4_to_raw_h2(
    uint32_t packed, uint32_t& h2_01, uint32_t& h2_23) {
    h2_01 = e4m3x2_to_raw_h2(
        static_cast<uint8_t>(packed & 0xFFu),
        static_cast<uint8_t>((packed >> 8) & 0xFFu));
    h2_23 = e4m3x2_to_raw_h2(
        static_cast<uint8_t>((packed >> 16) & 0xFFu),
        static_cast<uint8_t>((packed >> 24) & 0xFFu));
}

// Exact OCP FP8 E4M3FN -> f32 (0x7F / 0xFF preserve NaN, normals & subnormals exact).
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t mag = static_cast<uint32_t>(b) & 0x7Fu;
    if (mag == 0x7Fu) {
        return bits_to_f32(0x7FC00000u | (static_cast<uint32_t>(b & 0x80u) << 24));
    }
    const uint16_t raw = static_cast<uint16_t>(((static_cast<uint32_t>(b) & 0x80u) << 8) | (mag << 7));
    return f16_bits_to_f32(raw) * 256.0f;
}

// ---------------------------------------------------------------------------
// Scalar Activations (uses hw_exp2_f32 on RDNA for single TRANS instruction)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + hw_exp2_f32(-x * kLog2e));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

template <int Threshold = 20>
__device__ __forceinline__ float softplus_f32(float x) {
    if (x > static_cast<float>(Threshold)) return x;
    return log1pf(hw_exp2_f32(x * kLog2e));
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// ---------------------------------------------------------------------------
// Non-Temporal & Streaming Loads / Stores (strictly address_space(1))
// ---------------------------------------------------------------------------
__device__ __forceinline__ void store_nt_f32(G_PTR(float) p, float v) {
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}

__device__ __forceinline__ void store_nt_f4(G_PTR(float) p, float a, float b, float c, float d) {
    const kir_f32x4 v = kir_f32x4{a, b, c, d};
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, reinterpret_cast<G_PTR(kir_f32x4)>(p));
#else
    *reinterpret_cast<G_PTR(kir_f32x4)>(p) = v;
#endif
}

__device__ __forceinline__ void store_nt_u16(G_PTR(uint16_t) p, uint16_t v) {
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}

__device__ __forceinline__ void store_slc_u16(G_PTR(uint16_t) p, uint16_t v) {
    store_nt_u16(p, v);
}

__device__ __forceinline__ void store_nt_u4(G_PTR(kir_u32x4_vec) p, kir_u32x4_vec v) {
#if defined(HIX2_RDNA)
    __builtin_nontemporal_store(v, p);
#else
    *p = v;
#endif
}

template <bool UseSlc = true>
__device__ __forceinline__ kir_f32x4 load_nt_f4(G_CPTR(kir_f32x4) p) {
#if defined(HIX2_RDNA)
    if constexpr (UseSlc) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool UseSlc = true>
__device__ __forceinline__ kir_u32x4_vec load_v4u32(G_CPTR(kir_u32x4_vec) p) {
#if defined(HIX2_RDNA)
    if constexpr (UseSlc) {
        return __builtin_nontemporal_load(p);
    }
#endif
    return *p;
}

template <bool UseSlc = true>
__device__ __forceinline__ uint4 load_uint4(G_CPTR(uint4) p) {
    const kir_u32x4_vec v = load_v4u32<UseSlc>(reinterpret_cast<G_CPTR(kir_u32x4_vec)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

} // namespace hix2_kir
