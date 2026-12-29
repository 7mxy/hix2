#pragma once
// HIX2-KIR Typed Global/Shared/Register Tiles, Coherency & Buffer Resource Primitives.
//
// Design baseline: HIX2-KIR Roadmap 10K Phase 1 (zero-conflict shared header).
// All target parameters come from hix2_kir::kTargetArch (generated from targets.json):
//   - Zero hardcoded 0x31014000 buffer-descriptor literals (built from named bitfields).
//   - Zero 16x16 BF16 defaults on targets where !kTargetArch.has_wmma_bf16 (defaults to FP16).
//   - Global pointers strictly use G_PTR / G_CPTR (address_space(1)) -> zero flat_* ops.
//
// EXPLICIT CDNA / NVIDIA TRAP EXCLUSIONS (do NOT add here):
//   - b128 raw_buffer_load_lds: RDNA1-3 only supports 1/2/4 B dword-to-LDS (4x VMEM issue).
//   - chiplet_transform_chunked: CDNA XCD swizzle; RDNA2 is monolithic, RDNA3 shares LLC.
//   - AGPR / MFMA / Wave64: absent on RDNA1-3 (use Wave32 dot2 / sdot4 / dot8 / WMMA).
//   - gfx1250 s_setreg (expert_scope / lock_simd / s_setprio_inc_wg): gfx1250-only encodings.
//   - TMA / WGMMA / tcgen05 / mbarrier / setmaxnreg / cluster_dims / multimem: NVIDIA-only.

#include "hix2_rdna.h"
#include "hix2_arch_spec.h"

#include <stddef.h>
#include <stdint.h>

namespace hix2_kir {

// ---------------------------------------------------------------------------
// Architecture Capability Guards (explicit trap exclusions)
// ---------------------------------------------------------------------------
inline constexpr bool kHasBufferLoadLdsB128 = false;
inline constexpr bool kHasRawBufferLoadLdsB32 = true;
inline constexpr bool kHasChipletXcdSwizzle = false;
inline constexpr bool kHasAgprMfmaWave64 = false;
inline constexpr bool kHasGfx1250ExpertSetreg = false;
inline constexpr bool kHasTmaWgmmaMbarrier = false;
inline constexpr bool kHasClusterMultimem = false;

template <typename A, typename B, bool Cond>
struct KirConditionalType {
    using type = A;
};

template <typename A, typename B>
struct KirConditionalType<A, B, false> {
    using type = B;
};

// Default compute tile dtype parameterized by target capability:
//   - RDNA1/2 (!has_wmma_bf16): strictly FP16 (no native BF16 hardware ALU).
//   - RDNA3+ (has_wmma_bf16): still FP16 by default unless a kernel explicitly opts into BF16.
template <bool PreferBf16WhenSupported = false, typename Bf16Tag = uint16_t>
using KirDefaultTileDtype = typename KirConditionalType<
    Bf16Tag,
#if defined(__HIPCC__)
    _Float16,
#else
    uint16_t,
#endif
    PreferBf16WhenSupported && kTargetArch.has_wmma_bf16>::type;

template <int N>
constexpr bool kir_is_pow2() {
    return (N > 0) && ((N & (N - 1)) == 0);
}

template <size_t Bytes>
constexpr bool kir_is_valid_vec_bytes() {
    return Bytes == 4u || Bytes == 8u || Bytes == 16u;
}

using kir_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using kir_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------------------
// Buffer Resource Descriptor Word 3 (built from named AMDGPU bitfields)
// ---------------------------------------------------------------------------
namespace buf_rsrc_bits {
inline constexpr uint32_t kTypeBuffer = 0u << 30;
inline constexpr uint32_t kOobSelectRaw = 3u << 28;
inline constexpr uint32_t kResourceLevel = 1u << 24;
// GFX10 (RDNA1/2) raw 32-bit float format field vs GFX11/12 (RDNA3/4) raw 32-bit uint format.
inline constexpr uint32_t kFormatShift = 12u;
inline constexpr uint32_t kFormatRawGfx10 = 0x14u << kFormatShift;
inline constexpr uint32_t kFormatRawGfx11Plus = 0x04u << kFormatShift;
} // namespace buf_rsrc_bits

// Derives SQ_BUF_RSRC_WORD3 without raw architecture magic literals.
constexpr uint32_t kir_buf_rsrc_word3(const ArchSpec& arch = kTargetArch) {
    const bool is_gfx11_plus = arch.has_wmma_f16;
    const uint32_t fmt = is_gfx11_plus
        ? buf_rsrc_bits::kFormatRawGfx11Plus
        : buf_rsrc_bits::kFormatRawGfx10;
    return buf_rsrc_bits::kTypeBuffer
        | buf_rsrc_bits::kOobSelectRaw
        | buf_rsrc_bits::kResourceLevel
        | fmt;
}

// ---------------------------------------------------------------------------
// Typed Cache Coherency Policy (RDNA1/2/3/4 aware)
// ---------------------------------------------------------------------------
enum class KirCoherency : uint8_t {
    CACHE_ALL = 0,           // Default cached read/write across L0/L1/L2/MALL.
    CACHE_GLOBAL = 1,        // Bypass L0/L1, coherent in L2 (glc / sc0).
    BYPASS_L1_KEEP_L2 = 2,   // Alias for L1 bypass while retaining L2 hits.
    BYPASS_L2_STREAM = 3,    // Streaming / evict-first in L2 (slc).
    BYPASS_MALL_KEEP_L2 = 4, // DLC-only on RDNA2/3 MALL targets (keeps L2, skips MALL pollution).
    NON_TEMPORAL = 5,        // Matches hix2_arch_spec.h kNontemporalBufAux (slc on RDNA1/2, slc|dlc on RDNA3).
    SYSTEM_COHERENT = 6,     // Full coherency flags (glc | slc | [dlc on MALL targets]).
};

// Pre-GFX12 discrete CPol bits (GFX10/GFX11 raw_buffer_load/store aux operand).
namespace cpol_gfx10_11 {
inline constexpr int kGlc = 1 << 0;
inline constexpr int kSlc = 1 << 1;
inline constexpr int kDlc = 1 << 2;
} // namespace cpol_gfx10_11

// GFX12 unified temporal-hint (TH[2:0]) + scope (SCOPE[4:3]) layout.
namespace cpol_gfx12 {
inline constexpr int kThNt = 1;       // TH_LOAD_NT / TH_STORE_NT
inline constexpr int kThHt = 2;       // TH_LOAD_HT (keep in cache)
inline constexpr int kThBypass = 3;   // TH_LOAD_BYPASS (skip cache levels)
inline constexpr int kScopeDev = 2 << 3;
inline constexpr int kScopeSys = 3 << 3;
} // namespace cpol_gfx12

constexpr int kir_buf_aux(KirCoherency pol, const ArchSpec& arch = kTargetArch) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void)arch;
    switch (pol) {
        case KirCoherency::CACHE_ALL: return 0;
        case KirCoherency::CACHE_GLOBAL:
        case KirCoherency::BYPASS_L1_KEEP_L2: return cpol_gfx12::kThHt;
        case KirCoherency::BYPASS_L2_STREAM: return cpol_gfx12::kThNt;
        case KirCoherency::BYPASS_MALL_KEEP_L2: return cpol_gfx12::kThBypass;
        case KirCoherency::NON_TEMPORAL: return cpol_gfx12::kThNt;
        case KirCoherency::SYSTEM_COHERENT: return cpol_gfx12::kThBypass | cpol_gfx12::kScopeSys;
    }
    return 0;
#else
    const bool has_mall = (arch.l3_infinity_cache_mb > 0);
    const bool has_dlc_nt = arch.has_wmma_f16; // RDNA3+ pairs slc|dlc for non-temporal.
    switch (pol) {
        case KirCoherency::CACHE_ALL:
            return 0;
        case KirCoherency::CACHE_GLOBAL:
        case KirCoherency::BYPASS_L1_KEEP_L2:
            return cpol_gfx10_11::kGlc;
        case KirCoherency::BYPASS_L2_STREAM:
            return cpol_gfx10_11::kSlc;
        case KirCoherency::BYPASS_MALL_KEEP_L2:
            // RDNA1 has no L3/MALL (l3_infinity_cache_mb == 0): avoid emitting dead DLC bit.
            return has_mall ? cpol_gfx10_11::kDlc : 0;
        case KirCoherency::NON_TEMPORAL:
            return has_dlc_nt
                ? (cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc)
                : cpol_gfx10_11::kSlc;
        case KirCoherency::SYSTEM_COHERENT:
            return cpol_gfx10_11::kGlc
                | cpol_gfx10_11::kSlc
                | (has_dlc_nt ? cpol_gfx10_11::kDlc : 0);
    }
    return 0;
#endif
}

// Derive expected NON_TEMPORAL encoding directly from compiler target macros so
// this header stays valid regardless of whether hix2_arch_spec.h was included
// before hix2_rdna.h (hix2_arch_spec.h is generated by tools/kir/emit.zig and
// verified byte-for-byte in tools/kir/main.zig; emit.zig is intentionally left
// untouched here to avoid conflicting with concurrent PRs).
inline constexpr int kExpectedNontemporalBufAux =
#if defined(__HIPCC__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc;
#else
    cpol_gfx10_11::kSlc;
#endif

#if !defined(__gfx1200__) && !defined(__gfx1201__)
static_assert(
    kir_buf_aux(KirCoherency::NON_TEMPORAL) == kExpectedNontemporalBufAux,
    "KirCoherency::NON_TEMPORAL must match target arch non-temporal encoding");

static_assert(kir_buf_aux(KirCoherency::CACHE_ALL, kArch_gfx1011) == 0);
static_assert(kir_buf_aux(KirCoherency::CACHE_GLOBAL, kArch_gfx1011) == cpol_gfx10_11::kGlc);
static_assert(kir_buf_aux(KirCoherency::BYPASS_L1_KEEP_L2, kArch_gfx1011) == cpol_gfx10_11::kGlc);
static_assert(kir_buf_aux(KirCoherency::BYPASS_L2_STREAM, kArch_gfx1011) == cpol_gfx10_11::kSlc);
static_assert(
    kir_buf_aux(KirCoherency::BYPASS_MALL_KEEP_L2, kArch_gfx1011) == 0,
    "gfx1011 lacks MALL/Infinity Cache; BYPASS_MALL_KEEP_L2 must degrade to 0");
static_assert(kir_buf_aux(KirCoherency::NON_TEMPORAL, kArch_gfx1011) == cpol_gfx10_11::kSlc);
static_assert(
    kir_buf_aux(KirCoherency::SYSTEM_COHERENT, kArch_gfx1011) ==
    (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc));

static_assert(kir_buf_aux(KirCoherency::CACHE_ALL, kArch_gfx1030) == 0);
static_assert(kir_buf_aux(KirCoherency::CACHE_GLOBAL, kArch_gfx1030) == cpol_gfx10_11::kGlc);
static_assert(kir_buf_aux(KirCoherency::BYPASS_L1_KEEP_L2, kArch_gfx1030) == cpol_gfx10_11::kGlc);
static_assert(kir_buf_aux(KirCoherency::BYPASS_L2_STREAM, kArch_gfx1030) == cpol_gfx10_11::kSlc);
static_assert(
    kir_buf_aux(KirCoherency::BYPASS_MALL_KEEP_L2, kArch_gfx1030) == cpol_gfx10_11::kDlc,
    "gfx1030 BYPASS_MALL_KEEP_L2 must emit DLC-only");
static_assert(kir_buf_aux(KirCoherency::NON_TEMPORAL, kArch_gfx1030) == cpol_gfx10_11::kSlc);
static_assert(
    kir_buf_aux(KirCoherency::SYSTEM_COHERENT, kArch_gfx1030) ==
    (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc));

static_assert(kir_buf_aux(KirCoherency::CACHE_ALL, kArch_gfx1100) == 0);
static_assert(kir_buf_aux(KirCoherency::CACHE_GLOBAL, kArch_gfx1100) == cpol_gfx10_11::kGlc);
static_assert(kir_buf_aux(KirCoherency::BYPASS_L1_KEEP_L2, kArch_gfx1100) == cpol_gfx10_11::kGlc);
static_assert(kir_buf_aux(KirCoherency::BYPASS_L2_STREAM, kArch_gfx1100) == cpol_gfx10_11::kSlc);
static_assert(
    kir_buf_aux(KirCoherency::BYPASS_MALL_KEEP_L2, kArch_gfx1100) == cpol_gfx10_11::kDlc,
    "gfx1100 BYPASS_MALL_KEEP_L2 must emit DLC-only");
static_assert(
    kir_buf_aux(KirCoherency::NON_TEMPORAL, kArch_gfx1100) ==
    (cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc));
static_assert(
    kir_buf_aux(KirCoherency::SYSTEM_COHERENT, kArch_gfx1100) ==
    (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc));
#endif

// Exhaustive validity check so out-of-range casts fail at compile time.
constexpr bool kir_is_valid_coherency(KirCoherency pol) {
    switch (pol) {
        case KirCoherency::CACHE_ALL:
        case KirCoherency::CACHE_GLOBAL:
        case KirCoherency::BYPASS_L1_KEEP_L2:
        case KirCoherency::BYPASS_L2_STREAM:
        case KirCoherency::BYPASS_MALL_KEEP_L2:
        case KirCoherency::NON_TEMPORAL:
        case KirCoherency::SYSTEM_COHERENT:
            return true;
    }
    return false;
}

template <KirCoherency Pol>
struct KirUnsupportedCoherency {
    static constexpr bool value = false;
};

// ---------------------------------------------------------------------------
// Hoisted Buffer Resource Creation & Raw Buffer Load / Store Intrinsics
// ---------------------------------------------------------------------------
#if defined(HIX2_RDNA)
__device__ __forceinline__ __amdgpu_buffer_rsrc_t kir_uniform_srsrc(
    uint64_t va,
    uint32_t size_bytes) {
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    uint32_t ub = __builtin_amdgcn_readfirstlane(size_bytes);
    asm volatile("" : "+s"(lo), "+s"(hi), "+s"(ub));
    const uint64_t u_va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>(u_va),
        static_cast<short>(0),
        static_cast<int>(ub),
        static_cast<int>(kir_buf_rsrc_word3()));
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ uint32_t kir_raw_buffer_load_b32(
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    return __builtin_amdgcn_raw_buffer_load_b32(
        rsrc, static_cast<int>(voff), static_cast<int>(soff), kir_buf_aux(Pol));
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ kir_u32x2 kir_raw_buffer_load_b64(
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    return __builtin_amdgcn_raw_buffer_load_b64(
        rsrc, static_cast<int>(voff), static_cast<int>(soff), kir_buf_aux(Pol));
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ kir_u32x4 kir_raw_buffer_load_b128(
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    return __builtin_amdgcn_raw_buffer_load_b128(
        rsrc, static_cast<int>(voff), static_cast<int>(soff), kir_buf_aux(Pol));
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ void kir_raw_buffer_store_b32(
    uint32_t val,
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    __builtin_amdgcn_raw_buffer_store_b32(
        val, rsrc, static_cast<int>(voff), static_cast<int>(soff), kir_buf_aux(Pol));
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ void kir_raw_buffer_store_b64(
    kir_u32x2 val,
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    __builtin_amdgcn_raw_buffer_store_b64(
        val, rsrc, static_cast<int>(voff), static_cast<int>(soff), kir_buf_aux(Pol));
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ void kir_raw_buffer_store_b128(
    kir_u32x4 val,
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    __builtin_amdgcn_raw_buffer_store_b128(
        val, rsrc, static_cast<int>(voff), static_cast<int>(soff), kir_buf_aux(Pol));
}
#else
struct KirHostBufferRsrc {
    uint64_t base_va;
    uint32_t size_bytes;
    uint32_t word3;
};

__device__ __forceinline__ KirHostBufferRsrc kir_uniform_srsrc(
    uint64_t va,
    uint32_t size_bytes) {
    return KirHostBufferRsrc{va, size_bytes, kir_buf_rsrc_word3()};
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ uint32_t kir_raw_buffer_load_b32(
    const KirHostBufferRsrc&,
    uint32_t,
    uint32_t = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    return 0u;
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ kir_u32x2 kir_raw_buffer_load_b64(
    const KirHostBufferRsrc&,
    uint32_t,
    uint32_t = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    return kir_u32x2{0u, 0u};
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ kir_u32x4 kir_raw_buffer_load_b128(
    const KirHostBufferRsrc&,
    uint32_t,
    uint32_t = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
    return kir_u32x4{0u, 0u, 0u, 0u};
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ void kir_raw_buffer_store_b32(
    uint32_t,
    const KirHostBufferRsrc&,
    uint32_t,
    uint32_t = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ void kir_raw_buffer_store_b64(
    kir_u32x2,
    const KirHostBufferRsrc&,
    uint32_t,
    uint32_t = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
}

template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ void kir_raw_buffer_store_b128(
    kir_u32x4,
    const KirHostBufferRsrc&,
    uint32_t,
    uint32_t = 0u) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
}
#endif

// Address-space(1) global 128-bit load honoring every KirCoherency policy identically to
// kir_buf_aux(Pol) across RDNA1 (gfx101x), RDNA2 (gfx103x), and RDNA3 (gfx110x) — zero flat_*.
// Each inline-asm branch declares volatile + "memory" (preventing CSE across intervening stores)
// and drains vmcnt(0) before returning (so consumers never read an uncompleted register).
// Callers needing issue-ahead VMEM overlap should use try_make_srsrc() + kir_raw_buffer_load_b128<Pol>().
template <KirCoherency Pol = KirCoherency::CACHE_ALL>
__device__ __forceinline__ kir_u32x4 kir_global_load_b128(G_CPTR(kir_u32x4) gp) {
    static_assert(kir_is_valid_coherency(Pol), "Unsupported KirCoherency value");
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    constexpr int aux = kir_buf_aux(Pol);
    if constexpr (aux == 0) {
        return *gp;
    } else if constexpr (aux == cpol_gfx10_11::kGlc) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == cpol_gfx10_11::kSlc) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off slc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == cpol_gfx10_11::kDlc) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == (cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc)) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off slc dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc)) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc)) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else {
        static_assert(KirUnsupportedCoherency<Pol>::value, "Unhandled GFX10 KirCoherency aux encoding");
        return *gp;
    }
#elif defined(HIX2_RDNA3)
    constexpr int aux = kir_buf_aux(Pol);
    if constexpr (aux == 0) {
        return *gp;
    } else if constexpr (aux == cpol_gfx10_11::kGlc) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off glc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == cpol_gfx10_11::kSlc) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off slc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == cpol_gfx10_11::kDlc) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == (cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc)) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off slc dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc)) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else if constexpr (aux == (cpol_gfx10_11::kGlc | cpol_gfx10_11::kSlc | cpol_gfx10_11::kDlc)) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(gp) : "memory");
        return v;
    } else {
        static_assert(KirUnsupportedCoherency<Pol>::value, "Unhandled GFX11 KirCoherency aux encoding");
        return *gp;
    }
#else
    return *gp;
#endif
}

// ---------------------------------------------------------------------------
// Global Layout: kir_gl<T, B, D, R, C, Mutable>
//   - Strictly typed with address_space(1) (G_PTR / G_CPTR) -> zero flat_*.
//   - Static dimension value <= 0 means runtime dimension passed in constructor.
//   - Optional cached srsrc hoisted into SGPRs via kir_uniform_srsrc().
// ---------------------------------------------------------------------------
template <
    typename T,
    int B_ = 1,
    int D_ = 1,
    int R_ = -1,
    int C_ = -1,
    bool Mutable_ = false>
struct kir_gl {
    using dtype = T;
    using ptr_type = typename KirConditionalType<G_PTR(T), G_CPTR(T), Mutable_>::type;
    static constexpr int kBatch = B_;
    static constexpr int kDepth = D_;
    static constexpr int kRows = R_;
    static constexpr int kCols = C_;
    static constexpr bool kMutable = Mutable_;
    static constexpr size_t kElemBytes = sizeof(T);

    static constexpr bool kAllDimsStatic = (B_ > 0) && (D_ > 0) && (R_ > 0) && (C_ > 0);
    static constexpr uint64_t kMaxBufferRsrcBytes = 0xFFFFFFFFull;

    static constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
        if (a != 0ull && b > (static_cast<uint64_t>(-1) / a)) {
            out = 0ull;
            return false;
        }
        out = a * b;
        return true;
    }

    static constexpr bool compute_static_fits_srsrc() {
        if (!kAllDimsStatic) return true;
        uint64_t n = 0ull;
        if (!checked_mul_u64(static_cast<uint64_t>(B_), static_cast<uint64_t>(D_), n)) return false;
        if (!checked_mul_u64(n, static_cast<uint64_t>(R_), n)) return false;
        if (!checked_mul_u64(n, static_cast<uint64_t>(C_), n)) return false;
        if (!checked_mul_u64(n, sizeof(T), n)) return false;
        return n <= kMaxBufferRsrcBytes;
    }
    static constexpr bool kStaticFitsSrsrc = compute_static_fits_srsrc();

    static_assert(sizeof(T) > 0u, "kir_gl element type must be complete");
    static_assert(B_ != 0 && D_ != 0 && R_ != 0 && C_ != 0, "kir_gl dims must be >0 or runtime (-1)");

    ptr_type ptr;
    uint32_t b;
    uint32_t d;
    uint32_t r;
    uint32_t c;
    uint64_t row_stride_bytes;
    bool stride_valid;

    __device__ __forceinline__ kir_gl(
        ptr_type p,
        uint32_t b_rt = static_cast<uint32_t>(B_ > 0 ? B_ : 1),
        uint32_t d_rt = static_cast<uint32_t>(D_ > 0 ? D_ : 1),
        uint32_t r_rt = static_cast<uint32_t>(R_ > 0 ? R_ : 1),
        uint32_t c_rt = static_cast<uint32_t>(C_ > 0 ? C_ : 1),
        uint64_t row_stride_elems = 0ull)
        : ptr(p),
          b(B_ > 0 ? static_cast<uint32_t>(B_) : b_rt),
          d(D_ > 0 ? static_cast<uint32_t>(D_) : d_rt),
          r(R_ > 0 ? static_cast<uint32_t>(R_) : r_rt),
          c(C_ > 0 ? static_cast<uint32_t>(C_) : c_rt),
          row_stride_bytes(0ull),
          stride_valid(false) {
        const uint64_t stride_elems = (row_stride_elems > 0ull)
            ? row_stride_elems
            : static_cast<uint64_t>(C_ > 0 ? static_cast<uint32_t>(C_) : c_rt);
        stride_valid = (stride_elems >= static_cast<uint64_t>(c)) &&
                       checked_mul_u64(stride_elems, sizeof(T), row_stride_bytes);
    }

    __device__ __forceinline__ uint64_t byte_offset(
        uint32_t bi,
        uint32_t di,
        uint32_t ri,
        uint32_t ci) const {
        const uint64_t plane_rows = static_cast<uint64_t>(r);
        const uint64_t linear_row = (static_cast<uint64_t>(bi) * d + di) * plane_rows + ri;
        return linear_row * row_stride_bytes + static_cast<uint64_t>(ci) * sizeof(T);
    }

    __device__ __forceinline__ bool checked_total_bytes(uint64_t& out) const {
        if (!stride_valid) {
            out = 0ull;
            return false;
        }
        uint64_t n = 0ull;
        if (!checked_mul_u64(static_cast<uint64_t>(b), static_cast<uint64_t>(d), n)) {
            out = 0ull;
            return false;
        }
        if (!checked_mul_u64(n, static_cast<uint64_t>(r), n)) {
            out = 0ull;
            return false;
        }
        return checked_mul_u64(n, row_stride_bytes, out);
    }

    __device__ __forceinline__ uint64_t total_bytes() const {
        const uint64_t total_rows = static_cast<uint64_t>(b) * d * r;
        return total_rows * row_stride_bytes;
    }

    __device__ __forceinline__ ptr_type at(
        uint32_t bi,
        uint32_t di,
        uint32_t ri,
        uint32_t ci) const {
        const uint64_t va = reinterpret_cast<uint64_t>(ptr) + byte_offset(bi, di, ri, ci);
        return reinterpret_cast<ptr_type>(va);
    }

    // Raw-buffer descriptors carry a 32-bit byte size (max 4 GiB - 1).
    // - Static views exceeding 4 GiB fail at compile time here; split them via
    //   try_make_srsrc(out, slice_offset_bytes, slice_bytes) or make_srsrc(slice_bytes).
    // - Runtime views exceeding 4 GiB (or overflowing 64-bit byte math) fail fast
    //   by returning an OOB-safe zero-size descriptor rather than truncating to 0xFFFFFFFF.
    // - 64-bit load_b128() uses global_load and supports views > 4 GiB directly.
    __device__ __forceinline__ auto make_srsrc() const {
        static_assert(
            !kAllDimsStatic || kStaticFitsSrsrc,
            "kir_gl exceeds 4 GiB-1 buffer descriptor limit; split via try_make_srsrc() or make_srsrc(slice_bytes)");
        uint64_t bytes = 0ull;
        if (!checked_total_bytes(bytes) || bytes > kMaxBufferRsrcBytes) {
            return kir_uniform_srsrc(0ull, 0u);
        }
        return kir_uniform_srsrc(
            reinterpret_cast<uint64_t>(ptr),
            static_cast<uint32_t>(bytes));
    }

    // Explicit <= (4 GiB - 1) slice descriptor starting at ptr (safe for > 4 GiB views),
    // bounded to checked_total_bytes(). Returns an OOB-safe zero-size descriptor if
    // override_bytes == 0, total byte count overflows, or override_bytes exceeds the view.
    __device__ __forceinline__ auto make_srsrc(uint32_t override_bytes) const {
        uint64_t total = 0ull;
        if (override_bytes == 0u || !checked_total_bytes(total) ||
            static_cast<uint64_t>(override_bytes) > total) {
            return kir_uniform_srsrc(0ull, 0u);
        }
        return kir_uniform_srsrc(reinterpret_cast<uint64_t>(ptr), override_bytes);
    }

    // Checked descriptor builder for full views or explicit slices of > 4 GiB tensors.
    // Returns false and writes an OOB-safe zero-size descriptor on overflow, > 4 GiB-1,
    // or out-of-range slice bounds.
    __device__ __forceinline__ bool try_make_srsrc(
        decltype(kir_uniform_srsrc(0ull, 0u))& out,
        uint64_t slice_offset_bytes = 0ull,
        uint64_t slice_bytes = 0ull) const {
        uint64_t total = 0ull;
        if (!checked_total_bytes(total) || slice_offset_bytes > total) {
            out = kir_uniform_srsrc(0ull, 0u);
            return false;
        }
        const uint64_t avail = total - slice_offset_bytes;
        const uint64_t req = (slice_bytes == 0ull) ? avail : slice_bytes;
        const uint64_t base_va = reinterpret_cast<uint64_t>(ptr);
        if (req == 0ull || req > avail || req > kMaxBufferRsrcBytes ||
            base_va > (static_cast<uint64_t>(-1) - slice_offset_bytes)) {
            out = kir_uniform_srsrc(0ull, 0u);
            return false;
        }
        out = kir_uniform_srsrc(base_va + slice_offset_bytes, static_cast<uint32_t>(req));
        return true;
    }

    template <KirCoherency Pol = KirCoherency::CACHE_ALL>
    __device__ __forceinline__ kir_u32x4 load_b128(
        uint32_t bi,
        uint32_t di,
        uint32_t ri,
        uint32_t ci) const {
        const uint64_t va = reinterpret_cast<uint64_t>(ptr) + byte_offset(bi, di, ri, ci);
        G_CPTR(kir_u32x4) gp = reinterpret_cast<G_CPTR(kir_u32x4)>(va);
        return kir_global_load_b128<Pol>(gp);
    }
};

// ---------------------------------------------------------------------------
// Shared Tile Shape & Bank-Conflict-Free Wave32 XOR Swizzle
// ---------------------------------------------------------------------------
template <
    typename T,
    int Rows_,
    int Cols_,
    int AccessBytes_ = 16,
    int PadBytes_ = 0,
    bool Swizzle_ = true,
    int LdsBanks_ = kTargetArch.lds_banks,
    int MaxLdsBytes_ = kTargetArch.lds_per_cu_bytes>
struct kir_st_shape {
    using dtype = T;
    static constexpr int kRows = Rows_;
    static constexpr int kCols = Cols_;
    static constexpr int kAccessBytes = AccessBytes_;
    static constexpr int kPadBytes = PadBytes_;
    static constexpr bool kSwizzle = Swizzle_;
    static constexpr int kLdsBanks = LdsBanks_;
    static constexpr int kBankWidthBytes = 4;
    static constexpr int kRowDataBytes = Cols_ * static_cast<int>(sizeof(T));
    static constexpr int kRowStrideBytes = kRowDataBytes + PadBytes_;
    static constexpr int kChunksPerRow = kRowDataBytes / AccessBytes_;
    static constexpr int kElemsPerChunk = AccessBytes_ / static_cast<int>(sizeof(T));
    static constexpr int kTotalBytes = Rows_ * kRowStrideBytes;
    static constexpr int kSwzBits =
        (kChunksPerRow == 2) ? 1 :
        (kChunksPerRow == 4) ? 2 :
        (kChunksPerRow == 8) ? 3 :
        (kChunksPerRow >= 16) ? 4 : 0;
    static constexpr int kSwzMask = (1 << kSwzBits) - 1;
    // Rows sharing a 128-byte (32 banks * 4 B) bank cycle before rotating XOR phase.
    static constexpr int kRowsPerCycle =
        (kRowStrideBytes >= kLdsBanks * kBankWidthBytes)
            ? 1
            : ((kLdsBanks * kBankWidthBytes) / kRowStrideBytes);

    static_assert(Rows_ > 0 && Cols_ > 0, "kir_st_shape dimensions must be positive");
    static_assert(PadBytes_ >= 0, "kir_st_shape PadBytes_ must be non-negative");
    static_assert(kir_is_valid_vec_bytes<static_cast<size_t>(AccessBytes_)>(), "AccessBytes must be 4, 8, or 16");
    static_assert((AccessBytes_ % static_cast<int>(sizeof(T))) == 0, "AccessBytes must divide sizeof(T)");
    static_assert((kRowDataBytes % AccessBytes_) == 0, "Row byte width must be divisible by AccessBytes");
    static_assert((kRowStrideBytes % AccessBytes_) == 0, "Row stride must stay vector-aligned");
    static_assert(kLdsBanks == 32, "RDNA LDS shape expects 32 banks");
    static_assert(
        !Swizzle_ || (PadBytes_ == 0 && kir_is_pow2<kChunksPerRow>() && kChunksPerRow >= 2),
        "XOR swizzle requires PadBytes==0 and power-of-2 ChunksPerRow >= 2");
    static_assert(
        kTotalBytes <= MaxLdsBytes_,
        "kir_st_shape LDS footprint exceeds kTargetArch.lds_per_cu_bytes");

    __device__ __forceinline__ static constexpr int swizzle_chunk(int row, int chunk) {
        if constexpr (Swizzle_) {
            return chunk ^ ((row / kRowsPerCycle) & kSwzMask);
        } else {
            return chunk;
        }
    }

    __device__ __forceinline__ static constexpr int byte_offset_chunk(int row, int chunk) {
        return row * kRowStrideBytes + swizzle_chunk(row, chunk) * AccessBytes_;
    }

    __device__ __forceinline__ static constexpr int byte_offset(int row, int col) {
        const int col_bytes = col * static_cast<int>(sizeof(T));
        const int chunk = col_bytes / AccessBytes_;
        const int intra = col_bytes % AccessBytes_;
        return byte_offset_chunk(row, chunk) + intra;
    }

    // HipKittens-style loop-invariant swizzled offset prefill (avoids per-K-step XOR/mul VALU).
    template <int NPerThread>
    __device__ __forceinline__ static void prefill_swizzled_offsets(
        uint32_t (&dst_offsets)[NPerThread],
        int base_row,
        int base_chunk,
        int row_step,
        int chunk_step = 0) {
        #pragma unroll
        for (int i = 0; i < NPerThread; ++i) {
            const int r = base_row + i * row_step;
            const int c = base_chunk + i * chunk_step;
            dst_offsets[i] = static_cast<uint32_t>(byte_offset_chunk(r, c));
        }
    }
};

// ---------------------------------------------------------------------------
// Shared Memory Tile & Zero-Cost Subtile View
// ---------------------------------------------------------------------------
template <
    typename T,
    int Rows_,
    int Cols_,
    typename Shape_ = kir_st_shape<T, Rows_, Cols_>>
struct kir_st {
    using dtype = T;
    using shape_type = Shape_;
    static constexpr int kRows = Rows_;
    static constexpr int kCols = Cols_;
    static constexpr int kTotalBytes = Shape_::kTotalBytes;

    static_assert(Shape_::kRows == Rows_ && Shape_::kCols == Cols_, "kir_st shape mismatch");
    static_assert(kTotalBytes <= kTargetArch.lds_per_cu_bytes, "kir_st exceeds CU LDS capacity");
    static_assert((kTotalBytes % 16) == 0, "kir_st byte size must be 16-byte aligned");

    alignas(16) uint8_t storage[kTotalBytes];

    __device__ __forceinline__ uint8_t* raw_bytes() { return storage; }
    __device__ __forceinline__ const uint8_t* raw_bytes() const { return storage; }

    __device__ __forceinline__ T* ptr_at(int row, int col) {
        return reinterpret_cast<T*>(storage + Shape_::byte_offset(row, col));
    }

    __device__ __forceinline__ const T* ptr_at(int row, int col) const {
        return reinterpret_cast<const T*>(storage + Shape_::byte_offset(row, col));
    }

    __device__ __forceinline__ kir_u32x4 load_b128_chunk(int row, int chunk) const {
        static_assert(Shape_::kAccessBytes == 16, "load_b128_chunk requires 16-byte AccessBytes");
        return *reinterpret_cast<const kir_u32x4*>(storage + Shape_::byte_offset_chunk(row, chunk));
    }

    __device__ __forceinline__ void store_b128_chunk(int row, int chunk, const kir_u32x4& v) {
        static_assert(Shape_::kAccessBytes == 16, "store_b128_chunk requires 16-byte AccessBytes");
        *reinterpret_cast<kir_u32x4*>(storage + Shape_::byte_offset_chunk(row, chunk)) = v;
    }

    __device__ __forceinline__ kir_u32x4 load_b128_precomputed(uint32_t byte_off) const {
        return *reinterpret_cast<const kir_u32x4*>(storage + byte_off);
    }

    __device__ __forceinline__ void store_b128_precomputed(uint32_t byte_off, const kir_u32x4& v) {
        *reinterpret_cast<kir_u32x4*>(storage + byte_off) = v;
    }
};

template <typename ParentSt, int SubRows_, int SubCols_>
struct kir_st_subtile {
    using dtype = typename ParentSt::dtype;
    using shape_type = typename ParentSt::shape_type;
    static constexpr int kRows = SubRows_;
    static constexpr int kCols = SubCols_;

    static_assert(SubRows_ > 0 && SubRows_ <= ParentSt::kRows, "subtile rows out of bounds");
    static_assert(SubCols_ > 0 && SubCols_ <= ParentSt::kCols, "subtile cols out of bounds");
    static_assert((ParentSt::kRows % SubRows_) == 0, "subtile rows must divide parent rows");
    static_assert((ParentSt::kCols % SubCols_) == 0, "subtile cols must divide parent cols");

    uint8_t* base;
    int row_origin;
    int col_origin;

    __device__ __forceinline__ dtype* ptr_at(int row, int col) {
        return reinterpret_cast<dtype*>(
            base + shape_type::byte_offset(row_origin + row, col_origin + col));
    }

    __device__ __forceinline__ const dtype* ptr_at(int row, int col) const {
        return reinterpret_cast<const dtype*>(
            base + shape_type::byte_offset(row_origin + row, col_origin + col));
    }
};

template <int SubRows, int SubCols, typename ParentSt>
__device__ __forceinline__ kir_st_subtile<ParentSt, SubRows, SubCols> kir_subtile_inplace(
    ParentSt& parent,
    int tile_row_idx,
    int tile_col_idx) {
    return kir_st_subtile<ParentSt, SubRows, SubCols>{
        parent.raw_bytes(),
        tile_row_idx * SubRows,
        tile_col_idx * SubCols,
    };
}

// ---------------------------------------------------------------------------
// Register Tile & Vector Layout Tags (Wave32 RDNA1/2/3 compute backends)
// ---------------------------------------------------------------------------
struct KirDot2Layout {
    static constexpr int kAtomM = 1;
    static constexpr int kAtomN = 1;
    static constexpr int kAtomK = 2; // 2 FP16 elements packed per uint32 (v_dot2_f32_f16).
    static constexpr bool kRequiresWmma = false;
};

struct KirSdot4Layout {
    static constexpr int kAtomM = 1;
    static constexpr int kAtomN = 1;
    static constexpr int kAtomK = 4; // 4 INT8 elements packed per uint32 (v_dot4_i32_i8 / sudot4).
    static constexpr bool kRequiresWmma = false;
};

struct KirWmma16Layout {
    static constexpr int kAtomM = 16;
    static constexpr int kAtomN = 16;
    static constexpr int kAtomK = 16; // RDNA3+ Wave32 16x16x16 WMMA (lanes 0..15 row 2i, 16..31 row 2i+1).
    static constexpr bool kRequiresWmma = true;

    __device__ __forceinline__ static constexpr int lane_row(int lane, int frag_idx) {
        return (frag_idx << 1) | (lane >> 4);
    }

    __device__ __forceinline__ static constexpr int lane_col(int lane) {
        return lane & 15;
    }
};

template <
    typename T,
    int Rows_,
    int Cols_,
    typename Layout_ = KirDot2Layout>
struct kir_rt {
    using dtype = T;
    using layout_type = Layout_;
    static constexpr int kRows = Rows_;
    static constexpr int kCols = Cols_;
    static constexpr int kAtomsM = Rows_ / Layout_::kAtomM;
    static constexpr int kAtomsN = Cols_ / Layout_::kAtomN;
    static constexpr int kElemsPerAtom =
        Layout_::kRequiresWmma ? 8 : 1; // Wave32 16x16 WMMA C/D holds 8 f32/i32 regs per lane.

    static_assert(Rows_ > 0 && Cols_ > 0, "kir_rt dimensions must be positive");
    static_assert((Rows_ % Layout_::kAtomM) == 0, "kir_rt Rows must divide layout atom M");
    static_assert((Cols_ % Layout_::kAtomN) == 0, "kir_rt Cols must divide layout atom N");
    static_assert(
        !Layout_::kRequiresWmma || kTargetArch.has_wmma_f16,
        "KirWmma16Layout requires kTargetArch.has_wmma_f16 (RDNA3+)");

    T data[kAtomsM][kAtomsN][kElemsPerAtom];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int mi = 0; mi < kAtomsM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < kAtomsN; ++ni) {
                #pragma unroll
                for (int e = 0; e < kElemsPerAtom; ++e) {
                    data[mi][ni][e] = static_cast<T>(0);
                }
            }
        }
    }
};

template <
    typename T,
    int Len_,
    typename Layout_ = KirDot2Layout>
struct kir_rv {
    using dtype = T;
    using layout_type = Layout_;
    static constexpr int kLen = Len_;
    static constexpr int kLanes = kTargetArch.wave_size;
    static constexpr int kElemsPerLane = (Len_ + kLanes - 1) / kLanes;

    static_assert(Len_ > 0, "kir_rv length must be positive");
    static_assert(kLanes == 32, "HIX2-KIR targets Wave32 architectures");
    static_assert((Len_ % kLanes) == 0, "kir_rv length must be divisible by Wave32");

    T data[kElemsPerLane];

    __device__ __forceinline__ void fill(T val) {
        #pragma unroll
        for (int i = 0; i < kElemsPerLane; ++i) {
            data[i] = val;
        }
    }
};

/// 16-byte-aligned transposed shared-memory tile `[K][N]` for Wave32 `sdot4` GEMM/MoE.
/// Producers write along `K` (`store_col_u4` / `store_col_pair`); consumers read 4 contiguous
/// elements along `N` via aligned `ds_read_b128` (`load_vec4`).
template <uint32_t K, uint32_t N>
struct KirTransposedU32Tile {
    static_assert((N % 4u) == 0u, "KirTransposedU32Tile N must be 4-aligned for ds_read_b128");
    alignas(16) uint32_t data[K][N];

    __device__ __forceinline__ void store_col_u4(uint32_t kk, uint32_t col, uint4 v) {
        data[kk + 0u][col] = v.x;
        data[kk + 1u][col] = v.y;
        data[kk + 2u][col] = v.z;
        data[kk + 3u][col] = v.w;
    }

    __device__ __forceinline__ void store_col_pair(uint32_t kk, uint32_t col, uint32_t v0, uint32_t v1) {
        data[kk + 0u][col] = v0;
        data[kk + 1u][col] = v1;
    }

    __device__ __forceinline__ uint2 load_vec2(uint32_t kk, uint32_t col) const {
        return *reinterpret_cast<const uint2*>(&data[kk][col]);
    }

    __device__ __forceinline__ uint4 load_vec4(uint32_t kk, uint32_t col) const {
        return *reinterpret_cast<const uint4*>(&data[kk][col]);
    }
};

/// Row-major M x K u32 tile with padded K stride (default +4) for conflict-free
/// aligned `ds_write_b128` (`store_row_u4`) and `ds_read_b128` (`load_row_u4`).
template <uint32_t M, uint32_t K, uint32_t Pad = 4u>
struct KirRowMajorU32Tile {
    static_assert(((K + Pad) % 4u) == 0u, "KirRowMajorU32Tile stride must be 4-aligned for ds_read_b128");
    alignas(16) uint32_t data[M][K + Pad];

    __device__ __forceinline__ void store_row_u4(uint32_t row, uint32_t kk, uint4 v) {
        *reinterpret_cast<uint4*>(&data[row][kk]) = v;
    }

    __device__ __forceinline__ uint4 load_row_u4(uint32_t row, uint32_t kk) const {
        return *reinterpret_cast<const uint4*>(&data[row][kk]);
    }
};

} // namespace hix2_kir
