#pragma once
// Canonical HIX2-KIR MALL Cache-Policy & Wave32 Register-Budget Primitives (RDNA1/2/3).
//
// Targets:
//   - RDNA1 (gfx1010..gfx1012): no L3/MALL; DLC degrades to cached load; 128 VGPRs @ 8w/SIMD (granule 16).
//   - RDNA2 (gfx1030..gfx1036): Infinity Cache (L3/MALL); 128 VGPRs @ 8w/SIMD (granule 16).
//   - RDNA3 (gfx1100..gfx1103): MALL + GL2; 144 VGPRs @ 10w/SIMD (granule 24).
//
// Anti-elision guards on *_slc / *_nt helpers:
//   Leading `asm volatile("")` prevents branch/LICM/GVN merging of non-temporal
//   and cached loads; trailing `asm volatile("" : "+v"(...))` pins VGPR results
//   so LLVM 23/24 does not fold or drop `slc` on gfx1100 or promote to `s_load`.
//
// Alignment contracts:
//   - kir_load_u32_slc / _dlc / _glc / kir_store_u32_nt: 4-byte aligned G_PTR/G_CPTR (AS1).
//   - kir_load_u32x2_slc: 8-byte aligned G_CPTR(kir_u32x2) (AS1).
//   - kir_load_u32x4_slc: 16-byte aligned G_CPTR(kir_u32x4) (AS1).

#include "hix2_rdna.h"
#include "hix2_arch_spec.h"

#include <stdint.h>

#if defined(HIX2_RDNA1)
#define KIR_ARCH_MAX_WAVES_PER_SIMD 20
#elif defined(HIX2_RDNA2) || defined(HIX2_RDNA3)
#define KIR_ARCH_MAX_WAVES_PER_SIMD 16
#else
#define KIR_ARCH_MAX_WAVES_PER_SIMD 16
#endif

namespace hix2_kir {

using kir_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using kir_u32x4 = uint32_t __attribute__((ext_vector_type(4)));

// ---------------------------------------------------------------------------
// Register-budget helpers derived from hix2_arch_spec.h (zero duplicated specs)
//   hix2_arch_spec.h aliases __gfx1102__/__gfx1103__ to kArch_gfx1101 (1536/24),
//   whereas tools/kir/targets.zig:vgprFileSpec models them as 1024/16. Override
//   only the VGPR file fields here so C++ budgets match checkMallIsaContract().
// ---------------------------------------------------------------------------
constexpr ArchSpec kir_mall_vgpr_arch() {
    ArchSpec spec = kTargetArch;
#if defined(__HIPCC__) && (defined(__gfx1102__) || defined(__gfx1103__))
    spec.vgprs_per_simd = kArch_gfx1030.vgprs_per_simd;
    spec.vgpr_granule = kArch_gfx1030.vgpr_granule;
#endif
    return spec;
}

inline constexpr ArchSpec kKirVgprTargetArch = kir_mall_vgpr_arch();
inline constexpr int kKirArchVgprGran = kKirVgprTargetArch.vgpr_granule;
inline constexpr int kKirDefaultMinWavesPerSimd = (kKirVgprTargetArch.vgprs_per_simd >= 1536) ? 10 : 8;

constexpr int kir_max_vgprs_for_waves(int waves_per_simd, const ArchSpec& arch = kKirVgprTargetArch) {
    if (waves_per_simd <= 0 || arch.vgpr_granule <= 0) return 0;
    const int raw = ((arch.vgprs_per_simd / waves_per_simd) / arch.vgpr_granule) * arch.vgpr_granule;
    return (raw > 256) ? 256 : raw;
}

constexpr int kir_align_vgprs(int vgprs, const ArchSpec& arch = kKirVgprTargetArch) {
    const int clamped = (vgprs < 1) ? 1 : vgprs;
    const int gran = arch.vgpr_granule;
    const int rounded = ((clamped + gran - 1) / gran) * gran;
    return (rounded < gran) ? gran : rounded;
}

constexpr int kir_waves_per_simd_for_vgprs(int vgprs, const ArchSpec& arch = kKirVgprTargetArch) {
    const int alloc = kir_align_vgprs(vgprs, arch);
    const int waves = arch.vgprs_per_simd / alloc;
    return (waves > arch.max_waves_per_simd) ? arch.max_waves_per_simd : waves;
}

inline constexpr int kKirArchMaxVgprs = kir_max_vgprs_for_waves(kKirDefaultMinWavesPerSimd, kKirVgprTargetArch);

static_assert(kKirVgprTargetArch.max_waves_per_simd == KIR_ARCH_MAX_WAVES_PER_SIMD, "KIR_ARCH_MAX_WAVES_PER_SIMD mismatch");
static_assert(kArch_gfx1011.vgpr_granule == 16 && kir_max_vgprs_for_waves(8, kArch_gfx1011) == 128);
static_assert(kArch_gfx1030.vgpr_granule == 16 && kir_max_vgprs_for_waves(8, kArch_gfx1030) == 128);
static_assert(kArch_gfx1100.vgpr_granule == 24 && kir_max_vgprs_for_waves(10, kArch_gfx1100) == 144);
#if defined(__HIPCC__) && (defined(__gfx1102__) || defined(__gfx1103__))
static_assert(kKirArchVgprGran == 16 && kKirArchMaxVgprs == 128 && kKirDefaultMinWavesPerSimd == 8);
#endif

// ---------------------------------------------------------------------------
// Non-temporal / streaming SLC loads (async issue-ahead; guarded for LLVM 23/24)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t kir_load_u32_slc(G_CPTR(uint32_t) __restrict__ p) {
#if defined(HIX2_RDNA)
    asm volatile("");
    uint32_t v = __builtin_nontemporal_load(p);
    asm volatile("" : "+v"(v));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ kir_u32x2 kir_load_u32x2_slc(G_CPTR(kir_u32x2) __restrict__ p) {
#if defined(HIX2_RDNA)
    asm volatile("");
    const kir_u32x2 v = __builtin_nontemporal_load(p);
    uint32_t v0 = v[0];
    uint32_t v1 = v[1];
    asm volatile("" : "+v"(v0), "+v"(v1));
    return kir_u32x2{v0, v1};
#else
    return *p;
#endif
}

__device__ __forceinline__ kir_u32x4 kir_load_u32x4_slc(G_CPTR(kir_u32x4) __restrict__ p) {
#if defined(HIX2_RDNA)
    asm volatile("");
    const kir_u32x4 v = __builtin_nontemporal_load(p);
    uint32_t v0 = v[0];
    uint32_t v1 = v[1];
    uint32_t v2 = v[2];
    uint32_t v3 = v[3];
    asm volatile("" : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3));
    return kir_u32x4{v0, v1, v2, v3};
#else
    return *p;
#endif
}

// ---------------------------------------------------------------------------
// DLC-only (bypass MALL, keep L2) and GLC+DLC coherent synchronous scalar loads
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t kir_load_u32_dlc(G_CPTR(uint32_t) p) {
#if defined(HIX2_RDNA2)
    if constexpr (kTargetArch.l3_infinity_cache_mb > 0) {
        uint32_t v;
        asm volatile(
            "global_load_dword %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(p) : "memory");
        return v;
    }
    return *p;
#elif defined(HIX2_RDNA3)
    if constexpr (kTargetArch.l3_infinity_cache_mb > 0) {
        uint32_t v;
        asm volatile(
            "global_load_b32 %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(p) : "memory");
        return v;
    }
    return *p;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t kir_load_u32_glc(G_CPTR(uint32_t) p) {
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    uint32_t v;
    asm volatile(
        "global_load_dword %0, %1, off glc dlc\n\ts_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(p) : "memory");
    return v;
#elif defined(HIX2_RDNA3)
    uint32_t v;
    asm volatile(
        "global_load_b32 %0, %1, off glc dlc\n\ts_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

// ---------------------------------------------------------------------------
// Non-temporal streaming store (evict-first / bypass cache pollution)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void kir_store_u32_nt(G_PTR(uint32_t) __restrict__ p, uint32_t v) {
#if defined(HIX2_RDNA)
    asm volatile("" : "+v"(v));
    __builtin_nontemporal_store(v, p);
    asm volatile("" ::: "memory");
#else
    *p = v;
#endif
}

} // namespace hix2_kir

#define KIR_ARCH_VGPR_GRAN (::hix2_kir::kKirArchVgprGran)
#define KIR_ARCH_MAX_VGPRS (::hix2_kir::kKirArchMaxVgprs)

#if defined(HIX2_RDNA)
// Sets max threads/WG and min waves/SIMD without capping max below hardware ceiling.
#define KIR_LAUNCH_BOUNDS_W32(threads, min_waves) \
    __launch_bounds__(threads)                    \
    __attribute__((amdgpu_waves_per_eu(min_waves, KIR_ARCH_MAX_WAVES_PER_SIMD)))
#else
#define KIR_LAUNCH_BOUNDS_W32(threads, min_waves) __launch_bounds__(threads)
#endif
