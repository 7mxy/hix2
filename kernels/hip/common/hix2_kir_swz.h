#pragma once
// HIX2-KIR Minimal Wave32 ds_swizzle Primitives (zero HIP-runtime dependency).
//
// Safe under both full ROCm/HIP compiles and `-nogpuinc -nogpulib` offline
// AMDGCN compiles (e.g. `hix2_quant_compute.h` / `preprocess_rows.hip`).

#include "hix2_arch_spec.h"

#include <stdint.h>

#if !defined(__HIPCC__) && !defined(__HIP__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__AMDGCN__)
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

namespace hix2_kir {

inline constexpr int kWaveSize = kTargetArch.wave_size;
static_assert(kWaveSize == 32, "hix2_kir_swz.h requires Wave32 targets");

template <int Mask>
__device__ __forceinline__ int shfl_xor_i32_swz(int v) {
    static_assert(Mask >= 1 && Mask < kWaveSize && ((Mask & (Mask - 1)) == 0),
                  "Mask must be pow2 < 32");
#if defined(HIX2_RDNA) || defined(__AMDGCN__)
    return __builtin_amdgcn_ds_swizzle(v, (Mask << 10) | 0x1F);
#else
    return v;
#endif
}

template <int Mask>
__device__ __forceinline__ uint32_t shfl_xor_u32_swz(uint32_t v) {
    return static_cast<uint32_t>(shfl_xor_i32_swz<Mask>(static_cast<int>(v)));
}

template <int Mask>
__device__ __forceinline__ float shfl_xor_f32_swz(float v) {
    return __builtin_bit_cast(float, shfl_xor_i32_swz<Mask>(__builtin_bit_cast(int, v)));
}

} // namespace hix2_kir
