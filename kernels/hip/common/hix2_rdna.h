#pragma once
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) && ( \
    defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
#define HIX2_RDNA1 1
#define HIX2_RDNA 1
#elif defined(__HIPCC__) && ( \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
#define HIX2_RDNA2 1
#define HIX2_RDNA 1
#elif defined(__HIPCC__) && ( \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define HIX2_RDNA3 1
#define HIX2_RDNA 1
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hix2 kernels require RDNA1 (gfx1010..gfx1012), RDNA2 (gfx1030..gfx1036), or RDNA3 (gfx1100..gfx1103)"
#endif

#if defined(HIX2_RDNA)
#define G_PTR(T) T __attribute__((address_space(1))) *
#define G_CPTR(T) const T __attribute__((address_space(1))) *
static constexpr bool HIX2_IS_RDNA = true;
__device__ __forceinline__ float hw_rcpf_f32(float x) {
    return __builtin_amdgcn_rcpf(x);
}
__device__ __forceinline__ float hw_bfly_add_dpp_q1_f32(float a, float s) {
    float r;
    asm("v_add_f32_dpp %0, %1, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
        : "=v"(r) : "v"(a), "v"(s));
    return r;
}
__device__ __forceinline__ float hw_bfly_add_dpp_q2_f32(float a, float s) {
    float r;
    asm("v_add_f32_dpp %0, %1, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
        : "=v"(r) : "v"(a), "v"(s));
    return r;
}
#else
#define G_PTR(T) T*
#define G_CPTR(T) const T*
static constexpr bool HIX2_IS_RDNA = false;
__device__ __forceinline__ float hw_rcpf_f32(float x) {
    return 1.0f / x;
}
__device__ __forceinline__ float hw_bfly_add_dpp_q1_f32(float a, float s) {
    return a + s;
}
__device__ __forceinline__ float hw_bfly_add_dpp_q2_f32(float a, float s) {
    return a + s;
}
#endif

__device__ __forceinline__ int sdot4_i8(int32_t a, int32_t b, int32_t c) {
#if defined(HIX2_RDNA2) || defined(__gfx1011__) || defined(__gfx1012__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif defined(__gfx1010__)
    int32_t acc = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
#elif defined(HIX2_RDNA3)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
#error "sdot4_i8 requires RDNA1, RDNA2, or RDNA3"
#else
    return c;
#endif
}

__device__ __forceinline__ uint64_t gpu_wall_clock64() {
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    uint64_t clk;
    asm volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(clk));
    return clk;
#elif defined(HIX2_RDNA3)
    return static_cast<uint64_t>(wall_clock64());
#elif defined(__HIP_DEVICE_COMPILE__)
#error "gpu_wall_clock64 requires RDNA1, RDNA2, or RDNA3"
#else
    return 0ull;
#endif
}

__device__ __forceinline__ float hw_exp2_f32(float x) {
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#elif defined(HIX2_RDNA3)
    float r;
    // GFX11 VALUTransUseHazard: inline-asm TRANS (v_exp_f32) is opaque to LLVM's
    // hazard recognizer; drain VA_VDST before any VALU consumer reads r.
    // Note: __builtin_amdgcn_exp2f causes gfx1100 hix2_decode_megakernel divergence under ROCm 7.14 clang.
    asm("v_exp_f32 %0, %1\n\ts_waitcnt_depctr depctr_va_vdst(0)" : "=v"(r) : "v"(x));
    return r;
#elif defined(__HIP_DEVICE_COMPILE__)
#error "hw_exp2_f32 requires RDNA1, RDNA2, or RDNA3"
#else
    return exp2f(x);
#endif
}

namespace hix2_kir {
// LDS-only workgroup barrier without global L0 invalidate (__syncthreads emits
// buffer_gl0_inv + s_waitcnt_vscnt on RDNA1/2, stalling pure-LDS K-loops).
__device__ __forceinline__ void kir_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}
} // namespace hix2_kir
