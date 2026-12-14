// Qwen4 multi-token MTP verification megakernel entrypoints.
// All implementation lives in qwen4_megakernel.hip via unified templates:
//   qwen4_megakernel_body<IsVerify=true, IS_V6, IS_TP, EnableProfile=false>

#define HIX2_QWEN4_SHARED_INCLUDE 1
#include "qwen4_megakernel.hip"
#undef HIX2_QWEN4_SHARED_INCLUDE

extern "C" __global__ __launch_bounds__(kMegaThreads)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8, 16)))
#else
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_qwen4_verify_megakernel(Hix2Qwen4VerifyLaunchArgs launch_args) {
    qwen4_megakernel_body<true, false, false, false>(launch_args.state_va);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8, 16)))
#else
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_qwen4_verify_megakernel_v6(Hix2Qwen4VerifyLaunchArgs launch_args) {
    qwen4_megakernel_body<true, true, false, false>(launch_args.state_va);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8, 16)))
#else
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_qwen4_verify_megakernel_tp(Hix2Qwen4VerifyLaunchArgs launch_args) {
    qwen4_megakernel_body<true, false, true, false>(launch_args.state_va);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8, 16)))
#else
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_qwen4_verify_megakernel_v6_tp(Hix2Qwen4VerifyLaunchArgs launch_args) {
    qwen4_megakernel_body<true, true, true, false>(launch_args.state_va);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8, 16)))
#else
__attribute__((amdgpu_waves_per_eu(8, 16)))
#endif
void hix2_qwen4_verify_megakernel_v6_tp_prof(Hix2Qwen4VerifyLaunchArgs launch_args) {
    qwen4_megakernel_body<true, true, true, true>(launch_args.state_va);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_verify_attn_slice_v6(Hix2Qwen4VerifySliceArgs slice_args) {
    qwen4_megakernel_body<true, true, false, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_qwen4_verify_attn_slice_v6_tp(Hix2Qwen4VerifySliceArgs slice_args) {
    qwen4_megakernel_body<true, true, true, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}
