#include "hix2_abi.h"
#include "hix2_kir_hi2_legacy.h"
#include "hix2_hi2_v5_bn128.h"

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(64)))
#pragma clang diagnostic pop
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void hix2_v5_fwht_quant_i8(Hix2FwhtQuantI8Args args) {
    hix2_kir::kir_hi2_v5_fwht_quant_i8_run(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_fwht_quant_i8_multirow(Hix2FwhtQuantI8Args args) {
    hix2_kir::kir_hi2_v5_fwht_quant_i8_multirow_run(args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_v5_fwht_quant_i8_rot128_128(Hix2FwhtQuantI8Args args) {
    hix2_kir::kir_hi2_v5_fwht_quant_i8_rot128_none_run<128u>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_v5_fwht_quant_i8_rot128_256(Hix2FwhtQuantI8Args args) {
    hix2_kir::kir_hi2_v5_fwht_quant_i8_rot128_none_run<256u>(args);
}

extern "C" __global__ __launch_bounds__(64)
void hix2_v5_unrot_out_128(Hix2UnrotOut128Args args) {
    hix2_kir::kir_hi2_v5_unrot_out_128_run(args);
}

#include "hi2_v5_gemm_emit.hip"
