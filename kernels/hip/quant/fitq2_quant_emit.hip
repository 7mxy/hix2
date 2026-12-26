// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   FITQ 2.0 (Morrowmake/fitq) Native Quantized Kernels
//   (fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2, fq2p5, fq3, fq3p5,
//    fq4, fq4p5, fq5, fq5p5, fq6, v2_plain8).
#include "../../../abi/common/hix2_quant_abi.h"
#include "hix2_kir_fitq2.h"

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq2_quant_a8_blk128(Hix2FitqQuantA8Blk128Args args) {
    hix2_kir::fitq2_quant_a8_blk128_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq2_swiglu_quant_a8_blk128(Hix2FitqSwigluQuantA8Args args) {
    hix2_kir::fitq2_swiglu_quant_a8_blk128_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq2_swiglu_quant_a8_blk128_dual(Hix2FitqSwigluDualQuantA8Args args) {
    hix2_kir::fitq2_swiglu_quant_a8_blk128_dual_impl(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_unrot_out(Hix2FitqUnrotOutArgs args) {
    hix2_kir::fitq_unrot_out_impl(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_moe_unrot_reduce(Hix2FitqMoeUnrotReduceArgs args) {
    hix2_kir::fitq_moe_unrot_reduce_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 4)
void hix2_fitq2_splitk_reduce(Hix2V5SplitKReduceArgs args) {
    hix2_kir::kir_splitk_reduce_impl<Hix2V5SplitKReduceArgs, false, true, true>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_splitk_reduce_unrot(Hix2FitqSplitKReduceUnrotArgs args) {
    hix2_kir::fitq2_splitk_reduce_unrot_impl(args);
}

#define HIX2_FITQ2_DEFINE_CODE_KERNELS(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(64, 8) \
void hix2_fitq2_##NAME##_gemv_a8(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq2_gemv_a8_impl<CODE_ID, 1u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void hix2_fitq2_##NAME##_gemv_a8_cta_sk4(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq2_gemv_a8_impl<CODE_ID, 4u>(args); \
} \
extern "C" __global__ __launch_bounds__(64, 4) \
void hix2_fitq2_##NAME##_gemv_a8_m4(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u>(args); \
} \
extern "C" __global__ __launch_bounds__(64, 4) \
void hix2_fitq2_##NAME##_gemv_a8_m8(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq2_gemv_a8_multi_dense_impl<CODE_ID, 8u>(args); \
} \
extern "C" __global__ __launch_bounds__(64, 4) \
void hix2_fitq2_##NAME##_gemv_a8_grouped(Hix2FitqGemvA8GroupedArgs args) { \
    hix2_kir::fitq2_gemv_a8_grouped_impl<CODE_ID, 1u, 8u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_grouped(Hix2FitqGemvA8GroupedArgs args) { \
    hix2_kir::fitq2_gemv_a8_grouped_impl<CODE_ID, 4u, 8u>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq2_##NAME##_gemm_a8(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, false>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq2_##NAME##_gemm_a8_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, true>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq2_##NAME##_gemm_a8_bm16(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, false, 16u>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq2_##NAME##_gemm_a8_bm16_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, true, 16u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_gemm_a8_bm64(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, false, 64u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_gemm_a8_bm64_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, true, 64u>(args); \
}

#define HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(64, 4) \
void hix2_fitq2_##NAME##_gemv_a8_grouped_m4(Hix2FitqGemvA8GroupedArgs args) { \
    hix2_kir::fitq2_gemv_a8_grouped_impl<CODE_ID, 1u, 4u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_gemv_a8_cta_sk4_grouped_m4(Hix2FitqGemvA8GroupedArgs args) { \
    hix2_kir::fitq2_gemv_a8_grouped_impl<CODE_ID, 4u, 4u>(args); \
}

#if defined(HIX2_RDNA3)
#define HIX2_FITQ2_BM64_BN128_LB __launch_bounds__(256)
#else
#define HIX2_FITQ2_BM64_BN128_LB __launch_bounds__(256, 2)
#endif

#define HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(NAME, CODE_ID) \
extern "C" __global__ HIX2_FITQ2_BM64_BN128_LB \
void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, false, 64u, 128u>(args); \
} \
extern "C" __global__ HIX2_FITQ2_BM64_BN128_LB \
void hix2_fitq2_##NAME##_gemm_a8_bm64_bn128_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq2_gemm_a8_impl<CODE_ID, true, 64u, 128u>(args); \
}

HIX2_FITQ2_DEFINE_CODE_KERNELS(fq0p5, HIX2_FITQ_CODE_FQ0P5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq0p75, HIX2_FITQ_CODE_FQ0P75)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq1, HIX2_FITQ_CODE_FQ1)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq1p25, HIX2_FITQ_CODE_FQ1P25)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq1p5, HIX2_FITQ_CODE_FQ1P5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq1p75, HIX2_FITQ_CODE_FQ1P75)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq2, HIX2_FITQ_CODE_FQ2)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq2p5, HIX2_FITQ_CODE_FQ2P5)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq2p5, HIX2_FITQ_CODE_FQ2P5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq3, HIX2_FITQ_CODE_FQ3)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq3, HIX2_FITQ_CODE_FQ3)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq3p5, HIX2_FITQ_CODE_FQ3P5)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq3p5, HIX2_FITQ_CODE_FQ3P5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_DEFINE_CODE_KERNELS(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_DEFINE_CODE_KERNELS(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_CODE_KERNELS(v4_hi, hix2_kir::kFitq2V4HiId)
HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(v4_hi, hix2_kir::kFitq2V4HiId)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(v4_hi, hix2_kir::kFitq2V4HiId)
