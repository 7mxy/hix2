// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Unified FITQ 1.x + 2.0 (Morrowmake/fitq) Native Quantized Kernels:
//     - FITQ 1.x: t2, t2p5, t3, t3p5, t4, t5, t6, plain8
//     - FITQ 2.0: fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2, fq2p5,
//                 fq3, fq3p5, fq4, fq4p5, fq5, fq5p5, fq6, v2_plain8.
#include "../../../abi/common/hix2_quant_abi.h"
#include "hix2_kir_fitq2.h"

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq_quant_a8(Hix2FitqQuantA8Args args) {
    hix2_kir::fitq_quant_a8_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq_swiglu_quant_a8(Hix2FitqSwigluQuantA8Args args) {
    hix2_kir::fitq_swiglu_quant_a8_impl(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq_unrot_out(Hix2FitqUnrotOutArgs args) {
    hix2_kir::fitq_unrot_out_impl(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq_moe_unrot_reduce(Hix2FitqMoeUnrotReduceArgs args) {
    hix2_kir::fitq_moe_unrot_reduce_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 4)
void hix2_fitq_splitk_reduce(Hix2V5SplitKReduceArgs args) {
    hix2_kir::kir_splitk_reduce_impl<Hix2V5SplitKReduceArgs, false, true, true>(args);
}

#define HIX2_FITQ1_DEFINE_CODE_KERNELS(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(64, 8) \
void hix2_fitq_##NAME##_gemv_a8(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq_gemv_a8_impl<CODE_ID, 1u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 4) \
void hix2_fitq_##NAME##_gemv_a8_cta_sk4(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq_gemv_a8_impl<CODE_ID, 4u>(args); \
} \
extern "C" __global__ __launch_bounds__(64, 4) \
void hix2_fitq_##NAME##_gemv_a8_grouped(Hix2FitqGemvA8GroupedArgs args) { \
    hix2_kir::fitq_gemv_a8_grouped_impl<CODE_ID, 1u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq_##NAME##_gemv_a8_cta_sk4_grouped(Hix2FitqGemvA8GroupedArgs args) { \
    hix2_kir::fitq_gemv_a8_grouped_impl<CODE_ID, 4u>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq_##NAME##_gemm_a8(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq_gemm_a8_impl<CODE_ID, false>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq_##NAME##_gemm_a8_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq_gemm_a8_impl<CODE_ID, true>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq_##NAME##_gemm_a8_bm16(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq_gemm_a8_impl<CODE_ID, false, 16u>(args); \
} \
extern "C" __global__ __launch_bounds__(128, 2) \
void hix2_fitq_##NAME##_gemm_a8_bm16_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq_gemm_a8_impl<CODE_ID, true, 16u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq_##NAME##_gemm_a8_bm64(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq_gemm_a8_impl<CODE_ID, false, 64u>(args); \
} \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq_##NAME##_gemm_a8_bm64_splitk(Hix2FitqGemmA8Args args) { \
    hix2_kir::fitq_gemm_a8_impl<CODE_ID, true, 64u>(args); \
}

HIX2_FITQ1_DEFINE_CODE_KERNELS(t2, HIX2_FITQ_CODE_T2)
HIX2_FITQ1_DEFINE_CODE_KERNELS(t2p5, HIX2_FITQ_CODE_T2P5)
HIX2_FITQ1_DEFINE_CODE_KERNELS(t3, HIX2_FITQ_CODE_T3)
HIX2_FITQ1_DEFINE_CODE_KERNELS(t3p5, HIX2_FITQ_CODE_T3P5)
HIX2_FITQ1_DEFINE_CODE_KERNELS(t4, HIX2_FITQ_CODE_T4)
HIX2_FITQ1_DEFINE_CODE_KERNELS(t5, HIX2_FITQ_CODE_T5)
HIX2_FITQ1_DEFINE_CODE_KERNELS(t6, HIX2_FITQ_CODE_T6)
HIX2_FITQ1_DEFINE_CODE_KERNELS(plain8, HIX2_FITQ_CODE_PLAIN8)

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq2_quant_a8_blk128(Hix2FitqQuantA8Blk128Args args) {
    hix2_kir::fitq2_quant_a8_blk128_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 4)
void hix2_fitq2_quant_a8_blk128_rot128_1d(Hix2FitqQuantA8Blk128Args args) {
    hix2_kir::kir_quant_a8_blk128_rot128_fast_run<false>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_quant_a8_blk128_rot128_2d(Hix2FitqQuantA8Blk128Args args) {
    hix2_kir::kir_quant_a8_blk128_rot128_fast_run<true>(args);
}

extern "C" __global__ __launch_bounds__(256, 4)
void hix2_fitq2_unrot_quant_a8_blk128_rot128_1d(Hix2FitqUnrotQuantA8Blk128Args args) {
    hix2_kir::kir_unrot_quant_a8_blk128_rot128_run<false>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_fitq2_unrot_quant_a8_blk128_rot128_2d(Hix2FitqUnrotQuantA8Blk128Args args) {
    hix2_kir::kir_unrot_quant_a8_blk128_rot128_run<true>(args);
}

__device__ __forceinline__ float fitq2_clamped_relu2_scalar(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    const float z = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(v / clamp_scale)) : v;
    return z * z;
}

__device__ __forceinline__ float fitq2_load_clamped_relu2_elem(
    G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols, float clamp_scale) {
    if (col >= k_cols) return 0.0f;
    float v = fitq2_clamped_relu2_scalar(hix2_h_bits2f(xp[col]), clamp_scale);
    if (sig != nullptr) v = hix2_apply_sign_word(v, sig[col >> 5], col);
    return v;
}

__device__ __forceinline__ void fitq2_load_clamped_relu2_signed4(
    G_CPTR(uint16_t) xp,
    G_CPTR(uint32_t) sig,
    uint32_t col,
    uint32_t k_cols,
    bool apply_sign,
    float clamp_scale,
    float (&v)[4]) {
    if (col + 3u < k_cols) {
        const uint2 xv = hix2_kir::kir_load_h4_bits(xp + col);
        hix2_unpack_h2_word(xv.x, v[0], v[1]);
        hix2_unpack_h2_word(xv.y, v[2], v[3]);
        const uint32_t sw = (apply_sign && sig != nullptr) ? sig[col >> 5] : 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float val = fitq2_clamped_relu2_scalar(v[i], clamp_scale);
            if (apply_sign && sig != nullptr) val = hix2_apply_sign_word(val, sw, col + i);
            v[i] = val;
        }
    } else {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) v[i] = 0.0f;
    }
}

// Fused Mistral-5 clampedReLU^2 + FITQ 2.0 blk128 activation quant (clamp_scale bit-cast in args._pad).
extern "C" __global__ __launch_bounds__(256, 2)
void hix2_clamped_relu2_fitq2_quant_a8_blk128(Hix2FitqQuantA8Blk128Args args) {
    float clamp_scale = 0.0f;
    static_assert(sizeof(clamp_scale) == sizeof(args._pad), "clamp_scale bit-cast size");
    __builtin_memcpy(&clamp_scale, &args._pad, sizeof(clamp_scale));

    hix2_kir::kir_quant_a8_blk128_run(
        args,
        [&](G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols, bool apply_sign, float (&v)[4]) {
            fitq2_load_clamped_relu2_signed4(xp, sig, col, k_cols, apply_sign, clamp_scale, v);
        },
        [&](G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols) {
            return fitq2_load_clamped_relu2_elem(xp, sig, col, k_cols, clamp_scale);
        });
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq2_swiglu_quant_a8_blk128(Hix2FitqSwigluQuantA8Args args) {
    hix2_kir::fitq2_swiglu_quant_a8_blk128_impl(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_fitq2_clamped_swiglu_quant_a8_blk128(Hix2FitqClampedSwigluQuantA8Args args) {
    hix2_kir::fitq2_swiglu_quant_a8_blk128_impl<true>(args.swiglu, args.limit);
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
    hix2_kir::kir_splitk_reduce_unrot_impl(args);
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

namespace hix2_kir {
inline constexpr int kFitq2Bm64Bn128MinBlocks = kTargetArch.has_wmma_i8 ? 1 : 2;
} // namespace hix2_kir
#define HIX2_FITQ2_BM64_BN128_LB __launch_bounds__(256, hix2_kir::kFitq2Bm64Bn128MinBlocks)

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
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq1p75, HIX2_FITQ_CODE_FQ1P75)
HIX2_FITQ2_DEFINE_CODE_KERNELS(fq2, HIX2_FITQ_CODE_FQ2)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(fq2, HIX2_FITQ_CODE_FQ2)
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
#define HIX2_FITQ2_DEFINE_DENSE_M4_SK4_KERNEL(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_gemv_a8_m4_cta_sk4(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u, 4u>(args); \
}

HIX2_FITQ2_DEFINE_CODE_KERNELS(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_DEFINE_DENSE_M4_SK4_KERNEL(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(v2_plain8, HIX2_FITQ_CODE_V2_PLAIN8)
#define HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_decode_to_i8(Hix2Fitq2DecodeToI8Args args) { \
    hix2_kir::fitq2_decode_to_i8_impl<CODE_ID>(args); \
}

HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq0p5, HIX2_FITQ_CODE_FQ0P5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq0p75, HIX2_FITQ_CODE_FQ0P75)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq1, HIX2_FITQ_CODE_FQ1)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq1p25, HIX2_FITQ_CODE_FQ1P25)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq1p5, HIX2_FITQ_CODE_FQ1P5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq1p75, HIX2_FITQ_CODE_FQ1P75)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq2, HIX2_FITQ_CODE_FQ2)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq2p5, HIX2_FITQ_CODE_FQ2P5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq3, HIX2_FITQ_CODE_FQ3)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq3p5, HIX2_FITQ_CODE_FQ3P5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq4p5, HIX2_FITQ_CODE_FQ4P5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(fq6, HIX2_FITQ_CODE_FQ6)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_DECODE_TO_I8_KERNEL(v4_hi, hix2_kir::kFitq2V4HiId)

extern "C" __global__ HIX2_FITQ2_BM64_BN128_LB
void hix2_fitq2_i8_gemm_a8_bm64_bn128(Hix2Fitq2I8GemmA8Args args) {
    hix2_kir::fitq2_i8_gemm_a8_bm64_bn128_impl<false>(args);
}

extern "C" __global__ HIX2_FITQ2_BM64_BN128_LB
void hix2_fitq2_i8_gemm_a8_bm64_bn128_splitk(Hix2Fitq2I8GemmA8Args args) {
    hix2_kir::fitq2_i8_gemm_a8_bm64_bn128_impl<true>(args);
}

#define HIX2_FITQ2_DEFINE_DENSE_M4_SK8_KERNEL(NAME, CODE_ID) \
extern "C" __global__ __launch_bounds__(256, 2) \
void hix2_fitq2_##NAME##_gemv_a8_m4_cta_sk8(Hix2FitqGemvA8Args args) { \
    hix2_kir::fitq2_gemv_a8_multi_dense_impl<CODE_ID, 4u, 8u>(args); \
}

HIX2_FITQ2_DEFINE_DENSE_M4_SK8_KERNEL(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_DENSE_M4_SK8_KERNEL(v4_hi, hix2_kir::kFitq2V4HiId)
HIX2_FITQ2_DEFINE_DENSE_M4_SK8_KERNEL(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_FITQ2_DEFINE_DENSE_M4_SK8_KERNEL(fq6, HIX2_FITQ_CODE_FQ6)

HIX2_FITQ2_DEFINE_CODE_KERNELS(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_DENSE_M4_SK4_KERNEL(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(v4_lo, hix2_kir::kFitq2V4LoId)
HIX2_FITQ2_DEFINE_CODE_KERNELS(v4_hi, hix2_kir::kFitq2V4HiId)
HIX2_FITQ2_DEFINE_GROUPED_M4_KERNELS(v4_hi, hix2_kir::kFitq2V4HiId)
HIX2_FITQ2_DEFINE_DENSE_M4_SK4_KERNEL(v4_hi, hix2_kir::kFitq2V4HiId)
HIX2_FITQ2_DEFINE_BM64_BN128_KERNELS(v4_hi, hix2_kir::kFitq2V4HiId)

extern "C" __global__ __launch_bounds__(256)
void hix2_fitq2_v4_lo_gemm_a8_bm32_bn64(Hix2FitqGemmA8Args args) {
    hix2_kir::fitq2_gemm_a8_bm32_bn64_v4_impl<hix2_kir::kFitq2V4LoId>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_fitq2_v4_hi_gemm_a8_bm32_bn64(Hix2FitqGemmA8Args args) {
    hix2_kir::fitq2_gemm_a8_bm32_bn64_v4_impl<hix2_kir::kFitq2V4HiId>(args);
}

// High-occupancy M=1 plain8 GEMV: 8 output rows per CTA, 8 Wave32 split-K waves (256 threads).
// Grid: (ceil(r_total/8), m_tokens, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4)
void hix2_fitq2_v2_plain8_gemv_a8_r8_sk8(Hix2FitqGemvA8Args args) {
    const uint32_t rt = static_cast<uint32_t>(blockIdx.x);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y);
    if (pid >= args.m_tokens) return;
    uint32_t xrow = 0u;
    if (args.router_ids_va != 0ull) {
        const int32_t eid = hix2_kir::fitq_resolve_local_eid(
            reinterpret_cast<G_CPTR(int32_t)>(args.router_ids_va)[pid], args.expert_mod);
        if (eid < 0) return;
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
        args.desc_va += static_cast<uint64_t>(eid) * sizeof(Hix2FitqDesc);
    } else {
        xrow = (args.x_src_div > 1u) ? (pid / args.x_src_div) : pid;
    }
    G_CPTR(Hix2FitqDesc) desc = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.desc_va);
    if (desc->code != HIX2_FITQ_CODE_V2_PLAIN8) return;
    const uint32_t r_total = desc->r_total;
    const uint32_t k_cols = desc->k_cols;
    const uint32_t row_base = rt * 8u;
    if (row_base >= r_total || (k_cols & 15u) != 0u) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t kt_sub = lane & 7u;
    const uint32_t r_sub = lane >> 3;
    const uint32_t k_tiles = k_cols >> 4;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t use_slc = hix2_readfirst_u32(args.use_slc);

    G_CPTR(uint4) __restrict__ qdata_v4 = reinterpret_cast<G_CPTR(uint4)>(desc->qdata_va);
    G_CPTR(uint4) __restrict__ xi_v4 = reinterpret_cast<G_CPTR(uint4)>(args.x_i8_va) + static_cast<uint64_t>(xrow) * k_tiles;
    G_CPTR(float) __restrict__ xsc_row = reinterpret_cast<G_CPTR(float)>(args.x_sc_va) + static_cast<uint64_t>(xrow) * k_blk;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint32_t r0 = row_base + r_sub;
    const uint32_t r1 = row_base + 4u + r_sub;
    const bool r0_ok = (r0 < r_total);
    const bool r1_ok = (r1 < r_total);

    for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
        const uint32_t kt0 = kb * 8u;
        const uint32_t kt_end = ((kt0 + 8u) < k_tiles) ? (kt0 + 8u) : k_tiles;
        if (kt_sub < (kt_end - kt0)) {
            const uint32_t kt = kt0 + kt_sub;
            const uint4 xv = xi_v4[kt];
            const float xsc = xsc_row[kb];
            if (r0_ok) {
                const uint4 wv = hix2_load_uint4_slc(qdata_v4 + static_cast<uint64_t>(r0) * k_tiles + kt, use_slc);
                const uint32_t qw[4] = { wv.x ^ 0x80808080u, wv.y ^ 0x80808080u, wv.z ^ 0x80808080u, wv.w ^ 0x80808080u };
                acc0 += static_cast<float>(hix2_kir::fitq_dot16_u4(qw, xv)) * xsc;
            }
            if (r1_ok) {
                const uint4 wv = hix2_load_uint4_slc(qdata_v4 + static_cast<uint64_t>(r1) * k_tiles + kt, use_slc);
                const uint32_t qw[4] = { wv.x ^ 0x80808080u, wv.y ^ 0x80808080u, wv.z ^ 0x80808080u, wv.w ^ 0x80808080u };
                acc1 += static_cast<float>(hix2_kir::fitq_dot16_u4(qw, xv)) * xsc;
            }
        }
    }

    acc0 += hix2_shfl_xor_f32<4>(acc0);
    acc0 += hix2_shfl_xor_f32<2>(acc0);
    acc0 += hix2_shfl_xor_f32<1>(acc0);
    acc1 += hix2_shfl_xor_f32<4>(acc1);
    acc1 += hix2_shfl_xor_f32<2>(acc1);
    acc1 += hix2_shfl_xor_f32<1>(acc1);

    __shared__ float s_red[8][8];
    if (kt_sub == 0u) {
        s_red[wave][r_sub] = acc0;
        s_red[wave][4u + r_sub] = acc1;
    }
    hix2_kir::kir_lds_barrier();

    if (wave == 0u && kt_sub == 0u) {
        const uint32_t out_stride = (args.out_stride != 0u) ? args.out_stride : r_total;
        const uint64_t out_base = static_cast<uint64_t>(pid) * out_stride;
        G_CPTR(float) eff_sc = reinterpret_cast<G_CPTR(float)>(desc->eff_scale_va);
        if (r0_ok) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t wi = 0u; wi < 8u; ++wi) s += s_red[wi][r_sub];
            hix2_kir::fitq_store_elem(args.out_va, out_base + r0, args.out_f32, s * eff_sc[r0]);
        }
        if (r1_ok) {
            float s = 0.0f;
            #pragma unroll
            for (uint32_t wi = 0u; wi < 8u; ++wi) s += s_red[wi][4u + r_sub];
            hix2_kir::fitq_store_elem(args.out_va, out_base + r1, args.out_f32, s * eff_sc[r1]);
        }
    }
}
