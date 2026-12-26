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

__device__ __forceinline__ float fitq2_clamped_relu2_scalar(float v, float clamp_scale) {
    if (v <= 0.0f) return 0.0f;
    const float z = (clamp_scale > 0.0f) ? (clamp_scale * tanhf(v / clamp_scale)) : v;
    return z * z;
}

__device__ __forceinline__ float fitq2_load_clamped_relu2_elem(
    G_CPTR(uint16_t) xp, G_CPTR(uint32_t) sig, uint32_t col, uint32_t k_cols, float clamp_scale) {
    if (col >= k_cols) return 0.0f;
    float v = fitq2_clamped_relu2_scalar(hix2_h_bits2f(xp[col]), clamp_scale);
    if (sig != nullptr) v = hix2_kir::fitq_apply_sign_word(v, sig[col >> 5], col);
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
        const uint2 xv = hix2_kir::fitq_load_h4_bits(xp + col);
        hix2_unpack_h2_word(xv.x, v[0], v[1]);
        hix2_unpack_h2_word(xv.y, v[2], v[3]);
        const uint32_t sw = (apply_sign && sig != nullptr) ? sig[col >> 5] : 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            float val = fitq2_clamped_relu2_scalar(v[i], clamp_scale);
            if (apply_sign && sig != nullptr) val = hix2_kir::fitq_apply_sign_word(val, sw, col + i);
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
    const uint32_t row = static_cast<uint32_t>(blockIdx.x);
    if (row >= args.n_rows) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t k_cols = args.k_cols;
    const uint32_t k_blk = (k_cols + 127u) >> 7;
    const uint32_t stride = (args.x_stride != 0u) ? args.x_stride : k_cols;
    const uint32_t rot_in = (args.rot_in > 1u) ? args.rot_in : 1u;
    float clamp_scale = 0.0f;
    static_assert(sizeof(clamp_scale) == sizeof(args._pad), "clamp_scale bit-cast size");
    __builtin_memcpy(&clamp_scale, &args._pad, sizeof(clamp_scale));

    G_CPTR(uint16_t) xp = reinterpret_cast<G_CPTR(uint16_t)>(args.x_va) + static_cast<uint64_t>(row) * stride;
    G_CPTR(uint32_t) sig = (rot_in > 1u && args.sign_in_va != 0ull)
        ? reinterpret_cast<G_CPTR(uint32_t)>(args.sign_in_va)
        : nullptr;
    G_PTR(uint32_t) out_w = reinterpret_cast<G_PTR(uint32_t)>(args.out_i8_va) +
        (static_cast<uint64_t>(row) * k_cols >> 2);
    G_PTR(float) out_sc_row = reinterpret_cast<G_PTR(float)>(args.out_sc_va) +
        static_cast<uint64_t>(row) * k_blk;
    G_PTR(int32_t) out_sum_row = reinterpret_cast<G_PTR(int32_t)>(args.out_sum_va) +
        static_cast<uint64_t>(row) * k_blk;

    if (rot_in == 1u || rot_in == 128u) {
        for (uint32_t kb = wave; kb < k_blk; kb += 8u) {
            const uint32_t col = kb * 128u + lane * 4u;
            float v[4];
            fitq2_load_clamped_relu2_signed4(xp, sig, col, k_cols, rot_in == 128u, clamp_scale, v);
            if (rot_in == 128u) hix2_kir::fitq_fwht_block_wave32_regs(v, lane, 128u);
            hix2_kir::fitq2_quantize_blk128_wave32(v, out_w, out_sc_row, out_sum_row, kb, col, k_cols, lane);
        }
        return;
    }

    if ((rot_in == 256u || rot_in == 512u || rot_in == 1024u) && (k_cols & (rot_in - 1u)) == 0u) {
        hix2_kir::fitq2_fwht_quant_blk128_wave_cross(
            [&](uint32_t col_base, uint32_t lane_idx, float (&out4)[4]) {
                fitq2_load_clamped_relu2_signed4(xp, sig, col_base + lane_idx * 4u, k_cols, true, clamp_scale, out4);
            },
            out_w, out_sc_row, out_sum_row, k_cols, k_blk, rot_in, tid);
        return;
    }

    extern __shared__ float dyn_lds[];
    hix2_kir::fitq2_fwht_quant_blk128_driver(
        [&](uint32_t c0, uint32_t chunk, float* lds_buf) {
            for (uint32_t i = tid; i < chunk; i += 256u) {
                lds_buf[i] = fitq2_load_clamped_relu2_elem(xp, sig, c0 + i, k_cols, clamp_scale);
            }
        },
        [&](uint32_t col_base, uint32_t, float (&out4)[4]) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                out4[i] = fitq2_load_clamped_relu2_elem(xp, sig, col_base + i, k_cols, clamp_scale);
            }
        },
        dyn_lds, out_w, out_sc_row, out_sum_row, k_cols, rot_in, true, tid);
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
