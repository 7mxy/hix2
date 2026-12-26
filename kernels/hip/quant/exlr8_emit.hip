// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// EXLR8 v5 Wave32 HIP Kernel Emissions (gfx1011 / gfx1030 / gfx1100).
#include "hix2_kir_exlr8.h"

extern "C" __global__ __launch_bounds__(hix2_kir::kExlr8DequantThreads, 2)
void hix2_exlr8_dequant(Hix2Exlr8DequantArgs args) {
    hix2_kir::exlr8_dequant_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kExlr8GemvThreads, 2)
void hix2_exlr8_gemv(Hix2Exlr8MatmulArgs args) {
    hix2_kir::exlr8_gemv_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kExlr8GemmThreads, 2)
void hix2_exlr8_gemm(Hix2Exlr8MatmulArgs args) {
    hix2_kir::exlr8_gemm_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kExlr8QhealWeightThreads, 2)
void hix2_exlr8_qheal_apply(Hix2Exlr8QhealApplyArgs args) {
    hix2_kir::exlr8_qheal_apply_body(args);
}
