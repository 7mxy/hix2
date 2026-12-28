// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
#include "../../../abi/common/hix2_quant_abi.h"
#include "hix2_kir_fitq2.h"

extern "C" __global__ __launch_bounds__(128, 2)
void hix2_fitq2_v4_lo_bm16_wave32(Hix2FitqGemmA8Args args) {
    hix2_kir::fitq2_gemm_a8_impl<hix2_kir::kFitq2V4LoId, false, 16u, 0u, true>(args);
}
