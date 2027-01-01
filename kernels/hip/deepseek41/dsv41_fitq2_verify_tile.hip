// SPDX-License-Identifier: Apache-2.0
#include "hix2_kir_ds41_fitq2_verify.h"


#define HIX2_VERIFY_TILE(name, code) \
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10) \
void hix2_ds41_verify_##name(Hix2FitqGemvA8Args args) { \
    hix2_kir::ds41_verify_tile<code>(args); \
}

HIX2_VERIFY_TILE(fq4, HIX2_FITQ_CODE_FQ4)
HIX2_VERIFY_TILE(fq5, HIX2_FITQ_CODE_FQ5)
HIX2_VERIFY_TILE(fq5p5, HIX2_FITQ_CODE_FQ5P5)
HIX2_VERIFY_TILE(fq6, HIX2_FITQ_CODE_FQ6)

// Eight waves decode one distinct block each. Keep the reduction in K order.
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 10)
void hix2_ds41_reuse8_fq4(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ4, 8>(args);
}
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 10)
void hix2_ds41_reuse8_fq5(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ5, 8>(args);
}
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 10)
void hix2_ds41_reuse8_fq5p5(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ5P5, 8>(args);
}
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(256, 10)
void hix2_ds41_reuse8_fq6(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ6, 8>(args);
}

// One CTA covers 32 output channels. Process at most four rows at once,
// including the second half of an eight-entry group when present.


extern "C" __global__ __launch_bounds__(128, 4)
void hix2_ds41_verify_groups_lo(Hix2FitqGemvA8GroupedArgs args) {
    hix2_kir::ds41_verify_groups_lo(args);
}

// Plain8 rows are contiguous in K. Keep the existing eight-lane sum order
// but give a group of eight lanes only two channels instead of eight.
// A weight vector feeds four or up to eight verifier rows before the next K block.


extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 16)
void hix2_ds41_verify_v2_plain8(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_plain8<4, 2>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_ds41_reuse8_v2_plain8(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_plain8<8, 1>(args);
}

// Launch all four-row tiles in one grid. Each workgroup keeps its
// original ordered K reduction and owns disjoint rows of the output.
extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_grid24_fq4(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ4, 4, 24>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_grid24_fq5(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ5, 4, 24>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_grid24_fq5p5(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ5P5, 4, 24>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_grid24_fq6(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ6, 4, 24>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 16)
void hix2_ds41_grid24_v2_plain8(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_plain8<4, 1, 24>(args);
}

// Store the exact signed dot4 operands produced by the packed decoder once,
// in channel tiles of 32. Original packed weights remain available for GEMM.


extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_verify_bytes_fq4(Hix2FitqGemvA8Args args) {
    hix2_kir::verify_bytes<HIX2_FITQ_CODE_FQ4>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_verify_bytes_fq5(Hix2FitqGemvA8Args args) {
    hix2_kir::verify_bytes<HIX2_FITQ_CODE_FQ5>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_verify_bytes_fq5p5(Hix2FitqGemvA8Args args) {
    hix2_kir::verify_bytes<HIX2_FITQ_CODE_FQ5P5>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_verify_bytes_fq6(Hix2FitqGemvA8Args args) {
    hix2_kir::verify_bytes<HIX2_FITQ_CODE_FQ6>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_expand_tile_fq4(Hix2FitqGemvA8Args args) {
    hix2_kir::expand_tile<HIX2_FITQ_CODE_FQ4>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_expand_tile_fq5(Hix2FitqGemvA8Args args) {
    hix2_kir::expand_tile<HIX2_FITQ_CODE_FQ5>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_expand_tile_fq5p5(Hix2FitqGemvA8Args args) {
    hix2_kir::expand_tile<HIX2_FITQ_CODE_FQ5P5>(args);
}

extern "C" __global__ __launch_bounds__(256, 2)
void hix2_ds41_expand_tile_fq6(Hix2FitqGemvA8Args args) {
    hix2_kir::expand_tile<HIX2_FITQ_CODE_FQ6>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_sk4_fq4(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ4, 4, 24, true>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_sk4_fq5(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ5, 4, 24, true>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_sk4_fq5p5(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ5P5, 4, 24, true>(args);
}

extern "C" __global__ KIR_LAUNCH_BOUNDS_W32(128, 10)
void hix2_ds41_sk4_fq6(Hix2FitqGemvA8Args args) {
    hix2_kir::ds41_verify_tile<HIX2_FITQ_CODE_FQ6, 4, 24, true>(args);
}

extern "C" __global__ __launch_bounds__(128, 4)
void hix2_ds41_sk4_groups_lo(Hix2FitqGemvA8GroupedArgs args) {
    hix2_kir::ds41_verify_groups_lo<true>(args);
}
