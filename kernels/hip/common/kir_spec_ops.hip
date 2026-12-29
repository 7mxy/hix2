// HIX2-KIR Phase 1: Zero-Sync Wave32 Speculative Verify & Bank Rollback Kernels.
// Targets: <= 96 SGPR, 0v/0s spills, 0B scratch, 0 flat_* on gfx1011 / gfx1030 / gfx1100.

#include "hix2_kir_spec_verify.h"
#include "hix2_kir_mpk_epilogue.h"

extern "C" __global__ __launch_bounds__(256)
void hix2_kir_spec_verify_greedy(Hix2SpecVerifyDesc args) {
    __shared__ hix2_kir::Hix2SpecGreedySmem gsm;
    hix2_kir::spec_verify_greedy_impl(args, static_cast<uint32_t>(threadIdx.x), gsm);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_kir_spec_verify_stochastic(Hix2SpecVerifyDesc args) {
    __shared__ hix2_kir::Hix2SpecVerifySmem sm;
    hix2_kir::spec_verify_stochastic_impl(args, static_cast<uint32_t>(threadIdx.x), sm);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_kir_spec_rollback_copy(Hix2SpecRollbackDesc args) {
    hix2_kir::spec_rollback_copy_impl(args, static_cast<uint32_t>(threadIdx.x));
}

extern "C" __global__ __launch_bounds__(32)
void hix2_kir_mpk_step_epilogue(Hix2MpkStepEpilogueArgs args) {
    hix2_kir::mpk_step_epilogue_impl(args);
}
