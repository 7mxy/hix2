// Qwen4 HI2 v7.0 sliced verify megakernel entrypoints.
// All implementation lives in qwen4_megakernel.hip + hix2_qwen4_hi2v7_helpers.h.
// Kept in a separate module so HI2 v5/v6 and FITQ 2.0 hsacos are untouched.

#define HIX2_QWEN4_SHARED_INCLUDE 1
#define HIX2_QWEN4_HI2V7_VERIFY 1
#include "qwen4_megakernel.hip"
#undef HIX2_QWEN4_HI2V7_VERIFY
#undef HIX2_QWEN4_SHARED_INCLUDE

// GDN layer slices (embed + PLE + GDN attention + attn/mlp HC + MoE M1).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_hi2v7, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceGdn, 6u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_hi2v7_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceGdn, 6u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_hi2v7_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceGdn, 8u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_hi2v7_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceGdn, 8u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// QSA layer slices (QSA attention + attn/mlp HC + MoE M1).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_hi2v7, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceQsa, 6u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_hi2v7_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceQsa, 6u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_hi2v7_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceQsa, 8u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_hi2v7_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceQsa, 8u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// LM tail slice (final HC + LM head + argmax).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_hi2v7, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceLm, 6u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_hi2v7_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceLm, 6u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_hi2v7_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceLm, 8u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_hi2v7_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceLm, 8u, false, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}
