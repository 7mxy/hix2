// Qwen4 FITQ 2.0 sliced verify & decode megakernel entrypoints.
// All implementation lives in qwen4_megakernel.hip + hix2_kir_fitq2.h (zero copy-paste).
// Each slice stays < 128 KiB to avoid LLVM long-branch s_getpc_b64 s[98:99] trampolines
// and target sgpr <= 96 (2 CTAs/CU = 72 CTAs on gfx1011).

#define HIX2_QWEN4_SHARED_INCLUDE 1
#define HIX2_QWEN4_FITQ2_VERIFY 1
#include "qwen4_megakernel.hip"
#undef HIX2_QWEN4_FITQ2_VERIFY
#undef HIX2_QWEN4_SHARED_INCLUDE

// GDN layer slices (embed + PLE + GDN attention + attn/mlp HC + MoE M1).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_fitq2, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceGdn, 6u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_fitq2_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceGdn, 6u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_fitq2_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceGdn, 8u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_fitq2_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceGdn, 8u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// QSA layer slices (QSA attention + attn/mlp HC + MoE M1).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_fitq2, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceQsa, 6u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_fitq2_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceQsa, 6u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_fitq2_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceQsa, 8u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_fitq2_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceQsa, 8u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// LM tail slice (final HC + LM head + argmax).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_fitq2, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceLm, 6u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_fitq2_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceLm, 6u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_fitq2_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, false, false, true, kSliceLm, 8u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_fitq2_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, false, true, false, true, kSliceLm, 8u, true>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}
