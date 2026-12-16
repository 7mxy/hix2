// Qwen4 multi-token MTP verification megakernel entrypoints.
// All implementation lives in qwen4_megakernel.hip via unified templates:
//   qwen4_megakernel_body<IsVerify=true, IS_V6, IS_TP, EnableProfile=false>

#define HIX2_QWEN4_SHARED_INCLUDE 1
#include "qwen4_megakernel.hip"
#undef HIX2_QWEN4_SHARED_INCLUDE

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, false, false, false, false, kSliceAll, 6u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_v6, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, true, false, false, false, kSliceAll, 6u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_tp, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, false, true, false, false, kSliceAll, 6u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_v6_tp, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, true, true, false, false, kSliceAll, 6u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_v6_tp_prof, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, true, true, true, false, kSliceAll, 6u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_v6_m8, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, true, false, false, false, kSliceAll, 8u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_v6_tp_m8, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, true, true, false, false, kSliceAll, 8u>(launch_args.state_va);
}

HIX2_QWEN4_MEGA_KERNEL_GFX11(hix2_qwen4_verify_megakernel_v6_tp_prof_m8, Hix2Qwen4VerifyLaunchArgs, launch_args) {
    qwen4_megakernel_body<true, true, true, true, false, kSliceAll, 8u>(launch_args.state_va);
}

// General fallback slice (handles any layer mix; used only when a model's layer 0
// is not GDN or a QSA layer carries PLE).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_attn_slice_v6, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceAll, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_attn_slice_v6_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceAll, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_attn_slice_v6_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceAll, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_attn_slice_v6_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceAll, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// GDN layer slices (embed + PLE + GDN attention + attn/mlp HC + MoE M1).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceGdn, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceGdn, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_prof, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, true, true, kSliceGdn, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_tp_prof, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, true, true, kSliceGdn, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceGdn, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceGdn, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_prof_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, true, true, kSliceGdn, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_gdn_slice_v6_tp_prof_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, true, true, kSliceGdn, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// QSA layer slices (QSA attention + attn/mlp HC + MoE M1).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceQsa, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceQsa, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_prof, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, true, true, kSliceQsa, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_tp_prof, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, true, true, kSliceQsa, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceQsa, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceQsa, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_prof_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, true, true, kSliceQsa, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_qsa_slice_v6_tp_prof_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, true, true, kSliceQsa, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

// LM tail slice (final HC + LM head + argmax).
HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceLm, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_tp, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceLm, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_prof, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, true, true, kSliceLm, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_tp_prof, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, true, true, kSliceLm, 6u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, false, true, kSliceLm, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_tp_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, false, true, kSliceLm, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_prof_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, false, true, true, kSliceLm, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}

HIX2_QWEN4_MEGA_KERNEL(hix2_qwen4_verify_lm_slice_v6_tp_prof_m8, Hix2Qwen4VerifySliceArgs, slice_args) {
    qwen4_megakernel_body<true, true, true, true, true, kSliceLm, 8u>(slice_args.state_va, slice_args.layer_idx, slice_args.flags);
}
