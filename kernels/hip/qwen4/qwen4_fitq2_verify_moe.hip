// Qwen4 FITQ 2.0 MoE verification megakernel entrypoints.
// All implementation lives in qwen4_verify_moe.hip + hix2_qwen4_fitq2_helpers.h
// + hix2_kir_fitq2.h (zero copy-paste). Kept in a separate module so HI2 v6
// qwen4_verify_moe.hsaco is untouched.

#define HIX2_QWEN4_FITQ2_VERIFY_MOE 1
#include "qwen4_verify_moe.hip"
#undef HIX2_QWEN4_FITQ2_VERIFY_MOE
