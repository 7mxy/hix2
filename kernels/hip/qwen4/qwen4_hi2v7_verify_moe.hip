// Qwen4 HI2 v7.0 MoE verification megakernel entrypoints.
// All implementation lives in qwen4_verify_moe.hip + hix2_qwen4_hi2v7_helpers.h.
// Kept in a separate module so HI2 v6 and FITQ 2.0 verify_moe hsacos are untouched.

#define HIX2_QWEN4_HI2V7_VERIFY_MOE 1
#include "qwen4_verify_moe.hip"
#undef HIX2_QWEN4_HI2V7_VERIFY_MOE
