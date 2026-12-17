// HIX2-KIR MXFP4 (E2M1 + UE8M0/32) & MXFP8 (E4M3 + UE8M0/32, E4M3/16, FP16) Kernels.
//
// Kernel wrappers are deterministically emitted into `mxfp_gemm_emit.hip` by
// `tools/kir/emit.zig` (`kir emit --check`).

#include "hix2_abi.h"
#include "hix2_kir_mxfp.h"

#include "mxfp_gemm_emit.hip"
