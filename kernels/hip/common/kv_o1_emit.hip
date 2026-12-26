// HIX2-KIR Clean-Room O(1) Constant-Memory KV-Cache Kernel Emissions (RDNA1/2/3).
#include "hix2_kir_kv_o1.h"

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1SalThreads)
void hix2_kvo1_salience_score_f32(Hix2KvO1SalienceArgs args) {
    hix2_kir::kvo1_salience_score_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1FwThreads)
void hix2_kvo1_fw_delta_update_f16(Hix2KvO1FwDeltaArgs args) {
    hix2_kir::kvo1_fw_delta_update_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1FwThreads)
void hix2_kvo1_fw_delta_update_kv_block(Hix2KvO1FwDeltaKvBlockArgs args) {
    hix2_kir::kvo1_fw_delta_update_kv_block_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1FwThreads)
void hix2_kvo1_fw_query_fuse_f16(Hix2KvO1FwQueryFuseArgs args) {
    hix2_kir::kvo1_fw_query_fuse_body(args);
}
