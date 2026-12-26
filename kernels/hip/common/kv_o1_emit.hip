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

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1LmUpdateThreads)
void hix2_kvo1_landmark_update_kv_block(Hix2KvO1LandmarkUpdateArgs args) {
    hix2_kir::kvo1_landmark_update_kv_block_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1LmScoreThreads)
void hix2_kvo1_landmark_score_i8(Hix2KvO1LandmarkScoreArgs args) {
    hix2_kir::kvo1_landmark_score_i8_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1LmTopkThreads)
void hix2_kvo1_landmark_topk_select(Hix2KvO1LandmarkTopkArgs args) {
    hix2_kir::kvo1_landmark_topk_select_body(args);
}

extern "C" __global__ __launch_bounds__(hix2_kir::kKvO1LmMergeThreads)
void hix2_kvo1_landmark_merge_attn_f16(Hix2KvO1LandmarkMergeArgs args) {
    hix2_kir::kvo1_landmark_merge_attn_f16_body(args);
}
