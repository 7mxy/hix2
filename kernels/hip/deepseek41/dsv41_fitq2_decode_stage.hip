#include "hix2_kir_fitq2_stage.h"

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_stage_prepare(Hix2Ds41Fitq2DecodeStageArgs args) {
    hix2_kir::prepare_fitq2_decode<false>(args, {});
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_stage_copy(Hix2Ds41Fitq2DecodeStageArgs args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.copy_list_va);
    if (slot < copy_list[0]) hix2_kir::copy_fitq2_decode_page(args, copy_list[1 + slot], slot);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_loan_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    // The opt-in wide bank is adaptive for ordinary batched decode as well
    // as verification. Smaller legacy banks retain their fixed heat order.
    if (args.hot_slots >= 8u && args.hot_slots <= HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS && args.stage.experts <= 512u) {
        hix2_kir::prepare_fitq2_decode<true, true>(args.stage, args);
    } else {
        hix2_kir::prepare_fitq2_decode<true>(args.stage, args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<false>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy_pipelined(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<true>(args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_adaptive_loan_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::prepare_fitq2_decode<true, true>(args.stage, args);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_frequency_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::prepare_fitq2_decode<true, true, true>(args.stage, args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy_gate(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<false, 1>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy_down(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::copy_fitq2_loan<false, 2>(args);
}

// Keep the router's original pair index. This preserves the final top-k
// reduction order and lets the two passes write disjoint rows of one buffer.
extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_partition(Hix2Ds41Fitq2PartitionArgs args) {
    hix2_kir::partition_fitq2_routes(args);
}

// Four sequences, each with an anchor and up to five drafts. The normal
// 128-thread prepare and Qwen4 sorter retain their original contracts.
extern "C" __global__ __launch_bounds__(160)
void hix2_ds41_fitq2_prepare24(Hix2Ds41Fitq2DecodeLoanArgs args) {
    hix2_kir::prepare_fitq2_decode<true, true, false, 160>(args.stage, args);
}

extern "C" __global__ __launch_bounds__(160)
void hix2_ds41_fitq2_group24(Hix2Qwen4MoeGroupSmallMArgs args) {
    hix2_kir::group24_fitq2_routes<160>(args);
}
