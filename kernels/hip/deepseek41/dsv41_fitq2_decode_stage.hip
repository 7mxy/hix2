// HIX2-KIR: DeepSeek-V4.1 FITQ2 decode expert staging and loan cache entrypoints.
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
    if (args.hot_slots == HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS && args.stage.experts <= 512u) {
        hix2_kir::prepare_fitq2_decode<true, true>(args.stage, args);
    } else {
        hix2_kir::prepare_fitq2_decode<true>(args.stage, args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy(Hix2Ds41Fitq2DecodeLoanArgs args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.stage.copy_list_va);
    if (slot < args.stage.stage_slots) {
        if (slot < copy_list[0]) hix2_kir::copy_fitq2_decode_page(args.stage, copy_list[1 + slot], slot);
    } else {
        const uint32_t expert = copy_list[1 + slot];
        if (expert != HIX2_MOE_SKIP_EID) {
            hix2_kir::copy_fitq2_decode_page(args.stage, expert, args.slot_base + slot - args.stage.stage_slots);
        }
    }
}
