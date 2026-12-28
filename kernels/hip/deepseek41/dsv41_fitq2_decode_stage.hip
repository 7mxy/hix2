#include "hix2_abi.h"
#include "hix2_common.h"

// Copy the descriptor as words and rebase only pointers owned by this page.
// Input signs shared across the layer stay at their original address.
__device__ __forceinline__ void stageFitq2Desc(
    G_PTR(uint64_t) dst, G_CPTR(uint64_t) src, uint64_t page_va,
    uint32_t page_bytes, uint64_t stage_va
) {
    static_assert(sizeof(Hix2FitqDesc) == 8u * sizeof(uint64_t), "FITQ descriptor word count");
#pragma unroll
    for (uint32_t word = 0; word < 8u; ++word) {
        const uint64_t value = src[word];
        const bool relative = word < 4u && stage_va != 0 && value >= page_va && value - page_va < page_bytes;
        dst[word] = relative ? stage_va + (value - page_va) : value;
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_stage_prepare(Hix2Ds41Fitq2DecodeStageArgs args) {
    __shared__ uint32_t count;
    G_CPTR(uint32_t) routes = reinterpret_cast<G_CPTR(uint32_t)>(args.routes_va);
    G_CPTR(Hix2Ds41Fitq2DecodePage) pages = reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va);
    G_PTR(uint32_t) copy_list = reinterpret_cast<G_PTR(uint32_t)>(args.copy_list_va);
    const uint32_t pair = threadIdx.x;
    if (pair == 0) count = 0;
    __syncthreads();
    if (pair < args.pairs) {
        const uint32_t expert = routes[pair];
        bool first = expert < args.experts;
        for (uint32_t previous = 0; previous < pair && first; ++previous) {
            first = routes[previous] != expert;
        }
        if (first) {
            const Hix2Ds41Fitq2DecodePage page = pages[expert];
            uint64_t stage_va = 0;
            if (page.va != 0 && page.bytes <= args.slot_bytes) {
                const uint32_t slot = atomicAdd(&count, 1u);
                if (slot < args.stage_slots) {
                    copy_list[1 + slot] = expert;
                    stage_va = args.scratch_va + static_cast<uint64_t>(slot) * args.slot_bytes;
                }
            }
            const uint64_t desc_offset = static_cast<uint64_t>(expert) * sizeof(Hix2FitqDesc);
            stageFitq2Desc(reinterpret_cast<G_PTR(uint64_t)>(args.staged_w13_va + desc_offset),
                reinterpret_cast<G_CPTR(uint64_t)>(args.source_w13_va + desc_offset), page.va, page.bytes, stage_va);
            stageFitq2Desc(reinterpret_cast<G_PTR(uint64_t)>(args.staged_w2_va + desc_offset),
                reinterpret_cast<G_CPTR(uint64_t)>(args.source_w2_va + desc_offset), page.va, page.bytes, stage_va);
        }
    }
    __syncthreads();
    if (pair == 0) copy_list[0] = count < args.stage_slots ? count : args.stage_slots;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_stage_copy(Hix2Ds41Fitq2DecodeStageArgs args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.copy_list_va);
    if (slot >= copy_list[0]) return;
    G_CPTR(Hix2Ds41Fitq2DecodePage) pages = reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va);
    const Hix2Ds41Fitq2DecodePage page = pages[copy_list[1 + slot]];
    G_CPTR(uint4) source = reinterpret_cast<G_CPTR(uint4)>(page.va);
    G_PTR(uint4) dest = reinterpret_cast<G_PTR(uint4)>(args.scratch_va + static_cast<uint64_t>(slot) * args.slot_bytes);
    const uint32_t vectors = page.bytes / sizeof(uint4);
    const uint32_t stride = gridDim.y * blockDim.x;
    for (uint32_t i = blockIdx.y * blockDim.x + threadIdx.x; i < vectors; i += stride) {
        dest[i] = source[i];
    }
}
