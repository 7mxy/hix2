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

// Use a separate namespace in the tag so switching back to a fixed heat
// order cannot reuse an adaptive slot belonging to a different expert.
__device__ __forceinline__ uint64_t adaptiveLoanGeneration(uint64_t generation) {
    // Low 9 bits identify the expert, next 8 hold its saturating idle age.
    constexpr uint64_t generation_mask = (1ull << 46u) - 1u;
    return (1ull << 63u) | ((generation & generation_mask) << 17u);
}

template <bool HasLoan, bool AdaptiveLoan = false>
__device__ __forceinline__ void prepareFitq2Decode(const Hix2Ds41Fitq2DecodeStageArgs& args,
                                                  const Hix2Ds41Fitq2DecodeLoanArgs& loan) {
    __shared__ uint32_t count;
    G_CPTR(uint32_t) routes = reinterpret_cast<G_CPTR(uint32_t)>(args.routes_va);
    G_CPTR(Hix2Ds41Fitq2DecodePage) pages = reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va);
    G_PTR(uint32_t) copy_list = reinterpret_cast<G_PTR(uint32_t)>(args.copy_list_va);
    const uint32_t pair = threadIdx.x;
    if (pair == 0) count = 0;
    __shared__ uint32_t adaptive_ids[HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS];
    if constexpr (AdaptiveLoan) {
        __shared__ uint32_t candidates[HIX2_DS41_FITQ2_STAGE_MAX_PAIRS];
        uint32_t candidate = HIX2_MOE_SKIP_EID;
        if (pair < args.pairs) {
            const uint32_t expert = routes[pair];
            if (expert < args.experts && pages[expert].va != 0 && pages[expert].bytes <= args.slot_bytes)
                candidate = expert;
        }
        candidates[pair] = candidate;
        __syncthreads();
        // One lane per cache slot. Protect hits before ranking victims.
        // A larger priority evicts first. Slot index breaks ties.
        __shared__ uint32_t priority[HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS];
        __shared__ uint32_t misses[HIX2_DS41_FITQ2_STAGE_MAX_PAIRS];
        G_PTR(uint64_t) tags = reinterpret_cast<G_PTR(uint64_t)>(loan.tags_va);
        const uint64_t generation = adaptiveLoanGeneration(loan.generation);
        if (pair < loan.hot_slots) {
            const uint64_t tag = tags[pair];
            const uint32_t id = tag & 511u;
            const uint32_t age = (tag >> 9u) & 255u;
            const bool valid = (tag & ~0x1ffffull) == generation;
            bool hit = false;
            if (valid) {
                for (uint32_t i = 0; i < args.pairs; ++i)
                    hit |= candidates[i] == id;
            }
            adaptive_ids[pair] = hit ? id : HIX2_MOE_SKIP_EID;
            priority[pair] = hit ? 0u : valid ? age + 1u : 257u;
            if (valid && !hit && age < 255u) tags[pair] = tag + 512ull;
        }
        __syncthreads();
        if (pair < args.pairs) {
            bool miss = candidate != HIX2_MOE_SKIP_EID;
            for (uint32_t slot = 0; slot < loan.hot_slots && miss; ++slot)
                miss = adaptive_ids[slot] != candidate;
            for (uint32_t prev = 0; prev < pair && miss; ++prev)
                miss = candidates[prev] != candidate;
            misses[pair] = miss ? candidate : HIX2_MOE_SKIP_EID;
        }
        __syncthreads();
        if (pair < loan.hot_slots && priority[pair] != 0u) {
            uint32_t rank = 0;
            for (uint32_t i = 0; i < loan.hot_slots; ++i)
                rank += priority[i] > priority[pair] || (priority[i] == priority[pair] && i < pair);
            for (uint32_t i = 0; i < args.pairs; ++i) {
                if (misses[i] == HIX2_MOE_SKIP_EID) continue;
                if (rank == 0) {
                    adaptive_ids[pair] = misses[i];
                    break;
                }
                --rank;
            }
        }
    }
    if constexpr (HasLoan) {
        if (pair < loan.hot_slots) {
            copy_list[1 + args.stage_slots + pair] = HIX2_MOE_SKIP_EID;
        }
    }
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
                if constexpr (HasLoan) {
                    G_PTR(uint64_t) tags = reinterpret_cast<G_PTR(uint64_t)>(loan.tags_va);
                    for (uint32_t i = 0; i < loan.hot_slots; ++i) {
                        const uint32_t hot_expert = AdaptiveLoan ? adaptive_ids[i] : loan.hot_ids[i];
                        if (expert == hot_expert) {
                            stage_va = args.scratch_va + static_cast<uint64_t>(loan.slot_base + i) * args.slot_bytes;
                            const uint64_t tag = AdaptiveLoan ? adaptiveLoanGeneration(loan.generation) | expert : loan.generation;
                            const uint64_t previous = tags[i];
                            const uint64_t identity = AdaptiveLoan ? previous & ~(255ull << 9u) : previous;
                            if (previous != tag) tags[i] = tag; // reset age on a hit
                            if (identity != tag) copy_list[1 + args.stage_slots + i] = expert;
                        }
                    }
                }
                if (stage_va == 0) {
                    const uint32_t slot = atomicAdd(&count, 1u);
                    if (slot < args.stage_slots) {
                        copy_list[1 + slot] = expert;
                        stage_va = args.scratch_va + static_cast<uint64_t>(slot) * args.slot_bytes;
                    }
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

__device__ __forceinline__ void copyFitq2DecodePage(const Hix2Ds41Fitq2DecodeStageArgs& args,
                                                   uint32_t expert, uint32_t slot) {
    G_CPTR(Hix2Ds41Fitq2DecodePage) pages = reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va);
    const Hix2Ds41Fitq2DecodePage page = pages[expert];
    G_CPTR(uint4) source = reinterpret_cast<G_CPTR(uint4)>(page.va);
    G_PTR(uint4) dest = reinterpret_cast<G_PTR(uint4)>(args.scratch_va + static_cast<uint64_t>(slot) * args.slot_bytes);
    const uint32_t vectors = page.bytes / sizeof(uint4);
    const uint32_t stride = gridDim.y * blockDim.x;
    for (uint32_t i = blockIdx.y * blockDim.x + threadIdx.x; i < vectors; i += stride) {
        dest[i] = source[i];
    }
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_stage_prepare(Hix2Ds41Fitq2DecodeStageArgs args) {
    prepareFitq2Decode<false>(args, {});
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_stage_copy(Hix2Ds41Fitq2DecodeStageArgs args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.copy_list_va);
    if (slot < copy_list[0]) copyFitq2DecodePage(args, copy_list[1 + slot], slot);
}

extern "C" __global__ __launch_bounds__(128)
void hix2_ds41_fitq2_decode_loan_prepare(Hix2Ds41Fitq2DecodeLoanArgs args) {
    if (args.hot_slots == HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS && args.stage.experts <= 512u) {
        prepareFitq2Decode<true, true>(args.stage, args);
    } else {
        prepareFitq2Decode<true>(args.stage, args);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_fitq2_decode_loan_copy(Hix2Ds41Fitq2DecodeLoanArgs args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.stage.copy_list_va);
    if (slot < args.stage.stage_slots) {
        if (slot < copy_list[0]) copyFitq2DecodePage(args.stage, copy_list[1 + slot], slot);
    } else {
        const uint32_t expert = copy_list[1 + slot];
        if (expert != HIX2_MOE_SKIP_EID) {
            copyFitq2DecodePage(args.stage, expert, args.slot_base + slot - args.stage.stage_slots);
        }
    }
}
