#pragma once
// HIX2-KIR Wave32 DeepSeek-V4.1 FITQ2 decode expert staging and loan cache op.
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch
// #ifdefs, zero scratch, deterministic route/cache victim selection, and exact
// descriptor word rebasing for page-owned pointers.

#include "hix2_abi.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_rdna.h"

#include <stdint.h>

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "FITQ2 decode stage requires Wave32 target");

// Copy the descriptor as words and rebase only pointers owned by this page.
// Input signs shared across the layer stay at their original address.
__device__ __forceinline__ void stage_fitq2_desc(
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
__device__ __forceinline__ uint64_t adaptive_loan_generation(uint64_t generation) {
    // Low 9 bits identify the expert, next 8 hold its saturating idle age.
    constexpr uint64_t generation_mask = (1ull << 46u) - 1u;
    return (1ull << 63u) | ((generation & generation_mask) << 17u);
}

template <bool HasLoan, bool AdaptiveLoan = false, bool Frequency = false, uint32_t Threads = HIX2_DS41_FITQ2_STAGE_MAX_PAIRS>
__device__ __forceinline__ void prepare_fitq2_decode(const Hix2Ds41Fitq2DecodeStageArgs& args,
                                                  const Hix2Ds41Fitq2DecodeLoanArgs& loan) {
    __shared__ uint32_t count;
    G_CPTR(uint32_t) routes = reinterpret_cast<G_CPTR(uint32_t)>(args.routes_va);
    G_CPTR(Hix2Ds41Fitq2DecodePage) pages = reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va);
    G_PTR(uint32_t) copy_list = reinterpret_cast<G_PTR(uint32_t)>(args.copy_list_va);
    const uint32_t pair = threadIdx.x;
    if (pair == 0) count = 0;
    __shared__ uint32_t adaptive_ids[HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS];
    if constexpr (AdaptiveLoan) {
        __shared__ uint32_t candidates[Threads];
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
        __shared__ uint32_t misses[Threads];
        G_PTR(uint64_t) tags = reinterpret_cast<G_PTR(uint64_t)>(loan.tags_va);
        const uint64_t generation = adaptive_loan_generation(loan.generation);
        // The frequency variant has one extra counter per possible local ID
        // after the 24 tags. Count a page once per turn, independent of
        // duplicates across speculative rows. Never count a fixed VRAM page.
        __shared__ uint32_t scores[512];
        if constexpr (Frequency) {
            for (uint32_t i = pair; i < 512u; i += Threads)
                scores[i] = 0u;
            __syncthreads();
            bool first = candidate != HIX2_MOE_SKIP_EID;
            for (uint32_t i = 0; i < pair && first; ++i)
                first = candidates[i] != candidate;
            if (first) scores[candidate] = 256u;
            __syncthreads();
            G_PTR(uint64_t) history = tags + HIX2_DS41_FITQ2_LOAN_HOT_EXPERTS;
            for (uint32_t i = pair; i < args.experts; i += Threads) {
                const uint64_t old = history[i];
                const uint32_t prev = (old & ~0x1ffffull) == generation ? old & 0x1ffffu : 0u;
                const uint32_t score = prev - ((prev + 31u) >> 5u) + scores[i];
                scores[i] = score;
                history[i] = generation | score;
            }
            __syncthreads();
        }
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
            if constexpr (Frequency)
                priority[pair] = hit ? 0u : valid ? 8193u - scores[id] : 8194u;
            else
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
        if constexpr (Frequency) {
            // Match the hottest miss to the coldest unprotected slot.
            // Equal miss scores prefer the earliest route. An incumbent
            // wins ties. A miss that loses still uses transient staging.
            if (pair < args.pairs && misses[pair] != HIX2_MOE_SKIP_EID) {
                const uint32_t score = scores[misses[pair]];
                uint32_t rank = 0;
                for (uint32_t i = 0; i < args.pairs; ++i) {
                    if (misses[i] == HIX2_MOE_SKIP_EID) continue;
                    const uint32_t other = scores[misses[i]];
                    rank += other > score || (other == score && i < pair);
                }
                for (uint32_t slot = 0; slot < loan.hot_slots; ++slot) {
                    const uint32_t prio = priority[slot];
                    if (prio == 0u || prio + score <= 8193u) continue;
                    uint32_t victim = 0;
                    for (uint32_t i = 0; i < loan.hot_slots; ++i)
                        victim += priority[i] > prio || (priority[i] == prio && i < slot);
                    if (rank == victim) {
                        adaptive_ids[slot] = candidate;
                        break;
                    }
                }
            }
        } else if (pair < loan.hot_slots && priority[pair] != 0u) {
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
                            const uint64_t tag = AdaptiveLoan ? adaptive_loan_generation(loan.generation) | expert : loan.generation;
                            const uint64_t previous = tags[i];
                            const uint64_t identity = AdaptiveLoan ? previous & ~(255ull << 9u) : previous;
                            if (previous != tag) tags[i] = tag; // reset age on a hit
                            if (identity != tag) copy_list[1 + args.stage_slots + i] = expert;
                        }
                    }
                }
                bool stage_transient = stage_va == 0;
                if constexpr (HasLoan) {
                    const uint32_t min_uses = loan.control & 255u;
                    if (stage_transient && min_uses > 1) {
                        uint32_t uses = 1;
                        for (uint32_t next = pair + 1; next < args.pairs && uses < min_uses; ++next)
                            uses += routes[next] == expert;
                        stage_transient = uses >= min_uses;
                    }
                }
                if (stage_transient) {
                    const uint32_t slot = atomicAdd(&count, 1u);
                    if (slot < args.stage_slots) {
                        copy_list[1 + slot] = expert;
                        stage_va = args.scratch_va + static_cast<uint64_t>(slot) * args.slot_bytes;
                    }
                }
            }
            const uint64_t desc_offset = static_cast<uint64_t>(expert) * sizeof(Hix2FitqDesc);
            stage_fitq2_desc(reinterpret_cast<G_PTR(uint64_t)>(args.staged_w13_va + desc_offset),
                reinterpret_cast<G_CPTR(uint64_t)>(args.source_w13_va + desc_offset), page.va, page.bytes, stage_va);
            stage_fitq2_desc(reinterpret_cast<G_PTR(uint64_t)>(args.staged_w2_va + desc_offset),
                reinterpret_cast<G_CPTR(uint64_t)>(args.source_w2_va + desc_offset), page.va, page.bytes, stage_va);
        }
    }
    __syncthreads();
    if (pair == 0) {
        const uint32_t copied = count < args.stage_slots ? count : args.stage_slots;
        copy_list[0] = copied;
        if constexpr (HasLoan) {
            if ((loan.control & HIX2_DS41_FITQ2_STAGE_PROFILE_FLAG) != 0) {
                uint32_t bytes = 0;
                for (uint32_t i = 0; i < copied; ++i) bytes += pages[copy_list[1 + i]].bytes;
                for (uint32_t i = 0; i < loan.hot_slots; ++i) {
                    const uint32_t expert = copy_list[1 + args.stage_slots + i];
                    if (expert < args.experts) bytes += pages[expert].bytes;
                }
                copy_list[HIX2_DS41_FITQ2_STAGE_PROFILE_BYTES_INDEX] = bytes;
            }
        }
    }
}

template <bool Pipelined = false, int Part = 0>
__device__ __forceinline__ void copy_fitq2_decode_page(const Hix2Ds41Fitq2DecodeStageArgs& args,
                                                   uint32_t expert, uint32_t slot) {
    G_CPTR(Hix2Ds41Fitq2DecodePage) pages = reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va);
    const Hix2Ds41Fitq2DecodePage page = pages[expert];
    G_CPTR(uint4) __restrict__ source = reinterpret_cast<G_CPTR(uint4)>(page.va);
    G_PTR(uint4) __restrict__ dest = reinterpret_cast<G_PTR(uint4)>(args.scratch_va + static_cast<uint64_t>(slot) * args.slot_bytes);
    // Each slab packs gate/up first. The first down byte is its qdata.
    uint32_t vectors = page.bytes / sizeof(uint4);
    if constexpr (Part != 0) {
        G_CPTR(Hix2FitqDesc) down = reinterpret_cast<G_CPTR(Hix2FitqDesc)>(args.source_w2_va);
        const uint32_t prefix = static_cast<uint32_t>(down[expert].qdata_va - page.va) / sizeof(uint4);
        if constexpr (Part == 1) {
            vectors = prefix;
        } else {
            source += prefix;
            dest += prefix;
            vectors -= prefix;
        }
    }
    const uint32_t stride = gridDim.y * blockDim.x;
    uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
    if constexpr (Pipelined) {
        // Issue 2 independent PCIe reads before waiting to store so all 3 RDNA targets stay spill-free (0B scratch).
        for (; i + stride < vectors; i += 2u * stride) {
            const uint4 a = source[i];
            const uint4 b = source[i + stride];
            dest[i] = a;
            dest[i + stride] = b;
        }
    }
    for (; i < vectors; i += stride) {
        dest[i] = source[i];
    }
}
template <bool Pipelined, int Part = 0>
__device__ __forceinline__ void copy_fitq2_loan(const Hix2Ds41Fitq2DecodeLoanArgs& args) {
    const uint32_t slot = blockIdx.x;
    G_CPTR(uint32_t) copy_list = reinterpret_cast<G_CPTR(uint32_t)>(args.stage.copy_list_va);
    if (slot < args.stage.stage_slots) {
        if (slot < copy_list[0]) copy_fitq2_decode_page<Pipelined, Part>(args.stage, copy_list[1 + slot], slot);
    } else {
        const uint32_t expert = copy_list[1 + slot];
        if (expert != HIX2_MOE_SKIP_EID) {
            copy_fitq2_decode_page<Pipelined, Part>(args.stage, expert, args.slot_base + slot - args.stage.stage_slots);
        }
    }
}

// Keep the router's original pair index so resident and cold passes write
// disjoint rows of one buffer while preserving the final top-k reduction order.
__device__ __forceinline__ void partition_fitq2_routes(const Hix2Ds41Fitq2PartitionArgs& args) {
    const uint32_t pair = threadIdx.x;
    if (pair >= args.pairs) return;
    const uint32_t id = reinterpret_cast<G_CPTR(uint32_t)>(args.routes_va)[pair];
    const bool local = id < args.experts;
    const bool cold = local && reinterpret_cast<G_CPTR(Hix2Ds41Fitq2DecodePage)>(args.pages_va)[id].va != 0;
    reinterpret_cast<G_PTR(uint32_t)>(args.resident_va)[pair] = local && !cold ? id : HIX2_MOE_SKIP_EID;
    reinterpret_cast<G_PTR(uint32_t)>(args.cold_va)[pair] = cold ? id : HIX2_MOE_SKIP_EID;
}

// Four sequences, each with an anchor and up to five drafts. Each sixth
// occurrence starts a group and one lane writes all members in pair order.
template <uint32_t Threads = 160>
__device__ __forceinline__ void group24_fitq2_routes(const Hix2Qwen4MoeGroupSmallMArgs& args) {
    __shared__ uint32_t ids[Threads];
    __shared__ uint32_t count;
    const uint32_t p = threadIdx.x;
    G_CPTR(uint32_t) routes = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    const uint32_t id = p < args.pairs ? routes[p] : HIX2_MOE_SKIP_EID;
    ids[p] = id;
    if (p == 0) count = 0;
    __syncthreads();
    if (id < args.expert_mod) {
        uint32_t before = 0;
        for (uint32_t i = 0; i < p; ++i) before += ids[i] == id;
        if (before % 6u == 0u) {
            G_PTR(Hix2MoeUniqueGroup) out =
                reinterpret_cast<G_PTR(Hix2MoeUniqueGroup)>(args.groups_va) + atomicAdd(&count, 1u);
            out->eid = id;
            uint32_t n = 0;
            for (uint32_t i = p; i < args.pairs && n < 6; ++i) {
                if (ids[i] != id) continue;
                out->xrow[n] = i / 6u;
                out->out_pid[n++] = i;
            }
            out->count = n;
        }
    }
    __syncthreads();
    if (p == 0) *reinterpret_cast<G_PTR(uint32_t)>(args.num_uniq_va) = count;
}

} // namespace hix2_kir
