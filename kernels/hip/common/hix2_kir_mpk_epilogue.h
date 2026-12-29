#pragma once
// HIX2-KIR Wave C2 (K3 P1): 1-Wave Device-Side Step-Scheduler Epilogue.
//
// Updates pos / seq_len / active_k, optionally patches pinned AqlGraph kernarg
// slots directly from device memory, and publishes done_flag / complete_seq on
// cacheline 1 with system-scope __ATOMIC_ACQ_REL semantics (#474 lesson: avoid
// relaxed atomics that elide RDNA waitcnt + GL0/GL1 invalidations).
//
// Strictly gated on cu_mask_full_residency != 0 so the epilogue never mutates
// state or spins under restricted SET_CU_MASK partitions.
//
// Portable Wave32 KIR header: zero raw arch #ifdef, zero flat_*, zero loops,
// zero relocs, 0v/0s spills, 0B scratch.

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "common/hix2_common_abi.h"

namespace hix2_kir {

static_assert(kTargetArch.wave_size == 32, "hix2_kir_mpk_epilogue.h requires Wave32 targets");

struct MpkStepTransition {
    uint32_t next_pos;
    uint32_t next_seq_len;
    uint32_t next_active_k;
    uint32_t status;
    uint32_t is_done;
};

__host__ __device__ __forceinline__ uint32_t mpk_sat_add_u32(uint32_t a, uint32_t b) {
    return (a > 0xFFFFFFFFu - b) ? 0xFFFFFFFFu : (a + b);
}

__host__ __device__ __forceinline__ MpkStepTransition mpk_compute_next_step(
    uint32_t pos,
    uint32_t active_k,
    uint32_t max_k,
    uint32_t max_seq_len,
    uint32_t stop_token,
    uint32_t last_token,
    uint32_t accepted_tokens,
    uint32_t target_active_k,
    uint32_t flags) {
    const uint32_t step_tokens = (accepted_tokens == 0u) ? 1u : accepted_tokens;
    uint32_t next_pos = mpk_sat_add_u32(pos, step_tokens);
    if (max_seq_len > 0u && next_pos > max_seq_len) {
        next_pos = max_seq_len;
    }

    const bool hit_eos = (stop_token != HIX2_MPK_NO_STOP_TOKEN) && (last_token == stop_token);
    const bool hit_max_len = (max_seq_len > 0u) && (next_pos >= max_seq_len);
    const bool is_done = hit_eos || hit_max_len;

    uint32_t next_active_k = 0u;
    uint32_t next_seq_len = next_pos;
    if (!is_done) {
        uint32_t raw_k = active_k;
        if ((flags & HIX2_MPK_STEP_FLAG_SET_ACTIVE_K) != 0u || target_active_k != 0u) {
            raw_k = target_active_k;
        }
        if (raw_k > max_k) {
            raw_k = max_k;
        }
        if (max_seq_len > 0u) {
            const uint32_t remaining = max_seq_len - next_pos;
            const uint32_t max_k_by_ctx = remaining - 1u;
            if (raw_k > max_k_by_ctx) {
                raw_k = max_k_by_ctx;
            }
        }
        next_active_k = raw_k;
        next_seq_len = mpk_sat_add_u32(mpk_sat_add_u32(next_pos, 1u), next_active_k);
        if (max_seq_len > 0u && next_seq_len > max_seq_len) {
            next_seq_len = max_seq_len;
        }
    }

    const uint32_t status = hit_eos
        ? HIX2_MPK_STATUS_DONE_EOS
        : (hit_max_len ? HIX2_MPK_STATUS_DONE_MAX_LEN : HIX2_MPK_STATUS_OK);

    return MpkStepTransition{next_pos, next_seq_len, next_active_k, status, is_done ? 1u : 0u};
}

#ifdef __HIP_DEVICE_COMPILE__

__device__ __forceinline__ void mpk_step_epilogue_impl(Hix2MpkStepEpilogueArgs args) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (args.state_va == 0ull) return;

    G_PTR(Hix2MpkStepState) st = reinterpret_cast<G_PTR(Hix2MpkStepState)>(args.state_va);

    // Strictly gated by 100% CU-mask residency: never mutate step state or spin
    // under restricted SET_CU_MASK partitions.
    const uint32_t full_res = __hip_atomic_load(
        &st->cu_mask_full_residency, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (full_res == 0u) {
        __hip_atomic_store(
            &st->status, HIX2_MPK_STATUS_BYPASSED_CU_MASK, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        return;
    }

    const uint32_t already_done = __hip_atomic_load(
        &st->done_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (already_done != 0u) {
        __hip_atomic_store(
            &st->status, HIX2_MPK_STATUS_DONE_ALREADY, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        return;
    }

    // Wrap-free guard: never allow complete_seq to wrap from UINT64_MAX to 0.
    const uint64_t cur_seq = __hip_atomic_load(
        &st->complete_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (cur_seq == 0xFFFFFFFFFFFFFFFFull) {
        __hip_atomic_store(
            &st->status, HIX2_MPK_STATUS_OVERFLOW, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        return;
    }

    const uint32_t flags = st->flags;
    const MpkStepTransition next = mpk_compute_next_step(
        st->pos,
        st->active_k,
        st->max_k,
        st->max_seq_len,
        st->stop_token,
        st->last_token,
        st->accepted_tokens,
        st->target_active_k,
        flags);

    st->pos = next.next_pos;
    st->seq_len = next.next_seq_len;
    st->active_k = next.next_active_k;
    st->status = next.status;

    if ((flags & HIX2_MPK_STEP_FLAG_PATCH_KERNARGS) != 0u) {
        const uint64_t pos_va = st->patch_pos_va;
        if (pos_va != 0ull) {
            __hip_atomic_store(
                reinterpret_cast<G_PTR(uint32_t)>(pos_va),
                next.next_pos,
                __ATOMIC_RELEASE,
                __HIP_MEMORY_SCOPE_SYSTEM);
        }
        const uint64_t seq_len_va = st->patch_seq_len_va;
        if (seq_len_va != 0ull) {
            __hip_atomic_store(
                reinterpret_cast<G_PTR(uint32_t)>(seq_len_va),
                next.next_seq_len,
                __ATOMIC_RELEASE,
                __HIP_MEMORY_SCOPE_SYSTEM);
        }
        const uint64_t active_k_va = st->patch_active_k_va;
        if (active_k_va != 0ull) {
            __hip_atomic_store(
                reinterpret_cast<G_PTR(uint32_t)>(active_k_va),
                next.next_active_k,
                __ATOMIC_RELEASE,
                __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // Publish terminal done_flag and monotonic complete_seq with __ATOMIC_ACQ_REL
    // RMWs at system scope so host polls & subsequent kernels observe all line-0
    // and kernarg updates without stale cache reads (#474).
    if (next.is_done != 0u) {
        (void)__hip_atomic_exchange(
            &st->done_flag, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    (void)__hip_atomic_fetch_add(
        &st->complete_seq, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_SYSTEM);
}

#endif /* __HIP_DEVICE_COMPILE__ */

} // namespace hix2_kir
