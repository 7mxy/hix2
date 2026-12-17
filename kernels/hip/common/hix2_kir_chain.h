#ifndef HIX2_KIR_CHAIN_H
#define HIX2_KIR_CHAIN_H

/*
 * HIX2-KIR barrier-free AQL kernel chaining helpers for low-M dispatches.
 *
 * When AqlGraph chains consecutive dispatches with the hardware AQL `barrier`
 * bit cleared (gated by HIX2_AQL_CHAIN=1, 1 <= M <= HIX2_AQL_CHAIN_MAX_M,
 * grid_ctas <= resident_ctas_cap, and bounded co-resident window occupancy),
 * consumer CTAs spin on a monotonic device-cached arrival counter via
 * AGENT-scoped atomic loads, invalidate L0/L1/SMEM scalar caches, execute the
 * stage body without wave-divergent early returns, fence global stores, and
 * atomically increment the arrival counter upon CTA completion.
 */

#include <stdint.h>
#include "hix2_common.h"

#ifdef __HIP_DEVICE_COMPILE__

typedef uint64_t __attribute__((address_space(1)))* hix2_kir_chain_gptr_u64;

__device__ __forceinline__ void hix2_kir_chain_invalidate_caches() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile(
        "s_dcache_inv\n\t"
        "s_wait_loadcnt 0x0\n\t"
        "s_wait_kmcnt 0x0" ::: "memory");
#else
    asm volatile(
        "buffer_gl1_inv\n\t"
        "buffer_gl0_inv\n\t"
        "s_dcache_inv\n\t"
        "s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void hix2_kir_chain_wait_store_load() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile(
        "s_wait_storecnt 0x0\n\t"
        "s_wait_loadcnt 0x0\n\t"
        "s_wait_kmcnt 0x0" ::: "memory");
#else
    asm volatile(
        "s_waitcnt_vscnt null, 0\n\t"
        "s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ bool hix2_kir_chain_is_leader_thread() {
    return (threadIdx.x == 0u) && (threadIdx.y == 0u) && (threadIdx.z == 0u);
}

__device__ __forceinline__ void hix2_kir_chain_wait(
    const Hix2AqlChainTicket ticket) {
    if ((ticket.flags & HIX2_AQL_CHAIN_FLAG_WAIT) == 0u ||
        ticket.counter_va == 0ULL) {
        return;
    }
    if (hix2_kir_chain_is_leader_thread()) {
        hix2_kir_chain_gptr_u64 ctr =
            reinterpret_cast<hix2_kir_chain_gptr_u64>(ticket.counter_va);
        uint32_t spins = 0u;
        for (;;) {
            uint64_t cur = __hip_atomic_load(
                ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (cur >= ticket.wait_target) {
                break;
            }
            if (spins < 32u) {
                __builtin_amdgcn_s_sleep(1);
            } else if (spins < 128u) {
                __builtin_amdgcn_s_sleep(2);
            } else {
                __builtin_amdgcn_s_sleep(4);
            }
            ++spins;
        }
    }
    __syncthreads();
    hix2_kir_chain_invalidate_caches();
}

__device__ __forceinline__ void hix2_kir_chain_done(
    const Hix2AqlChainTicket ticket) {
    if ((ticket.flags & HIX2_AQL_CHAIN_FLAG_DONE) == 0u ||
        ticket.counter_va == 0ULL) {
        return;
    }
    __syncthreads();
    if (hix2_kir_chain_is_leader_thread()) {
        hix2_kir_chain_wait_store_load();
        hix2_kir_chain_gptr_u64 ctr =
            reinterpret_cast<hix2_kir_chain_gptr_u64>(ticket.counter_va);
        __hip_atomic_fetch_add(
            ctr, 1ULL, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

#endif /* __HIP_DEVICE_COMPILE__ */

/*
 * Defines a chain-enabled `<name>_chain` kernel wrapper alongside `<name>`
 * without altering `<name>`'s kernarg ABI. `body_fn` MUST NOT use early
 * `return` statements that skip `hix2_kir_chain_done` across active CTAs/waves.
 */
#define HIX2_KIR_CHAIN_KERNEL(name, lb_threads, args_ty, body_fn)             \
    extern "C" __global__ __launch_bounds__(lb_threads) void name(            \
        args_ty args) {                                                       \
        body_fn(args);                                                        \
    }                                                                         \
    extern "C" __global__ __launch_bounds__(lb_threads) void name##_chain(    \
        args_ty args, Hix2AqlChainTicket hix2_chain_ticket) {                 \
        hix2_kir_chain_wait(hix2_chain_ticket);                               \
        body_fn(args);                                                        \
        hix2_kir_chain_done(hix2_chain_ticket);                               \
    }

#endif /* HIX2_KIR_CHAIN_H */
