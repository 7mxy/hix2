#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_p2p_common.h"

__device__ __forceinline__ uint32_t hix2_phase_u32(uint32_t x) {
    asm volatile("" : "+v"(x));
    return x;
}

template <bool PinSgpr = true>
__device__ __forceinline__ uint32_t hix2_uniform_u32(uint32_t v) {
    uint32_t u = __builtin_amdgcn_readfirstlane(v);
    if constexpr (PinSgpr) {
        asm volatile("" : "+s"(u));
    }
    return u;
}

template <bool PinSgpr = true>
__device__ __forceinline__ uint64_t hix2_uniform_u64(uint64_t v) {
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    if constexpr (PinSgpr) {
        asm volatile("" : "+s"(lo), "+s"(hi));
    }
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ void hix2_partition_ctas(
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t n_groups,
    uint32_t& grp,
    uint32_t& local_cta,
    uint32_t& grp_ctas) {
    const uint32_t base = hix2_uniform_u32(mega_ctas / n_groups);
    const uint32_t rem = hix2_uniform_u32(mega_ctas - base * n_groups);
    const uint32_t big_total = hix2_uniform_u32(rem * (base + 1u));
    if (cta < big_total) {
        grp = hix2_uniform_u32(cta / (base + 1u));
        local_cta = hix2_uniform_u32(cta - grp * (base + 1u));
        grp_ctas = hix2_uniform_u32(base + 1u);
    } else {
        const uint32_t off = hix2_uniform_u32(cta - big_total);
        grp = hix2_uniform_u32(rem + off / base);
        local_cta = hix2_uniform_u32(off - (grp - rem) * base);
        grp_ctas = base;
    }
}

__device__ __forceinline__ uint32_t hix2_load_u32_glc(G_CPTR(uint32_t) p) {
    uint32_t v;
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    asm volatile(
        "global_load_dword %0, %1, off glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(p) : "memory");
#elif defined(HIX2_RDNA3)
    asm volatile(
        "global_load_b32 %0, %1, off glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(p) : "memory");
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ float hix2_load_f32_glc(G_CPTR(float) p) {
    return __builtin_bit_cast(float, hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(p)));
}

static constexpr uint32_t kHix2MegaAbortBit = 0x80000000u;
static constexpr uint32_t kHix2MegaGenMask  = 0x7FFFFFFFu;

__device__ __forceinline__ bool hix2_mega_sync_aborted(uint32_t lds_gen_val) {
    return (lds_gen_val & kHix2MegaAbortBit) != 0u;
}

__device__ __forceinline__ void hix2_store_u32_glc(G_PTR(uint32_t) p, uint32_t v) {
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    asm volatile(
        "global_store_dword %0, %1, off glc\n\t"
        "s_waitcnt_vscnt null, 0"
        :: "v"(p), "v"(v) : "memory");
#elif defined(HIX2_RDNA3)
    asm volatile(
        "global_store_b32 %0, %1, off glc\n\t"
        "s_waitcnt_vscnt null, 0"
        :: "v"(p), "v"(v) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void hix2_mega_record_abort(
    G_PTR(uint32_t) gen,
    uint32_t kind,
    uint32_t diag_phase,
    uint32_t cta,
    uint32_t gen_val,
    uint32_t ctr_val,
    uint32_t aux_val) {
    uint32_t expected = 0u;
    if (__atomic_compare_exchange_n(
            gen + HIX2_MEGA_ABORT_WORD_OFF,
            &expected,
            kind,
            false,
            __ATOMIC_ACQ_REL,
            __ATOMIC_ACQUIRE)) {
        hix2_store_u32_glc(
            gen + HIX2_MEGA_DIAG_TAG_WORD_OFF,
            ((diag_phase & 0xFFFFu) << 16) | (cta & 0xFFFFu));
        hix2_store_u32_glc(gen + HIX2_MEGA_DIAG_GEN_WORD_OFF, gen_val);
        hix2_store_u32_glc(gen + HIX2_MEGA_DIAG_CTR_WORD_OFF, ctr_val);
        hix2_store_u32_glc(gen + HIX2_MEGA_DIAG_AUX_WORD_OFF, aux_val);
    }
}

template <bool InvVec = true, bool InvSmem = true, bool IsIdleSync = false, bool CheckAbort = true, bool WallTimeout = false>
__device__ __forceinline__ void hix2_mega_barrier_sync(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t n_ctas,
    uint32_t* lds_gen,
    uint32_t diag_phase = 0xFFFFu) {
    const uint32_t cur_lds = *lds_gen;
    if constexpr (CheckAbort) {
        if (__builtin_expect((cur_lds & kHix2MegaAbortBit) != 0u, 0)) {
            return;
        }
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (cur_lds & kHix2MegaGenMask) + 1u;

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        uint32_t next_lds = next_gen;
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        if (ticket + 1u == next_gen * n_ctas) {
            // Keep release atomic (do not replace with hix2_store_u32_glc): inline store corrupted 5/5 gfx1011 runs (#646 revert).
            __atomic_store_n(gen, next_gen, __ATOMIC_RELEASE);
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        } else {
            uint32_t spins = 0u;
            uint32_t t0_lo = 0u;
            bool t0_init = false;
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(gen);
                if (__builtin_expect(static_cast<int32_t>(cur_g - next_gen) >= 0, 1)) break;
                ++spins;
                if constexpr (CheckAbort) {
                    if (__builtin_expect((spins & 0xFFu) == 0u, 0)) {
                        if (__builtin_expect(hix2_load_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF) != 0u, 0)) {
                            next_lds = next_gen | kHix2MegaAbortBit;
                            break;
                        }
                        bool wall_timed_out = false;
                        if constexpr (WallTimeout && !IsIdleSync) {
                            const uint32_t now_lo = static_cast<uint32_t>(gpu_wall_clock64());
                            if (!t0_init) {
                                t0_lo = now_lo;
                                t0_init = true;
                            } else {
                                wall_timed_out = (now_lo - t0_lo) >= static_cast<uint32_t>(HIX2_MEGA_BARRIER_MAX_TICKS);
                            }
                        }
                        const bool timed_out = (WallTimeout && !IsIdleSync)
                            ? wall_timed_out
                            : (spins >= HIX2_MEGA_BARRIER_MAX_SPINS);
                        if (__builtin_expect(timed_out, 0)) {
                            const uint32_t cta = hix2_uniform_u32<false>(hix2_phase_u32(static_cast<uint32_t>(blockIdx.x)));
                            const bool allow_timeout = !IsIdleSync || (cta == 0u);
                            if (allow_timeout) {
                                if constexpr (WallTimeout) {
                                    hix2_mega_record_abort(
                                        gen,
                                        HIX2_MEGA_ABORT_GRID,
                                        diag_phase,
                                        cta,
                                        hix2_load_u32_glc(gen),
                                        hix2_load_u32_glc(ctr),
                                        0u);
                                } else {
                                    hix2_store_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF, HIX2_MEGA_ABORT_GRID);
                                }
                                next_lds = next_gen | kHix2MegaAbortBit;
                                break;
                            }
                            spins = 0u;
                        }
                    }
                }
                if (spins > 8u) __builtin_amdgcn_s_sleep(0);
            }
        }
        *lds_gen = next_lds;
        if constexpr (InvVec) {
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();
    if constexpr (InvVec && InvSmem) {
        asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    } else if constexpr (InvVec) {
        asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    } else if constexpr (InvSmem) {
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
    }
}

template <
    typename StateT,
    bool InvVec = true,
    bool InvSmem = true,
    uint32_t FallbackCtas = 0u,
    bool PinSgpr = true,
    bool IsIdleSync = false,
    bool WallTimeout = false>
__device__ __forceinline__ void hix2_mega_grid_sync(
    uint64_t state_va,
    uint32_t* lds_step_gen,
    uint32_t diag_phase = 0xFFFFu) {
    G_CPTR(StateT) st = reinterpret_cast<G_CPTR(StateT)>(hix2_uniform_u64<PinSgpr>(state_va));
    const uint32_t raw_mc = st->mega_ctas;
    const uint32_t mega_ctas = (FallbackCtas != 0u)
        ? hix2_uniform_u32<PinSgpr>((raw_mc != 0u) ? raw_mc : FallbackCtas)
        : hix2_uniform_u32<PinSgpr>(raw_mc);
    hix2_mega_barrier_sync<InvVec, InvSmem, IsIdleSync, true, WallTimeout>(
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va),
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va),
        mega_ctas,
        lds_step_gen,
        diag_phase);
}

template <bool InvVec = true, bool InvSmem = true>
__device__ __forceinline__ void hix2_mega_group_sync(
    uint64_t ctr_va,
    uint64_t gen_va,
    uint32_t group_ctas,
    uint32_t* lds_group_gen) {
    hix2_mega_barrier_sync<InvVec, InvSmem, false, false>(
        reinterpret_cast<G_PTR(uint32_t)>(ctr_va),
        reinterpret_cast<G_PTR(uint32_t)>(gen_va),
        group_ctas,
        lds_group_gen);
}

template <bool WallTimeout = false>
__device__ __forceinline__ bool hix2_mega_barrier_sync_striped_slow(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t cta,
    uint32_t n_ctas,
    uint32_t next_gen,
    bool inv_vec,
    bool inv_smem,
    bool is_idle_sync,
    uint32_t diag_phase = 0xFFFFu) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    bool aborted = false;
    if (tid == 0u) {
        const uint32_t g = hix2_uniform_u32<true>(cta & 7u);
        const uint32_t grp_sz = (n_ctas + 7u - g) >> 3;
        // 128 B (32-dword) stride keeps every group counter and generation word on its own RDNA3 cache line.
        G_PTR(uint32_t) g_ctr = ctr + g * 32u;
        G_PTR(uint32_t) m_ctr = ctr + 256u;
        G_PTR(uint32_t) g_gen = gen + g * 32u;
        const uint32_t ticket = __atomic_fetch_add(g_ctr, 1u, __ATOMIC_ACQ_REL);
        bool is_last = false;
        if (ticket + 1u == next_gen * grp_sz) {
            const uint32_t mt = __atomic_fetch_add(m_ctr, 1u, __ATOMIC_ACQ_REL);
            if (mt + 1u == next_gen * 8u) {
                is_last = true;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    G_PTR(uint32_t) gk = gen + k * 32u;
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
                    asm volatile(
                        "global_store_dword %0, %1, off glc"
                        :: "v"(gk), "v"(next_gen) : "memory");
#elif defined(HIX2_RDNA3)
                    asm volatile(
                        "global_store_b32 %0, %1, off glc"
                        :: "v"(gk), "v"(next_gen) : "memory");
#else
                    *gk = next_gen;
#endif
                }
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            }
        }
        if (!is_last) {
            uint32_t spins = 0u;
            uint32_t t0_lo = 0u;
            bool t0_init = false;
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(g_gen);
                if (__builtin_expect(static_cast<int32_t>(cur_g - next_gen) >= 0, 1)) break;
                ++spins;
                if (__builtin_expect((spins & 0xFFu) == 0u, 0)) {
                    if (__builtin_expect(hix2_load_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF) != 0u, 0)) {
                        aborted = true;
                        break;
                    }
                    bool wall_timed_out = false;
                    if constexpr (WallTimeout) {
                        if (!is_idle_sync) {
                            const uint32_t now_lo = static_cast<uint32_t>(gpu_wall_clock64());
                            if (!t0_init) {
                                t0_lo = now_lo;
                                t0_init = true;
                            } else {
                                wall_timed_out = (now_lo - t0_lo) >= static_cast<uint32_t>(HIX2_MEGA_BARRIER_MAX_TICKS);
                            }
                        }
                    }
                    const bool timed_out = (WallTimeout && !is_idle_sync)
                        ? wall_timed_out
                        : (spins >= HIX2_MEGA_BARRIER_MAX_SPINS);
                    if (__builtin_expect(timed_out, 0)) {
                        const bool allow_timeout = !is_idle_sync ||
                            (hix2_uniform_u32<false>(hix2_phase_u32(cta)) == 0u);
                        if (allow_timeout) {
                            if constexpr (WallTimeout) {
                                hix2_mega_record_abort(
                                    gen,
                                    HIX2_MEGA_ABORT_GRID,
                                    diag_phase,
                                    cta,
                                    hix2_load_u32_glc(gen),
                                    hix2_load_u32_glc(g_ctr),
                                    hix2_load_u32_glc(m_ctr));
                            } else {
                                hix2_store_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF, HIX2_MEGA_ABORT_GRID);
                            }
                            aborted = true;
                            break;
                        }
                        spins = 0u;
                    }
                }
                if (spins > 8u) __builtin_amdgcn_s_sleep(0);
            }
        }
        if (inv_vec) {
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();
    if (inv_vec && inv_smem) {
        asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    } else if (inv_vec) {
        asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    } else if (inv_smem) {
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
    }
    return aborted;
}

template <bool InvVec = true, bool InvSmem = true, bool IsIdleSync = false, bool WallTimeout = false>
__device__ __forceinline__ void hix2_mega_barrier_sync_striped(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t cta,
    uint32_t n_ctas,
    uint32_t* lds_gen,
    uint32_t diag_phase = 0xFFFFu) {
#if defined(HIX2_RDNA3)
    // On gfx1100 (ROCm 10.2.0 / clang 24), the 2-level striped barrier wrapper triggered
    // intermittent wave desync/abort failures in large sliced verify kernels, while the
    // single-counter barrier matches throughput and passes stress testing cleanly.
    (void)cta;
    hix2_mega_barrier_sync<InvVec, InvSmem, IsIdleSync, true, WallTimeout>(ctr, gen, n_ctas, lds_gen, diag_phase);
    return;
#else
    if (__builtin_expect(n_ctas <= 96u, 1)) {
        hix2_mega_barrier_sync<InvVec, InvSmem, IsIdleSync, true, WallTimeout>(ctr, gen, n_ctas, lds_gen, diag_phase);
        return;
    }
    const uint32_t cur_lds = *lds_gen;
    if (__builtin_expect((cur_lds & kHix2MegaAbortBit) != 0u, 0)) {
        return;
    }
    const uint32_t next_gen = (cur_lds & kHix2MegaGenMask) + 1u;
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    const bool aborted = hix2_mega_barrier_sync_striped_slow<WallTimeout>(
        ctr, gen, cta, n_ctas, next_gen, InvVec, InvSmem, IsIdleSync, diag_phase);
    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        *lds_gen = aborted ? (next_gen | kHix2MegaAbortBit) : next_gen;
    }
    __syncthreads();
#endif
}

template <
    typename StateT,
    bool InvVec = true,
    bool InvSmem = true,
    uint32_t FallbackCtas = 0u,
    bool PinSgpr = true,
    bool IsIdleSync = false,
    bool WallTimeout = false>
__device__ __forceinline__ void hix2_mega_grid_sync_striped(
    uint64_t state_va,
    uint32_t* lds_step_gen,
    uint32_t diag_phase = 0xFFFFu) {
    G_CPTR(StateT) st = reinterpret_cast<G_CPTR(StateT)>(hix2_uniform_u64<PinSgpr>(state_va));
    const uint32_t raw_mc = st->mega_ctas;
    const uint32_t mega_ctas = (FallbackCtas != 0u)
        ? hix2_uniform_u32<PinSgpr>((raw_mc != 0u) ? raw_mc : FallbackCtas)
        : hix2_uniform_u32<PinSgpr>(raw_mc);
    const uint32_t cta = hix2_uniform_u32<PinSgpr>(static_cast<uint32_t>(blockIdx.x));
    hix2_mega_barrier_sync_striped<InvVec, InvSmem, IsIdleSync, WallTimeout>(
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va),
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va),
        cta,
        mega_ctas,
        lds_step_gen,
        diag_phase);
}

static constexpr uint64_t kHix2MegaP2pDefaultTimeoutMs = 5000ull;

__device__ __forceinline__ bool hix2_mega_p2p_wait_peers_bounded(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq,
    uint64_t timeout_ticks_override) {
    if (timeout_ticks_override == 0ull) {
        return hix2_p2p_wait_peers_fast<false>(ps, rank, world, seq);
    }
    G_CPTR(uint32_t) myflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);
    for (uint32_t j = 0u; j < world; ++j) {
        if (j == rank) continue;
        uint32_t poll_iter = 0u;
        uint64_t t0 = 0ull;
        uint64_t next_probe = 0ull;
        int64_t seen_dt = -1;
        while (hix2_p2p_before(
            __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&myflags[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
            seq)) {
            if (++poll_iter > 8u) __builtin_amdgcn_s_sleep(1);
            if ((poll_iter & 255u) != 0u) continue;
            const uint64_t now = gpu_wall_clock64();
            const uint64_t raw_wait = ps->wait_ticks;
            const uint64_t wait_ticks = (raw_wait != 0ull && raw_wait < timeout_ticks_override)
                ? raw_wait
                : timeout_ticks_override;
            const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
            const uint64_t slow_ticks = HIX2_AR_SLOW_MS * ticks_per_ms;
            if (t0 == 0ull) {
                t0 = now;
                next_probe = slow_ticks;
            }
            const uint64_t dt = now - t0;
            G_PTR(uint32_t) tp = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
            if (__atomic_load_n(tp, __ATOMIC_RELAXED) != 0u) {
                G_PTR(uint64_t) rp = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
                const uint32_t live_bit = (seen_dt >= 0) ? 4u : 0u;
                hix2_p2p_abort_ms(tp, rp, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), live_bit | 2u);
                return true;
            }
            if (dt >= next_probe) {
                next_probe += slow_ticks;
                if (hix2_p2p_peer_announced(ps, j, seq) && seen_dt < 0) {
                    seen_dt = static_cast<int64_t>(dt);
                }
            }
            if (dt > wait_ticks) {
                G_PTR(uint64_t) rp = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
                const uint32_t live_bit = (seen_dt >= 0) ? 4u : 0u;
                hix2_p2p_abort_ms(tp, rp, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), live_bit);
                return true;
            }
        }
    }
    return false;
}

// Hoisted from hix2_qwen4_verify_helpers.h:mega_p2p_sync_fused (named hix2_mega_p2p_sync_fused
// so Qwen4 continues compiling unchanged until it delegates here). Fuses the local cross-CTA
// arrival barrier with the system-scope P2P announce/wait and propagates kHix2MegaAbortBit.
__device__ __forceinline__ bool hix2_mega_p2p_sync_fused(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t n_ctas,
    uint32_t* lds_gen,
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    uint64_t timeout_ticks_override = 0ull) {
    const uint32_t cur_lds = *lds_gen;
    if (__builtin_expect((cur_lds & kHix2MegaAbortBit) != 0u, 0)) {
        return true;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (cur_lds & kHix2MegaGenMask) + 1u;

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        uint32_t next_lds = next_gen;
        if (ticket + 1u == next_gen * n_ctas) {
            const uint32_t rank = ps->rank;
            const uint32_t world = ps->world;
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
            __hip_atomic_store(
                reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va),
                seq,
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq);
            if (hix2_mega_p2p_wait_peers_bounded(ps, rank, world, seq, timeout_ticks_override)) {
                asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                hix2_mega_record_abort(
                    gen,
                    HIX2_MEGA_ABORT_GRID,
                    0xFFFFu,
                    static_cast<uint32_t>(blockIdx.x),
                    hix2_load_u32_glc(gen),
                    hix2_load_u32_glc(ctr),
                    seq);
                next_lds = next_gen | kHix2MegaAbortBit;
            }
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
            hix2_store_u32_glc(gen, next_gen);
        } else {
            uint32_t spins = 0u;
            uint64_t t0 = 0ull;
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(gen);
                if (__builtin_expect(static_cast<int32_t>(cur_g - next_gen) >= 0, 1)) {
                    if (__builtin_expect(hix2_p2p_is_aborted(ps), 0)) {
                        next_lds = next_gen | kHix2MegaAbortBit;
                    }
                    break;
                }
                ++spins;
                if (__builtin_expect((spins & 0xFFu) == 0u, 0)) {
                    if (__builtin_expect(hix2_load_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF) != 0u, 0)) {
                        next_lds = next_gen | kHix2MegaAbortBit;
                        break;
                    }
                    if (timeout_ticks_override != 0ull) {
                        const uint64_t now = gpu_wall_clock64();
                        if (t0 == 0ull) {
                            t0 = now;
                        } else if ((now - t0) > timeout_ticks_override) {
                            const bool is_cta0 = (hix2_uniform_u32<false>(hix2_phase_u32(static_cast<uint32_t>(blockIdx.x))) == 0u);
                            if (is_cta0) {
                                asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                                hix2_mega_record_abort(
                                    gen,
                                    HIX2_MEGA_ABORT_GRID,
                                    0xFFFFu,
                                    0u,
                                    hix2_load_u32_glc(gen),
                                    hix2_load_u32_glc(ctr),
                                    seq);
                                hix2_g_atomic_store_sys_u32(reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va), 1u);
                                next_lds = next_gen | kHix2MegaAbortBit;
                                break;
                            }
                        }
                    }
                }
                if (__builtin_expect(spins >= HIX2_MEGA_BARRIER_MAX_SPINS, 0)) {
                    const bool is_cta0 = (hix2_uniform_u32<false>(hix2_phase_u32(static_cast<uint32_t>(blockIdx.x))) == 0u);
                    if (is_cta0) {
                        hix2_mega_record_abort(
                            gen,
                            HIX2_MEGA_ABORT_GRID,
                            0xFFFFu,
                            0u,
                            hix2_load_u32_glc(gen),
                            hix2_load_u32_glc(ctr),
                            seq);
                        next_lds = next_gen | kHix2MegaAbortBit;
                        break;
                    }
                    spins = 0u;
                }
                if (spins > 8u) __builtin_amdgcn_s_sleep(0);
            }
        }
        *lds_gen = next_lds;
        asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    }
    __syncthreads();
    asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    return hix2_mega_sync_aborted(*lds_gen);
}

__device__ __forceinline__ bool hix2_mega_p2p_wait_mask_bounded(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t peer_mask,
    uint32_t seq,
    uint64_t timeout_ticks_override) {
    if (timeout_ticks_override == 0ull) {
        return hix2_p2p_wait_mask_fast<false>(ps, rank, peer_mask, seq);
    }
    G_CPTR(uint32_t) myflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);
    uint32_t m = peer_mask & ~(1u << rank);
    while (m != 0u) {
        const uint32_t j = static_cast<uint32_t>(__builtin_ctz(m));
        m &= (m - 1u);
        uint32_t poll_iter = 0u;
        uint64_t t0 = 0ull;
        uint64_t next_probe = 0ull;
        int64_t seen_dt = -1;
        while (hix2_p2p_before(
            __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&myflags[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
            seq)) {
            if (++poll_iter > 8u) __builtin_amdgcn_s_sleep(1);
            if ((poll_iter & 255u) != 0u) continue;
            const uint64_t now = gpu_wall_clock64();
            const uint64_t raw_wait = ps->wait_ticks;
            const uint64_t wait_ticks = (raw_wait != 0ull && raw_wait < timeout_ticks_override)
                ? raw_wait
                : timeout_ticks_override;
            const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
            const uint64_t slow_ticks = HIX2_AR_SLOW_MS * ticks_per_ms;
            if (t0 == 0ull) {
                t0 = now;
                next_probe = slow_ticks;
            }
            const uint64_t dt = now - t0;
            G_PTR(uint32_t) tp = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
            if (__atomic_load_n(tp, __ATOMIC_RELAXED) != 0u) {
                G_PTR(uint64_t) rp = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
                const uint32_t live_bit = (seen_dt >= 0) ? 4u : 0u;
                hix2_p2p_abort_ms(tp, rp, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), live_bit | 2u);
                return true;
            }
            if (dt >= next_probe) {
                next_probe += slow_ticks;
                if (hix2_p2p_peer_announced(ps, j, seq) && seen_dt < 0) {
                    seen_dt = static_cast<int64_t>(dt);
                }
            }
            if (dt > wait_ticks) {
                G_PTR(uint64_t) rp = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
                const uint32_t live_bit = (seen_dt >= 0) ? 4u : 0u;
                hix2_p2p_abort_ms(tp, rp, 2u, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), live_bit);
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool hix2_mega_p2p_sync_mask_fused(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t n_ctas,
    uint32_t* lds_gen,
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    uint32_t peer_mask,
    uint64_t timeout_ticks_override = 0ull) {
    const uint32_t cur_lds = *lds_gen;
    if (__builtin_expect((cur_lds & kHix2MegaAbortBit) != 0u, 0)) {
        return true;
    }
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (cur_lds & kHix2MegaGenMask) + 1u;

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL);
        uint32_t next_lds = next_gen;
        if (ticket + 1u == next_gen * n_ctas) {
            const uint32_t rank = ps->rank;
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
            __hip_atomic_store(
                reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va),
                seq,
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT);
            hix2_p2p_announce_mask_fast<false>(ps, rank, peer_mask, seq);
            if (hix2_mega_p2p_wait_mask_bounded(ps, rank, peer_mask, seq, timeout_ticks_override)) {
                asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                hix2_mega_record_abort(
                    gen,
                    HIX2_MEGA_ABORT_GRID,
                    0xFFFFu,
                    static_cast<uint32_t>(blockIdx.x),
                    hix2_load_u32_glc(gen),
                    hix2_load_u32_glc(ctr),
                    seq);
                next_lds = next_gen | kHix2MegaAbortBit;
            }
            asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
            hix2_store_u32_glc(gen, next_gen);
        } else {
            uint32_t spins = 0u;
            uint64_t t0 = 0ull;
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(gen);
                if (__builtin_expect(static_cast<int32_t>(cur_g - next_gen) >= 0, 1)) {
                    if (__builtin_expect(hix2_p2p_is_aborted(ps), 0)) {
                        next_lds = next_gen | kHix2MegaAbortBit;
                    }
                    break;
                }
                ++spins;
                if (__builtin_expect((spins & 0xFFu) == 0u, 0)) {
                    if (__builtin_expect(hix2_load_u32_glc(gen + HIX2_MEGA_ABORT_WORD_OFF) != 0u, 0)) {
                        next_lds = next_gen | kHix2MegaAbortBit;
                        break;
                    }
                    if (timeout_ticks_override != 0ull) {
                        const uint64_t now = gpu_wall_clock64();
                        if (t0 == 0ull) {
                            t0 = now;
                        } else if ((now - t0) > timeout_ticks_override) {
                            const bool is_cta0 = (hix2_uniform_u32<false>(hix2_phase_u32(static_cast<uint32_t>(blockIdx.x))) == 0u);
                            if (is_cta0) {
                                asm volatile("s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
                                hix2_mega_record_abort(
                                    gen,
                                    HIX2_MEGA_ABORT_GRID,
                                    0xFFFFu,
                                    0u,
                                    hix2_load_u32_glc(gen),
                                    hix2_load_u32_glc(ctr),
                                    seq);
                                hix2_g_atomic_store_sys_u32(reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va), 1u);
                                next_lds = next_gen | kHix2MegaAbortBit;
                                break;
                            }
                        }
                    }
                }
                if (__builtin_expect(spins >= HIX2_MEGA_BARRIER_MAX_SPINS, 0)) {
                    const bool is_cta0 = (hix2_uniform_u32<false>(hix2_phase_u32(static_cast<uint32_t>(blockIdx.x))) == 0u);
                    if (is_cta0) {
                        hix2_mega_record_abort(
                            gen,
                            HIX2_MEGA_ABORT_GRID,
                            0xFFFFu,
                            0u,
                            hix2_load_u32_glc(gen),
                            hix2_load_u32_glc(ctr),
                            seq);
                        next_lds = next_gen | kHix2MegaAbortBit;
                        break;
                    }
                    spins = 0u;
                }
                if (spins > 8u) __builtin_amdgcn_s_sleep(0);
            }
        }
        *lds_gen = next_lds;
        asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    }
    __syncthreads();
    asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    return hix2_mega_sync_aborted(*lds_gen);
}
