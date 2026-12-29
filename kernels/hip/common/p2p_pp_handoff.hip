// HIX2-KIR Wave32 Pipeline-Parallel (PP=N) P2P stage handoff kernels.
// Target-agnostic across RDNA1 (gfx1011), RDNA2 (gfx1030), and RDNA3 (gfx1100):
// zero #ifdef HIX2_RDNA*, zero raw dot ops, zero flat_*, zero v_movrel, zero spills.

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_tiles.h"
#include "hix2_p2p_common.h"

static constexpr uint32_t kPpThreads = 256u;
static constexpr uint64_t kPpDefaultTicksPerMs = 100000ull;
static constexpr uint64_t kPpDefaultWaitTicks = HIX2_AR_WAIT_MS * kPpDefaultTicksPerMs;

__device__ __forceinline__ void pp_copy_bytes_vec(
    uint64_t src_va,
    uint64_t dst_va,
    uint32_t n_bytes,
    uint32_t gid,
    uint32_t gstride,
    bool stream_nt) {
    using hix2_kir::KirCoherency;
    using hix2_kir::kir_raw_buffer_load_b128;
    using hix2_kir::kir_raw_buffer_load_b32;
    using hix2_kir::kir_raw_buffer_store_b128;
    using hix2_kir::kir_raw_buffer_store_b32;
    using hix2_kir::kir_u32x4;
    using hix2_kir::kir_uniform_srsrc;

    if (n_bytes == 0u || src_va == 0ull || dst_va == 0ull) {
        return;
    }
    if (((src_va | dst_va | n_bytes) & 3ull) != 0ull) {
        return;
    }

    const uint64_t align_mask = (src_va | dst_va) & 15ull;
    const auto src_rsrc = kir_uniform_srsrc(src_va, n_bytes);
    const auto dst_rsrc = kir_uniform_srsrc(dst_va, n_bytes);
    uint32_t done = 0u;
    if (align_mask == 0ull && n_bytes >= 16u) {
        const uint32_t n_vec = n_bytes >> 4;
        if (stream_nt) {
            for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                const uint32_t voff = vi << 4;
                const kir_u32x4 v = kir_raw_buffer_load_b128<KirCoherency::CACHE_ALL>(src_rsrc, voff);
                kir_raw_buffer_store_b128<KirCoherency::NON_TEMPORAL>(v, dst_rsrc, voff);
            }
        } else {
            for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                const uint32_t voff = vi << 4;
                const kir_u32x4 v = kir_raw_buffer_load_b128<KirCoherency::CACHE_ALL>(src_rsrc, voff);
                kir_raw_buffer_store_b128<KirCoherency::CACHE_ALL>(v, dst_rsrc, voff);
            }
        }
        done = n_vec << 4;
    }
    if (done < n_bytes) {
        const uint32_t rem_u32 = (n_bytes - done) >> 2;
        if (stream_nt) {
            for (uint32_t i = gid; i < rem_u32; i += gstride) {
                const uint32_t voff = done + (i << 2);
                const uint32_t v = kir_raw_buffer_load_b32<KirCoherency::CACHE_ALL>(src_rsrc, voff);
                kir_raw_buffer_store_b32<KirCoherency::NON_TEMPORAL>(v, dst_rsrc, voff);
            }
        } else {
            for (uint32_t i = gid; i < rem_u32; i += gstride) {
                const uint32_t voff = done + (i << 2);
                const uint32_t v = kir_raw_buffer_load_b32<KirCoherency::CACHE_ALL>(src_rsrc, voff);
                kir_raw_buffer_store_b32<KirCoherency::CACHE_ALL>(v, dst_rsrc, voff);
            }
        }
    }
}

__device__ __forceinline__ bool pp_wait_doorbell(
    G_CPTR(uint32_t) flag_p,
    uint32_t seq,
    G_CPTR(Hix2P2pState) ps,
    uint64_t wait_ticks_override,
    G_CPTR(uint32_t) abort_p) {
    const uint64_t wait_ticks = (ps != nullptr)
        ? hix2_p2p_effective_wait_ticks(ps, wait_ticks_override)
        : ((wait_ticks_override != 0ull) ? wait_ticks_override : kPpDefaultWaitTicks);
    const uint64_t ticks_per_ms = (ps != nullptr && ps->ticks_per_ms != 0ull)
        ? ps->ticks_per_ms
        : kPpDefaultTicksPerMs;
    uint32_t poll_iter = 0u;
    uint64_t t0 = 0ull;
    while (hix2_p2p_before(hix2_g_atomic_load_sys_u32(flag_p), seq)) {
        __builtin_amdgcn_s_sleep(1);
        if ((++poll_iter & 255u) != 0u) continue;
        if (abort_p != nullptr) {
            const uint32_t ab_seq = hix2_g_atomic_load_sys_u32(abort_p);
            if (ab_seq != 0u && !hix2_p2p_before(ab_seq, seq)) {
                if (!hix2_p2p_before(hix2_g_atomic_load_sys_u32(flag_p), seq)) {
                    break;
                }
                return true;
            }
        }
        const uint64_t now = gpu_wall_clock64();
        if (t0 == 0ull) t0 = now;
        const uint64_t dt = now - t0;
        if (ps != nullptr) {
            G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
            const bool aborted_elsewhere = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0u);
            if (aborted_elsewhere || dt > wait_ticks) {
                if (!hix2_p2p_before(hix2_g_atomic_load_sys_u32(flag_p), seq)) {
                    break;
                }
                G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
                hix2_p2p_abort_ms(
                    timeout_p,
                    report_p,
                    3u,
                    ps->rank,
                    seq,
                    hix2_p2p_ticks_to_ms(dt, ticks_per_ms),
                    aborted_elsewhere ? HIX2_AR_REC_LIVE : 0u);
                return true;
            }
        } else if (dt > wait_ticks) {
            return true;
        }
    }
    return false;
}

// Push [M, H] activations from local stage output to next stage's P2P BAR (or
// coherent host-pinned fallback) slot, flush vector global stores, coordinate
// multi-CTA completion, and release the remote doorbell flag = seq.
extern "C" __global__ __launch_bounds__(256)
void hix2_pp_push_act(Hix2PpHandoffArgs args) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t n_blocks = (args.n_blocks != 0u) ? args.n_blocks : 1u;
    const uint32_t gid = bid * kPpThreads + tid;
    const uint32_t gstride = n_blocks * kPpThreads;

    const bool stream_nt = (args.flags & HIX2_PP_FLAG_STREAM_NT) != 0u;

    pp_copy_bytes_vec(args.src_va, args.dst_stage_va, args.n_bytes, gid, gstride, stream_nt);
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");

    if (n_blocks == 1u) {
        __syncthreads();
        if (tid == 0u && args.dst_flag_va != 0ull) {
            G_PTR(uint32_t) flag_p = reinterpret_cast<G_PTR(uint32_t)>(args.dst_flag_va);
            hix2_g_atomic_store_sys_u32(flag_p, args.seq);
        }
        return;
    }

    __syncthreads();
    if (tid == 0u) {
        const uint32_t p = args.slot & 1u;
        G_PTR(uint32_t) arrive_p = reinterpret_cast<G_PTR(uint32_t)>(args.local_arrive_va);
        const uint32_t prev = __hip_atomic_fetch_add(&arrive_p[p], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == n_blocks) {
            __hip_atomic_store(&arrive_p[p], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (args.dst_flag_va != 0ull) {
                G_PTR(uint32_t) flag_p = reinterpret_cast<G_PTR(uint32_t)>(args.dst_flag_va);
                hix2_g_atomic_store_sys_u32(flag_p, args.seq);
            }
        }
    }
}

// Acquire-wait on local_flag_va >= seq with bounded timeout, then optionally copy
// [M, H] activations from the staging buffer into dst_stage_va (pass 0 for zero-copy wait).
extern "C" __global__ __launch_bounds__(256)
void hix2_pp_wait_recv(Hix2PpHandoffArgs args) {
    __shared__ uint32_t s_abort;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t n_blocks = (args.n_blocks != 0u) ? args.n_blocks : 1u;
    const uint32_t gid = bid * kPpThreads + tid;
    const uint32_t gstride = n_blocks * kPpThreads;
    const uint32_t p = args.slot & 1u;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint32_t) flag_p = reinterpret_cast<G_CPTR(uint32_t)>(args.local_flag_va);
    G_PTR(uint32_t) wake_p = reinterpret_cast<G_PTR(uint32_t)>(args.local_arrive_va);
    G_CPTR(uint32_t) abort_p = (args.local_arrive_va != 0ull) ? &wake_p[32u + p] : nullptr;

    if (n_blocks == 1u) {
        if (tid == 0u) {
            const bool aborted = (args.local_flag_va != 0ull)
                ? pp_wait_doorbell(flag_p, args.seq, ps, args.wait_ticks, abort_p)
                : false;
            if (aborted && args.local_arrive_va != 0ull) {
                const uint32_t cur_ab = hix2_g_atomic_load_sys_u32(&wake_p[32u + p]);
                if (cur_ab == 0u || hix2_p2p_before(cur_ab, args.seq)) {
                    hix2_g_atomic_store_sys_u32(&wake_p[32u + p], args.seq);
                }
            }
            s_abort = aborted ? 1u : 0u;
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            uint32_t ab = 0u;
            if (bid == 0u) {
                if (args.local_flag_va != 0ull && pp_wait_doorbell(flag_p, args.seq, ps, args.wait_ticks, abort_p)) {
                    ab = 1u;
                    if (args.local_arrive_va != 0ull) {
                        const uint32_t cur_ab = hix2_g_atomic_load_sys_u32(&wake_p[32u + p]);
                        if (cur_ab == 0u || hix2_p2p_before(cur_ab, args.seq)) {
                            hix2_g_atomic_store_sys_u32(&wake_p[32u + p], args.seq);
                        }
                    }
                }
                __hip_atomic_store(&wake_p[16u + p], args.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                uint32_t iter = 0u;
                while (hix2_p2p_before(__hip_atomic_load(&wake_p[16u + p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), args.seq)) {
                    if (++iter > 8u) __builtin_amdgcn_s_sleep(1);
                }
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                const uint32_t ab_val = __hip_atomic_load(&wake_p[32u + p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (ab_val != 0u && !hix2_p2p_before(ab_val, args.seq)) {
                    ab = 1u;
                }
            }
            if (ab == 0u && args.dst_stage_va != 0ull) {
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            }
            s_abort = ab;
        }
        __syncthreads();
    }

    if (s_abort != 0u || args.dst_stage_va == 0ull || args.n_bytes == 0u) {
        return;
    }

    pp_copy_bytes_vec(args.src_va, args.dst_stage_va, args.n_bytes, gid, gstride, false);
}

// Single-wave last-stage token-ID writeback to Stage 0 over P2P BAR (or host-pinned fallback).
extern "C" __global__ __launch_bounds__(32)
void hix2_pp_token_writeback(Hix2PpHandoffArgs args) {
    using hix2_kir::KirCoherency;
    using hix2_kir::kir_raw_buffer_load_b32;
    using hix2_kir::kir_raw_buffer_store_b32;
    using hix2_kir::kir_uniform_srsrc;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t n_toks = args.n_bytes >> 2;
    const uint32_t wb_bytes = n_toks << 2;
    if (wb_bytes != 0u && args.src_va != 0ull && args.dst_stage_va != 0ull) {
        const auto src_rsrc = kir_uniform_srsrc(args.src_va, wb_bytes);
        const auto dst_rsrc = kir_uniform_srsrc(args.dst_stage_va, wb_bytes);
        for (uint32_t i = lane; i < n_toks; i += 32u) {
            const uint32_t voff = i << 2;
            const uint32_t tok = kir_raw_buffer_load_b32<KirCoherency::CACHE_ALL>(src_rsrc, voff);
            kir_raw_buffer_store_b32<KirCoherency::CACHE_ALL>(tok, dst_rsrc, voff);
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (lane == 0u && args.dst_flag_va != 0ull) {
        G_PTR(uint32_t) flag_p = reinterpret_cast<G_PTR(uint32_t)>(args.dst_flag_va);
        hix2_g_atomic_store_sys_u32(flag_p, args.seq);
    }
}
