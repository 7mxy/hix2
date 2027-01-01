#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_p2p_common.h"

static constexpr uint32_t kP2pThreads = 256u;

__device__ __forceinline__ uint32_t p2p_push_peer_idx(uint32_t rank, uint32_t world, uint32_t step) {
    if (world == 4u) {
        static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
        return rank ^ kOff[step - 1u];
    }
    return ((world & (world - 1u)) == 0u)
        ? (rank ^ step)
        : ((rank + step < world) ? (rank + step) : (rank + step - world));
}

__device__ __forceinline__ uint32_t p2p_active_blocks(uint32_t sg, uint32_t g_align, uint32_t n_blocks) {
    const uint32_t needed = (sg + g_align - 1u) / g_align;
    const uint32_t active = (needed == 0u) ? 1u : needed;
    return (active < n_blocks) ? active : n_blocks;
}

__device__ __forceinline__ void p2p_barrier_cache_inv() {
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
    asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
#else
    asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ bool p2p_barrier_sync_mask(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    uint32_t p,
    uint32_t n_blocks,
    uint32_t peer_mask,
    uint64_t wait_ticks_override = 0ull) {
    __shared__ uint32_t s_abort;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;

    G_PTR(uint32_t) arrive_p = reinterpret_cast<G_PTR(uint32_t)>(ps->arrive_va);
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (n_blocks == 1u) {
        if (t == 0u) {
            s_abort = 0u;
            __hip_atomic_store(seq_p, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            hix2_p2p_announce_mask_fast<false>(ps, rank, peer_mask, seq);
            if (hix2_p2p_wait_mask_fast<false>(ps, rank, peer_mask, seq, wait_ticks_override)) {
                s_abort = 1u;
            }
        }
        __syncthreads();
        p2p_barrier_cache_inv();
        return s_abort != 0u;
    }

    if (t == 0u) {
        s_abort = 0u;
        (void)__hip_atomic_fetch_add(&arrive_p[p], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);

        if (b == 0u) {
            uint32_t bar_iter = 0u;
            uint64_t t0 = 0ull;
            while (__hip_atomic_load(&arrive_p[p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < n_blocks) {
                if (++bar_iter > 8u) __builtin_amdgcn_s_sleep(1);
                if ((bar_iter & 255u) != 0u) continue;
                const uint64_t now = gpu_wall_clock64();
                if (t0 == 0ull) t0 = now;
                const uint64_t dt = now - t0;
                const uint64_t wait_ticks = hix2_p2p_effective_wait_ticks(ps, wait_ticks_override);
                if (dt > wait_ticks) {
                    const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
                    G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
                    hix2_p2p_abort_ms(timeout_p, report_p, 1u, rank, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), 0u);
                    s_abort = 1u;
                    break;
                }
            }
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (s_abort == 0u) {
                hix2_p2p_announce_mask_fast<false>(ps, rank, peer_mask, seq);
                __hip_atomic_store(&arrive_p[p], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&arrive_p[1u - p], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(seq_p, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (hix2_p2p_wait_mask_fast<false>(ps, rank, peer_mask, seq, wait_ticks_override)) {
                    s_abort = 1u;
                }
            }
            if (s_abort != 0u) {
                __hip_atomic_store(&arrive_p[32u + p], seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            // Local release flag on separate cacheline (byte offset 64+4*p) wakes all other CTAs.
            __hip_atomic_store(&arrive_p[16u + p], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            uint32_t bar_iter = 0u;
            while (hix2_p2p_before(__hip_atomic_load(&arrive_p[16u + p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), seq)) {
                if (++bar_iter > 8u) __builtin_amdgcn_s_sleep(1);
                if ((bar_iter & 255u) == 0u && __atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) {
                    s_abort = 1u;
                    break;
                }
            }
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (s_abort == 0u && !hix2_p2p_before(__hip_atomic_load(&arrive_p[32u + p], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), seq)) {
                s_abort = 1u;
            }
        }
    }
    __syncthreads();
    p2p_barrier_cache_inv();
    return s_abort != 0u;
}

__device__ __forceinline__ bool p2p_barrier_sync(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    uint32_t p,
    uint32_t n_blocks,
    bool wait_own_flag,
    uint64_t wait_ticks_override = 0ull) {
    (void)wait_own_flag;
    const uint32_t world = ps->world;
    const uint32_t all_mask = (world >= 32u) ? 0xFFFFFFFFu : ((1u << world) - 1u);
    return p2p_barrier_sync_mask(ps, seq, p, n_blocks, all_mask, wait_ticks_override);
}

template <typename T, typename LoadFn>
__device__ __forceinline__ uint4 p2p_pack_vec4(const LoadFn& load, uint32_t vi) {
    if constexpr (LoadFn::kCanVec4) {
        if (load.canVec4()) {
            return load.loadVec4(vi);
        }
    }
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t base = vi * kVec;
    if constexpr (sizeof(T) == 2u) {
        const uint32_t w0 = static_cast<uint32_t>(load(base + 0u)) |
                            (static_cast<uint32_t>(load(base + 1u)) << 16);
        const uint32_t w1 = static_cast<uint32_t>(load(base + 2u)) |
                            (static_cast<uint32_t>(load(base + 3u)) << 16);
        const uint32_t w2 = static_cast<uint32_t>(load(base + 4u)) |
                            (static_cast<uint32_t>(load(base + 5u)) << 16);
        const uint32_t w3 = static_cast<uint32_t>(load(base + 6u)) |
                            (static_cast<uint32_t>(load(base + 7u)) << 16);
        return make_uint4(w0, w1, w2, w3);
    } else if constexpr (sizeof(T) == 4u) {
        return make_uint4(
            __builtin_bit_cast(uint32_t, load(base + 0u)),
            __builtin_bit_cast(uint32_t, load(base + 1u)),
            __builtin_bit_cast(uint32_t, load(base + 2u)),
            __builtin_bit_cast(uint32_t, load(base + 3u)));
    } else if constexpr (sizeof(T) == 8u) {
        const uint64_t u0 = __builtin_bit_cast(uint64_t, load(base + 0u));
        const uint64_t u1 = __builtin_bit_cast(uint64_t, load(base + 1u));
        return make_uint4(
            static_cast<uint32_t>(u0), static_cast<uint32_t>(u0 >> 32),
            static_cast<uint32_t>(u1), static_cast<uint32_t>(u1 >> 32));
    } else {
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        T* pe = reinterpret_cast<T*>(&out);
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) pe[q] = load(base + q);
        return out;
    }
}

template <typename T, typename LoadFn>
__device__ __forceinline__ bool p2p_exchange_barrier(
    G_CPTR(Hix2P2pState) ps,
    const LoadFn& load,
    uint32_t n_elems,
    uint32_t n_blocks,
    uint32_t& out_parity) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;

    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t nt = static_cast<uint32_t>(blockDim.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);
    const uint32_t pace = ps->pace;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    const uint32_t gid = b * nt + t;
    const uint32_t gstride = n_blocks * nt;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t n_vec = n_elems / kVec;
    const bool preload_vec = (pace == 0u && kVec > 1u && world == 4u && n_vec <= gstride && gid < n_vec);
    uint4 pre_pack = make_uint4(0u, 0u, 0u, 0u);
    if (preload_vec) {
        pre_pack = p2p_pack_vec4<T>(load, gid);
    }

    if (t == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t p = seq & 1u;
    out_parity = p;

    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq);
        }
        return true;
    }

    // 1. Staggered XOR-ring push of local payload into each peer's uncached staging slot for `rank`
    //    (or single NUMA-local write to own slot when coherent host-mailbox transport is active).
    const uint64_t slot_off_elems = (static_cast<uint64_t>(p) * world + rank) * max_elems;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    if (host_mb) {
        G_PTR(T) self_dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + slot_off_elems;
        if (pace == 0u && kVec > 1u) {
            if constexpr (LoadFn::kCanVec4) {
                if (load.canVec4()) {
                    G_PTR(v4u32) d4 = reinterpret_cast<G_PTR(v4u32)>(self_dst);
                    for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                        const uint4 v = load.loadVec4(vi);
                        __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, d4 + vi);
                    }
                } else {
                    for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                        const uint4 pack = preload_vec ? pre_pack : p2p_pack_vec4<T>(load, vi);
                        __builtin_nontemporal_store(v4u32{pack.x, pack.y, pack.z, pack.w}, reinterpret_cast<G_PTR(v4u32)>(self_dst) + vi);
                    }
                }
            } else {
                for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                    const uint4 pack = preload_vec ? pre_pack : p2p_pack_vec4<T>(load, vi);
                    __builtin_nontemporal_store(v4u32{pack.x, pack.y, pack.z, pack.w}, reinterpret_cast<G_PTR(v4u32)>(self_dst) + vi);
                }
            }
            for (uint32_t i = n_vec * kVec + gid; i < n_elems; i += gstride) {
                self_dst[i] = load(i);
            }
        } else {
            for (uint32_t i = gid; i < n_elems; i += gstride) {
                self_dst[i] = load(i);
                for (uint32_t q = 0u; q < pace; ++q) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
    } else if (pace == 0u && kVec > 1u && world > 1u) {
        bool did_step_xor = false;
        if constexpr (LoadFn::kCanVec4) {
            if (load.canVec4() && n_vec >= 4096u) {
                const uint32_t v_align = 32u;
                const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
                const uint32_t vA = (b * vpb < n_vec) ? (b * vpb) : n_vec;
                const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;
                if (vA < vB) {
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = p2p_push_peer_idx(rank, world, k);
                        G_PTR(v4u32) d4 = reinterpret_cast<G_PTR(v4u32)>(
                            reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems);
                        for (uint32_t vi = vA + t; vi < vB; vi += nt) {
                            const uint4 v = load.loadVec4(vi);
                            __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, d4 + vi);
                        }
                    }
                }
                did_step_xor = true;
            }
        }
        if (!did_step_xor) {
            if (world == 4u) {
                static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
                if (n_vec <= gstride) {
                    if (gid < n_vec) {
                        const v4u32 vv{pre_pack.x, pre_pack.y, pre_pack.z, pre_pack.w};
                        #pragma unroll
                        for (uint32_t s = 0u; s < 3u; ++s) {
                            G_PTR(v4u32) dj = reinterpret_cast<G_PTR(v4u32)>(
                                reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank ^ kOff[s]]) + slot_off_elems);
                            __builtin_nontemporal_store(vv, dj + gid);
                        }
                    }
                } else {
                    // Sequential per-peer bursts in NBIO-friendly order (no 3-peer interleaved store_nt).
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        G_PTR(v4u32) dj = reinterpret_cast<G_PTR(v4u32)>(
                            reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank ^ kOff[s]]) + slot_off_elems);
                        for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                            const uint4 pack = p2p_pack_vec4<T>(load, vi);
                            const v4u32 vv{pack.x, pack.y, pack.z, pack.w};
                            __builtin_nontemporal_store(vv, dj + vi);
                        }
                    }
                }
            } else {
                for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                    const uint4 pack = p2p_pack_vec4<T>(load, vi);
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = p2p_push_peer_idx(rank, world, k);
                        G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(
                            reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems);
                        d4[vi] = pack;
                    }
                }
            }
        }
        if (n_vec * kVec < n_elems) {
            for (uint32_t i = n_vec * kVec + gid; i < n_elems; i += gstride) {
                const T val = load(i);
                for (uint32_t k = 1u; k < world; ++k) {
                    const uint32_t j = p2p_push_peer_idx(rank, world, k);
                    G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems;
                    dst[i] = val;
                }
            }
        }
    } else {
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = p2p_push_peer_idx(rank, world, k);
            G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems;
            for (uint32_t i = gid; i < n_elems; i += gstride) {
                dst[i] = load(i);
                for (uint32_t q = 0u; q < pace; ++q) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
        }
    }
    // Flush vector global P2P stores on ALL waves before thread 0 increments arrive counter.
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    return p2p_barrier_sync(ps, seq, p, n_blocks, false);
}

template <typename T>
struct DirectLoad {
    G_CPTR(T) ptr;
    static constexpr bool kCanVec4 = true;
    __device__ __forceinline__ T operator()(uint32_t i) const { return ptr[i]; }
    __device__ __forceinline__ bool canVec4() const {
        return (reinterpret_cast<uint64_t>(ptr) & 15ull) == 0ull;
    }
    __device__ __forceinline__ uint4 loadVec4(uint32_t vi) const {
        return reinterpret_cast<G_CPTR(uint4)>(ptr)[vi];
    }
};

template <typename T, int W>
__device__ __forceinline__ void p2p_sum_vec(
    G_CPTR(T) in_p,
    G_PTR(T) out_p,
    G_CPTR(Hix2P2pState) ps,
    uint32_t parity,
    uint32_t rank,
    uint64_t max_elems,
    uint32_t n_vec,
    uint32_t gid,
    uint32_t gstride) {
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    G_CPTR(T) mine_base = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                           (static_cast<uint64_t>(parity) * W) * max_elems;
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

    G_CPTR(uint4) srcs[W];
    #pragma unroll
    for (int j = 0; j < W; ++j) {
        if (static_cast<uint32_t>(j) == rank) {
            srcs[j] = in4;
        } else if (host_mb) {
            const uint64_t peer_off = (static_cast<uint64_t>(parity) * W + static_cast<uint32_t>(j)) * max_elems;
            srcs[j] = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j]) + peer_off);
        } else {
            srcs[j] = reinterpret_cast<G_CPTR(uint4)>(mine_base + static_cast<uint64_t>(j) * max_elems);
        }
    }
    for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
        uint4 x[W];
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            x[j] = srcs[j][vi];
        }
        float acc[kVec];
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const T* ep = reinterpret_cast<const T*>(&x[j]);
            #pragma unroll
            for (uint32_t q = 0u; q < kVec; ++q) {
                if constexpr (sizeof(T) == 2u) {
                    acc[q] += hix2_h_bits2f(ep[q]);
                } else {
                    acc[q] += ep[q];
                }
            }
        }
        uint4 res;
        T* rp = reinterpret_cast<T*>(&res);
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) {
            if constexpr (sizeof(T) == 2u) {
                rp[q] = hix2_f2h_bits(acc[q]);
            } else {
                rp[q] = acc[q];
            }
        }
        out4[vi] = res;
    }
}

template <typename T, int W>
__device__ __forceinline__ void p2p_rs_ag_phase2_vec(
    G_CPTR(T) in_p,
    G_PTR(T) out_p,
    G_CPTR(T) mine_p1,
    G_CPTR(Hix2P2pState) ps,
    uint32_t p1,
    uint64_t p2_slot_off,
    uint32_t my_start,
    uint32_t my_vec,
    uint64_t max_elems,
    uint32_t rank,
    uint32_t gid,
    uint32_t gstride) {
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
    for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
        uint4 x[W];
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            G_CPTR(uint4) src4;
            if (static_cast<uint32_t>(j) == rank) {
                src4 = in4;
            } else if (host_mb) {
                const uint64_t peer_p1_off = (static_cast<uint64_t>(p1) * static_cast<uint32_t>(W) + rank) * max_elems;
                src4 = reinterpret_cast<G_CPTR(uint4)>(reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j]) + peer_p1_off);
            } else {
                src4 = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(j) * max_elems);
            }
            x[j] = src4[vi];
        }
        float acc[kVec];
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            const T* ep = reinterpret_cast<const T*>(&x[j]);
            #pragma unroll
            for (uint32_t q = 0u; q < kVec; ++q) {
                if constexpr (sizeof(T) == 2u) {
                    acc[q] += hix2_h_bits2f(ep[q]);
                } else {
                    acc[q] += ep[q];
                }
            }
        }
        uint4 res;
        T* rp = reinterpret_cast<T*>(&res);
        #pragma unroll
        for (uint32_t q = 0u; q < kVec; ++q) {
            if constexpr (sizeof(T) == 2u) {
                rp[q] = hix2_f2h_bits(acc[q]);
            } else {
                rp[q] = acc[q];
            }
        }
        out4[vi] = res;
        if (host_mb) {
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + p2_slot_off);
            dst4[vi] = res;
        } else {
            #pragma unroll
            for (int k = 1; k < W; ++k) {
                const uint32_t j = (rank + static_cast<uint32_t>(k) < static_cast<uint32_t>(W))
                    ? (rank + static_cast<uint32_t>(k))
                    : (rank + static_cast<uint32_t>(k) - static_cast<uint32_t>(W));
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                    reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off);
                dst4[vi] = res;
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ void p2p_allreduce_rs_ag_impl(Hix2P2pAllReduceArgs args) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(T) in_p = reinterpret_cast<G_CPTR(T)>(args.in_va);
    G_PTR(T) out_p = reinterpret_cast<G_PTR(T)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq = __atomic_load_n(seq_p, __ATOMIC_ACQUIRE) + 1u;
        s_abort = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq1 = s_seq;
    const uint32_t p1 = seq1 & 1u;
    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq1, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t n_vec_ceil = (n + kVec - 1u) / kVec;
    const uint32_t chunk_vecs = (n_vec_ceil + world - 1u) / world;
    const uint32_t chunk_elems = chunk_vecs * kVec;
    const bool aligned_io = ((args.in_va | args.out_va) & 15ull) == 0ull;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;

    // Phase 1: Reduce-Scatter push — each rank pushes only peer j's slice (1/(world) of payload).
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * world + rank) * max_elems;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
        const uint32_t j_start = (j * chunk_elems < n) ? (j * chunk_elems) : n;
        const uint32_t j_end = ((j + 1u) * chunk_elems < n) ? ((j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_PTR(T) dst = host_mb
            ? (reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + (static_cast<uint64_t>(p1) * world + j) * max_elems)
            : (reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p1_slot_off);
        uint32_t done = 0u;
        if (aligned_io && j_len >= kVec) {
            const uint32_t j_vec = j_len / kVec;
            G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(in_p + j_start);
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst);
            for (uint32_t vi = gid; vi < j_vec; vi += gstride) {
                dst4[vi] = src4[vi];
            }
            done = j_vec * kVec;
        }
        for (uint32_t i = done + gid; i < j_len; i += gstride) {
            dst[i] = in_p[j_start + i];
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq1, p1, n_blocks, true)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: Reduce own slice from phase-1 peer staging and write simultaneously to
    // final out_p[my_start..] AND peers' phase-2 staging slots (p2 = 1 - p1).
    const uint32_t seq2 = seq1 + 1u;
    const uint32_t p2 = seq2 & 1u;
    const uint32_t my_start = (rank * chunk_elems < n) ? (rank * chunk_elems) : n;
    const uint32_t my_end = ((rank + 1u) * chunk_elems < n) ? ((rank + 1u) * chunk_elems) : n;
    const uint32_t my_len = my_end - my_start;
    G_CPTR(T) mine_p1 = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(p1) * world) * max_elems;
    const uint64_t p2_slot_off = (static_cast<uint64_t>(p2) * world + rank) * max_elems;

    uint32_t my_done = 0u;
    if (aligned_io && my_len >= kVec) {
        const uint32_t my_vec = my_len / kVec;
        if (world == 2u) {
            p2p_rs_ag_phase2_vec<T, 2>(in_p, out_p, mine_p1, ps, p1, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else if (world == 3u) {
            p2p_rs_ag_phase2_vec<T, 3>(in_p, out_p, mine_p1, ps, p1, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else if (world == 4u) {
            p2p_rs_ag_phase2_vec<T, 4>(in_p, out_p, mine_p1, ps, p1, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else if (world == 8u) {
            p2p_rs_ag_phase2_vec<T, 8>(in_p, out_p, mine_p1, ps, p1, p2_slot_off, my_start, my_vec, max_elems, rank, gid, gstride);
        } else {
            G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
            G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
            for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
                float acc[kVec];
                #pragma unroll
                for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
                for (uint32_t j = 0u; j < world; ++j) {
                    G_CPTR(uint4) src4;
                    if (j == rank) {
                        src4 = in4;
                    } else if (host_mb) {
                        src4 = reinterpret_cast<G_CPTR(uint4)>(
                            reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j]) + (static_cast<uint64_t>(p1) * world + rank) * max_elems);
                    } else {
                        src4 = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(j) * max_elems);
                    }
                    const uint4 xj = src4[vi];
                    const T* ep = reinterpret_cast<const T*>(&xj);
                    #pragma unroll
                    for (uint32_t q = 0u; q < kVec; ++q) {
                        if constexpr (sizeof(T) == 2u) {
                            acc[q] += hix2_h_bits2f(ep[q]);
                        } else {
                            acc[q] += ep[q];
                        }
                    }
                }
                uint4 res;
                T* rp = reinterpret_cast<T*>(&res);
                #pragma unroll
                for (uint32_t q = 0u; q < kVec; ++q) {
                    if constexpr (sizeof(T) == 2u) {
                        rp[q] = hix2_f2h_bits(acc[q]);
                    } else {
                        rp[q] = acc[q];
                    }
                }
                out4[vi] = res;
                if (host_mb) {
                    G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                        reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + p2_slot_off);
                    dst4[vi] = res;
                } else {
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                            reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off);
                        dst4[vi] = res;
                    }
                }
            }
        }
        my_done = my_vec * kVec;
    }
    for (uint32_t i = my_done + gid; i < my_len; i += gstride) {
        float sum = 0.0f;
        for (uint32_t j = 0u; j < world; ++j) {
            const T val = (j == rank)
                ? in_p[my_start + i]
                : (host_mb
                    ? reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j])[(static_cast<uint64_t>(p1) * world + rank) * max_elems + i]
                    : mine_p1[static_cast<uint64_t>(j) * max_elems + i]);
            if constexpr (sizeof(T) == 2u) {
                sum += hix2_h_bits2f(val);
            } else {
                sum += val;
            }
        }
        T res_val;
        if constexpr (sizeof(T) == 2u) {
            res_val = hix2_f2h_bits(sum);
        } else {
            res_val = sum;
        }
        out_p[my_start + i] = res_val;
        if (host_mb) {
            G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + p2_slot_off;
            dst[i] = res_val;
        } else {
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off;
                dst[i] = res_val;
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq2, p2, n_blocks, false)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: Local All-Gather — copy reduced remote slices from staging to out_p.
    G_CPTR(T) mine_p2 = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(p2) * world) * max_elems;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
        const uint32_t j_start = (j * chunk_elems < n) ? (j * chunk_elems) : n;
        const uint32_t j_end = ((j + 1u) * chunk_elems < n) ? ((j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_CPTR(T) src = host_mb
            ? (reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j]) + (static_cast<uint64_t>(p2) * world + j) * max_elems)
            : (mine_p2 + static_cast<uint64_t>(j) * max_elems);
        uint32_t done = 0u;
        if (((args.out_va & 15ull) == 0ull) && j_len >= kVec) {
            const uint32_t j_vec = j_len / kVec;
            G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src);
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(out_p + j_start);
            for (uint32_t vi = gid; vi < j_vec; vi += gstride) {
                dst4[vi] = src4[vi];
            }
            done = j_vec * kVec;
        }
        for (uint32_t i = done + gid; i < j_len; i += gstride) {
            out_p[j_start + i] = src[i];
        }
    }
}

template <typename T>
__device__ __forceinline__ void p2p_allreduce_impl(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t n = args.n_elems;
    const uint32_t world = ps->world;
    if (world >= 2u && n >= 32768u && ps->pace == 0u) {
        p2p_allreduce_rs_ag_impl<T>(args);
        return;
    }

    G_CPTR(T) in_p = reinterpret_cast<G_CPTR(T)>(args.in_va);
    G_PTR(T) out_p = reinterpret_cast<G_PTR(T)>(args.out_va);
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);

    uint32_t p = 0u;
    if (p2p_exchange_barrier<T>(ps, DirectLoad<T>{in_p}, n, n_blocks, p)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    G_CPTR(T) mine = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                      (static_cast<uint64_t>(p) * world) * max_elems;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    uint32_t done = 0u;
    if ((((args.in_va | args.out_va) & 15ull) == 0ull) && n >= kVec) {
        const uint32_t n_vec = n / kVec;
        if (world == 2u) {
            p2p_sum_vec<T, 2>(in_p, out_p, ps, p, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 3u) {
            p2p_sum_vec<T, 3>(in_p, out_p, ps, p, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 4u) {
            p2p_sum_vec<T, 4>(in_p, out_p, ps, p, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 8u) {
            p2p_sum_vec<T, 8>(in_p, out_p, ps, p, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        }
    }
    if (done < n) {
        for (uint32_t i = done + gid; i < n; i += gstride) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                const T val = (j == rank)
                    ? in_p[i]
                    : (host_mb
                        ? reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j])[(static_cast<uint64_t>(p) * world + j) * max_elems + i]
                        : mine[static_cast<uint64_t>(j) * max_elems + i]);
                if constexpr (sizeof(T) == 2u) {
                    sum += hix2_h_bits2f(val);
                } else {
                    sum += val;
                }
            }
            if constexpr (sizeof(T) == 2u) {
                out_p[i] = hix2_f2h_bits(sum);
            } else {
                out_p[i] = sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Three-Tier INT6 (ti8) Compressed 2-Phase RS+AG P2P AllReduce (FP16)
// ---------------------------------------------------------------------------
// Wire layout per shard slot (sg = max groups per shard, 256 elems/group, 6.1875 bpe):
//   codes: uint32_t[48 * sg] at 0                  (192 * sg B, 16B-aligned, 6b/elem)
//   rec:   uint32_t[sg]      at 192 * sg           (  4 * sg B, 16B-aligned)
//   scale: uint16_t[sg]      at 196 * sg           (  2 * sg B, 16B-aligned per 8-group pkt)
//   tail:  uint16_t[<=255]   at n_pkts_max * 1584  (exact FP16 tail if n % 256 != 0)
// Total slot bytes <= 198 * sg + 2094 << n * 2 <= ps->max_bytes (zero ABI/alloc changes).

static constexpr uint32_t kTi8Group = 256u;
static constexpr uint32_t kTi8Epl = 8u;
static constexpr uint32_t kTi8Lpg = 32u;
static constexpr float kTi8Rlim = 253.0f;
static constexpr float kTi8FloorInv = 1.0f / 48.0f;
static constexpr float kTi8FltMax = 3.402823466e+38F;

__device__ __forceinline__ void ti8_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void ti8_load8_f16(G_CPTR(uint16_t) p, float (&out)[kTi8Epl]) {
    const uint4 raw = *reinterpret_cast<G_CPTR(uint4)>(p);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        hix2_unpack_h2_word(w[j], out[2 * j], out[2 * j + 1]);
    }
}

__device__ __forceinline__ void ti8_store8_f16(G_PTR(uint16_t) p, const float (&v)[kTi8Epl]) {
    const uint4 out4 = make_uint4(
        hix2_pack_h2_bits(v[0], v[1]),
        hix2_pack_h2_bits(v[2], v[3]),
        hix2_pack_h2_bits(v[4], v[5]),
        hix2_pack_h2_bits(v[6], v[7]));
    *reinterpret_cast<G_PTR(uint4)>(p) = out4;
}

__device__ __forceinline__ void ti8_wht256(float (&v)[kTi8Epl], uint32_t lig) {
    #pragma unroll
    for (int h = 1; h < static_cast<int>(kTi8Epl); h <<= 1) {
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
            if ((i & h) == 0) {
                const float x = v[i];
                const float y = v[i ^ h];
                v[i] = x + y;
                v[i ^ h] = x - y;
            }
        }
    }
    const bool lo1 = (lig & 1u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<1>(v[i]);
        v[i] = lo1 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo2 = (lig & 2u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<2>(v[i]);
        v[i] = lo2 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo4 = (lig & 4u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<4>(v[i]);
        v[i] = lo4 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo8 = (lig & 8u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<8>(v[i]);
        v[i] = lo8 ? (v[i] + o) : (o - v[i]);
    }
    const bool lo16 = (lig & 16u) == 0u;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float o = hix2_shfl_xor_f32<16>(v[i]);
        v[i] = lo16 ? (v[i] + o) : (o - v[i]);
    }
    constexpr float kNrm = 0.0625f; // 1 / sqrt(256)
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        v[i] *= kNrm;
    }
}

template <int Mask>
__device__ __forceinline__ void ti8_merge_stats(
    float& m1,
    float& m2,
    float& sumsq,
    int& gidx,
    float& mval) {
    const float om1 = hix2_shfl_xor_f32<Mask>(m1);
    const float om2 = hix2_shfl_xor_f32<Mask>(m2);
    const float osq = hix2_shfl_xor_f32<Mask>(sumsq);
    const int ogidx = hix2_shfl_xor_i32<Mask>(gidx);
    const float omval = hix2_shfl_xor_f32<Mask>(mval);
    m2 = fmaxf(fminf(m1, om1), fmaxf(m2, om2));
    if (om1 > m1) {
        m1 = om1;
        gidx = ogidx;
        mval = omval;
    }
    sumsq += osq;
}

__device__ __forceinline__ void ti8_encode_group_v_f16(
    float (&v)[kTi8Epl],
    uint32_t lig,
    uint32_t& out_lo24,
    uint32_t& out_hi24,
    uint32_t& rec,
    uint16_t& scale_bits) {
    float m1 = -1.0f;
    float sumsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float a = fabsf(v[i]);
        sumsq += v[i] * v[i];
        if (a > m1) m1 = a;
    }
    m1 = fmaxf(m1, hix2_shfl_xor_f32<1>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<2>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<4>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<8>(m1));
    m1 = fmaxf(m1, hix2_shfl_xor_f32<16>(m1));
    sumsq += hix2_shfl_xor_f32<1>(sumsq);
    sumsq += hix2_shfl_xor_f32<2>(sumsq);
    sumsq += hix2_shfl_xor_f32<4>(sumsq);
    sumsq += hix2_shfl_xor_f32<8>(sumsq);
    sumsq += hix2_shfl_xor_f32<16>(sumsq);

    const float rms_rest = sqrtf(fmaxf(0.0f, sumsq - m1 * m1) * (1.0f / 255.0f));
    const float delta = rms_rest * kTi8FloorInv;
    float mn = kTi8FltMax;
    #pragma unroll
    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
        const float a = fabsf(v[i]);
        if (a >= delta && a > 0.0f && a < mn) mn = a;
    }
    mn = fminf(mn, hix2_shfl_xor_f32<1>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<2>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<4>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<8>(mn));
    mn = fminf(mn, hix2_shfl_xor_f32<16>(mn));

    float amax;
    const float tlim = (mn < (kTi8FltMax / kTi8Rlim)) ? (kTi8Rlim * mn) : kTi8FltMax;
    const bool fast_finite = isfinite(m1) && isfinite(sumsq);
    if (isfinite(m1) && m1 <= tlim) {
        amax = m1;
        rec = 0u;
    } else {
        float m1_o = -1.0f;
        float m2 = 0.0f;
        float sumsq_o = 0.0f;
        int li = 0;
        float mval = 0.0f;
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
            const float a = fabsf(v[i]);
            sumsq_o += v[i] * v[i];
            if (a > m1_o) {
                m2 = m1_o;
                m1_o = a;
                li = i;
                mval = v[i];
            } else if (a > m2) {
                m2 = a;
            }
        }
        int gidx = static_cast<int>(lig * kTi8Epl) + li;
        ti8_merge_stats<1>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<2>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<4>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<8>(m1_o, m2, sumsq_o, gidx, mval);
        ti8_merge_stats<16>(m1_o, m2, sumsq_o, gidx, mval);

        if (isfinite(m2) && (m2 <= tlim || !isfinite(m1_o))) {
            amax = m2;
            rec = 1u |
                  (static_cast<uint32_t>(gidx) << 4) |
                  (static_cast<uint32_t>(hix2_f2h_bits(mval)) << 16);
        } else if (isfinite(m1_o)) {
            ti8_wht256(v, lig);
            float a = 0.0f;
            #pragma unroll
            for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
                a = fmaxf(a, fabsf(v[i]));
            }
            a = fmaxf(a, hix2_shfl_xor_f32<1>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<2>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<4>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<8>(a));
            a = fmaxf(a, hix2_shfl_xor_f32<16>(a));
            amax = a;
            rec = 2u;
        } else {
            amax = 65504.0f * 31.0f;
            rec = 0u;
        }
    }

    scale_bits = hix2_f2h_bits(amax * (1.0f / 31.0f));
    float s = hix2_h_bits2f(scale_bits);
    if (!(s > 0.0f)) {
        s = 1.0f;
        scale_bits = 0x3C00u;
    } else if (!isfinite(s)) {
        s = 65504.0f;
        scale_bits = 0x7BFFu;
    }

    const float inv = 1.0f / s;
    uint32_t lo24 = 0u;
    uint32_t hi24 = 0u;
    if (fast_finite) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = static_cast<int>(rintf(v[i] * inv));
            qi = (qi < -31) ? -31 : ((qi > 31) ? 31 : qi);
            lo24 |= static_cast<uint32_t>(qi + 31) << (i * 6);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = static_cast<int>(rintf(v[4 + i] * inv));
            qi = (qi < -31) ? -31 : ((qi > 31) ? 31 : qi);
            hi24 |= static_cast<uint32_t>(qi + 31) << (i * 6);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
            const float sv = isfinite(v[i])
                ? (v[i] * inv)
                : (v[i] > 0.0f ? 31.0f : (v[i] < 0.0f ? -31.0f : 0.0f));
            int qi = static_cast<int>(rintf(sv));
            qi = (qi < -31) ? -31 : ((qi > 31) ? 31 : qi);
            const uint32_t qb = static_cast<uint32_t>(qi + 31) << ((i & 3) * 6);
            if (i < 4) lo24 |= qb;
            else hi24 |= qb;
        }
    }
    out_lo24 = lo24;
    out_hi24 = hi24;
}

__device__ __forceinline__ void ti8_decode_group_f16(
    uint32_t lo24,
    uint32_t hi24,
    uint32_t rec,
    float s,
    uint32_t lig,
    float (&v)[kTi8Epl]) {
    const float bias = -31.0f * s;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (lo24 >> (i * 6)) & 63u;
        v[i] = fmaf(static_cast<float>(q), s, bias);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = (hi24 >> (i * 6)) & 63u;
        v[4 + i] = fmaf(static_cast<float>(q), s, bias);
    }
    const uint32_t tag = rec & 3u;
    if (tag == 2u) {
        ti8_wht256(v, lig);
    } else if (tag == 1u) {
        const uint32_t oi = (rec >> 4) & 255u;
        if ((oi >> 3) == lig) {
            const int oi_e = static_cast<int>(oi & 7u);
            const float oval = hix2_h_bits2f(static_cast<uint16_t>(rec >> 16));
            #pragma unroll
            for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) {
                if (i == oi_e) v[i] = oval;
            }
        }
    }
}

static constexpr uint32_t kTi8PktGroups = 8u;
static constexpr uint32_t kTi8PktCodesU32 = kTi8PktGroups * 48u;
static constexpr uint32_t kTi8PktBytes = kTi8PktGroups * 198u;
static constexpr uint32_t kTi8PktU4 = kTi8PktBytes >> 4;

union alignas(16) Ti8Pkt8 {
    struct {
        uint32_t codes[kTi8PktCodesU32];
        uint32_t rec[kTi8PktGroups];
        uint16_t sc[kTi8PktGroups];
    } s;
    uint4 u4[kTi8PktU4];
};

union alignas(16) Ti8Burst16 {
    Ti8Pkt8 pkts[2];
    uint4 u4[2u * kTi8PktU4];
};

union alignas(16) Ti8Burst32 {
    Ti8Pkt8 pkts[4];
    uint4 u4[4u * kTi8PktU4];
};

struct alignas(16) Ti8SharedUnion {
    union {
        struct {
            Ti8Burst16 out[2];
        } p1;
        struct {
            Ti8Pkt8 in[2][3];
            Ti8Burst16 out;
        } p2;
        struct {
            Ti8Burst32 in[2];
        } p3;
    } u;
};

static_assert(sizeof(Ti8Pkt8) == kTi8PktBytes, "Ti8Pkt8 size mismatch");
static_assert(sizeof(Ti8SharedUnion) <= 32768u, "Ti8SharedUnion exceeds 32KB LDS");

__device__ __forceinline__ void ti8_pack_write_lds(
    Ti8Pkt8& pkt,
    uint32_t t,
    uint32_t lo24,
    uint32_t hi24,
    uint32_t rec,
    uint16_t sc_bits,
    bool valid) {
    const uint32_t o_lo24 = hix2_shfl_xor_u32<1>(lo24);
    const uint32_t o_hi24 = hix2_shfl_xor_u32<1>(hi24);
    if ((t & 1u) == 0u) {
        const uint32_t base = (t >> 1) * 3u;
        if (valid) {
            pkt.s.codes[base + 0u] = lo24 | (hi24 << 24);
            pkt.s.codes[base + 1u] = (hi24 >> 8) | (o_lo24 << 16);
            pkt.s.codes[base + 2u] = (o_lo24 >> 16) | (o_hi24 << 8);
        } else {
            pkt.s.codes[base + 0u] = 0u;
            pkt.s.codes[base + 1u] = 0u;
            pkt.s.codes[base + 2u] = 0u;
        }
    }
    if ((t & 31u) == 0u) {
        pkt.s.rec[t >> 5] = valid ? rec : 0u;
        pkt.s.sc[t >> 5] = valid ? sc_bits : 0u;
    }
}

__device__ __forceinline__ void ti8_unpack_from_lds(
    const Ti8Pkt8& pkt,
    uint32_t t,
    uint32_t& lo24,
    uint32_t& hi24) {
    const uint32_t base = (t >> 1) * 3u;
    if ((t & 1u) == 0u) {
        const uint32_t w0 = pkt.s.codes[base + 0u];
        const uint32_t w1 = pkt.s.codes[base + 1u];
        lo24 = w0 & 0xFFFFFFu;
        hi24 = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
    } else {
        const uint32_t w1 = pkt.s.codes[base + 1u];
        const uint32_t w2 = pkt.s.codes[base + 2u];
        lo24 = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        hi24 = w2 >> 8;
    }
}

__device__ __forceinline__ void ti8_load_peers_to_regs(
    G_CPTR(uint8_t) mine_p1,
    uint64_t max_bytes,
    uint32_t rank,
    uint32_t total_u4,
    uint32_t pkt_idx,
    uint32_t t,
    uint4& r0,
    uint4& r1) {
    const uint64_t byte_off = static_cast<uint64_t>(pkt_idx) * kTi8PktBytes;
    if (t < total_u4) {
        const uint32_t pi0 = (t < kTi8PktU4) ? 0u : ((t < 2u * kTi8PktU4) ? 1u : 2u);
        const uint32_t u4_0 = t - pi0 * kTi8PktU4;
        const uint32_t pr0 = (pi0 < rank) ? pi0 : (pi0 + 1u);
        G_CPTR(uint4) p0 = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(pr0) * max_bytes + byte_off);
        r0 = p0[u4_0];
    }
    const uint32_t t1 = t + kP2pThreads;
    if (t1 < total_u4) {
        const uint32_t pi1 = (t1 < kTi8PktU4) ? 0u : ((t1 < 2u * kTi8PktU4) ? 1u : 2u);
        const uint32_t u4_1 = t1 - pi1 * kTi8PktU4;
        const uint32_t pr1 = (pi1 < rank) ? pi1 : (pi1 + 1u);
        G_CPTR(uint4) p1_ptr = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(pr1) * max_bytes + byte_off);
        r1 = p1_ptr[u4_1];
    }
}

#define TI8_STORE_REGS_TO_LDS(buf_idx, r0, r1)                                           \
    do {                                                                                  \
        if (t < total_u4) {                                                               \
            const uint32_t pi0 = (t < kTi8PktU4) ? 0u : ((t < 2u * kTi8PktU4) ? 1u : 2u); \
            const uint32_t u4_0 = t - pi0 * kTi8PktU4;                                    \
            s_ti8.u.p2.in[(buf_idx)][pi0].u4[u4_0] = (r0);                                \
        }                                                                                 \
        const uint32_t t1 = t + kP2pThreads;                                              \
        if (t1 < total_u4) {                                                              \
            const uint32_t pi1 = (t1 < kTi8PktU4) ? 0u : ((t1 < 2u * kTi8PktU4) ? 1u : 2u); \
            const uint32_t u4_1 = t1 - pi1 * kTi8PktU4;                                   \
            s_ti8.u.p2.in[(buf_idx)][pi1].u4[u4_1] = (r1);                                \
        }                                                                                 \
    } while (0)

__device__ __forceinline__ void p2p_allreduce_rs_ag_ti8_impl(Hix2P2pAllReduceArgs args) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;
    __shared__ Ti8SharedUnion s_ti8;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_bytes = ps->max_bytes;

    const uint32_t n_groups = n / kTi8Group;
    const uint32_t tail_elems = n - n_groups * kTi8Group;
    const uint32_t gbase = n_groups / world;
    const uint32_t grem = n_groups % world;
    const uint32_t sg = gbase + ((grem != 0u) ? 1u : 0u);
    const uint32_t g_align = kTi8PktGroups;
    const uint32_t active_blocks = p2p_active_blocks(sg, g_align, n_blocks);
    if (b >= active_blocks) return;

    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = active_blocks * kP2pThreads;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    ti8_lds_barrier();

    const uint32_t seq1 = s_seq;
    const uint32_t p1 = seq1 & 1u;
    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq1, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    auto g_off = [gbase, grem](uint32_t s) -> uint32_t {
        return s * gbase + ((s < grem) ? s : grem);
    };
    auto g_len = [gbase, grem](uint32_t s) -> uint32_t {
        return gbase + ((s < grem) ? 1u : 0u);
    };

    const uint32_t n_pkts_max = (sg + kTi8PktGroups - 1u) / kTi8PktGroups;
    const uint32_t tail_off = n_pkts_max * kTi8PktBytes;
    const uint32_t gpb = (((sg + active_blocks - 1u) / active_blocks) + (g_align - 1u)) & ~(g_align - 1u);
    const uint32_t gA = (b * gpb < sg) ? (b * gpb) : sg;
    const uint32_t gB = (gA + gpb < sg) ? (gA + gpb) : sg;

    // Phase 1: Encode local contribution into contiguous 8-group packets (16 groups/burst) and push via NT stores.
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * world + rank) * max_bytes;
    uint32_t p1_buf = 0u;
    for (uint32_t step = 1u; step < world; ++step) {
        const uint32_t owner = p2p_push_peer_idx(rank, world, step);
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA < gE) {
            G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[owner]) + p1_slot_off;
            G_CPTR(uint16_t) src = in_p + static_cast<uint64_t>(g_off(owner)) * kTi8Group;
            for (uint32_t g0 = gA; g0 < gE; g0 += 16u) {
                const uint32_t cnt = (gE - g0 < 16u) ? (gE - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                uint4 raw_p[2];
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    if (sub < n_pkts) {
                        const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                        if (t < sub_cnt * kTi8Lpg) {
                            const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                            raw_p[sub] = *reinterpret_cast<G_CPTR(uint4)>(src + static_cast<uint64_t>(k) * kTi8Epl);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    if (sub < n_pkts) {
                        const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                        const bool valid = (t < sub_cnt * kTi8Lpg);
                        uint32_t lo24 = 0u, hi24 = 0u, rec = 0u;
                        uint16_t sc_bits = 0u;
                        if (valid) {
                            float v[kTi8Epl];
                            const uint32_t w[4] = {raw_p[sub].x, raw_p[sub].y, raw_p[sub].z, raw_p[sub].w};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hix2_unpack_h2_word(w[j], v[2 * j], v[2 * j + 1]);
                            ti8_encode_group_v_f16(v, t & 31u, lo24, hi24, rec, sc_bits);
                        }
                        ti8_pack_write_lds(s_ti8.u.p1.out[p1_buf].pkts[sub], t, lo24, hi24, rec, sc_bits, valid);
                    }
                }
                ti8_lds_barrier();
                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                const uint32_t pkt0 = g0 >> 3;
                G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(dst + static_cast<uint64_t>(pkt0) * kTi8PktBytes);
                for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                    const uint4 v = s_ti8.u.p1.out[p1_buf].u4[idx];
                    __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, dst4 + idx);
                }
                p1_buf ^= 1u;
            }
        }
    }
    if (tail_elems > 0u && b == 0u && rank != 0u && t < tail_elems) {
        G_PTR(uint16_t) tail_dst = reinterpret_cast<G_PTR(uint16_t)>(
            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[0]) + p1_slot_off + tail_off);
        tail_dst[t] = in_p[static_cast<uint64_t>(n_groups) * kTi8Group + t];
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq1, p1, active_blocks, true)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: Reduce own slice from phase-1 peer staging, re-encode, broadcast to peers, decode to my_out.
    const uint32_t seq2 = seq1 + 1u;
    const uint32_t p2 = seq2 & 1u;
    const uint32_t my_glen = g_len(rank);
    const uint32_t gM = (gB < my_glen) ? gB : my_glen;
    G_CPTR(uint16_t) my_in = in_p + static_cast<uint64_t>(g_off(rank)) * kTi8Group;
    G_PTR(uint16_t) my_out = out_p + static_cast<uint64_t>(g_off(rank)) * kTi8Group;
    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * world * max_bytes;
    const uint64_t p2_slot_off = (static_cast<uint64_t>(p2) * world + rank) * max_bytes;

    if (gA < gM) {
        if (world == 3u || world == 4u) {
            const uint32_t n_peers = world - 1u;
            const uint32_t total_u4 = n_peers * kTi8PktU4;
            uint32_t ibuf = 0u;
            {
                uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
                ti8_load_peers_to_regs(mine_p1, max_bytes, rank, total_u4, gA >> 3, t, r0, r1);
                TI8_STORE_REGS_TO_LDS(0u, r0, r1);
            }
            ti8_lds_barrier();

            for (uint32_t g0 = gA; g0 < gM; g0 += 16u) {
                const uint32_t cnt = (gM - g0 < 16u) ? (gM - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_g0 = g0 + (sub << 3);
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    const uint32_t next_g0 = sub_g0 + 8u;
                    const bool has_next = (next_g0 < gM);
                    uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 nx1 = make_uint4(0u, 0u, 0u, 0u);
                    if (has_next) {
                        ti8_load_peers_to_regs(mine_p1, max_bytes, rank, total_u4, next_g0 >> 3, t, nx0, nx1);
                    }
                    const bool valid = (t < sub_cnt * kTi8Lpg);
                    uint4 my_raw = make_uint4(0u, 0u, 0u, 0u);
                    if (valid) {
                        const uint32_t k = sub_g0 * kTi8Lpg + t;
                        my_raw = *reinterpret_cast<G_CPTR(uint4)>(my_in + static_cast<uint64_t>(k) * kTi8Epl);
                    }
                    uint32_t lo24 = 0u, hi24 = 0u, rc2 = 0u;
                    uint16_t scl2_bits = 0u;
                    if (valid) {
                        const uint32_t lig = t & 31u;
                        const uint32_t g_loc = t >> 5;
                        float acc[kTi8Epl];
                        {
                            const uint32_t mw[4] = {my_raw.x, my_raw.y, my_raw.z, my_raw.w};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hix2_unpack_h2_word(mw[j], acc[2 * j], acc[2 * j + 1]);
                        }
                        #pragma unroll
                        for (uint32_t pi = 0u; pi < 3u; ++pi) {
                            if (pi < n_peers) {
                                uint32_t plo = 0u, phi = 0u;
                                ti8_unpack_from_lds(s_ti8.u.p2.in[ibuf][pi], t, plo, phi);
                                const uint32_t rc = s_ti8.u.p2.in[ibuf][pi].s.rec[g_loc];
                                const uint16_t sc = s_ti8.u.p2.in[ibuf][pi].s.sc[g_loc];
                                float v[kTi8Epl];
                                ti8_decode_group_f16(plo, phi, rc, hix2_h_bits2f(sc), lig, v);
                                #pragma unroll
                                for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += v[i];
                            }
                        }
                        ti8_encode_group_v_f16(acc, lig, lo24, hi24, rc2, scl2_bits);
                    }
                    ti8_pack_write_lds(s_ti8.u.p2.out.pkts[sub], t, lo24, hi24, rc2, scl2_bits, valid);
                    if (has_next) {
                        TI8_STORE_REGS_TO_LDS(ibuf ^ 1u, nx0, nx1);
                        ibuf ^= 1u;
                    }
                    ti8_lds_barrier();
                }

                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                const uint32_t pkt0 = g0 >> 3;
                const uint64_t byte_off = static_cast<uint64_t>(pkt0) * kTi8PktBytes;
                if (world == 4u) {
                    static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
                    #pragma unroll
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        G_PTR(v4u32) dj = reinterpret_cast<G_PTR(v4u32)>(
                            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank ^ kOff[s]]) + p2_slot_off + byte_off);
                        for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                            const uint4 v = s_ti8.u.p2.out.u4[idx];
                            __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, dj + idx);
                        }
                    }
                } else {
                    for (uint32_t step = 1u; step < world; ++step) {
                        const uint32_t dst_rank = (rank + step < world) ? (rank + step) : (rank + step - world);
                        G_PTR(v4u32) d4 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[dst_rank]) + p2_slot_off + byte_off);
                        for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                            const uint4 v = s_ti8.u.p2.out.u4[idx];
                            __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, d4 + idx);
                        }
                    }
                }

                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    if (t < sub_cnt * kTi8Lpg) {
                        const uint32_t g_loc = t >> 5;
                        const uint32_t lig = t & 31u;
                        uint32_t plo = 0u, phi = 0u;
                        ti8_unpack_from_lds(s_ti8.u.p2.out.pkts[sub], t, plo, phi);
                        const uint32_t rc2 = s_ti8.u.p2.out.pkts[sub].s.rec[g_loc];
                        const uint16_t sc2 = s_ti8.u.p2.out.pkts[sub].s.sc[g_loc];
                        float v[kTi8Epl];
                        ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                        const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                        ti8_store8_f16(my_out + static_cast<uint64_t>(k) * kTi8Epl, v);
                    }
                }
            }
        } else {
            for (uint32_t g0 = gA; g0 < gM; g0 += 16u) {
                const uint32_t cnt = (gM - g0 < 16u) ? (gM - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_g0 = g0 + (sub << 3);
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    const uint64_t byte_off = static_cast<uint64_t>(sub_g0 >> 3) * kTi8PktBytes;
                    float acc[kTi8Epl];
                    #pragma unroll
                    for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] = 0.0f;
                    for (uint32_t r = 0u; r < world; ++r) {
                        if (r == rank) {
                            if (t < sub_cnt * kTi8Lpg) {
                                const uint32_t k = sub_g0 * kTi8Lpg + t;
                                float mv[kTi8Epl];
                                ti8_load8_f16(my_in + static_cast<uint64_t>(k) * kTi8Epl, mv);
                                #pragma unroll
                                for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += mv[i];
                            }
                        } else {
                            G_CPTR(uint4) psrc = reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(r) * max_bytes + byte_off);
                            if (t < kTi8PktU4) s_ti8.u.p2.in[0][0].u4[t] = psrc[t];
                            ti8_lds_barrier();
                            if (t < sub_cnt * kTi8Lpg) {
                                const uint32_t lig = t & 31u;
                                const uint32_t g_loc = t >> 5;
                                uint32_t plo = 0u, phi = 0u;
                                ti8_unpack_from_lds(s_ti8.u.p2.in[0][0], t, plo, phi);
                                const uint32_t rc = s_ti8.u.p2.in[0][0].s.rec[g_loc];
                                const uint16_t sc = s_ti8.u.p2.in[0][0].s.sc[g_loc];
                                float v[kTi8Epl];
                                ti8_decode_group_f16(plo, phi, rc, hix2_h_bits2f(sc), lig, v);
                                #pragma unroll
                                for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += v[i];
                            }
                            ti8_lds_barrier();
                        }
                    }
                    const bool valid = (t < sub_cnt * kTi8Lpg);
                    uint32_t lo24 = 0u, hi24 = 0u, rc2 = 0u;
                    uint16_t scl2_bits = 0u;
                    if (valid) ti8_encode_group_v_f16(acc, t & 31u, lo24, hi24, rc2, scl2_bits);
                    ti8_pack_write_lds(s_ti8.u.p2.out.pkts[sub], t, lo24, hi24, rc2, scl2_bits, valid);
                }
                ti8_lds_barrier();
                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                const uint32_t pkt0 = g0 >> 3;
                const uint64_t byte_off = static_cast<uint64_t>(pkt0) * kTi8PktBytes;
                for (uint32_t step = 1u; step < world; ++step) {
                    const uint32_t dst_rank = p2p_push_peer_idx(rank, world, step);
                    G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[dst_rank]) + p2_slot_off + byte_off);
                    for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) d4[idx] = s_ti8.u.p2.out.u4[idx];
                }
                for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                    const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                    if (t < sub_cnt * kTi8Lpg) {
                        const uint32_t g_loc = t >> 5;
                        const uint32_t lig = t & 31u;
                        uint32_t plo = 0u, phi = 0u;
                        ti8_unpack_from_lds(s_ti8.u.p2.out.pkts[sub], t, plo, phi);
                        const uint32_t rc2 = s_ti8.u.p2.out.pkts[sub].s.rec[g_loc];
                        const uint16_t sc2 = s_ti8.u.p2.out.pkts[sub].s.sc[g_loc];
                        float v[kTi8Epl];
                        ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                        const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                        ti8_store8_f16(my_out + static_cast<uint64_t>(k) * kTi8Epl, v);
                    }
                }
            }
        }
    }
    if (tail_elems > 0u && b == 0u && rank == 0u && t < tail_elems) {
        const uint64_t tail_elem_base = static_cast<uint64_t>(n_groups) * kTi8Group;
        float sum = hix2_h_bits2f(in_p[tail_elem_base + t]);
        for (uint32_t r = 1u; r < world; ++r) {
            G_CPTR(uint16_t) peer_tail = reinterpret_cast<G_CPTR(uint16_t)>(
                mine_p1 + static_cast<uint64_t>(r) * max_bytes + tail_off);
            sum += hix2_h_bits2f(peer_tail[t]);
        }
        const uint16_t res_t = hix2_f2h_bits(sum);
        out_p[tail_elem_base + t] = res_t;
        for (uint32_t j = 1u; j < world; ++j) {
            G_PTR(uint16_t) peer_tail_dst = reinterpret_cast<G_PTR(uint16_t)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[j]) + p2_slot_off + tail_off);
            peer_tail_dst[t] = res_t;
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq2, p2, active_blocks, false)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: Register-prefetched coalesced uint4 load from peer-2 staging into double-buffered LDS, decode & store.
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * world * max_bytes;
    uint32_t p3_buf = 0u;
    for (uint32_t step = 1u; step < world; ++step) {
        const uint32_t owner = p2p_push_peer_idx(rank, world, step);
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA >= gE) continue;
        G_CPTR(uint8_t) baseB = mine_p2 + static_cast<uint64_t>(owner) * max_bytes;
        G_PTR(uint16_t) dst = out_p + static_cast<uint64_t>(g_off(owner)) * kTi8Group;
        {
            const uint32_t cnt0 = (gE - gA < 32u) ? (gE - gA) : 32u;
            const uint32_t np0 = (cnt0 + 7u) >> 3;
            const uint32_t nu0 = np0 * kTi8PktU4;
            G_CPTR(uint4) s0 = reinterpret_cast<G_CPTR(uint4)>(baseB + static_cast<uint64_t>(gA >> 3) * kTi8PktBytes);
            for (uint32_t idx = t; idx < nu0; idx += kP2pThreads) {
                s_ti8.u.p3.in[p3_buf].u4[idx] = s0[idx];
            }
            ti8_lds_barrier();
        }
        for (uint32_t g0 = gA; g0 < gE; g0 += 32u) {
            const uint32_t cnt = (gE - g0 < 32u) ? (gE - g0) : 32u;
            const uint32_t n_pkts = (cnt + 7u) >> 3;
            const uint32_t next_g0 = g0 + 32u;
            const bool has_next = (next_g0 < gE);
            uint4 pf0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t n_u4_nx = 0u;
            if (has_next) {
                const uint32_t cnt_nx = (gE - next_g0 < 32u) ? (gE - next_g0) : 32u;
                n_u4_nx = ((cnt_nx + 7u) >> 3) * kTi8PktU4;
                G_CPTR(uint4) snx = reinterpret_cast<G_CPTR(uint4)>(baseB + static_cast<uint64_t>(next_g0 >> 3) * kTi8PktBytes);
                if (t < n_u4_nx) pf0 = snx[t];
                if (t + kP2pThreads < n_u4_nx) pf1 = snx[t + kP2pThreads];
            }
            for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                if (t < sub_cnt * kTi8Lpg) {
                    const uint32_t g_loc = t >> 5;
                    const uint32_t lig = t & 31u;
                    uint32_t plo = 0u, phi = 0u;
                    ti8_unpack_from_lds(s_ti8.u.p3.in[p3_buf].pkts[sub], t, plo, phi);
                    const uint32_t rc2 = s_ti8.u.p3.in[p3_buf].pkts[sub].s.rec[g_loc];
                    const uint16_t sc2 = s_ti8.u.p3.in[p3_buf].pkts[sub].s.sc[g_loc];
                    float v[kTi8Epl];
                    ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                    const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                    ti8_store8_f16(dst + static_cast<uint64_t>(k) * kTi8Epl, v);
                }
            }
            if (has_next) {
                const uint32_t nb = p3_buf ^ 1u;
                if (t < n_u4_nx) s_ti8.u.p3.in[nb].u4[t] = pf0;
                if (t + kP2pThreads < n_u4_nx) s_ti8.u.p3.in[nb].u4[t + kP2pThreads] = pf1;
                ti8_lds_barrier();
                p3_buf = nb;
            }
        }
        // The last packet has no prefetch barrier. All waves must finish
        // reading it before the next peer writes into the same LDS buffer.
        if (step + 1u < world) ti8_lds_barrier();
    }
    if (tail_elems > 0u && b == 0u && rank != 0u && t < tail_elems) {
        G_CPTR(uint16_t) tail_src = reinterpret_cast<G_CPTR(uint16_t)>(mine_p2 + tail_off);
        out_p[static_cast<uint64_t>(n_groups) * kTi8Group + t] = tail_src[t];
    }
}

#undef TI8_STORE_REGS_TO_LDS

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_f16(Hix2P2pAllReduceArgs args) {
    p2p_allreduce_impl<uint16_t>(args);
}

// 2-Phase per-32-elem Symmetric INT8 RS+AG P2P AllReduce (FP16) — zero WHT,
// zero sqrtf, 1 shfl_xor<1>, 8.7 KB LDS, 100% 16B-aligned v4u32 NT bursts
// (zero 2-byte P2P writes), ~1.0625 bpe (~3.55 MB TX vs 6.69 MB FP16 RS+AG).
// Slot layout per shard (sg groups of 32 elems, sg_pad = align8(sg)):
//   codes:  uint8_t[sg * 32]   at 0
//   scales: uint16_t[sg_pad]   at align16(sg * 32)
//   tail:   uint16_t[<=31]     at align16(sg * 32) + sg_pad * 2
__device__ __forceinline__ void p2p_allreduce_rs_ag_i8_impl(Hix2P2pAllReduceArgs args) {
    struct alignas(16) I8Smem {
        uint4 c4[512]; // 256 groups * 32 B = 8,192 B
        uint4 sc4[32]; // 256 groups * 2 B  =   512 B
    };
    __shared__ I8Smem s_i8;
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t pair = t >> 1; // 0..127 (each pair owns 32 elems)
    const uint32_t sub = t & 1u;  // 0: elems 0..15, 1: elems 16..31
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_bytes = ps->max_bytes;

    const uint32_t n_groups = n >> 5;
    const uint32_t tail_elems = n - (n_groups << 5);
    const uint32_t gbase = n_groups / world;
    const uint32_t grem = n_groups % world;
    const uint32_t sg = gbase + ((grem != 0u) ? 1u : 0u);
    const uint32_t g_align = 8u;
    const uint32_t active_blocks = p2p_active_blocks(sg, g_align, n_blocks);
    if (b >= active_blocks) return;

    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = active_blocks * kP2pThreads;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq1 = s_seq;
    const uint32_t p1 = seq1 & 1u;
    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq1, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    const uint32_t sg_pad = (sg + 7u) & ~7u;
    const uint64_t sc_off_b = (static_cast<uint64_t>(sg) * 32ull + 15ull) & ~15ull;
    const uint64_t tail_off_b = sc_off_b + static_cast<uint64_t>(sg_pad) * 2ull;
    auto g_off = [gbase, grem](uint32_t s) -> uint32_t {
        return s * gbase + ((s < grem) ? s : grem);
    };
    auto g_len = [gbase, grem](uint32_t s) -> uint32_t {
        return gbase + ((s < grem) ? 1u : 0u);
    };

    const uint32_t gpb = (((sg + active_blocks - 1u) / active_blocks) + (g_align - 1u)) & ~(g_align - 1u);
    const uint32_t gA = (b * gpb < sg) ? (b * gpb) : sg;
    const uint32_t gB = (gA + gpb < sg) ? (gA + gpb) : sg;

    uint16_t* s_sc = reinterpret_cast<uint16_t*>(s_i8.sc4);

    auto quant16 = [&](const float (&v)[16], uint4& q_out, uint16_t& sc_h) __attribute__((always_inline)) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
        amax = fmaxf(amax, hix2_shfl_xor_f32<1>(amax));
        const float sc_raw = (isfinite(amax) && amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        sc_h = hix2_f2h_bits(sc_raw);
        const float sc = hix2_h_bits2f(sc_h);
        const float inv = (sc > 0.0f && isfinite(sc)) ? (1.0f / sc) : 0.0f;
        q_out.x = hix2_pack_i8x4_from_f(v[0], v[1], v[2], v[3], inv);
        q_out.y = hix2_pack_i8x4_from_f(v[4], v[5], v[6], v[7], inv);
        q_out.z = hix2_pack_i8x4_from_f(v[8], v[9], v[10], v[11], inv);
        q_out.w = hix2_pack_i8x4_from_f(v[12], v[13], v[14], v[15], inv);
    };

    auto store16_f16 = [&](G_PTR(uint4) dst_c4, const float (&v)[16]) __attribute__((always_inline)) {
        uint4 o0, o1;
        o0.x = hix2_pack_h2_bits(v[0], v[1]);
        o0.y = hix2_pack_h2_bits(v[2], v[3]);
        o0.z = hix2_pack_h2_bits(v[4], v[5]);
        o0.w = hix2_pack_h2_bits(v[6], v[7]);
        o1.x = hix2_pack_h2_bits(v[8], v[9]);
        o1.y = hix2_pack_h2_bits(v[10], v[11]);
        o1.z = hix2_pack_h2_bits(v[12], v[13]);
        o1.w = hix2_pack_h2_bits(v[14], v[15]);
        dst_c4[0] = o0;
        dst_c4[1] = o1;
    };

    // Phase 1: Reduce-scatter — push all codes for a 256-group tile uninterrupted, then 1 contiguous scale burst.
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * world + rank) * max_bytes;
    for (uint32_t step = 1u; step < world; ++step) {
        const uint32_t owner = p2p_push_peer_idx(rank, world, step);
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA >= gE) continue;
        G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[owner]) + p1_slot_off;
        G_PTR(v4u32) dst_c4 = reinterpret_cast<G_PTR(v4u32)>(dst);
        G_PTR(v4u32) dst_sc4 = reinterpret_cast<G_PTR(v4u32)>(dst + sc_off_b);
        G_CPTR(uint4) src_c4 = reinterpret_cast<G_CPTR(uint4)>(in_p + static_cast<uint64_t>(g_off(owner)) * 32ull);
        for (uint32_t g0 = gA; g0 < gE; g0 += 256u) {
            const uint32_t cnt = (gE - g0 < 256u) ? (gE - g0) : 256u;
            for (uint32_t lp = pair; lp < cnt; lp += 128u) {
                const uint32_t g = g0 + lp;
                const uint64_t base_u4 = (static_cast<uint64_t>(g) * 2u + sub) * 2u;
                const uint4 r0 = src_c4[base_u4 + 0u];
                const uint4 r1 = src_c4[base_u4 + 1u];
                float v[16];
                hix2_unpack_h2_word(r0.x, v[0], v[1]);
                hix2_unpack_h2_word(r0.y, v[2], v[3]);
                hix2_unpack_h2_word(r0.z, v[4], v[5]);
                hix2_unpack_h2_word(r0.w, v[6], v[7]);
                hix2_unpack_h2_word(r1.x, v[8], v[9]);
                hix2_unpack_h2_word(r1.y, v[10], v[11]);
                hix2_unpack_h2_word(r1.z, v[12], v[13]);
                hix2_unpack_h2_word(r1.w, v[14], v[15]);
                uint4 q;
                uint16_t sc_h;
                quant16(v, q, sc_h);
                __builtin_nontemporal_store(v4u32{q.x, q.y, q.z, q.w}, dst_c4 + static_cast<uint64_t>(g) * 2u + sub);
                if (sub == 0u) s_sc[lp] = sc_h;
            }
            __syncthreads();
            const uint32_t n_sc4 = (cnt + 7u) >> 3;
            if (t < n_sc4) {
                const uint4 sv = s_i8.sc4[t];
                __builtin_nontemporal_store(v4u32{sv.x, sv.y, sv.z, sv.w}, dst_sc4 + (g0 >> 3) + t);
            }
            if (g0 + 256u < gE || step + 1u < world) __syncthreads();
        }
    }
    if (tail_elems > 0u && b == 0u && rank != 0u && t < tail_elems) {
        G_PTR(uint16_t) td = reinterpret_cast<G_PTR(uint16_t)>(
            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[0]) + p1_slot_off + tail_off_b);
        td[t] = in_p[static_cast<uint64_t>(n_groups) * 32ull + t];
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (p2p_barrier_sync(ps, seq1, p1, active_blocks, true)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: Reduce peers' per-32 INT8 shards, write my_out, stage 256-group tile in 8.7 KB LDS,
    // and push sequentially per peer via 100% 16B-aligned v4u32 NT bursts.
    const uint32_t seq2 = seq1 + 1u;
    const uint32_t p2 = seq2 & 1u;
    const uint32_t my_glen = g_len(rank);
    const uint32_t gM = (gB < my_glen) ? gB : my_glen;
    G_CPTR(uint4) my_in_c4 = reinterpret_cast<G_CPTR(uint4)>(in_p + static_cast<uint64_t>(g_off(rank)) * 32ull);
    G_PTR(uint4) my_out_c4 = reinterpret_cast<G_PTR(uint4)>(out_p + static_cast<uint64_t>(g_off(rank)) * 32ull);
    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * world * max_bytes;
    const uint64_t p2_slot_off = (static_cast<uint64_t>(p2) * world + rank) * max_bytes;

    for (uint32_t g0 = gA; g0 < gM; g0 += 256u) {
        const uint32_t cnt = (gM - g0 < 256u) ? (gM - g0) : 256u;
        for (uint32_t lp = pair; lp < cnt; lp += 128u) {
            const uint32_t g = g0 + lp;
            const uint64_t base_u4 = (static_cast<uint64_t>(g) * 2u + sub) * 2u;
            const uint4 r0 = my_in_c4[base_u4 + 0u];
            const uint4 r1 = my_in_c4[base_u4 + 1u];
            float acc[16];
            hix2_unpack_h2_word(r0.x, acc[0], acc[1]);
            hix2_unpack_h2_word(r0.y, acc[2], acc[3]);
            hix2_unpack_h2_word(r0.z, acc[4], acc[5]);
            hix2_unpack_h2_word(r0.w, acc[6], acc[7]);
            hix2_unpack_h2_word(r1.x, acc[8], acc[9]);
            hix2_unpack_h2_word(r1.y, acc[10], acc[11]);
            hix2_unpack_h2_word(r1.z, acc[12], acc[13]);
            hix2_unpack_h2_word(r1.w, acc[14], acc[15]);
            for (uint32_t step = 1u; step < world; ++step) {
                const uint32_t pr = p2p_push_peer_idx(rank, world, step);
                G_CPTR(uint8_t) pb = mine_p1 + static_cast<uint64_t>(pr) * max_bytes;
                const uint4 q = reinterpret_cast<G_CPTR(uint4)>(pb)[static_cast<uint64_t>(g) * 2u + sub];
                const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(pb + sc_off_b)[g]);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t ww = qw[w];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc[w * 4 + k] = fmaf(static_cast<float>(static_cast<int8_t>((ww >> (k * 8)) & 0xFFu)), sc, acc[w * 4 + k]);
                    }
                }
            }
            uint4 q2;
            uint16_t sc2_h;
            quant16(acc, q2, sc2_h);
            s_i8.c4[lp * 2u + sub] = q2;
            if (sub == 0u) s_sc[lp] = sc2_h;
            store16_f16(my_out_c4 + base_u4, acc);
        }
        __syncthreads();
        const uint32_t n_c4 = cnt * 2u;
        const uint32_t n_sc4 = (cnt + 7u) >> 3;
        for (uint32_t step = 1u; step < world; ++step) {
            const uint32_t j = p2p_push_peer_idx(rank, world, step);
            G_PTR(uint8_t) dj = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[j]) + p2_slot_off;
            G_PTR(v4u32) dj_c4 = reinterpret_cast<G_PTR(v4u32)>(dj);
            G_PTR(v4u32) dj_sc4 = reinterpret_cast<G_PTR(v4u32)>(dj + sc_off_b);
            for (uint32_t idx = t; idx < n_c4; idx += kP2pThreads) {
                const uint4 cv = s_i8.c4[idx];
                __builtin_nontemporal_store(v4u32{cv.x, cv.y, cv.z, cv.w}, dj_c4 + static_cast<uint64_t>(g0) * 2u + idx);
            }
            if (t < n_sc4) {
                const uint4 sv = s_i8.sc4[t];
                __builtin_nontemporal_store(v4u32{sv.x, sv.y, sv.z, sv.w}, dj_sc4 + (g0 >> 3) + t);
            }
        }
        if (g0 + 256u < gM) __syncthreads();
    }
    if (tail_elems > 0u && b == 0u && rank == 0u && t < tail_elems) {
        const uint64_t teb = static_cast<uint64_t>(n_groups) * 32ull;
        float sum = hix2_h_bits2f(in_p[teb + t]);
        for (uint32_t r = 1u; r < world; ++r) {
            G_CPTR(uint16_t) pt = reinterpret_cast<G_CPTR(uint16_t)>(mine_p1 + static_cast<uint64_t>(r) * max_bytes + tail_off_b);
            sum += hix2_h_bits2f(pt[t]);
        }
        const uint16_t res_t = hix2_f2h_bits(sum);
        out_p[teb + t] = res_t;
        for (uint32_t j = 1u; j < world; ++j) {
            G_PTR(uint16_t) td = reinterpret_cast<G_PTR(uint16_t)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[j]) + p2_slot_off + tail_off_b);
            td[t] = res_t;
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (p2p_barrier_sync(ps, seq2, p2, active_blocks, false)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: All-gather — read peers' reduced per-32 INT8 shards from local VRAM, dequantize, store FP16.
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * world * max_bytes;
    for (uint32_t step = 1u; step < world; ++step) {
        const uint32_t owner = p2p_push_peer_idx(rank, world, step);
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA >= gE) continue;
        G_CPTR(uint8_t) pb = mine_p2 + static_cast<uint64_t>(owner) * max_bytes;
        G_PTR(uint4) dst_c4 = reinterpret_cast<G_PTR(uint4)>(out_p + static_cast<uint64_t>(g_off(owner)) * 32ull);
        for (uint32_t g0 = gA; g0 < gE; g0 += 128u) {
            const uint32_t cnt = (gE - g0 < 128u) ? (gE - g0) : 128u;
            if (pair < cnt) {
                const uint32_t g = g0 + pair;
                const uint4 q = reinterpret_cast<G_CPTR(uint4)>(pb)[static_cast<uint64_t>(g) * 2u + sub];
                const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(pb + sc_off_b)[g]);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                float v[16];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t ww = qw[w];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        v[w * 4 + k] = static_cast<float>(static_cast<int8_t>((ww >> (k * 8)) & 0xFFu)) * sc;
                    }
                }
                store16_f16(dst_c4 + (static_cast<uint64_t>(g) * 2u + sub) * 2u, v);
            }
        }
    }
    if (tail_elems > 0u && b == 0u && rank != 0u && t < tail_elems) {
        G_CPTR(uint16_t) ts = reinterpret_cast<G_CPTR(uint16_t)>(mine_p2 + tail_off_b);
        out_p[static_cast<uint64_t>(n_groups) * 32ull + t] = ts[t];
    }
}

// 3-kernel device_cached per-32 INT8 TP=4 all-reduce (uses inter-kernel AQL .system barriers
// so GL2 is hardware-invalidated on architectures without intra-kernel buffer_wbl2, allowing
// write-combined PCIe TX at ~32 GB/s instead of MTYPE_UC ~7.25 GB/s on RDNA1).
__device__ __forceinline__ void p2p_ti8_quant16(const float (&v)[16], uint4& q_out, uint16_t& sc_h) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, hix2_shfl_xor_f32<1>(amax));
    const float sc_raw = (isfinite(amax) && amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    sc_h = hix2_f2h_bits(sc_raw);
    const float sc = hix2_h_bits2f(sc_h);
    const float inv = (sc > 0.0f && isfinite(sc)) ? (1.0f / sc) : 0.0f;
    q_out.x = hix2_pack_i8x4_from_f(v[0], v[1], v[2], v[3], inv);
    q_out.y = hix2_pack_i8x4_from_f(v[4], v[5], v[6], v[7], inv);
    q_out.z = hix2_pack_i8x4_from_f(v[8], v[9], v[10], v[11], inv);
    q_out.w = hix2_pack_i8x4_from_f(v[12], v[13], v[14], v[15], inv);
}

__device__ __forceinline__ void p2p_ti8_store16_f16(G_PTR(uint4) dst_c4, const float (&v)[16]) {
    uint4 o0, o1;
    o0.x = hix2_pack_h2_bits(v[0], v[1]);
    o0.y = hix2_pack_h2_bits(v[2], v[3]);
    o0.z = hix2_pack_h2_bits(v[4], v[5]);
    o0.w = hix2_pack_h2_bits(v[6], v[7]);
    o1.x = hix2_pack_h2_bits(v[8], v[9]);
    o1.y = hix2_pack_h2_bits(v[10], v[11]);
    o1.z = hix2_pack_h2_bits(v[12], v[13]);
    o1.w = hix2_pack_h2_bits(v[14], v[15]);
    dst_c4[0] = o0;
    dst_c4[1] = o1;
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_ti8_rs_f16(Hix2P2pTi8PhaseArgs args) {
    __shared__ __attribute__((aligned(16))) uint4 s_sc4[16];
    uint16_t* s_sc = reinterpret_cast<uint16_t*>(s_sc4);
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t pair = t >> 1;
    const uint32_t sub = t & 1u;
    const uint32_t sg = args.sg;
    const uint32_t gpb = (((sg + static_cast<uint32_t>(gridDim.x) - 1u) / static_cast<uint32_t>(gridDim.x)) + 7u) & ~7u;
    const uint32_t gA = (static_cast<uint32_t>(blockIdx.x) * gpb < sg) ? (static_cast<uint32_t>(blockIdx.x) * gpb) : sg;
    const uint32_t gB = (gA + gpb < sg) ? (gA + gpb) : sg;
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    const uint32_t rot = static_cast<uint32_t>(blockIdx.x) % 3u;
    for (uint32_t si = 0u; si < 3u; ++si) {
        const uint32_t s = (si + rot >= 3u) ? (si + rot - 3u) : (si + rot);
        const uint32_t owner = args.rank ^ (s + 1u);
        G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(args.buf_va[s]);
        G_PTR(v4u32) dc4 = reinterpret_cast<G_PTR(v4u32)>(dst);
        G_PTR(v4u32) dsc4 = reinterpret_cast<G_PTR(v4u32)>(dst + args.sc_off_b);
        G_CPTR(uint4) src_c4 = reinterpret_cast<G_CPTR(uint4)>(in_p + static_cast<uint64_t>(owner) * sg * 32ull);
        for (uint32_t g0 = gA; g0 < gB; g0 += 128u) {
            const uint32_t cnt = (gB - g0 < 128u) ? (gB - g0) : 128u;
            if (pair < cnt) {
                const uint32_t g = g0 + pair;
                const uint64_t bu4 = (static_cast<uint64_t>(g) * 2u + sub) * 2u;
                const uint4 r0 = src_c4[bu4 + 0u];
                const uint4 r1 = src_c4[bu4 + 1u];
                float v[16];
                hix2_unpack_h2_word(r0.x, v[0], v[1]);
                hix2_unpack_h2_word(r0.y, v[2], v[3]);
                hix2_unpack_h2_word(r0.z, v[4], v[5]);
                hix2_unpack_h2_word(r0.w, v[6], v[7]);
                hix2_unpack_h2_word(r1.x, v[8], v[9]);
                hix2_unpack_h2_word(r1.y, v[10], v[11]);
                hix2_unpack_h2_word(r1.z, v[12], v[13]);
                hix2_unpack_h2_word(r1.w, v[14], v[15]);
                uint4 q;
                uint16_t sc_h;
                p2p_ti8_quant16(v, q, sc_h);
                __builtin_nontemporal_store(v4u32{q.x, q.y, q.z, q.w}, dc4 + static_cast<uint64_t>(g) * 2u + sub);
                if (sub == 0u) s_sc[pair] = sc_h;
            }
            __syncthreads();
            const uint32_t n_sc4 = (cnt + 7u) >> 3;
            if (t < n_sc4) {
                const uint4 sv = s_sc4[t];
                __builtin_nontemporal_store(v4u32{sv.x, sv.y, sv.z, sv.w}, dsc4 + (g0 >> 3) + t);
            }
            if (g0 + 128u < gB || si + 1u < 3u) __syncthreads();
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_ti8_ag_f16(Hix2P2pTi8PhaseArgs args) {
    __shared__ __attribute__((aligned(16))) uint4 s_sc4[16];
    uint16_t* s_sc = reinterpret_cast<uint16_t*>(s_sc4);
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t pair = t >> 1;
    const uint32_t sub = t & 1u;
    const uint32_t sg = args.sg;
    const uint32_t gpb = (((sg + static_cast<uint32_t>(gridDim.x) - 1u) / static_cast<uint32_t>(gridDim.x)) + 7u) & ~7u;
    const uint32_t gA = (static_cast<uint32_t>(blockIdx.x) * gpb < sg) ? (static_cast<uint32_t>(blockIdx.x) * gpb) : sg;
    const uint32_t gB = (gA + gpb < sg) ? (gA + gpb) : sg;
    const uint32_t rot = static_cast<uint32_t>(blockIdx.x) % 3u;
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    G_CPTR(uint4) my_in = reinterpret_cast<G_CPTR(uint4)>(in_p + static_cast<uint64_t>(args.rank) * sg * 32ull);
    G_PTR(uint4) my_out = reinterpret_cast<G_PTR(uint4)>(out_p + static_cast<uint64_t>(args.rank) * sg * 32ull);
    for (uint32_t g0 = gA; g0 < gB; g0 += 128u) {
        const uint32_t cnt = (gB - g0 < 128u) ? (gB - g0) : 128u;
        if (pair < cnt) {
            const uint32_t g = g0 + pair;
            const uint64_t bu4 = (static_cast<uint64_t>(g) * 2u + sub) * 2u;
            const uint4 r0 = my_in[bu4 + 0u];
            const uint4 r1 = my_in[bu4 + 1u];
            float acc[16];
            hix2_unpack_h2_word(r0.x, acc[0], acc[1]);
            hix2_unpack_h2_word(r0.y, acc[2], acc[3]);
            hix2_unpack_h2_word(r0.z, acc[4], acc[5]);
            hix2_unpack_h2_word(r0.w, acc[6], acc[7]);
            hix2_unpack_h2_word(r1.x, acc[8], acc[9]);
            hix2_unpack_h2_word(r1.y, acc[10], acc[11]);
            hix2_unpack_h2_word(r1.z, acc[12], acc[13]);
            hix2_unpack_h2_word(r1.w, acc[14], acc[15]);
            #pragma unroll
            for (uint32_t p = 0u; p < 3u; ++p) {
                G_CPTR(uint8_t) pb = reinterpret_cast<G_CPTR(uint8_t)>(args.buf_va[p]);
                const uint4 q = reinterpret_cast<G_CPTR(uint4)>(pb)[static_cast<uint64_t>(g) * 2u + sub];
                const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(pb + args.sc_off_b)[g]);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t ww = qw[w];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        acc[w * 4 + k] = fmaf(static_cast<float>(static_cast<int8_t>((ww >> (k * 8)) & 0xFFu)), sc, acc[w * 4 + k]);
                    }
                }
            }
            uint4 q2;
            uint16_t sc2;
            p2p_ti8_quant16(acc, q2, sc2);
            if (sub == 0u) s_sc[pair] = sc2;
            #pragma unroll
            for (uint32_t pi = 0u; pi < 3u; ++pi) {
                const uint32_t p = (pi + rot >= 3u) ? (pi + rot - 3u) : (pi + rot);
                G_PTR(v4u32) dc4 = reinterpret_cast<G_PTR(v4u32)>(args.aux_va[p]);
                __builtin_nontemporal_store(v4u32{q2.x, q2.y, q2.z, q2.w}, dc4 + static_cast<uint64_t>(g) * 2u + sub);
            }
            p2p_ti8_store16_f16(my_out + bu4, acc);
        }
        __syncthreads();
        const uint32_t n_sc4 = (cnt + 7u) >> 3;
        if (t < n_sc4) {
            const uint4 sv = s_sc4[t];
            for (uint32_t pi = 0u; pi < 3u; ++pi) {
                const uint32_t p = (pi + rot >= 3u) ? (pi + rot - 3u) : (pi + rot);
                G_PTR(v4u32) dsc4 = reinterpret_cast<G_PTR(v4u32)>(reinterpret_cast<G_PTR(uint8_t)>(args.aux_va[p]) + args.sc_off_b);
                __builtin_nontemporal_store(v4u32{sv.x, sv.y, sv.z, sv.w}, dsc4 + (g0 >> 3) + t);
            }
        }
        if (g0 + 128u < gB) __syncthreads();
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_ti8_unp_f16(Hix2P2pTi8PhaseArgs args) {
    const uint32_t tid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t pstride = (static_cast<uint32_t>(gridDim.x) * 256u) >> 1;
    const uint32_t pair = tid >> 1;
    const uint32_t sub = tid & 1u;
    const uint32_t sg = args.sg;
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    for (uint32_t s = 0u; s < 3u; ++s) {
        const uint32_t owner = args.rank ^ (s + 1u);
        G_CPTR(uint8_t) pb = reinterpret_cast<G_CPTR(uint8_t)>(args.buf_va[s]);
        G_PTR(uint4) dst_c4 = reinterpret_cast<G_PTR(uint4)>(out_p + static_cast<uint64_t>(owner) * sg * 32ull);
        for (uint32_t g = pair; g < sg; g += pstride) {
            const uint4 q = reinterpret_cast<G_CPTR(uint4)>(pb)[static_cast<uint64_t>(g) * 2u + sub];
            const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(pb + args.sc_off_b)[g]);
            const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
            float v[16];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ww = qw[w];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v[w * 4 + k] = static_cast<float>(static_cast<int8_t>((ww >> (k * 8)) & 0xFFu)) * sc;
                }
            }
            p2p_ti8_store16_f16(dst_c4 + (static_cast<uint64_t>(g) * 2u + sub) * 2u, v);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_ti8_f16(Hix2P2pAllReduceArgs args);

// Per-CTA flag sync helper using unused indices [64..639] of the existing 4 KiB HIX2_AR_FLAG_PAGE.
// Eliminates global arrive_p atomic counter, b==0 serialization, and cross-CTA grid barriers so
// each CTA advances independently across RS -> reduce -> AG while rotating peers by blockIdx.x % 3.
// Safe for back-to-back calls: peer B CTA b only sets seq2 after finishing its reads of p1, and
// AQL barrier guarantees call k Phase 3 completes before call k+1 Phase 1 begins on rank B.
static constexpr uint32_t kTi8CtaFlagBase = 64u;
static constexpr uint32_t kTi8CtaFlagMaxBlocks = 72u;

__device__ __forceinline__ bool p2p_ti8_cta_sync_w4(
    G_CPTR(Hix2P2pState) ps,
    uint32_t bid,
    uint32_t rank,
    uint32_t seq,
    uint32_t parity,
    uint32_t rot,
    uint32_t phase_tag) {
    __shared__ uint32_t s_abort;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    if (t == 0u) {
        s_abort = 0u;
        const uint32_t slot_base = kTi8CtaFlagBase + parity * (kTi8CtaFlagMaxBlocks * 4u) + bid * 4u;
        static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
        #pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) {
            const uint32_t si = (s + rot >= 3u) ? (s + rot - 3u) : (s + rot);
            const uint32_t j = rank ^ kOff[si];
            G_PTR(uint32_t) dst_f = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_flags_va[j]);
            hix2_g_atomic_store_sys_u32(&dst_f[slot_base + rank], seq);
        }
        G_CPTR(uint32_t) my_f = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);
        G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
        const uint64_t wait_ticks = hix2_p2p_effective_wait_ticks(ps, 0ull);
        const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
        G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
        #pragma unroll
        for (uint32_t s = 0u; s < 3u; ++s) {
            const uint32_t j = rank ^ kOff[s];
            uint32_t iter = 0u;
            uint64_t t0 = 0ull;
            while (hix2_p2p_before(
                __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&my_f[slot_base + j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM),
                seq)) {
                if (++iter > 8u) __builtin_amdgcn_s_sleep(1);
                if ((iter & 255u) != 0u) continue;
                if (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) {
                    s_abort = 1u;
                    break;
                }
                const uint64_t now = gpu_wall_clock64();
                if (t0 == 0ull) t0 = now;
                const uint64_t dt = now - t0;
                if (dt > wait_ticks) {
                    hix2_p2p_abort_ms(timeout_p, report_p, phase_tag, j, seq, hix2_p2p_ticks_to_ms(dt, ticks_per_ms), 0u);
                    s_abort = 1u;
                    break;
                }
            }
            if (s_abort != 0u) break;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    __syncthreads();
    p2p_barrier_cache_inv();
    return s_abort != 0u;
}

__device__ __forceinline__ void p2p_allreduce_rs_ag_ti8_percta_impl(Hix2P2pAllReduceArgs args) {
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;
    __shared__ Ti8SharedUnion s_ti8;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_groups = n / kTi8Group;

    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint64_t max_bytes = ps->max_bytes;

    const uint32_t gbase = n_groups / 4u;
    const uint32_t grem = n_groups & 3u;
    const uint32_t sg = gbase + ((grem != 0u) ? 1u : 0u);
    const uint32_t g_align = kTi8PktGroups;
    const uint32_t active_blocks = p2p_active_blocks(sg, g_align, n_blocks);
    if (b >= active_blocks) return;

    const uint32_t rot = b % 3u;
    static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = active_blocks * kP2pThreads;
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    ti8_lds_barrier();

    const uint32_t seq1 = s_seq;
    const uint32_t p1 = seq1 & 1u;
    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq1, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, 4u, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    auto g_off = [gbase, grem](uint32_t s) -> uint32_t {
        return s * gbase + ((s < grem) ? s : grem);
    };
    auto g_len = [gbase, grem](uint32_t s) -> uint32_t {
        return gbase + ((s < grem) ? 1u : 0u);
    };

    const uint32_t gpb = (((sg + active_blocks - 1u) / active_blocks) + (g_align - 1u)) & ~(g_align - 1u);
    const uint32_t gA = (b * gpb < sg) ? (b * gpb) : sg;
    const uint32_t gB = (gA + gpb < sg) ? (gA + gpb) : sg;

    // Phase 1: Rotated peer push (24 CTAs per peer link instead of 72 slamming 1 port).
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * 4ull + rank) * max_bytes;
    uint32_t p1_buf = 0u;
    #pragma unroll 1
    for (uint32_t s = 0u; s < 3u; ++s) {
        const uint32_t si = (s + rot >= 3u) ? (s + rot - 3u) : (s + rot);
        const uint32_t owner = rank ^ kOff[si];
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA < gE) {
            G_PTR(uint8_t) dst = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[owner]) + p1_slot_off;
            G_CPTR(uint16_t) src = in_p + static_cast<uint64_t>(g_off(owner)) * kTi8Group;
            for (uint32_t g0 = gA; g0 < gE; g0 += 16u) {
                const uint32_t cnt = (gE - g0 < 16u) ? (gE - g0) : 16u;
                const uint32_t n_pkts = (cnt + 7u) >> 3;
                uint4 raw_p[2];
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    if (sub < n_pkts) {
                        const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                        if (t < sub_cnt * kTi8Lpg) {
                            const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                            raw_p[sub] = *reinterpret_cast<G_CPTR(uint4)>(src + static_cast<uint64_t>(k) * kTi8Epl);
                        }
                    }
                }
                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    if (sub < n_pkts) {
                        const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                        const bool valid = (t < sub_cnt * kTi8Lpg);
                        uint32_t lo24 = 0u, hi24 = 0u, rec = 0u;
                        uint16_t sc_bits = 0u;
                        if (valid) {
                            float v[kTi8Epl];
                            const uint32_t w[4] = {raw_p[sub].x, raw_p[sub].y, raw_p[sub].z, raw_p[sub].w};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) hix2_unpack_h2_word(w[j], v[2 * j], v[2 * j + 1]);
                            ti8_encode_group_v_f16(v, t & 31u, lo24, hi24, rec, sc_bits);
                        }
                        ti8_pack_write_lds(s_ti8.u.p1.out[p1_buf].pkts[sub], t, lo24, hi24, rec, sc_bits, valid);
                    }
                }
                ti8_lds_barrier();
                const uint32_t n_u4 = n_pkts * kTi8PktU4;
                G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(dst + static_cast<uint64_t>(g0 >> 3) * kTi8PktBytes);
                for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                    const uint4 v = s_ti8.u.p1.out[p1_buf].u4[idx];
                    __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, dst4 + idx);
                }
                p1_buf ^= 1u;
            }
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (p2p_ti8_cta_sync_w4(ps, b, rank, seq1, p1, rot, 1u)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: Reduce own slice, re-encode, rotated peer broadcast, write my_out.
    const uint32_t seq2 = seq1 + 1u;
    const uint32_t p2 = seq2 & 1u;
    const uint32_t my_glen = g_len(rank);
    const uint32_t gM = (gB < my_glen) ? gB : my_glen;
    G_CPTR(uint16_t) my_in = in_p + static_cast<uint64_t>(g_off(rank)) * kTi8Group;
    G_PTR(uint16_t) my_out = out_p + static_cast<uint64_t>(g_off(rank)) * kTi8Group;
    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * 4ull * max_bytes;
    const uint64_t p2_slot_off = (static_cast<uint64_t>(p2) * 4ull + rank) * max_bytes;

    if (gA < gM) {
        const uint32_t total_u4 = 3u * kTi8PktU4;
        uint32_t ibuf = 0u;
        {
            uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
            ti8_load_peers_to_regs(mine_p1, max_bytes, rank, total_u4, gA >> 3, t, r0, r1);
            if (t < total_u4) {
                const uint32_t pi0 = (t < kTi8PktU4) ? 0u : ((t < 2u * kTi8PktU4) ? 1u : 2u);
                s_ti8.u.p2.in[0u][pi0].u4[t - pi0 * kTi8PktU4] = r0;
            }
            const uint32_t t1 = t + kP2pThreads;
            if (t1 < total_u4) {
                const uint32_t pi1 = (t1 < kTi8PktU4) ? 0u : ((t1 < 2u * kTi8PktU4) ? 1u : 2u);
                s_ti8.u.p2.in[0u][pi1].u4[t1 - pi1 * kTi8PktU4] = r1;
            }
        }
        ti8_lds_barrier();

        for (uint32_t g0 = gA; g0 < gM; g0 += 16u) {
            const uint32_t cnt = (gM - g0 < 16u) ? (gM - g0) : 16u;
            const uint32_t n_pkts = (cnt + 7u) >> 3;
            for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                const uint32_t sub_g0 = g0 + (sub << 3);
                const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                const uint32_t next_g0 = sub_g0 + 8u;
                const bool has_next = (next_g0 < gM);
                uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 nx1 = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    ti8_load_peers_to_regs(mine_p1, max_bytes, rank, total_u4, next_g0 >> 3, t, nx0, nx1);
                }
                const bool valid = (t < sub_cnt * kTi8Lpg);
                uint4 my_raw = make_uint4(0u, 0u, 0u, 0u);
                if (valid) {
                    const uint32_t k = sub_g0 * kTi8Lpg + t;
                    my_raw = *reinterpret_cast<G_CPTR(uint4)>(my_in + static_cast<uint64_t>(k) * kTi8Epl);
                }
                uint32_t lo24 = 0u, hi24 = 0u, rc2 = 0u;
                uint16_t scl2_bits = 0u;
                if (valid) {
                    const uint32_t lig = t & 31u;
                    const uint32_t g_loc = t >> 5;
                    float acc[kTi8Epl];
                    {
                        const uint32_t mw[4] = {my_raw.x, my_raw.y, my_raw.z, my_raw.w};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hix2_unpack_h2_word(mw[j], acc[2 * j], acc[2 * j + 1]);
                    }
                    #pragma unroll
                    for (uint32_t pi = 0u; pi < 3u; ++pi) {
                        uint32_t plo = 0u, phi = 0u;
                        ti8_unpack_from_lds(s_ti8.u.p2.in[ibuf][pi], t, plo, phi);
                        const uint32_t rc = s_ti8.u.p2.in[ibuf][pi].s.rec[g_loc];
                        const uint16_t sc = s_ti8.u.p2.in[ibuf][pi].s.sc[g_loc];
                        float v[kTi8Epl];
                        ti8_decode_group_f16(plo, phi, rc, hix2_h_bits2f(sc), lig, v);
                        #pragma unroll
                        for (int i = 0; i < static_cast<int>(kTi8Epl); ++i) acc[i] += v[i];
                    }
                    ti8_encode_group_v_f16(acc, lig, lo24, hi24, rc2, scl2_bits);
                }
                ti8_pack_write_lds(s_ti8.u.p2.out.pkts[sub], t, lo24, hi24, rc2, scl2_bits, valid);
                if (has_next) {
                    if (t < total_u4) {
                        const uint32_t pi0 = (t < kTi8PktU4) ? 0u : ((t < 2u * kTi8PktU4) ? 1u : 2u);
                        s_ti8.u.p2.in[ibuf ^ 1u][pi0].u4[t - pi0 * kTi8PktU4] = nx0;
                    }
                    const uint32_t t1 = t + kP2pThreads;
                    if (t1 < total_u4) {
                        const uint32_t pi1 = (t1 < kTi8PktU4) ? 0u : ((t1 < 2u * kTi8PktU4) ? 1u : 2u);
                        s_ti8.u.p2.in[ibuf ^ 1u][pi1].u4[t1 - pi1 * kTi8PktU4] = nx1;
                    }
                    ibuf ^= 1u;
                }
                ti8_lds_barrier();
            }

            const uint32_t n_u4 = n_pkts * kTi8PktU4;
            const uint64_t byte_off = static_cast<uint64_t>(g0 >> 3) * kTi8PktBytes;
            #pragma unroll
            for (uint32_t s = 0u; s < 3u; ++s) {
                const uint32_t si = (s + rot >= 3u) ? (s + rot - 3u) : (s + rot);
                G_PTR(v4u32) dj = reinterpret_cast<G_PTR(v4u32)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank ^ kOff[si]]) + p2_slot_off + byte_off);
                for (uint32_t idx = t; idx < n_u4; idx += kP2pThreads) {
                    const uint4 v = s_ti8.u.p2.out.u4[idx];
                    __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, dj + idx);
                }
            }

            for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                if (t < sub_cnt * kTi8Lpg) {
                    const uint32_t g_loc = t >> 5;
                    const uint32_t lig = t & 31u;
                    uint32_t plo = 0u, phi = 0u;
                    ti8_unpack_from_lds(s_ti8.u.p2.out.pkts[sub], t, plo, phi);
                    const uint32_t rc2 = s_ti8.u.p2.out.pkts[sub].s.rec[g_loc];
                    const uint16_t sc2 = s_ti8.u.p2.out.pkts[sub].s.sc[g_loc];
                    float v[kTi8Epl];
                    ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                    const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                    ti8_store8_f16(my_out + static_cast<uint64_t>(k) * kTi8Epl, v);
                }
            }
        }
    }

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (p2p_ti8_cta_sync_w4(ps, b, rank, seq2, p2, rot, 2u)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: Rotated peer unpack & store from p2 staging.
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * 4ull * max_bytes;
    uint32_t p3_buf = 0u;
    #pragma unroll 1
    for (uint32_t s = 0u; s < 3u; ++s) {
        const uint32_t si = (s + rot >= 3u) ? (s + rot - 3u) : (s + rot);
        const uint32_t owner = rank ^ kOff[si];
        const uint32_t owner_len = g_len(owner);
        const uint32_t gE = (gB < owner_len) ? gB : owner_len;
        if (gA >= gE) continue;
        G_CPTR(uint8_t) baseB = mine_p2 + static_cast<uint64_t>(owner) * max_bytes;
        G_PTR(uint16_t) dst = out_p + static_cast<uint64_t>(g_off(owner)) * kTi8Group;
        {
            const uint32_t cnt0 = (gE - gA < 32u) ? (gE - gA) : 32u;
            const uint32_t nu0 = ((cnt0 + 7u) >> 3) * kTi8PktU4;
            G_CPTR(uint4) s0 = reinterpret_cast<G_CPTR(uint4)>(baseB + static_cast<uint64_t>(gA >> 3) * kTi8PktBytes);
            for (uint32_t idx = t; idx < nu0; idx += kP2pThreads) {
                s_ti8.u.p3.in[p3_buf].u4[idx] = s0[idx];
            }
            ti8_lds_barrier();
        }
        for (uint32_t g0 = gA; g0 < gE; g0 += 32u) {
            const uint32_t cnt = (gE - g0 < 32u) ? (gE - g0) : 32u;
            const uint32_t n_pkts = (cnt + 7u) >> 3;
            const uint32_t next_g0 = g0 + 32u;
            const bool has_next = (next_g0 < gE);
            uint4 pf0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 pf1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t n_u4_nx = 0u;
            if (has_next) {
                const uint32_t cnt_nx = (gE - next_g0 < 32u) ? (gE - next_g0) : 32u;
                n_u4_nx = ((cnt_nx + 7u) >> 3) * kTi8PktU4;
                G_CPTR(uint4) snx = reinterpret_cast<G_CPTR(uint4)>(baseB + static_cast<uint64_t>(next_g0 >> 3) * kTi8PktBytes);
                if (t < n_u4_nx) pf0 = snx[t];
                if (t + kP2pThreads < n_u4_nx) pf1 = snx[t + kP2pThreads];
            }
            for (uint32_t sub = 0u; sub < n_pkts; ++sub) {
                const uint32_t sub_cnt = (cnt - (sub << 3) < 8u) ? (cnt - (sub << 3)) : 8u;
                if (t < sub_cnt * kTi8Lpg) {
                    const uint32_t g_loc = t >> 5;
                    const uint32_t lig = t & 31u;
                    uint32_t plo = 0u, phi = 0u;
                    ti8_unpack_from_lds(s_ti8.u.p3.in[p3_buf].pkts[sub], t, plo, phi);
                    const uint32_t rc2 = s_ti8.u.p3.in[p3_buf].pkts[sub].s.rec[g_loc];
                    const uint16_t sc2 = s_ti8.u.p3.in[p3_buf].pkts[sub].s.sc[g_loc];
                    float v[kTi8Epl];
                    ti8_decode_group_f16(plo, phi, rc2, hix2_h_bits2f(sc2), lig, v);
                    const uint32_t k = (g0 + (sub << 3)) * kTi8Lpg + t;
                    ti8_store8_f16(dst + static_cast<uint64_t>(k) * kTi8Epl, v);
                }
            }
            if (has_next) {
                const uint32_t nb = p3_buf ^ 1u;
                if (t < n_u4_nx) s_ti8.u.p3.in[nb].u4[t] = pf0;
                if (t + kP2pThreads < n_u4_nx) s_ti8.u.p3.in[nb].u4[t + kP2pThreads] = pf1;
                ti8_lds_barrier();
                p3_buf = nb;
            }
        }
        if (s + 1u < 3u) ti8_lds_barrier();
    }

    if (b == 0u && t == 0u) {
        __hip_atomic_store(seq_p, seq2, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_ti8_f16(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    const uint32_t n = args.n_elems;
    const uint32_t world = ps->world;
    const bool aligned_io = ((args.in_va | args.out_va) & 15ull) == 0ull;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const uint32_t n_groups = n / kTi8Group;
    if (!host_mb && world > 2u && n >= 32768u && ps->pace == 0u && aligned_io && n_groups >= world) {
        if constexpr (hix2_kir::kTargetArch.l3_infinity_cache_mb == 0) {
            p2p_allreduce_rs_ag_i8_impl(args);
            return;
        }
        const uint32_t tail_elems = n - n_groups * kTi8Group;
        if (world == 4u && tail_elems == 0u && args.n_blocks <= kTi8CtaFlagMaxBlocks) {
            p2p_allreduce_rs_ag_ti8_percta_impl(args);
            return;
        }
        p2p_allreduce_rs_ag_ti8_impl(args);
        return;
    }
    p2p_allreduce_impl<uint16_t>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_f32(Hix2P2pAllReduceArgs args) {
    p2p_allreduce_impl<float>(args);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allgather_f16(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(uint16_t);
    const uint32_t row_elems = (args.dtype != 0u) ? args.dtype : n;
    const uint32_t out_rank_stride = (args.pad != 0u) ? args.pad : row_elems;
    const bool flat_1d = (row_elems >= n);
    const bool pow2_world = (world & (world - 1u)) == 0u;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(uint16_t));

    const bool aligned_io = (((args.in_va | args.out_va) & 15ull) == 0ull) &&
        ((row_elems & (kVec - 1u)) == 0u) &&
        ((out_rank_stride & (kVec - 1u)) == 0u) &&
        n >= kVec;

    if (world == 4u && ps->pace == 0u && aligned_io && args.in_va != args.out_va) {
        __shared__ uint32_t s_seq;
        __shared__ uint32_t s_abort;
        G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
        G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
        if (tid == 0u) {
            s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
        }
        __syncthreads();
        const uint32_t seq = s_seq;
        const uint32_t p = seq & 1u;

        const uint32_t n_vec = n / kVec;
        const uint32_t row_v4 = row_elems / kVec;
        const uint32_t stride_v4 = out_rank_stride / kVec;
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

        if (s_abort != 0u) {
            if (bid == 0u && tid == 0u) {
                __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
                hix2_p2p_announce_fast<false>(ps, rank, world, seq);
            }
            for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                const uint32_t t_row = flat_1d ? 0u : (vi / row_v4);
                const uint32_t c4 = flat_1d ? vi : (vi - t_row * row_v4);
                out4[(static_cast<uint64_t>(t_row) * 4ull + rank) * stride_v4 + c4] = in4[vi];
            }
            return;
        }

        const uint32_t v_align = 32u;
        const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
        const uint32_t vA = (bid * vpb < n_vec) ? (bid * vpb) : n_vec;
        const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;
        const uint64_t max_u4 = max_elems / kVec;
        const uint64_t slot_off_u4 = (static_cast<uint64_t>(p) * 4ull + rank) * max_u4;

        const bool pow2_row = (row_v4 & (row_v4 - 1u)) == 0u;
        const uint32_t row_shift = pow2_row ? static_cast<uint32_t>(__builtin_ctz(row_v4)) : 0u;
        const uint32_t row_mask = row_v4 - 1u;

        const bool host_mb4 = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;

        // Phase 1: Broadcast to 3 peers in NBIO-friendly order {1,3,2} (no 3-peer interleaved store_nt)
        //          while overlapping rank's local out4 write on the first pass (or single host-mailbox write).
        if (vA < vB) {
            uint32_t vi0 = vA + tid;
            if (vi0 < vB) {
                if (host_mb4) {
                    G_PTR(v4u32) d_self = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank]) + slot_off_u4;
                    uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi0 >> row_shift) : (vi0 / row_v4));
                    uint32_t c4 = flat_1d ? vi0 : (pow2_row ? (vi0 & row_mask) : (vi0 - t_row * row_v4));
                    const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                    const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                    for (uint32_t vi = vi0; vi < vB; vi += kP2pThreads) {
                        const uint4 x0 = in4[vi];
                        __builtin_nontemporal_store(v4u32{x0.x, x0.y, x0.z, x0.w}, d_self + vi);
                        const uint64_t out_idx = flat_1d
                            ? (static_cast<uint64_t>(rank) * stride_v4 + vi)
                            : ((static_cast<uint64_t>(t_row) * 4ull + rank) * stride_v4 + c4);
                        out4[out_idx] = x0;
                        if (!flat_1d) {
                            t_row += dt;
                            c4 += dc;
                            if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                        }
                    }
                } else {
                    static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
                    {
                        G_PTR(v4u32) d0 = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank ^ kOff[0]]) + slot_off_u4;
                        uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi0 >> row_shift) : (vi0 / row_v4));
                        uint32_t c4 = flat_1d ? vi0 : (pow2_row ? (vi0 & row_mask) : (vi0 - t_row * row_v4));
                        const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                        const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                        for (uint32_t vi = vi0; vi < vB; vi += kP2pThreads) {
                            const uint4 x0 = in4[vi];
                            __builtin_nontemporal_store(v4u32{x0.x, x0.y, x0.z, x0.w}, d0 + vi);
                            const uint64_t out_idx = flat_1d
                                ? (static_cast<uint64_t>(rank) * stride_v4 + vi)
                                : ((static_cast<uint64_t>(t_row) * 4ull + rank) * stride_v4 + c4);
                            out4[out_idx] = x0;
                            if (!flat_1d) {
                                t_row += dt;
                                c4 += dc;
                                if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                            }
                        }
                    }
                    #pragma unroll
                    for (uint32_t s = 1u; s < 3u; ++s) {
                        G_PTR(v4u32) dj = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank ^ kOff[s]]) + slot_off_u4;
                        for (uint32_t vi = vi0; vi < vB; vi += kP2pThreads) {
                            const uint4 x0 = in4[vi];
                            __builtin_nontemporal_store(v4u32{x0.x, x0.y, x0.z, x0.w}, dj + vi);
                        }
                    }
                }
            }
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        __syncthreads();

        if (p2p_barrier_sync(ps, seq, p, n_blocks, false)) {
            return;
        }

        // Phase 2: Copy 3 remote peer shards from local staging (or peer host mailboxes) into out4.
        if (vA < vB) {
            const uint32_t p0 = (rank == 0u) ? 1u : 0u;
            const uint32_t p1_r = (rank <= 1u) ? 2u : 1u;
            const uint32_t p2_r = (rank <= 2u) ? 3u : 2u;
            G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                                  (static_cast<uint64_t>(p) * 4ull) * max_u4;
            G_CPTR(uint4) s0 = host_mb4
                ? (reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[p0]) + (static_cast<uint64_t>(p) * 4ull + p0) * max_u4)
                : (mine4 + static_cast<uint64_t>(p0) * max_u4);
            G_CPTR(uint4) s1 = host_mb4
                ? (reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[p1_r]) + (static_cast<uint64_t>(p) * 4ull + p1_r) * max_u4)
                : (mine4 + static_cast<uint64_t>(p1_r) * max_u4);
            G_CPTR(uint4) s2 = host_mb4
                ? (reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[p2_r]) + (static_cast<uint64_t>(p) * 4ull + p2_r) * max_u4)
                : (mine4 + static_cast<uint64_t>(p2_r) * max_u4);

            uint32_t vi = vA + tid;
            if (vi < vB) {
                uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
                uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
                const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                for (; vi < vB; vi += kP2pThreads) {
                    const uint64_t row_base = flat_1d ? vi : (static_cast<uint64_t>(t_row) * 4ull * stride_v4 + c4);
                    out4[row_base + static_cast<uint64_t>(p0) * stride_v4] = s0[vi];
                    out4[row_base + static_cast<uint64_t>(p1_r) * stride_v4] = s1[vi];
                    out4[row_base + static_cast<uint64_t>(p2_r) * stride_v4] = s2[vi];
                    if (!flat_1d) {
                        t_row += dt;
                        c4 += dc;
                        if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                    }
                }
            }
        }
        return;
    }

    uint32_t p = 0u;
    if (p2p_exchange_barrier<uint16_t>(ps, DirectLoad<uint16_t>{in_p}, n, n_blocks, p)) {
        for (uint32_t i = gid; i < n; i += gstride) {
            const uint32_t t = flat_1d ? 0u : (i / row_elems);
            const uint32_t c = flat_1d ? i : (i - t * row_elems);
            const uint64_t dst_idx = (static_cast<uint64_t>(t) * world + rank) * out_rank_stride + c;
            out_p[dst_idx] = in_p[i];
        }
        return;
    }

    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                             (static_cast<uint64_t>(p) * world) * max_elems;
    uint32_t done = 0u;
    if (aligned_io) {
        const uint32_t n_vec = n / kVec;
        const uint32_t row_v4 = row_elems / kVec;
        const uint32_t stride_v4 = out_rank_stride / kVec;
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

        const uint32_t v_align = 32u;
        const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
        const uint32_t vA = (bid * vpb < n_vec) ? (bid * vpb) : n_vec;
        const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;

        if (vA < vB) {
            const bool pow2_row = (row_v4 & (row_v4 - 1u)) == 0u;
            const uint32_t row_shift = pow2_row ? static_cast<uint32_t>(__builtin_ctz(row_v4)) : 0u;
            const uint32_t row_mask = row_v4 - 1u;
            uint32_t vi = vA + tid;
            if (vi < vB) {
                uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
                uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
                const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
                const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));
                const uint64_t max_u4 = max_elems / kVec;
                G_CPTR(uint4) mine4 = reinterpret_cast<G_CPTR(uint4)>(mine);
                for (; vi < vB; vi += kP2pThreads) {
                    const uint64_t row_base = flat_1d ? vi : (static_cast<uint64_t>(t_row) * world * stride_v4 + c4);
                    for (uint32_t step = 0u; step < world; ++step) {
                        const uint32_t j = pow2_world
                            ? (rank ^ step)
                            : ((rank + step < world) ? (rank + step) : (rank + step - world));
                        G_CPTR(uint4) sj = (j == rank)
                            ? in4
                            : (host_mb
                                ? (reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[j]) + (static_cast<uint64_t>(p) * world + j) * max_u4)
                                : (mine4 + static_cast<uint64_t>(j) * max_u4));
                        out4[row_base + static_cast<uint64_t>(j) * stride_v4] = sj[vi];
                    }
                    if (!flat_1d) {
                        t_row += dt;
                        c4 += dc;
                        if (c4 >= row_v4) {
                            c4 -= row_v4;
                            ++t_row;
                        }
                    }
                }
            }
        }
        done = n_vec * kVec;
    }

    if (done < n) {
        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint16_t) src = (j == rank)
                ? in_p
                : (host_mb
                    ? (reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[j]) + (static_cast<uint64_t>(p) * world + j) * max_elems)
                    : (mine + static_cast<uint64_t>(j) * max_elems));
            for (uint32_t i = done + gid; i < n; i += gstride) {
                const uint32_t t = flat_1d ? 0u : (i / row_elems);
                const uint32_t c = flat_1d ? i : (i - t * row_elems);
                const uint64_t dst_idx = (static_cast<uint64_t>(t) * world + j) * out_rank_stride + c;
                out_p[dst_idx] = src[i];
            }
        }
    }
}

using P2pValIdxPair = Hix2P2pValIdxPair;

struct LoadValIdx {
    G_CPTR(float) vals;
    G_CPTR(uint32_t) idxs;
    uint32_t vocab_offset;
    static constexpr bool kCanVec4 = false;
    __device__ __forceinline__ P2pValIdxPair operator()(uint32_t i) const {
        return P2pValIdxPair{vals[i], vocab_offset + idxs[i]};
    }
    __device__ __forceinline__ bool canVec4() const { return false; }
    __device__ __forceinline__ uint4 loadVec4(uint32_t) const { return make_uint4(0u, 0u, 0u, 0u); }
};

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_argmax_f32(Hix2P2pArgmaxArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(float) vals = reinterpret_cast<G_CPTR(float)>(args.in_val_va);
    G_CPTR(uint32_t) idxs = reinterpret_cast<G_CPTR(uint32_t)>(args.in_idx_va);
    G_PTR(uint32_t) out_idx = reinterpret_cast<G_PTR(uint32_t)>(args.out_idx_va);
    const uint32_t n = args.n_rows;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(P2pValIdxPair);

    const LoadValIdx loader{vals, idxs, args.vocab_offset};
    uint32_t p = 0u;
    if (p2p_exchange_barrier<P2pValIdxPair>(ps, loader, n, n_blocks, p)) {
        for (uint32_t i = gid; i < n; i += gstride) out_idx[i] = args.vocab_offset + idxs[i];
        return;
    }

    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    G_CPTR(P2pValIdxPair) mine = reinterpret_cast<G_CPTR(P2pValIdxPair)>(ps->peer_stage_va[rank]) +
                                  (static_cast<uint64_t>(p) * world) * max_elems;
    for (uint32_t i = gid; i < n; i += gstride) {
        const P2pValIdxPair m0 = host_mb
            ? reinterpret_cast<G_CPTR(P2pValIdxPair)>(ps->peer_stage_va[0])[(static_cast<uint64_t>(p) * world) * max_elems + i]
            : mine[i];
        P2pValIdxPair best = (rank == 0u) ? loader(i) : m0;
        for (uint32_t j = 1u; j < world; ++j) {
            const P2pValIdxPair mj = host_mb
                ? reinterpret_cast<G_CPTR(P2pValIdxPair)>(ps->peer_stage_va[j])[(static_cast<uint64_t>(p) * world + j) * max_elems + i]
                : mine[static_cast<uint64_t>(j) * max_elems + i];
            const P2pValIdxPair cand = (j == rank) ? loader(i) : mj;
            if (cand.v > best.v || (cand.v == best.v && cand.idx < best.idx)) {
                best = cand;
            }
        }
        out_idx[i] = best.idx;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_zero_u32(uint64_t va, uint32_t n_words) {
    G_PTR(uint32_t) dst = reinterpret_cast<G_PTR(uint32_t)>(va);
    const uint32_t gid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x) * 256u;
    for (uint32_t i = gid; i < n_words; i += gstride) {
        dst[i] = 0u;
    }
}

#include "hix2_kir_collectives.h"

// ---------------------------------------------------------------------------
// 2-Level Hierarchical PCIe-Island AllReduce (FP16) — e.g. 4+4 PLX 88096
// ---------------------------------------------------------------------------
// Parameterized by `Hix2P2pHierTopo` decoded from `world`, `rank`, and `args.pad`:
//   args.pad[1:0]: cross-island wire mode
//     0 = coded_u4 (lossless entropy-coded FP16 subtotal)
//     1 = int8_g32 (experimental lossy FP32 group-32 scale + 8x int8)
//     2 = raw_f32 (exact FP32 cross-island subtotals)
//     3 = f16_ov (FP16-wire with wave-ballot overflow guard: 1/nextPow2(G) exact exponent prescale,
//                 FP32 L1 & L2 accum, 1.98x fewer cross-island bytes vs mode=2)
//   args.pad[7:4]: explicit switch/island group size G from TopoInfo (0 => world/2 for even world >= 4)
// Level 1: Intra-switch Reduce-Scatter inside local group [group_base .. group_base + G) (0 CPU-root traffic).
// Level 2: Cross-island AllReduce on 1/G-sized shard across (world/G - 1) peers.
//          For 4+4 (G=4, world=8): 1 peer (rank^4) and 1/4 shard -> >=4x less CPU-root traffic!
// Level 3: Intra-switch All-Gather of final reduced shard inside local switch (disjoint half-slot offset).
using v2u32_local = uint32_t __attribute__((ext_vector_type(2)));

static constexpr uint32_t kHierI8Group = 32u;
static constexpr uint32_t kHierI8GroupBytes = 36u;     // 32x int8 + 1x float32 scale
static constexpr uint32_t kHierI8GroupBytesF16s = 34u; // 32x int8 + 1x fp16 scale
static constexpr uint32_t kHierI4GroupBytesF16s = 18u; // 32x int4 + 1x fp16 scale (0.5625 B/elem)
static constexpr float kHierF16MaxFinite = 65504.0f;

struct HierFastDiv {
    uint32_t d;
    uint32_t magic;
    uint32_t shift;
    bool is_pow2;
};

__device__ __forceinline__ HierFastDiv make_hier_fast_div(uint32_t d) {
    HierFastDiv fd{ d, 0u, 0u, false };
    if (d <= 1u) {
        fd.is_pow2 = true;
        return fd;
    }
    if ((d & (d - 1u)) == 0u) {
        fd.is_pow2 = true;
        fd.shift = static_cast<uint32_t>(__builtin_ctz(d));
        return fd;
    }
    const uint32_t s = 31u - static_cast<uint32_t>(__builtin_clz(d - 1u));
    const uint64_t num = 1ull << (32u + s);
    fd.magic = static_cast<uint32_t>((num + static_cast<uint64_t>(d) - 1ull) / static_cast<uint64_t>(d));
    fd.shift = s;
    return fd;
}

__device__ __forceinline__ void hier_divmod(const HierFastDiv& fd, uint32_t x, uint32_t& q, uint32_t& r) {
    if (fd.is_pow2) {
        q = x >> fd.shift;
        r = (fd.d > 1u) ? (x & (fd.d - 1u)) : 0u;
        return;
    }
    if (fd.d == 0u) {
        q = 0u;
        r = 0u;
        return;
    }
    // Exact for all x < 2^31 when d is not a power of 2 (magic = ceil(2^(32+s)/d) < 2^32).
    if (x < 0x80000000u) {
        q = __umulhi(x, fd.magic) >> fd.shift;
        r = x - q * fd.d;
    } else {
        q = x / fd.d;
        r = x - q * fd.d;
    }
}

__device__ __forceinline__ uint64_t hier_f16_ov_bytes(uint64_t chunk_elems) {
    const uint64_t n_vec = (chunk_elems + 7ull) >> 3;
    const uint64_t ov_words = ((n_vec + 31ull) >> 5) + 1ull; // +1 word for tail (<8 elems)
    return (ov_words * 4ull + 15ull) & ~15ull;
}

__device__ __forceinline__ uint32_t hier_next_pow2_u32(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

__device__ __forceinline__ void hier_mhc_combine_elem(
    uint64_t res_va,
    uint64_t gates_va,
    const HierFastDiv& hidden_fd,
    uint32_t res_is_f32,
    uint32_t elem_idx,
    float dv) {
    uint32_t m = 0u, d = 0u;
    hier_divmod(hidden_fd, elem_idx, m, d);
    const uint32_t hidden = hidden_fd.d;
    G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(gates_va) + static_cast<uint64_t>(m) * 24u;
    G_PTR(float) res32 = reinterpret_cast<G_PTR(float)>(res_va) + static_cast<uint64_t>(m) * 4u * hidden;
    G_PTR(uint16_t) res16 = reinterpret_cast<G_PTR(uint16_t)>(res_va) + static_cast<uint64_t>(m) * 4u * hidden;
    float old_r[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        old_r[i] = (res_is_f32 != 0u) ? res32[static_cast<uint64_t>(i) * hidden + d]
                                      : hix2_h_bits2f(res16[static_cast<uint64_t>(i) * hidden + d]);
    }
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        float acc = g[4u + j] * dv;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            acc = fmaf(g[8u + i * 4u + j], old_r[i], acc);
        }
        if (res_is_f32 != 0u) res32[static_cast<uint64_t>(j) * hidden + d] = acc;
        else res16[static_cast<uint64_t>(j) * hidden + d] = hix2_f2h_bits(acc);
    }
}

template <bool RoundFp32 = false>
__device__ __forceinline__ void hier_mhc_combine_vec8(
    uint64_t res_va,
    uint64_t gates_va,
    const HierFastDiv& hidden_fd,
    uint32_t res_is_f32,
    uint32_t elem_idx,
    float d0, float d1, float d2, float d3,
    float d4, float d5, float d6, float d7) {
    const uint32_t hidden = hidden_fd.d;
    const bool vec_row_ok = ((hidden & 7u) == 0u) &&
        ((res_is_f32 != 0u) ? ((res_va & 15ull) == 0ull) : ((res_va & 7ull) == 0ull));
    if (!vec_row_ok) {
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 0u, d0);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 1u, d1);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 2u, d2);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 3u, d3);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 4u, d4);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 5u, d5);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 6u, d6);
        hier_mhc_combine_elem(res_va, gates_va, hidden_fd, res_is_f32, elem_idx + 7u, d7);
        return;
    }
    uint32_t m = 0u, d0_off = 0u;
    hier_divmod(hidden_fd, elem_idx, m, d0_off);
    G_CPTR(float) g = reinterpret_cast<G_CPTR(float)>(gates_va) + static_cast<uint64_t>(m) * 24u;
    const float g_post0 = g[4], g_post1 = g[5], g_post2 = g[6], g_post3 = g[7];
    if (res_is_f32 != 0u) {
        G_PTR(float4) res4 = reinterpret_cast<G_PTR(float4)>(res_va) +
                             (static_cast<uint64_t>(m) * 4u * hidden + d0_off) / 4u;
        const uint64_t h4 = hidden >> 2;
        #pragma nounroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const float4 r0 = res4[0ull * h4 + half];
            const float4 r1 = res4[1ull * h4 + half];
            const float4 r2 = res4[2ull * h4 + half];
            const float4 r3 = res4[3ull * h4 + half];
            const float d0v = (half == 0u) ? d0 : d4;
            const float d1v = (half == 0u) ? d1 : d5;
            const float d2v = (half == 0u) ? d2 : d6;
            const float d3v = (half == 0u) ? d3 : d7;
            const float g_posts[4] = { g_post0, g_post1, g_post2, g_post3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float c0 = g[8u + 0u + j];
                const float c1 = g[8u + 4u + j];
                const float c2 = g[8u + 8u + j];
                const float c3 = g[8u + 12u + j];
                const float gp = g_posts[j];
                res4[static_cast<uint64_t>(j) * h4 + half] = make_float4(
                    fmaf(c3, r3.x, fmaf(c2, r2.x, fmaf(c1, r1.x, fmaf(c0, r0.x, gp * d0v)))),
                    fmaf(c3, r3.y, fmaf(c2, r2.y, fmaf(c1, r1.y, fmaf(c0, r0.y, gp * d1v)))),
                    fmaf(c3, r3.z, fmaf(c2, r2.z, fmaf(c1, r1.z, fmaf(c0, r0.z, gp * d2v)))),
                    fmaf(c3, r3.w, fmaf(c2, r2.w, fmaf(c1, r1.w, fmaf(c0, r0.w, gp * d3v)))));
            }
        }
    } else {
        G_PTR(uint2) res2 = reinterpret_cast<G_PTR(uint2)>(res_va) +
                            (static_cast<uint64_t>(m) * 4u * hidden + d0_off) / 4u;
        const uint64_t h4 = hidden >> 2;
        #pragma nounroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            float r[4][4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint2 p = res2[static_cast<uint64_t>(i) * h4 + half];
                hix2_unpack_h2_word(p.x, r[i][0], r[i][1]);
                hix2_unpack_h2_word(p.y, r[i][2], r[i][3]);
            }
            const float d0v = (half == 0u) ? d0 : d4;
            const float d1v = (half == 0u) ? d1 : d5;
            const float d2v = (half == 0u) ? d2 : d6;
            const float d3v = (half == 0u) ? d3 : d7;
            const float g_posts[4] = { g_post0, g_post1, g_post2, g_post3 };
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float c0 = g[8u + 0u + j];
                const float c1 = g[8u + 4u + j];
                const float c2 = g[8u + 8u + j];
                const float c3 = g[8u + 12u + j];
                const float gp = g_posts[j];
                float o0 = fmaf(c3, r[3][0], fmaf(c2, r[2][0], fmaf(c1, r[1][0], fmaf(c0, r[0][0], gp * d0v))));
                float o1 = fmaf(c3, r[3][1], fmaf(c2, r[2][1], fmaf(c1, r[1][1], fmaf(c0, r[0][1], gp * d1v))));
                float o2 = fmaf(c3, r[3][2], fmaf(c2, r[2][2], fmaf(c1, r[1][2], fmaf(c0, r[0][2], gp * d2v))));
                float o3 = fmaf(c3, r[3][3], fmaf(c2, r[2][3], fmaf(c1, r[1][3], fmaf(c0, r[0][3], gp * d3v))));
                if constexpr (RoundFp32) {
                    kir_mhc_f32_boundary(o0, o1, o2, o3);
                }
                res2[static_cast<uint64_t>(j) * h4 + half] = make_uint2(hix2_pack_h2_bits(o0, o1), hix2_pack_h2_bits(o2, o3));
            }
        }
    }
}

// Reduce 8 FP16 elements belonging to one 4-lane sub-group of a 32-element group
// in strict ascending global rank order inside the local island (coalesced uint4 reads).
__device__ __forceinline__ void hier_reduce_l1_vec8(
    G_CPTR(uint4) in4,
    G_CPTR(uint8_t) mine_p1,
    uint64_t max_bytes,
    uint32_t group_base,
    uint32_t local_rank,
    uint32_t G,
    uint32_t vi,
    float (&a)[8]) {
    a[0] = 0.f; a[1] = 0.f; a[2] = 0.f; a[3] = 0.f;
    a[4] = 0.f; a[5] = 0.f; a[6] = 0.f; a[7] = 0.f;
    for (uint32_t lj = 0u; lj < G; ++lj) {
        const uint4 xj = (lj == local_rank)
            ? in4[vi]
            : reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(group_base + lj) * max_bytes)[vi];
        float f0, f1;
        hix2_unpack_h2_word(xj.x, f0, f1); a[0] += f0; a[1] += f1;
        hix2_unpack_h2_word(xj.y, f0, f1); a[2] += f0; a[3] += f1;
        hix2_unpack_h2_word(xj.z, f0, f1); a[4] += f0; a[5] += f1;
        hix2_unpack_h2_word(xj.w, f0, f1); a[6] += f0; a[7] += f1;
    }
}

// Pack 8 floats -> 8 signed int8 bytes using an FP32 group-32 scale shared across 4 consecutive lanes.
__device__ __forceinline__ void hier_i8_encode_subgrp4(
    const float (&a)[8],
    uint32_t sub_l,
    uint32_t& out_lo,
    uint32_t& out_hi,
    float& out_sc) {
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) local_max = fmaxf(local_max, fabsf(a[i]));
    float amax = fmaxf(local_max, hix2_shfl_xor_f32<1>(local_max));
    amax = fmaxf(amax, hix2_shfl_xor_f32<2>(amax));
    float sc = 0.0f;
    float inv = 0.0f;
    if (amax > 0.0f && isfinite(amax)) {
        sc = amax * (1.0f / 127.0f);
        if (sc > 0.0f && isfinite(sc)) inv = 1.0f / sc;
        else sc = 0.0f;
    }
    out_sc = sc;
    out_lo = hix2_pack_i8x4_from_f(a[0], a[1], a[2], a[3], inv);
    out_hi = hix2_pack_i8x4_from_f(a[4], a[5], a[6], a[7], inv);
    (void)sub_l;
}

__device__ __forceinline__ void hier_i8_decode_subgrp4(
    G_CPTR(uint2) src_q2,
    G_CPTR(float) src_sc,
    uint32_t g,
    uint32_t sub_l,
    float (&acc)[8]) {
    const uint2 q = src_q2[static_cast<uint64_t>(g) * 4ull + sub_l];
    const float sc = src_sc[g];
    acc[0] += static_cast<float>(static_cast<int8_t>(q.x & 0xFFu)) * sc;
    acc[1] += static_cast<float>(static_cast<int8_t>((q.x >> 8) & 0xFFu)) * sc;
    acc[2] += static_cast<float>(static_cast<int8_t>((q.x >> 16) & 0xFFu)) * sc;
    acc[3] += static_cast<float>(static_cast<int8_t>((q.x >> 24) & 0xFFu)) * sc;
    acc[4] += static_cast<float>(static_cast<int8_t>(q.y & 0xFFu)) * sc;
    acc[5] += static_cast<float>(static_cast<int8_t>((q.y >> 8) & 0xFFu)) * sc;
    acc[6] += static_cast<float>(static_cast<int8_t>((q.y >> 16) & 0xFFu)) * sc;
    acc[7] += static_cast<float>(static_cast<int8_t>((q.y >> 24) & 0xFFu)) * sc;
}

__device__ __forceinline__ uint32_t hier_pack_nf_i8x4(float a0, float a1, float a2, float a3) {
    auto enc = [](float x) __attribute__((always_inline)) -> uint32_t {
        const int8_t q = isnan(x) ? static_cast<int8_t>(-128)
                                  : (isinf(x) ? static_cast<int8_t>(x > 0.0f ? 127 : -127) : static_cast<int8_t>(0));
        return static_cast<uint32_t>(static_cast<uint8_t>(q));
    };
    return enc(a0) | (enc(a1) << 8) | (enc(a2) << 16) | (enc(a3) << 24);
}

__device__ __forceinline__ float hier_decode_nf_i8(int8_t q) {
    if (q == static_cast<int8_t>(-128)) return __builtin_nanf("");
    if (q == static_cast<int8_t>(127)) return __builtin_inff();
    if (q == static_cast<int8_t>(-127)) return -__builtin_inff();
    return 0.0f;
}

// 3-hop symmetric group-32 int8 encoder with NaN/Inf sentinel (`sc = -1.0f` / `0xBC00`).
// Caller must keep all 4 lanes in each subgroup `(lane & ~3u)` converged.
__device__ __forceinline__ void hier_i8_encode_subgrp4_ex(
    const float (&a)[8],
    bool f16_scale,
    uint32_t& out_lo,
    uint32_t& out_hi,
    float& out_sc_f32,
    uint16_t& out_sc_f16) {
    bool local_nf = false;
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(a[i])) local_nf = true;
        else local_max = fmaxf(local_max, fabsf(a[i]));
    }
    uint32_t any_nf = local_nf ? 1u : 0u;
    any_nf |= hix2_shfl_xor_u32<1>(any_nf);
    any_nf |= hix2_shfl_xor_u32<2>(any_nf);
    float amax = fmaxf(local_max, hix2_shfl_xor_f32<1>(local_max));
    amax = fmaxf(amax, hix2_shfl_xor_f32<2>(amax));
    if (any_nf != 0u) {
        out_sc_f32 = -1.0f;
        out_sc_f16 = 0xBC00u; // -1.0 in fp16
        out_lo = hier_pack_nf_i8x4(a[0], a[1], a[2], a[3]);
        out_hi = hier_pack_nf_i8x4(a[4], a[5], a[6], a[7]);
        return;
    }
    float sc = 0.0f;
    float inv = 0.0f;
    if (amax > 0.0f) {
        sc = amax * (1.0f / 127.0f);
        if (f16_scale) {
            const uint16_t sh = hix2_f2h_bits(sc);
            const float sq = hix2_h_bits2f(sh);
            out_sc_f16 = (sq > 0.0f && isfinite(sq)) ? sh : 0u;
            out_sc_f32 = (sq > 0.0f && isfinite(sq)) ? sq : 0.0f;
            if (out_sc_f32 > 0.0f) inv = 1.0f / out_sc_f32;
        } else {
            out_sc_f32 = (sc > 0.0f && isfinite(sc)) ? sc : 0.0f;
            out_sc_f16 = 0u;
            if (out_sc_f32 > 0.0f) inv = 1.0f / out_sc_f32;
        }
    } else {
        out_sc_f32 = 0.0f;
        out_sc_f16 = 0u;
    }
    out_lo = hix2_pack_i8x4_from_f(a[0], a[1], a[2], a[3], inv);
    out_hi = hix2_pack_i8x4_from_f(a[4], a[5], a[6], a[7], inv);
}

__device__ __forceinline__ void hier_i8_decode_subgrp4_ex(
    G_CPTR(uint2) src_q2,
    G_CPTR(uint8_t) src_sc_bytes,
    bool f16_scale,
    uint32_t g,
    uint32_t sub_l,
    float (&acc)[8]) {
    const uint2 q = src_q2[static_cast<uint64_t>(g) * 4ull + sub_l];
    const float sc = f16_scale
        ? hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(src_sc_bytes)[g])
        : reinterpret_cast<G_CPTR(float)>(src_sc_bytes)[g];
    if (sc < 0.0f) {
        acc[0] += hier_decode_nf_i8(static_cast<int8_t>(q.x & 0xFFu));
        acc[1] += hier_decode_nf_i8(static_cast<int8_t>((q.x >> 8) & 0xFFu));
        acc[2] += hier_decode_nf_i8(static_cast<int8_t>((q.x >> 16) & 0xFFu));
        acc[3] += hier_decode_nf_i8(static_cast<int8_t>((q.x >> 24) & 0xFFu));
        acc[4] += hier_decode_nf_i8(static_cast<int8_t>(q.y & 0xFFu));
        acc[5] += hier_decode_nf_i8(static_cast<int8_t>((q.y >> 8) & 0xFFu));
        acc[6] += hier_decode_nf_i8(static_cast<int8_t>((q.y >> 16) & 0xFFu));
        acc[7] += hier_decode_nf_i8(static_cast<int8_t>((q.y >> 24) & 0xFFu));
        return;
    }
    acc[0] += static_cast<float>(static_cast<int8_t>(q.x & 0xFFu)) * sc;
    acc[1] += static_cast<float>(static_cast<int8_t>((q.x >> 8) & 0xFFu)) * sc;
    acc[2] += static_cast<float>(static_cast<int8_t>((q.x >> 16) & 0xFFu)) * sc;
    acc[3] += static_cast<float>(static_cast<int8_t>((q.x >> 24) & 0xFFu)) * sc;
    acc[4] += static_cast<float>(static_cast<int8_t>(q.y & 0xFFu)) * sc;
    acc[5] += static_cast<float>(static_cast<int8_t>((q.y >> 8) & 0xFFu)) * sc;
    acc[6] += static_cast<float>(static_cast<int8_t>((q.y >> 16) & 0xFFu)) * sc;
    acc[7] += static_cast<float>(static_cast<int8_t>((q.y >> 24) & 0xFFu)) * sc;
}

__device__ __forceinline__ float hier_decode_nf_i4(int q) {
    if (q == -8) return __builtin_nanf("");
    if (q == 7) return __builtin_inff();
    if (q == -7) return -__builtin_inff();
    return 0.0f;
}

// Symmetric group-32 int4 encoder with FP16 scale (`18B/32 = 0.5625 B/elem`) and NaN/Inf
// sentinel (`sc_h = 0xBC00` = -1.0f). All 4 lanes in `(lane & ~3u)` must stay converged.
__device__ __forceinline__ void hier_i4_encode_subgrp4_f16s(
    const float (&a)[8],
    uint32_t& out_q32,
    uint16_t& out_sc_f16) {
    bool local_nf = false;
    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(a[i])) local_nf = true;
        else local_max = fmaxf(local_max, fabsf(a[i]));
    }
    uint32_t any_nf = local_nf ? 1u : 0u;
    any_nf |= hix2_shfl_xor_u32<1>(any_nf);
    any_nf |= hix2_shfl_xor_u32<2>(any_nf);
    float amax = fmaxf(local_max, hix2_shfl_xor_f32<1>(local_max));
    amax = fmaxf(amax, hix2_shfl_xor_f32<2>(amax));
    if (any_nf != 0u) {
        out_sc_f16 = 0xBC00u;
        uint32_t pk = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = isnan(a[i]) ? -8 : (isinf(a[i]) ? (a[i] > 0.0f ? 7 : -7) : 0);
            pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
        }
        out_q32 = pk;
        return;
    }
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float sc = amax * (1.0f / 7.0f);
        const uint16_t sh = hix2_f2h_bits(sc);
        const float sq = hix2_h_bits2f(sh);
        out_sc_f16 = (sq > 0.0f && isfinite(sq)) ? sh : 0u;
        if (sq > 0.0f && isfinite(sq)) inv = 1.0f / sq;
    } else {
        out_sc_f16 = 0u;
    }
    uint32_t pk = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = static_cast<int>(rintf(a[i] * inv));
        q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
        pk |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
    }
    out_q32 = pk;
}

__device__ __forceinline__ void hier_i4_decode_subgrp4_f16s(
    G_CPTR(uint32_t) src_q,
    G_CPTR(uint8_t) src_sc_bytes,
    uint32_t g,
    uint32_t sub_l,
    float (&acc)[8]) {
    const uint32_t w = src_q[static_cast<uint64_t>(g) * 4ull + sub_l];
    const float sc = hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(src_sc_bytes)[g]);
    if (sc < 0.0f) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>((w >> (i * 4)) << 28) >> 28;
            acc[i] += hier_decode_nf_i4(q);
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>((w >> (i * 4)) << 28) >> 28;
        acc[i] += static_cast<float>(q) * sc;
    }
}

// All 3 hops (L1 intra-island RS, L2 cross-island exchange, L3 intra-island AG) compressed
// with symmetric group-32 INT8 (`36B/32` FP32 scale for mode=4, `34B/32` FP16 scale for mode=5),
// or hybrid `int4_g32 f16s` cross-switch / `int8_g32 f16s` intra-switch (CrossI4=true, mode=7).
template <bool FuseMhc, bool CrossI4 = false>
__device__ __forceinline__ void p2p_hier_i8_3hop_body(
    G_CPTR(Hix2P2pState) ps,
    const Hix2P2pHierTopo& topo,
    G_CPTR(uint16_t) in_p,
    G_PTR(uint16_t) out_p,
    uint32_t n,
    uint32_t chunk_elems,
    uint32_t n_blocks,
    uint32_t seq_base,
    uint32_t p1,
    uint64_t half_slot_bytes,
    bool write_out,
    uint64_t res_va,
    uint64_t gates_va,
    const HierFastDiv& s_hidden_fd,
    uint32_t res_is_f32,
    bool f16_scale) {
    const uint64_t sc_bytes = f16_scale ? 2ull : 4ull;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_bytes = ps->max_bytes;
    const uint32_t G = topo.group_size;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = t & 31u;
    const uint32_t sub_l = lane & 3u;
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = n_blocks * kP2pThreads;

    auto emit_tail_elem = [&](uint32_t elem_idx, uint16_t fv) __attribute__((always_inline)) {
        if (write_out) out_p[elem_idx] = fv;
        if constexpr (FuseMhc) {
            const HierFastDiv hfd = s_hidden_fd;
            hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, elem_idx, hix2_h_bits2f(fv));
        }
    };

    // Hop 1: L1 intra-island Reduce-Scatter encode & NT-store into (p1, rank, off=0).
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
        const uint32_t peer = topo.group_base + local_j;
        const uint32_t j_start = (local_j * chunk_elems < n) ? (local_j * chunk_elems) : n;
        const uint32_t j_end = ((local_j + 1u) * chunk_elems < n) ? ((local_j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        const uint32_t n_grp = j_len / kHierI8Group;
        const uint32_t tail_off = n_grp * kHierI8Group;
        const uint64_t sc_off = static_cast<uint64_t>(n_grp) * kHierI8Group;
        const uint64_t tail_byte_off = (sc_off + static_cast<uint64_t>(n_grp) * sc_bytes + 15ull) & ~15ull;
        const uint32_t n_sub_total = n_grp * 4u;
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + j_start);
        G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                               (static_cast<uint64_t>(p1) * world + rank) * max_bytes;
        for (uint32_t base = b * kP2pThreads; base < n_sub_total; base += gstride) {
            const uint32_t vi = base + t;
            if (vi < n_sub_total) {
                const uint32_t g = vi >> 2;
                const uint4 x = in4[vi];
                float a[8];
                hix2_unpack_h2_word(x.x, a[0], a[1]);
                hix2_unpack_h2_word(x.y, a[2], a[3]);
                hix2_unpack_h2_word(x.z, a[4], a[5]);
                hix2_unpack_h2_word(x.w, a[6], a[7]);
                uint32_t qlo = 0u, qhi = 0u;
                float sc_f = 0.0f;
                uint16_t sc_h = 0u;
                hier_i8_encode_subgrp4_ex(a, f16_scale, qlo, qhi, sc_f, sc_h);
                const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
                __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(dst_b) + vi);
                if (sub_l == 0u) {
                    if (f16_scale) __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(dst_b + sc_off) + g);
                    else __builtin_nontemporal_store(sc_f, reinterpret_cast<G_PTR(float)>(dst_b + sc_off) + g);
                }
            }
        }
        if (j_len > tail_off) {
            G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_b + tail_byte_off);
            for (uint32_t i = tail_off + gid; i < j_len; i += gstride) {
                __builtin_nontemporal_store(in_p[j_start + i], dst_t + (i - tail_off));
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 1u, p1, n_blocks, topo.group_peer_mask)) {
        for (uint32_t i = gid; i < n; i += gstride) emit_tail_elem(i, in_p[i]);
        return;
    }

    // Hop 2: L1 decode + FP32 reduce (ascending global rank order) + L2 INT8 re-encode & NT-store.
    const uint32_t my_start = (topo.local_rank * chunk_elems < n) ? (topo.local_rank * chunk_elems) : n;
    const uint32_t my_end = ((topo.local_rank + 1u) * chunk_elems < n) ? ((topo.local_rank + 1u) * chunk_elems) : n;
    const uint32_t my_len = my_end - my_start;
    const uint32_t my_grp = my_len / kHierI8Group;
    const uint32_t my_tail_off = my_grp * kHierI8Group;
    const uint64_t my_sc_off = static_cast<uint64_t>(my_grp) * kHierI8Group;
    const uint64_t my_l2_sc_off = CrossI4 ? (static_cast<uint64_t>(my_grp) * 16ull) : my_sc_off;
    const uint64_t my_tail_byte_off = (my_sc_off + static_cast<uint64_t>(my_grp) * sc_bytes + 15ull) & ~15ull;
    const uint64_t my_l2_tail_byte_off = CrossI4
        ? ((my_l2_sc_off + static_cast<uint64_t>(my_grp) * 2ull + 15ull) & ~15ull)
        : my_tail_byte_off;
    const uint32_t my_sub_total = my_grp * 4u;
    const uint32_t p2 = (seq_base + 2u) & 1u;

    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * world * max_bytes;
    G_CPTR(uint4) in4_my = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
    G_PTR(uint8_t) self_p2 = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) +
                             (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
    for (uint32_t base = b * kP2pThreads; base < my_sub_total; base += gstride) {
        const uint32_t vi = base + t;
        if (vi < my_sub_total) {
            const uint32_t g = vi >> 2;
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (uint32_t lj = 0u; lj < G; ++lj) {
                if (lj == topo.local_rank) {
                    const uint4 x = in4_my[vi];
                    float f0, f1;
                    hix2_unpack_h2_word(x.x, f0, f1); a[0] += f0; a[1] += f1;
                    hix2_unpack_h2_word(x.y, f0, f1); a[2] += f0; a[3] += f1;
                    hix2_unpack_h2_word(x.z, f0, f1); a[4] += f0; a[5] += f1;
                    hix2_unpack_h2_word(x.w, f0, f1); a[6] += f0; a[7] += f1;
                } else {
                    G_CPTR(uint8_t) src_b = mine_p1 + static_cast<uint64_t>(topo.group_base + lj) * max_bytes;
                    hier_i8_decode_subgrp4_ex(reinterpret_cast<G_CPTR(uint2)>(src_b), src_b + my_sc_off, f16_scale, g, sub_l, a);
                }
            }
            if constexpr (CrossI4) {
                uint32_t q32 = 0u;
                uint16_t sc_h = 0u;
                hier_i4_encode_subgrp4_f16s(a, q32, sc_h);
                __builtin_nontemporal_store(q32, reinterpret_cast<G_PTR(uint32_t)>(self_p2) + vi);
                if (sub_l == 0u) {
                    __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(self_p2 + my_l2_sc_off) + g);
                }
                uint32_t cm = topo.cross_peer_mask;
                while (cm != 0u) {
                    const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                    cm &= (cm - 1u);
                    G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                                           (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
                    __builtin_nontemporal_store(q32, reinterpret_cast<G_PTR(uint32_t)>(dst_b) + vi);
                    if (sub_l == 0u) {
                        __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(dst_b + my_l2_sc_off) + g);
                    }
                }
            } else {
                uint32_t qlo = 0u, qhi = 0u;
                float sc_f = 0.0f;
                uint16_t sc_h = 0u;
                hier_i8_encode_subgrp4_ex(a, f16_scale, qlo, qhi, sc_f, sc_h);
                const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
                __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(self_p2) + vi);
                if (sub_l == 0u) {
                    if (f16_scale) __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(self_p2 + my_sc_off) + g);
                    else __builtin_nontemporal_store(sc_f, reinterpret_cast<G_PTR(float)>(self_p2 + my_sc_off) + g);
                }
                uint32_t cm = topo.cross_peer_mask;
                while (cm != 0u) {
                    const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                    cm &= (cm - 1u);
                    G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                                           (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
                    __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(dst_b) + vi);
                    if (sub_l == 0u) {
                        if (f16_scale) __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(dst_b + my_sc_off) + g);
                        else __builtin_nontemporal_store(sc_f, reinterpret_cast<G_PTR(float)>(dst_b + my_sc_off) + g);
                    }
                }
            }
        }
    }
    if (my_len > my_tail_off) {
        G_PTR(float) self_t = reinterpret_cast<G_PTR(float)>(self_p2 + my_l2_tail_byte_off);
        for (uint32_t i = my_tail_off + gid; i < my_len; i += gstride) {
            float acc = 0.0f;
            for (uint32_t lj = 0u; lj < G; ++lj) {
                if (lj == topo.local_rank) acc += hix2_h_bits2f(in_p[my_start + i]);
                else {
                    G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(
                        mine_p1 + static_cast<uint64_t>(topo.group_base + lj) * max_bytes + my_tail_byte_off);
                    acc += hix2_h_bits2f(src_t[i - my_tail_off]);
                }
            }
            __builtin_nontemporal_store(acc, self_t + (i - my_tail_off));
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(float) dst_t = reinterpret_cast<G_PTR(float)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                    (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes + my_l2_tail_byte_off);
                __builtin_nontemporal_store(acc, dst_t + (i - my_tail_off));
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 2u, p2, n_blocks, topo.cross_peer_mask)) {
        return;
    }

    // Hop 3: L2 decode + FP32 reduce (ascending island order) + L3 INT8 re-encode & NT-store.
    const uint32_t p3 = p1;
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * world * max_bytes + half_slot_bytes;
    G_PTR(uint4) out4_my = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
    for (uint32_t base = b * kP2pThreads; base < my_sub_total; base += gstride) {
        const uint32_t vi = base + t;
        if (vi < my_sub_total) {
            const uint32_t g = vi >> 2;
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(uint8_t) src_b = mine_p2 + static_cast<uint64_t>(src_r) * max_bytes;
                if constexpr (CrossI4) {
                    hier_i4_decode_subgrp4_f16s(reinterpret_cast<G_CPTR(uint32_t)>(src_b), src_b + my_l2_sc_off, g, sub_l, a);
                } else {
                    hier_i8_decode_subgrp4_ex(reinterpret_cast<G_CPTR(uint2)>(src_b), src_b + my_sc_off, f16_scale, g, sub_l, a);
                }
            }
            uint32_t qlo = 0u, qhi = 0u;
            float sc_f = 0.0f;
            uint16_t sc_h = 0u;
            hier_i8_encode_subgrp4_ex(a, f16_scale, qlo, qhi, sc_f, sc_h);
            const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                                       (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes;
                __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(dst_b) + vi);
                if (sub_l == 0u) {
                    if (f16_scale) __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(dst_b + my_sc_off) + g);
                    else __builtin_nontemporal_store(sc_f, reinterpret_cast<G_PTR(float)>(dst_b + my_sc_off) + g);
                }
            }
            // Local rank emits the exact same Hop-3 decoded values that peers receive for bit-exact rank determinism.
            float dec[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            if (sc_f < 0.0f) {
                dec[0] = hier_decode_nf_i8(static_cast<int8_t>(qlo & 0xFFu));
                dec[1] = hier_decode_nf_i8(static_cast<int8_t>((qlo >> 8) & 0xFFu));
                dec[2] = hier_decode_nf_i8(static_cast<int8_t>((qlo >> 16) & 0xFFu));
                dec[3] = hier_decode_nf_i8(static_cast<int8_t>((qlo >> 24) & 0xFFu));
                dec[4] = hier_decode_nf_i8(static_cast<int8_t>(qhi & 0xFFu));
                dec[5] = hier_decode_nf_i8(static_cast<int8_t>((qhi >> 8) & 0xFFu));
                dec[6] = hier_decode_nf_i8(static_cast<int8_t>((qhi >> 16) & 0xFFu));
                dec[7] = hier_decode_nf_i8(static_cast<int8_t>((qhi >> 24) & 0xFFu));
            } else {
                dec[0] = static_cast<float>(static_cast<int8_t>(qlo & 0xFFu)) * sc_f;
                dec[1] = static_cast<float>(static_cast<int8_t>((qlo >> 8) & 0xFFu)) * sc_f;
                dec[2] = static_cast<float>(static_cast<int8_t>((qlo >> 16) & 0xFFu)) * sc_f;
                dec[3] = static_cast<float>(static_cast<int8_t>((qlo >> 24) & 0xFFu)) * sc_f;
                dec[4] = static_cast<float>(static_cast<int8_t>(qhi & 0xFFu)) * sc_f;
                dec[5] = static_cast<float>(static_cast<int8_t>((qhi >> 8) & 0xFFu)) * sc_f;
                dec[6] = static_cast<float>(static_cast<int8_t>((qhi >> 16) & 0xFFu)) * sc_f;
                dec[7] = static_cast<float>(static_cast<int8_t>((qhi >> 24) & 0xFFu)) * sc_f;
            }
            const v4u32 rv{
                hix2_pack_h2_bits(dec[0], dec[1]),
                hix2_pack_h2_bits(dec[2], dec[3]),
                hix2_pack_h2_bits(dec[4], dec[5]),
                hix2_pack_h2_bits(dec[6], dec[7]),
            };
            if (write_out) out4_my[vi] = make_uint4(rv[0], rv[1], rv[2], rv[3]);
            if constexpr (FuseMhc) {
                float dv[8];
                hix2_unpack_h2_word(rv[0], dv[0], dv[1]);
                hix2_unpack_h2_word(rv[1], dv[2], dv[3]);
                hix2_unpack_h2_word(rv[2], dv[4], dv[5]);
                hix2_unpack_h2_word(rv[3], dv[6], dv[7]);
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_vec8(res_va, gates_va, hfd, res_is_f32, my_start + vi * 8u, dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]);
            }
        }
    }
    if (my_len > my_tail_off) {
        for (uint32_t i = my_tail_off + gid; i < my_len; i += gstride) {
            float acc = 0.0f;
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(float) src_t = reinterpret_cast<G_CPTR(float)>(
                    mine_p2 + static_cast<uint64_t>(src_r) * max_bytes + my_l2_tail_byte_off);
                acc += src_t[i - my_tail_off];
            }
            const uint16_t fv = hix2_f2h_bits(acc);
            emit_tail_elem(my_start + i, fv);
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                    (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes + my_tail_byte_off);
                __builtin_nontemporal_store(fv, dst_t + (i - my_tail_off));
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 3u, p3, n_blocks, topo.group_peer_mask)) {
        return;
    }

    // Level 3 Gather: decode intra-island peers' compressed final shards (+ fused mHC combine).
    G_CPTR(uint8_t) mine_p3 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p3) * world * max_bytes + half_slot_bytes;
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
        const uint32_t peer = topo.group_base + local_j;
        const uint32_t j_start = (local_j * chunk_elems < n) ? (local_j * chunk_elems) : n;
        const uint32_t j_end = ((local_j + 1u) * chunk_elems < n) ? ((local_j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        const uint32_t n_grp = j_len / kHierI8Group;
        const uint32_t tail_off = n_grp * kHierI8Group;
        const uint64_t sc_off = static_cast<uint64_t>(n_grp) * kHierI8Group;
        const uint64_t tail_byte_off = (sc_off + static_cast<uint64_t>(n_grp) * sc_bytes + 15ull) & ~15ull;
        const uint32_t n_sub_total = n_grp * 4u;
        G_CPTR(uint8_t) src_b = mine_p3 + static_cast<uint64_t>(peer) * max_bytes;
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(out_p + j_start);
        for (uint32_t vi = gid; vi < n_sub_total; vi += gstride) {
            const uint32_t g = vi >> 2;
            float dec[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            hier_i8_decode_subgrp4_ex(reinterpret_cast<G_CPTR(uint2)>(src_b), src_b + sc_off, f16_scale, g, sub_l, dec);
            const v4u32 rv{
                hix2_pack_h2_bits(dec[0], dec[1]),
                hix2_pack_h2_bits(dec[2], dec[3]),
                hix2_pack_h2_bits(dec[4], dec[5]),
                hix2_pack_h2_bits(dec[6], dec[7]),
            };
            if (write_out) dst4[vi] = make_uint4(rv[0], rv[1], rv[2], rv[3]);
            if constexpr (FuseMhc) {
                float dv[8];
                hix2_unpack_h2_word(rv[0], dv[0], dv[1]);
                hix2_unpack_h2_word(rv[1], dv[2], dv[3]);
                hix2_unpack_h2_word(rv[2], dv[4], dv[5]);
                hix2_unpack_h2_word(rv[3], dv[6], dv[7]);
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_vec8(res_va, gates_va, hfd, res_is_f32, j_start + vi * 8u, dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]);
            }
        }
        if (j_len > tail_off) {
            G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(src_b + tail_byte_off);
            for (uint32_t i = tail_off + gid; i < j_len; i += gstride) {
                emit_tail_elem(j_start + i, src_t[i - tail_off]);
            }
        }
    }
}

// All 3 hops (L1+L2+L3) compressed with exact lossless `coded_u4` (mode=6).
template <bool FuseMhc>
__device__ __forceinline__ void p2p_hier_coded_u4_3hop_body(
    G_CPTR(Hix2P2pState) ps,
    const Hix2P2pHierTopo& topo,
    G_CPTR(uint16_t) in_p,
    G_PTR(uint16_t) out_p,
    uint32_t n,
    uint32_t chunk_elems,
    uint32_t n_blocks,
    uint32_t seq_base,
    uint32_t p1,
    uint64_t half_slot_bytes,
    bool write_out,
    uint64_t res_va,
    uint64_t gates_va,
    const HierFastDiv& s_hidden_fd,
    uint32_t res_is_f32) {
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_bytes = ps->max_bytes;
    const uint32_t G = topo.group_size;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = t & 31u;
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t wave_id = b * 8u + (t >> 5);
    const uint32_t n_waves = n_blocks * 8u;

    auto emit_elem = [&](uint32_t elem_idx, uint16_t fv) __attribute__((always_inline)) {
        if (write_out) out_p[elem_idx] = fv;
        if constexpr (FuseMhc) {
            const HierFastDiv hfd = s_hidden_fd;
            hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, elem_idx, hix2_h_bits2f(fv));
        }
    };

    // Hop 1: L1 coded_u4 encode to intra-island peers (p1, rank, off=0).
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
        const uint32_t peer = topo.group_base + local_j;
        const uint32_t j_start = (local_j * chunk_elems < n) ? (local_j * chunk_elems) : n;
        const uint32_t j_end = ((local_j + 1u) * chunk_elems < n) ? ((local_j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        const uint32_t n_tiles = j_len / HIX2_CODED_U4_TILE_ELEMS;
        const uint32_t tail_off = n_tiles * HIX2_CODED_U4_TILE_ELEMS;
        G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
            (static_cast<uint64_t>(p1) * world + rank) * max_bytes);
        for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
            kir_coded_u4_encode_wave<false>(
                in_p[j_start + g * HIX2_CODED_U4_TILE_ELEMS + lane],
                lane,
                dst_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS);
        }
        if (j_len > tail_off) {
            G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
            for (uint32_t i = tail_off + gid; i < j_len; i += gstride) {
                __builtin_nontemporal_store(in_p[j_start + i], dst_t + (i - tail_off));
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 1u, p1, n_blocks, topo.group_peer_mask)) {
        for (uint32_t i = gid; i < n; i += gstride) emit_elem(i, in_p[i]);
        return;
    }

    // Hop 2: L1 coded_u4 decode + ascending FP32 reduce + L2 coded_u4 encode (p2, rank, off=half_slot_bytes).
    const uint32_t my_start = (topo.local_rank * chunk_elems < n) ? (topo.local_rank * chunk_elems) : n;
    const uint32_t my_end = ((topo.local_rank + 1u) * chunk_elems < n) ? ((topo.local_rank + 1u) * chunk_elems) : n;
    const uint32_t my_len = my_end - my_start;
    const uint32_t n_tiles = my_len / HIX2_CODED_U4_TILE_ELEMS;
    const uint32_t tail_off = n_tiles * HIX2_CODED_U4_TILE_ELEMS;
    const uint32_t p2 = (seq_base + 2u) & 1u;
    G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p1) * world * max_bytes;
    G_PTR(uint32_t) self_p2_w = reinterpret_cast<G_PTR(uint32_t)>(
        reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) +
        (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
    for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
        const uint32_t i = g * HIX2_CODED_U4_TILE_ELEMS + lane;
        float acc = 0.0f;
        for (uint32_t lj = 0u; lj < G; ++lj) {
            if (lj == topo.local_rank) acc += hix2_h_bits2f(in_p[my_start + i]);
            else {
                G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p1 + static_cast<uint64_t>(topo.group_base + lj) * max_bytes);
                acc += hix2_h_bits2f(kir_coded_u4_decode_wave<false>(src_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS, lane));
            }
        }
        const uint16_t part_h = hix2_f2h_bits(acc);
        kir_coded_u4_encode_wave<false>(part_h, lane, self_p2_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS);
        uint32_t cm = topo.cross_peer_mask;
        while (cm != 0u) {
            const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
            cm &= (cm - 1u);
            G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
            kir_coded_u4_encode_wave<false>(part_h, lane, dst_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS);
        }
    }
    if (my_len > tail_off) {
        G_PTR(uint16_t) self_t = reinterpret_cast<G_PTR(uint16_t)>(self_p2_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
        for (uint32_t i = tail_off + gid; i < my_len; i += gstride) {
            float acc = 0.0f;
            for (uint32_t lj = 0u; lj < G; ++lj) {
                if (lj == topo.local_rank) acc += hix2_h_bits2f(in_p[my_start + i]);
                else {
                    G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p1 + static_cast<uint64_t>(topo.group_base + lj) * max_bytes);
                    G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(src_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                    acc += hix2_h_bits2f(src_t[i - tail_off]);
                }
            }
            const uint16_t part_h = hix2_f2h_bits(acc);
            __builtin_nontemporal_store(part_h, self_t + (i - tail_off));
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                    (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
                G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                __builtin_nontemporal_store(part_h, dst_t + (i - tail_off));
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 2u, p2, n_blocks, topo.cross_peer_mask)) {
        return;
    }

    // Hop 3: L2 coded_u4 decode + ascending FP32 reduce + L3 coded_u4 encode (p3=p1, off=half_slot_bytes).
    const uint32_t p3 = p1;
    G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p2) * world * max_bytes + half_slot_bytes;
    for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
        const uint32_t i = g * HIX2_CODED_U4_TILE_ELEMS + lane;
        float acc = 0.0f;
        for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
            const uint32_t cp = isl * G + topo.local_rank;
            G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p2 + static_cast<uint64_t>(cp) * max_bytes);
            acc += hix2_h_bits2f(kir_coded_u4_decode_wave<false>(src_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS, lane));
        }
        const uint16_t fv = hix2_f2h_bits(acc);
        if (write_out) kir_store_wave32_u16_vec4(out_p + my_start + g * HIX2_CODED_U4_TILE_ELEMS, fv, lane);
        if constexpr (FuseMhc) {
            const HierFastDiv hfd = s_hidden_fd;
            hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, my_start + i, hix2_h_bits2f(fv));
        }
        for (uint32_t k = 1u; k < G; ++k) {
            const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
            const uint32_t peer = topo.group_base + local_j;
            G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
            kir_coded_u4_encode_wave<false>(fv, lane, dst_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS);
        }
    }
    if (my_len > tail_off) {
        for (uint32_t i = tail_off + gid; i < my_len; i += gstride) {
            float acc = 0.0f;
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t cp = isl * G + topo.local_rank;
                G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p2 + static_cast<uint64_t>(cp) * max_bytes);
                G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(src_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                acc += hix2_h_bits2f(src_t[i - tail_off]);
            }
            const uint16_t fv = hix2_f2h_bits(acc);
            emit_elem(my_start + i, fv);
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                    (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
                G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                __builtin_nontemporal_store(fv, dst_t + (i - tail_off));
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 3u, p3, n_blocks, topo.group_peer_mask)) {
        return;
    }

    // Level 3 Gather: decode intra-island peers' coded_u4 final shards (+ fused mHC combine).
    G_CPTR(uint8_t) mine_p3 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p3) * world * max_bytes + half_slot_bytes;
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
        const uint32_t peer = topo.group_base + local_j;
        const uint32_t j_start = (local_j * chunk_elems < n) ? (local_j * chunk_elems) : n;
        const uint32_t j_end = ((local_j + 1u) * chunk_elems < n) ? ((local_j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        const uint32_t n_tiles_j = j_len / HIX2_CODED_U4_TILE_ELEMS;
        const uint32_t tail_off_j = n_tiles_j * HIX2_CODED_U4_TILE_ELEMS;
        G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p3 + static_cast<uint64_t>(peer) * max_bytes);
        for (uint32_t g = wave_id; g < n_tiles_j; g += n_waves) {
            const uint16_t fv = kir_coded_u4_decode_wave<false>(src_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS, lane);
            if (write_out) kir_store_wave32_u16_vec4(out_p + j_start + g * HIX2_CODED_U4_TILE_ELEMS, fv, lane);
            if constexpr (FuseMhc) {
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, j_start + g * HIX2_CODED_U4_TILE_ELEMS + lane, hix2_h_bits2f(fv));
            }
        }
        if (j_len > tail_off_j) {
            G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(src_w + static_cast<uint64_t>(n_tiles_j) * HIX2_CODED_U4_TILE_WORDS);
            for (uint32_t i = tail_off_j + gid; i < j_len; i += gstride) {
                emit_elem(j_start + i, src_t[i - tail_off_j]);
            }
        }
    }
}

template <bool FuseMhc>
__device__ __forceinline__ void p2p_hier_4x2_impl(
    uint64_t p2p_state_va,
    uint64_t in_va,
    uint64_t out_va,
    uint32_t n,
    uint32_t n_blocks,
    uint32_t topo_pad,
    uint64_t res_va,
    uint64_t gates_va,
    uint32_t hidden,
    uint32_t res_is_f32) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(p2p_state_va);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const bool write_out = (!FuseMhc) || (out_va != 0ull);
    const bool aligned_io = ((in_va & 15ull) == 0ull) && (!write_out || ((out_va & 15ull) == 0ull));
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const Hix2P2pHierTopo topo = hix2_p2p_decode_hier_topo(world, rank, topo_pad);
    const bool prestaged_l1 = (topo.mode == 3u) && ((topo_pad & HIX2_P2P_HIER_FLAG_PRESTAGED_L1) != 0u);

    const uint32_t n_vec_ceil = (n + 7u) / 8u;
    const uint32_t chunk_vecs = (topo.group_size >= 2u) ? ((n_vec_ceil + topo.group_size - 1u) / topo.group_size) : 0u;
    const uint32_t chunk_elems = chunk_vecs * 8u;
    const uint64_t half_slot_bytes = (ps->max_bytes >> 1) & ~255ull;
    const uint64_t cross_max_bytes = (topo.mode == 7u)
        ? (((static_cast<uint64_t>(chunk_elems) / kHierI8Group) * kHierI4GroupBytesF16s) + 128ull)
        : ((topo.mode == 5u)
            ? (((static_cast<uint64_t>(chunk_elems) / kHierI8Group) * kHierI8GroupBytesF16s) + 128ull)
            : ((topo.mode == 4u || topo.mode == 1u)
                ? (((static_cast<uint64_t>(chunk_elems) / kHierI8Group) * kHierI8GroupBytes) + 128ull)
                : ((topo.mode == 3u)
                    ? ((((static_cast<uint64_t>(chunk_elems) * 2ull) + 15ull) & ~15ull) + hier_f16_ov_bytes(chunk_elems))
                    : ((topo.mode == 2u)
                        ? (static_cast<uint64_t>(chunk_elems) * 4ull)
                        : (((static_cast<uint64_t>(chunk_elems) / HIX2_CODED_U4_TILE_ELEMS) * HIX2_CODED_U4_TILE_BYTES) + 96ull)))));
    const uint64_t shard_max_bytes = (topo.mode == 7u)
        ? (((static_cast<uint64_t>(chunk_elems) / kHierI8Group) * kHierI8GroupBytesF16s) + 128ull)
        : ((topo.mode >= 4u) ? cross_max_bytes : (static_cast<uint64_t>(chunk_elems) * 2ull));
    const bool fits_half_slot = ((ps->max_bytes & 15ull) == 0ull) &&
        (half_slot_bytes >= shard_max_bytes) &&
        (half_slot_bytes + cross_max_bytes <= ps->max_bytes);
    const bool mhc_valid = (!FuseMhc) || (hidden != 0u);

    if (host_mb || ps->pace != 0u || !aligned_io || !mhc_valid || topo.group_size < 2u || topo.n_islands < 2u || !fits_half_slot) {
        if (prestaged_l1) return;
        const HierFastDiv fb_fd = FuseMhc ? make_hier_fast_div(hidden) : HierFastDiv{ 0u, 0u, 0u, true };
        G_CPTR(uint16_t) fb_in = reinterpret_cast<G_CPTR(uint16_t)>(in_va);
        G_PTR(uint16_t) fb_out = reinterpret_cast<G_PTR(uint16_t)>(out_va);
        const uint32_t fb_gid = static_cast<uint32_t>(blockIdx.x) * kP2pThreads + static_cast<uint32_t>(threadIdx.x);
        const uint32_t fb_stride = n_blocks * kP2pThreads;
        const uint64_t max_elems = ps->max_bytes >> 1;
        uint32_t fb_p = 0u;
        if (p2p_exchange_barrier<uint16_t>(ps, DirectLoad<uint16_t>{fb_in}, n, n_blocks, fb_p)) {
            for (uint32_t i = fb_gid; i < n; i += fb_stride) {
                const uint16_t h = fb_in[i];
                if (write_out) fb_out[i] = h;
                if constexpr (FuseMhc) {
                    if (hidden != 0u) hier_mhc_combine_elem(res_va, gates_va, fb_fd, res_is_f32, i, hix2_h_bits2f(h));
                }
            }
            return;
        }
        G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                                (static_cast<uint64_t>(fb_p) * world) * max_elems;
        for (uint32_t i = fb_gid; i < n; i += fb_stride) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                const uint16_t val = (j == rank)
                    ? fb_in[i]
                    : (host_mb
                        ? reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[j])[(static_cast<uint64_t>(fb_p) * world + j) * max_elems + i]
                        : mine[static_cast<uint64_t>(j) * max_elems + i]);
                sum += hix2_h_bits2f(val);
            }
            const uint16_t out_h = hix2_f2h_bits(sum);
            if (write_out) fb_out[i] = out_h;
            if constexpr (FuseMhc) {
                if (hidden != 0u) hier_mhc_combine_elem(res_va, gates_va, fb_fd, res_is_f32, i, hix2_h_bits2f(out_h));
            }
        }
        return;
    }

    __shared__ uint32_t s_seq_base;
    __shared__ uint32_t s_abort;
    __shared__ HierFastDiv s_hidden_fd;

    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(out_va);
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = t & 31u;
    const uint32_t gid = b * kP2pThreads + t;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t wave_id = b * 8u + (t >> 5);
    const uint32_t n_waves = n_blocks * 8u;
    const uint64_t max_bytes = ps->max_bytes;
    const uint32_t G = topo.group_size;
    const uint32_t ov_p2 = hier_next_pow2_u32(G);
    const float ov_scale = static_cast<float>(ov_p2);
    const float ov_inv_scale = 1.0f / ov_scale;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq_base = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
        if constexpr (FuseMhc) s_hidden_fd = make_hier_fast_div(hidden);
    }
    __syncthreads();

    if (s_abort != 0u) {
        const uint32_t seq_bail = s_seq_base + 1u;
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq_bail, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq_bail);
        }
        if (prestaged_l1) return;
        const HierFastDiv hfd = FuseMhc ? s_hidden_fd : HierFastDiv{ 0u, 0u, 0u, true };
        for (uint32_t i = gid; i < n; i += gstride) {
            const uint16_t h = in_p[i];
            if (write_out) out_p[i] = h;
            if constexpr (FuseMhc) hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, i, hix2_h_bits2f(h));
        }
        return;
    }

    const uint32_t seq_base = s_seq_base;
    const uint32_t p1 = (seq_base + 1u) & 1u;

    if (topo.mode == 4u || topo.mode == 5u) {
        p2p_hier_i8_3hop_body<FuseMhc, false>(ps, topo, in_p, out_p, n, chunk_elems, n_blocks, seq_base, p1, half_slot_bytes, write_out, res_va, gates_va, s_hidden_fd, res_is_f32, topo.mode == 5u);
        return;
    }
    if (topo.mode == 7u) {
        p2p_hier_i8_3hop_body<FuseMhc, true>(ps, topo, in_p, out_p, n, chunk_elems, n_blocks, seq_base, p1, half_slot_bytes, write_out, res_va, gates_va, s_hidden_fd, res_is_f32, true);
        return;
    }
    if (topo.mode == 6u) {
        p2p_hier_coded_u4_3hop_body<FuseMhc>(ps, topo, in_p, out_p, n, chunk_elems, n_blocks, seq_base, p1, half_slot_bytes, write_out, res_va, gates_va, s_hidden_fd, res_is_f32);
        return;
    }

    // Level 1: Intra-switch Reduce-Scatter push into (p1, rank, off=0) on local island peers.
    // Skipped when upstream producer fused the shard writes directly into p1 (prestaged_l1).
    if (!prestaged_l1) {
        for (uint32_t k = 1u; k < G; ++k) {
            const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
            const uint32_t peer = topo.group_base + local_j;
            const uint32_t j_start = (local_j * chunk_elems < n) ? (local_j * chunk_elems) : n;
            const uint32_t j_end = ((local_j + 1u) * chunk_elems < n) ? ((local_j + 1u) * chunk_elems) : n;
            const uint32_t j_len = j_end - j_start;
            G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                                   (static_cast<uint64_t>(p1) * world + rank) * max_bytes;
            const uint32_t j_vec = j_len >> 3;
            G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(in_p + j_start);
            G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(dst_b);
            for (uint32_t vi = gid; vi < j_vec; vi += gstride) {
                const uint4 v = src4[vi];
                __builtin_nontemporal_store(v4u32{v.x, v.y, v.z, v.w}, dst4 + vi);
            }
            for (uint32_t i = (j_vec << 3) + gid; i < j_len; i += gstride) {
                __builtin_nontemporal_store(in_p[j_start + i], reinterpret_cast<G_PTR(uint16_t)>(dst_b) + i);
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 1u, p1, n_blocks, topo.group_peer_mask)) {
        if (prestaged_l1) return;
        const HierFastDiv hfd = FuseMhc ? s_hidden_fd : HierFastDiv{ 0u, 0u, 0u, true };
        for (uint32_t i = gid; i < n; i += gstride) {
            const uint16_t h = in_p[i];
            if (write_out) out_p[i] = h;
            if constexpr (FuseMhc) hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, i, hix2_h_bits2f(h));
        }
        return;
    }

    // Fused Level-1 intra-island reduce + Level-2 cross-island encode & push (p2, rank, off=half_slot_bytes).
    const uint32_t my_start = (topo.local_rank * chunk_elems < n) ? (topo.local_rank * chunk_elems) : n;
    const uint32_t my_end = ((topo.local_rank + 1u) * chunk_elems < n) ? ((topo.local_rank + 1u) * chunk_elems) : n;
    const uint32_t my_len = my_end - my_start;

    auto reduce_local_elem = [&](uint32_t i) __attribute__((always_inline)) -> float {
        G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p1) * world * max_bytes;
        float acc = 0.0f;
        // Accumulate island-local ranks in strict ascending global rank order.
        for (uint32_t lj = 0u; lj < G; ++lj) {
            if (lj == topo.local_rank && !prestaged_l1) {
                acc += hix2_h_bits2f(in_p[my_start + i]);
            } else {
                G_CPTR(uint16_t) src_p = reinterpret_cast<G_CPTR(uint16_t)>(
                    mine_p1 + static_cast<uint64_t>(topo.group_base + lj) * max_bytes);
                acc += hix2_h_bits2f(src_p[i]);
            }
        }
        return acc;
    };

    const uint32_t p2 = (seq_base + 2u) & 1u;
    if (topo.mode == 0u) {
        // Lossless coded_u4 cross-island exchange with vectorized uint4 Level-1 reads.
        const uint32_t n_tiles = my_len / HIX2_CODED_U4_TILE_ELEMS;
        const uint32_t tail_off = n_tiles * HIX2_CODED_U4_TILE_ELEMS;
        G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p1) * world * max_bytes;
        G_CPTR(uint4) in4 = prestaged_l1
            ? reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(rank) * max_bytes)
            : reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
        for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            if (lane < 4u) {
                float a[8];
                hier_reduce_l1_vec8(in4, mine_p1, max_bytes, topo.group_base, topo.local_rank, G, g * 4u + lane, a);
                w0 = hix2_pack_h2_bits(a[0], a[1]);
                w1 = hix2_pack_h2_bits(a[2], a[3]);
                w2 = hix2_pack_h2_bits(a[4], a[5]);
                w3 = hix2_pack_h2_bits(a[6], a[7]);
                if (write_out) {
                    *reinterpret_cast<G_PTR(uint4)>(out_p + my_start + g * HIX2_CODED_U4_TILE_ELEMS + lane * 8u) =
                        make_uint4(w0, w1, w2, w3);
                }
            }
            const int src_l = static_cast<int>(lane >> 3);
            const uint32_t sw0 = static_cast<uint32_t>(__shfl(static_cast<int>(w0), src_l, HIX2_WAVE_SIZE));
            const uint32_t sw1 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), src_l, HIX2_WAVE_SIZE));
            const uint32_t sw2 = static_cast<uint32_t>(__shfl(static_cast<int>(w2), src_l, HIX2_WAVE_SIZE));
            const uint32_t sw3 = static_cast<uint32_t>(__shfl(static_cast<int>(w3), src_l, HIX2_WAVE_SIZE));
            const uint32_t w_idx = (lane >> 1) & 3u;
            const uint32_t word = (w_idx == 0u) ? sw0 : ((w_idx == 1u) ? sw1 : ((w_idx == 2u) ? sw2 : sw3));
            const uint16_t part_h = static_cast<uint16_t>((lane & 1u) ? (word >> 16) : (word & 0xFFFFu));
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                    (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
                kir_coded_u4_encode_wave<false>(part_h, lane, dst_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS);
            }
        }
        if (my_len > tail_off) {
            for (uint32_t i = tail_off + gid; i < my_len; i += gstride) {
                const uint16_t part_h = hix2_f2h_bits(reduce_local_elem(i));
                if (write_out) out_p[my_start + i] = part_h;
                uint32_t cm = topo.cross_peer_mask;
                while (cm != 0u) {
                    const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                    cm &= (cm - 1u);
                    G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(
                        reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                        (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
                    G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                    __builtin_nontemporal_store(part_h, dst_t + (i - tail_off));
                }
            }
        }
    } else if (topo.mode == 1u) {
        // Symmetric group-32 int8 with FP32 scale cross-island exchange (36B/32 elems).
        const uint32_t n_grp = my_len / kHierI8Group;
        const uint32_t tail_off = n_grp * kHierI8Group;
        const uint64_t sc_off = static_cast<uint64_t>(n_grp) * kHierI8Group;
        const uint64_t tail_byte_off = (sc_off + static_cast<uint64_t>(n_grp) * 4ull + 15ull) & ~15ull;
        const uint32_t sub_l = lane & 3u;
        G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p1) * world * max_bytes;
        G_CPTR(uint4) in4 = prestaged_l1
            ? reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(rank) * max_bytes)
            : reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
        G_PTR(uint8_t) self_p2 = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                 (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
        const uint32_t n_sub_total = n_grp * 4u;
        for (uint32_t vi = gid; vi < n_sub_total; vi += gstride) {
            const uint32_t g = vi >> 2;
            float a[8];
            hier_reduce_l1_vec8(in4, mine_p1, max_bytes, topo.group_base, topo.local_rank, G, vi, a);
            uint32_t qlo = 0u, qhi = 0u;
            float sc = 0.0f;
            hier_i8_encode_subgrp4(a, sub_l, qlo, qhi, sc);
            const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
            reinterpret_cast<G_PTR(uint64_t)>(self_p2)[vi] = q64;
            if (sub_l == 0u) reinterpret_cast<G_PTR(float)>(self_p2 + sc_off)[g] = sc;
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                                       (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
                __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(dst_b) + vi);
                if (sub_l == 0u) {
                    __builtin_nontemporal_store(sc, reinterpret_cast<G_PTR(float)>(dst_b + sc_off) + g);
                }
            }
        }
        if (my_len > tail_off) {
            G_PTR(uint16_t) self_t = reinterpret_cast<G_PTR(uint16_t)>(self_p2 + tail_byte_off);
            for (uint32_t i = tail_off + gid; i < my_len; i += gstride) {
                const uint16_t part_h = hix2_f2h_bits(reduce_local_elem(i));
                self_t[i - tail_off] = part_h;
                uint32_t cm = topo.cross_peer_mask;
                while (cm != 0u) {
                    const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                    cm &= (cm - 1u);
                    G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(
                        reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                        (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes + tail_byte_off);
                    __builtin_nontemporal_store(part_h, dst_t + (i - tail_off));
                }
            }
        }
    } else if (topo.mode == 3u) {
        // Overflow-guarded FP16-wire cross-island exchange (2B/elem + 4B/256-elem __ballot mask):
        // L1 accumulates in FP32 ascending rank order. When any element in an 8-elem vector exceeds
        // FP16 max finite (65504) or is non-finite, the owning lane flags its wave __ballot bit and
        // scales the vector by exact 1/nextPow2(G) (zero mantissa loss on normals; prevents spurious
        // +/-Inf overflow on G-rank sums; NaN/Inf inputs propagate faithfully). Both self_p2 and
        // cross peers receive identical packed bytes + ov_mask -> rank_diff_bytes == 0.
        const uint64_t ov_mask_off = ((static_cast<uint64_t>(chunk_elems) * 2ull) + 15ull) & ~15ull;
        const uint64_t ov_words_main = ((static_cast<uint64_t>(chunk_elems) >> 3) + 31ull) >> 5;
        const uint64_t ov_tail_off = ov_mask_off + ov_words_main * 4ull;
        const uint32_t my_vec = my_len >> 3;
        G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p1) * world * max_bytes;
        G_CPTR(uint4) in4 = prestaged_l1
            ? reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(rank) * max_bytes)
            : reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
        G_PTR(uint8_t) self_p2 = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                 (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
        G_PTR(v4u32) self_h4 = reinterpret_cast<G_PTR(v4u32)>(self_p2);
        G_PTR(uint32_t) self_ov = reinterpret_cast<G_PTR(uint32_t)>(self_p2 + ov_mask_off);
        for (uint32_t base = b * kP2pThreads; base < my_vec; base += gstride) {
            const uint32_t vi = base + t;
            bool local_ov = false;
            v4u32 packed{ 0u, 0u, 0u, 0u };
            if (vi < my_vec) {
                float a[8];
                hier_reduce_l1_vec8(in4, mine_p1, max_bytes, topo.group_base, topo.local_rank, G, vi, a);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (!isfinite(a[i]) || fabsf(a[i]) > kHierF16MaxFinite) local_ov = true;
                }
                if (local_ov) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) a[i] *= ov_inv_scale;
                }
                packed = v4u32{
                    hix2_pack_h2_bits(a[0], a[1]),
                    hix2_pack_h2_bits(a[2], a[3]),
                    hix2_pack_h2_bits(a[4], a[5]),
                    hix2_pack_h2_bits(a[6], a[7]),
                };
                __builtin_nontemporal_store(packed, self_h4 + vi);
            }
            // All 32 lanes in the wave stay converged for __ballot (no tail-wave divergence).
            const uint32_t ov_mask = static_cast<uint32_t>(__ballot(local_ov));
            const uint32_t wave_base = base + (t & ~31u);
            if (vi < my_vec) {
                uint32_t cm = topo.cross_peer_mask;
                while (cm != 0u) {
                    const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                    cm &= (cm - 1u);
                    G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                                           (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
                    __builtin_nontemporal_store(packed, reinterpret_cast<G_PTR(v4u32)>(dst_b) + vi);
                }
            }
            if (lane == 0u && wave_base < my_vec) {
                const uint32_t ow = wave_base >> 5;
                __builtin_nontemporal_store(ov_mask, self_ov + ow);
                uint32_t cm = topo.cross_peer_mask;
                while (cm != 0u) {
                    const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                    cm &= (cm - 1u);
                    G_PTR(uint32_t) dst_ov = reinterpret_cast<G_PTR(uint32_t)>(
                        reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                        (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes + ov_mask_off);
                    __builtin_nontemporal_store(ov_mask, dst_ov + ow);
                }
            }
        }
        const uint32_t tail_start = my_vec << 3;
        if (my_len > tail_start && b == 0u && t < 32u) {
            const uint32_t i = tail_start + t;
            bool local_ov = false;
            uint16_t part_h = 0u;
            if (i < my_len) {
                float v = reduce_local_elem(i);
                if (!isfinite(v) || fabsf(v) > kHierF16MaxFinite) {
                    local_ov = true;
                    v *= ov_inv_scale;
                }
                part_h = hix2_f2h_bits(v);
                reinterpret_cast<G_PTR(uint16_t)>(self_p2)[i] = part_h;
            }
            const uint32_t tail_mask = static_cast<uint32_t>(__ballot(local_ov));
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(uint8_t) dst_b = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                                       (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes;
                if (i < my_len) {
                    __builtin_nontemporal_store(part_h, reinterpret_cast<G_PTR(uint16_t)>(dst_b) + i);
                }
                if (lane == 0u) {
                    __builtin_nontemporal_store(tail_mask, reinterpret_cast<G_PTR(uint32_t)>(dst_b + ov_tail_off));
                }
            }
            if (lane == 0u) {
                *reinterpret_cast<G_PTR(uint32_t)>(self_p2 + ov_tail_off) = tail_mask;
            }
        }
    } else {
        // Exact FP32 cross-island exchange: accumulate local island in ascending rank order,
        // carry FP32 subtotals (zero intermediate FP16 rounding), then sum islands ascending.
        const uint32_t my_vec = my_len >> 3;
        G_CPTR(uint8_t) mine_p1 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p1) * world * max_bytes;
        G_CPTR(uint4) in4 = prestaged_l1
            ? reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(rank) * max_bytes)
            : reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
        G_PTR(v4u32) self_p2_f4 = reinterpret_cast<G_PTR(v4u32)>(
            reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) +
            (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
        for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
            float a[8];
            hier_reduce_l1_vec8(in4, mine_p1, max_bytes, topo.group_base, topo.local_rank, G, vi, a);
            const v4u32 lo4{
                __builtin_bit_cast(uint32_t, a[0]), __builtin_bit_cast(uint32_t, a[1]),
                __builtin_bit_cast(uint32_t, a[2]), __builtin_bit_cast(uint32_t, a[3]),
            };
            const v4u32 hi4{
                __builtin_bit_cast(uint32_t, a[4]), __builtin_bit_cast(uint32_t, a[5]),
                __builtin_bit_cast(uint32_t, a[6]), __builtin_bit_cast(uint32_t, a[7]),
            };
            self_p2_f4[static_cast<uint64_t>(vi) * 2ull + 0ull] = lo4;
            self_p2_f4[static_cast<uint64_t>(vi) * 2ull + 1ull] = hi4;
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(v4u32) dst_f4 = reinterpret_cast<G_PTR(v4u32)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                    (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
                __builtin_nontemporal_store(lo4, dst_f4 + static_cast<uint64_t>(vi) * 2ull + 0ull);
                __builtin_nontemporal_store(hi4, dst_f4 + static_cast<uint64_t>(vi) * 2ull + 1ull);
            }
        }
        G_PTR(uint32_t) self_p2_f1 = reinterpret_cast<G_PTR(uint32_t)>(self_p2_f4);
        for (uint32_t i = (my_vec << 3) + gid; i < my_len; i += gstride) {
            const uint32_t part_bits = __builtin_bit_cast(uint32_t, reduce_local_elem(i));
            self_p2_f1[i] = part_bits;
            uint32_t cm = topo.cross_peer_mask;
            while (cm != 0u) {
                const uint32_t cp = static_cast<uint32_t>(__builtin_ctz(cm));
                cm &= (cm - 1u);
                G_PTR(uint32_t) dst_f = reinterpret_cast<G_PTR(uint32_t)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[cp]) +
                    (static_cast<uint64_t>(p2) * world + rank) * max_bytes + half_slot_bytes);
                __builtin_nontemporal_store(part_bits, dst_f + i);
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 2u, p2, n_blocks, topo.cross_peer_mask)) {
        return;
    }

    // Fused Level-2 cross-island reduce + Level-3 intra-switch broadcast (p3=p1, off=half_slot_bytes).
    const uint32_t p3 = p1;
    auto broadcast_final_elem = [&](uint32_t i, uint16_t fv) __attribute__((always_inline)) {
        if (write_out) out_p[my_start + i] = fv;
        if constexpr (FuseMhc) {
            const HierFastDiv hfd = s_hidden_fd;
            hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, my_start + i, hix2_h_bits2f(fv));
        }
        for (uint32_t k = 1u; k < G; ++k) {
            const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
            const uint32_t peer = topo.group_base + local_j;
            G_PTR(uint16_t) dst_p = reinterpret_cast<G_PTR(uint16_t)>(
                reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
            __builtin_nontemporal_store(fv, dst_p + i);
        }
    };

    if (topo.mode == 0u) {
        G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p2) * world * max_bytes + half_slot_bytes;
        const uint32_t n_tiles = my_len / HIX2_CODED_U4_TILE_ELEMS;
        const uint32_t tail_off = n_tiles * HIX2_CODED_U4_TILE_ELEMS;
        for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
            const uint32_t i = g * HIX2_CODED_U4_TILE_ELEMS + lane;
            float acc = 0.0f;
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                if (isl == topo.group_id) {
                    acc += write_out ? hix2_h_bits2f(out_p[my_start + i]) : hix2_h_bits2f(hix2_f2h_bits(reduce_local_elem(i)));
                } else {
                    const uint32_t cp = isl * G + topo.local_rank;
                    G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p2 + static_cast<uint64_t>(cp) * max_bytes);
                    const uint16_t pv = kir_coded_u4_decode_wave<false>(
                        src_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS, lane);
                    acc += hix2_h_bits2f(pv);
                }
            }
            const uint16_t fv = hix2_f2h_bits(acc);
            if (write_out) {
                kir_store_wave32_u16_vec4(out_p + my_start + g * HIX2_CODED_U4_TILE_ELEMS, fv, lane);
            }
            if constexpr (FuseMhc) {
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, my_start + i, hix2_h_bits2f(fv));
            }
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(uint16_t) dst_p = reinterpret_cast<G_PTR(uint16_t)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                    (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
                kir_store_wave32_u16_vec4(dst_p + g * HIX2_CODED_U4_TILE_ELEMS, fv, lane);
            }
        }
        if (my_len > tail_off) {
            for (uint32_t i = tail_off + gid; i < my_len; i += gstride) {
                float acc = 0.0f;
                for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                    if (isl == topo.group_id) {
                        acc += write_out ? hix2_h_bits2f(out_p[my_start + i]) : hix2_h_bits2f(hix2_f2h_bits(reduce_local_elem(i)));
                    } else {
                        const uint32_t cp = isl * G + topo.local_rank;
                        G_CPTR(uint32_t) src_w = reinterpret_cast<G_CPTR(uint32_t)>(mine_p2 + static_cast<uint64_t>(cp) * max_bytes);
                        G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(src_w + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                        acc += hix2_h_bits2f(src_t[i - tail_off]);
                    }
                }
                broadcast_final_elem(i, hix2_f2h_bits(acc));
            }
        }
    } else if (topo.mode == 1u) {
        G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p2) * world * max_bytes + half_slot_bytes;
        const uint32_t n_grp = my_len / kHierI8Group;
        const uint32_t tail_off = n_grp * kHierI8Group;
        const uint64_t sc_off = static_cast<uint64_t>(n_grp) * kHierI8Group;
        const uint64_t tail_byte_off = (sc_off + static_cast<uint64_t>(n_grp) * 4ull + 15ull) & ~15ull;
        const uint32_t sub_l = lane & 3u;
        const uint32_t n_sub_total = n_grp * 4u;
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
        for (uint32_t vi = gid; vi < n_sub_total; vi += gstride) {
            const uint32_t g = vi >> 2;
            float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(uint8_t) src_b = mine_p2 + static_cast<uint64_t>(src_r) * max_bytes;
                hier_i8_decode_subgrp4(
                    reinterpret_cast<G_CPTR(uint2)>(src_b),
                    reinterpret_cast<G_CPTR(float)>(src_b + sc_off),
                    g, sub_l, acc);
            }
            const v4u32 rv{
                hix2_pack_h2_bits(acc[0], acc[1]),
                hix2_pack_h2_bits(acc[2], acc[3]),
                hix2_pack_h2_bits(acc[4], acc[5]),
                hix2_pack_h2_bits(acc[6], acc[7]),
            };
            if (write_out) out4[vi] = make_uint4(rv[0], rv[1], rv[2], rv[3]);
            if constexpr (FuseMhc) {
                float dv[8];
                hix2_unpack_h2_word(rv[0], dv[0], dv[1]);
                hix2_unpack_h2_word(rv[1], dv[2], dv[3]);
                hix2_unpack_h2_word(rv[2], dv[4], dv[5]);
                hix2_unpack_h2_word(rv[3], dv[6], dv[7]);
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_vec8(res_va, gates_va, hfd, res_is_f32, my_start + vi * 8u, dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]);
            }
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                    (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
                __builtin_nontemporal_store(rv, dst4 + vi);
            }
        }
        if (my_len > tail_off) {
            for (uint32_t i = tail_off + gid; i < my_len; i += gstride) {
                float acc = 0.0f;
                for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                    const uint32_t src_r = isl * G + topo.local_rank;
                    G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(mine_p2 + static_cast<uint64_t>(src_r) * max_bytes + tail_byte_off);
                    acc += hix2_h_bits2f(src_t[i - tail_off]);
                }
                broadcast_final_elem(i, hix2_f2h_bits(acc));
            }
        }
    } else if (topo.mode == 3u) {
        const uint64_t ov_mask_off = ((static_cast<uint64_t>(chunk_elems) * 2ull) + 15ull) & ~15ull;
        const uint64_t ov_words_main = ((static_cast<uint64_t>(chunk_elems) >> 3) + 31ull) >> 5;
        const uint64_t ov_tail_off = ov_mask_off + ov_words_main * 4ull;
        G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p2) * world * max_bytes + half_slot_bytes;
        const uint32_t my_vec = my_len >> 3;
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
        for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
            float a[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            const uint32_t ow = vi >> 5;
            const uint32_t obit = 1u << (vi & 31u);
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(uint8_t) src_b = mine_p2 + static_cast<uint64_t>(src_r) * max_bytes;
                const uint4 xj = reinterpret_cast<G_CPTR(uint4)>(src_b)[vi];
                const uint32_t ov_word = reinterpret_cast<G_CPTR(uint32_t)>(src_b + ov_mask_off)[ow];
                const float sc = ((ov_word & obit) != 0u) ? ov_scale : 1.0f;
                float f0, f1;
                hix2_unpack_h2_word(xj.x, f0, f1); a[0] += f0 * sc; a[1] += f1 * sc;
                hix2_unpack_h2_word(xj.y, f0, f1); a[2] += f0 * sc; a[3] += f1 * sc;
                hix2_unpack_h2_word(xj.z, f0, f1); a[4] += f0 * sc; a[5] += f1 * sc;
                hix2_unpack_h2_word(xj.w, f0, f1); a[6] += f0 * sc; a[7] += f1 * sc;
            }
            const v4u32 rv{
                hix2_pack_h2_bits(a[0], a[1]),
                hix2_pack_h2_bits(a[2], a[3]),
                hix2_pack_h2_bits(a[4], a[5]),
                hix2_pack_h2_bits(a[6], a[7]),
            };
            if (write_out) out4[vi] = make_uint4(rv[0], rv[1], rv[2], rv[3]);
            if constexpr (FuseMhc) {
                float dv[8];
                hix2_unpack_h2_word(rv[0], dv[0], dv[1]);
                hix2_unpack_h2_word(rv[1], dv[2], dv[3]);
                hix2_unpack_h2_word(rv[2], dv[4], dv[5]);
                hix2_unpack_h2_word(rv[3], dv[6], dv[7]);
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_vec8(res_va, gates_va, hfd, res_is_f32, my_start + vi * 8u, dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]);
            }
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                    (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
                __builtin_nontemporal_store(rv, dst4 + vi);
            }
        }
        const uint32_t tail_start = my_vec << 3;
        for (uint32_t i = tail_start + gid; i < my_len; i += gstride) {
            float acc = 0.0f;
            const uint32_t obit = 1u << (i - tail_start);
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(uint8_t) src_b = mine_p2 + static_cast<uint64_t>(src_r) * max_bytes;
                const uint32_t ov_word = *reinterpret_cast<G_CPTR(uint32_t)>(src_b + ov_tail_off);
                const float sc = ((ov_word & obit) != 0u) ? ov_scale : 1.0f;
                acc += hix2_h_bits2f(reinterpret_cast<G_CPTR(uint16_t)>(src_b)[i]) * sc;
            }
            broadcast_final_elem(i, hix2_f2h_bits(acc));
        }
    } else {
        G_CPTR(uint8_t) mine_p2 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                                  static_cast<uint64_t>(p2) * world * max_bytes + half_slot_bytes;
        const uint32_t my_vec = my_len >> 3;
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
        for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(float4) src_f4 = reinterpret_cast<G_CPTR(float4)>(mine_p2 + static_cast<uint64_t>(src_r) * max_bytes);
                const float4 lo4 = src_f4[static_cast<uint64_t>(vi) * 2ull + 0ull];
                const float4 hi4 = src_f4[static_cast<uint64_t>(vi) * 2ull + 1ull];
                a0 += lo4.x; a1 += lo4.y; a2 += lo4.z; a3 += lo4.w;
                a4 += hi4.x; a5 += hi4.y; a6 += hi4.z; a7 += hi4.w;
            }
            const v4u32 rv{
                hix2_pack_h2_bits(a0, a1),
                hix2_pack_h2_bits(a2, a3),
                hix2_pack_h2_bits(a4, a5),
                hix2_pack_h2_bits(a6, a7),
            };
            if (write_out) out4[vi] = make_uint4(rv[0], rv[1], rv[2], rv[3]);
            if constexpr (FuseMhc) {
                float dv[8];
                hix2_unpack_h2_word(rv[0], dv[0], dv[1]);
                hix2_unpack_h2_word(rv[1], dv[2], dv[3]);
                hix2_unpack_h2_word(rv[2], dv[4], dv[5]);
                hix2_unpack_h2_word(rv[3], dv[6], dv[7]);
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_vec8(res_va, gates_va, hfd, res_is_f32, my_start + vi * 8u, dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]);
            }
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
                const uint32_t peer = topo.group_base + local_j;
                G_PTR(v4u32) dst4 = reinterpret_cast<G_PTR(v4u32)>(
                    reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[peer]) +
                    (static_cast<uint64_t>(p3) * world + rank) * max_bytes + half_slot_bytes);
                __builtin_nontemporal_store(rv, dst4 + vi);
            }
        }
        for (uint32_t i = (my_vec << 3) + gid; i < my_len; i += gstride) {
            float acc = 0.0f;
            for (uint32_t isl = 0u; isl < topo.n_islands; ++isl) {
                const uint32_t src_r = isl * G + topo.local_rank;
                G_CPTR(float) src_p = reinterpret_cast<G_CPTR(float)>(mine_p2 + static_cast<uint64_t>(src_r) * max_bytes);
                acc += src_p[i];
            }
            broadcast_final_elem(i, hix2_f2h_bits(acc));
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync_mask(ps, seq_base + 3u, p3, n_blocks, topo.group_peer_mask)) {
        return;
    }

    // Level 3: Local intra-switch All-Gather of peers' final reduced shards (+ fused mHC combine).
    G_CPTR(uint8_t) mine_p3 = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) +
                              static_cast<uint64_t>(p3) * world * max_bytes + half_slot_bytes;
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t local_j = (topo.local_rank + k < G) ? (topo.local_rank + k) : (topo.local_rank + k - G);
        const uint32_t peer = topo.group_base + local_j;
        const uint32_t j_start = (local_j * chunk_elems < n) ? (local_j * chunk_elems) : n;
        const uint32_t j_end = ((local_j + 1u) * chunk_elems < n) ? ((local_j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_CPTR(uint8_t) src_b = mine_p3 + static_cast<uint64_t>(peer) * max_bytes;
        const uint32_t j_vec = j_len >> 3;
        G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src_b);
        G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(out_p + j_start);
        for (uint32_t vi = gid; vi < j_vec; vi += gstride) {
            const uint4 rv = src4[vi];
            if (write_out) dst4[vi] = rv;
            if constexpr (FuseMhc) {
                float dv[8];
                hix2_unpack_h2_word(rv.x, dv[0], dv[1]);
                hix2_unpack_h2_word(rv.y, dv[2], dv[3]);
                hix2_unpack_h2_word(rv.z, dv[4], dv[5]);
                hix2_unpack_h2_word(rv.w, dv[6], dv[7]);
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_vec8(res_va, gates_va, hfd, res_is_f32, j_start + vi * 8u, dv[0], dv[1], dv[2], dv[3], dv[4], dv[5], dv[6], dv[7]);
            }
        }
        for (uint32_t i = (j_vec << 3) + gid; i < j_len; i += gstride) {
            const uint16_t h = reinterpret_cast<G_CPTR(uint16_t)>(src_b)[i];
            if (write_out) out_p[j_start + i] = h;
            if constexpr (FuseMhc) {
                const HierFastDiv hfd = s_hidden_fd;
                hier_mhc_combine_elem(res_va, gates_va, hfd, res_is_f32, j_start + i, hix2_h_bits2f(h));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_hier_4x2_allreduce_f16(Hix2P2pAllReduceArgs args) {
    p2p_hier_4x2_impl<false>(args.p2p_state_va, args.in_va, args.out_va, args.n_elems, args.n_blocks, args.pad, 0ull, 0ull, 0u, 0u);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_hier_4x2_allreduce_mhc_combine_f16(Hix2P2pAllReduceMhcArgs args) {
    p2p_hier_4x2_impl<true>(
        args.p2p_state_va, args.in_va, args.out_va, args.n_elems, args.n_blocks, args.pad,
        args.res_va, args.gates_va, args.hidden, args.res_is_f32);
}

// 2-Level 4+4 PLX Hierarchical AllGather with symmetric group-32 INT8 (FP16 scale, `34B/32`).
// Cuts wire payload 1.88x vs FP16 (`2048x3200`: 12.5 MiB -> 6.64 MiB/rank; cross-switch 100 ->
// 53.1 MiB, intra-PLX pull 75 -> 39.8 MiB) while reusing hier_i8_encode/decode_subgrp4_ex and
// emitting identical decoded bytes on the owning rank for rank_diff_bytes == 0 determinism.
extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_hier_4x2_allgather_rows_i8_f16(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = tid & 31u;
    const uint32_t sub_l = lane & 3u;
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(uint16_t);
    const uint32_t row_elems = (args.dtype != 0u) ? args.dtype : n;
    const uint32_t out_rank_stride = (args.pad != 0u) ? args.pad : row_elems;
    const bool flat_1d = (row_elems >= n);

    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const uint32_t n_grp = n >> 5;
    const uint64_t sc_off = static_cast<uint64_t>(n_grp) * kHierI8Group;
    const uint64_t wire_bytes = sc_off + static_cast<uint64_t>(n_grp) * 2ull;
    const bool aligned_io = (((args.in_va | args.out_va) & 15ull) == 0ull) &&
        ((n & 31u) == 0u) &&
        ((row_elems & 31u) == 0u) &&
        ((out_rank_stride & 31u) == 0u) &&
        ((ps->max_bytes & 15ull) == 0ull) &&
        n >= kHierI8Group;
    const bool fits_slot = (wire_bytes <= ps->max_bytes);

    if (host_mb || world != 8u || ps->pace != 0u || !aligned_io || !fits_slot || args.in_va == args.out_va) {
        uint32_t fb_p = 0u;
        if (p2p_exchange_barrier<uint16_t>(ps, DirectLoad<uint16_t>{in_p}, n, n_blocks, fb_p)) {
            for (uint32_t i = gid; i < n; i += gstride) {
                const uint32_t t = flat_1d ? 0u : (i / row_elems);
                const uint32_t c = flat_1d ? i : (i - t * row_elems);
                out_p[(static_cast<uint64_t>(t) * world + rank) * out_rank_stride + c] = in_p[i];
            }
            return;
        }
        G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                                (static_cast<uint64_t>(fb_p) * world) * max_elems;
        for (uint32_t i = gid; i < n; i += gstride) {
            const uint32_t t = flat_1d ? 0u : (i / row_elems);
            const uint32_t c = flat_1d ? i : (i - t * row_elems);
            const uint64_t row_base = static_cast<uint64_t>(t) * world * out_rank_stride + c;
            for (uint32_t j = 0u; j < world; ++j) {
                const uint16_t val = (j == rank)
                    ? in_p[i]
                    : (host_mb
                        ? reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[j])[(static_cast<uint64_t>(fb_p) * world + j) * max_elems + i]
                        : mine[static_cast<uint64_t>(j) * max_elems + i]);
                out_p[row_base + static_cast<uint64_t>(j) * out_rank_stride] = val;
            }
        }
        return;
    }

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    if (tid == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t p = seq & 1u;
    const uint32_t n_vec = n_grp * 4u;
    const uint32_t row_v4 = row_elems >> 3;
    const uint32_t stride_v4 = out_rank_stride >> 3;
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

    if (s_abort != 0u) {
        if (bid == 0u && tid == 0u) {
            __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, 8u, seq);
        }
        for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
            const uint32_t t_row = flat_1d ? 0u : (vi / row_v4);
            const uint32_t c4 = flat_1d ? vi : (vi - t_row * row_v4);
            out4[(static_cast<uint64_t>(t_row) * 8ull + rank) * stride_v4 + c4] = in4[vi];
        }
        return;
    }

    const uint32_t v_align = 32u; // multiple of 4 so subgroup-4 shfl_xor stays uniform
    const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
    const uint32_t vA = (bid * vpb < n_vec) ? (bid * vpb) : n_vec;
    const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;
    const uint64_t max_bytes = ps->max_bytes;
    const uint64_t p_base_b = (static_cast<uint64_t>(p) * 8ull) * max_bytes;
    const uint64_t self_slot_b = p_base_b + static_cast<uint64_t>(rank) * max_bytes;
    const uint32_t opp_rank = rank ^ 4u;

    const bool pow2_row = (row_v4 & (row_v4 - 1u)) == 0u;
    const uint32_t row_shift = pow2_row ? static_cast<uint32_t>(__builtin_ctz(row_v4)) : 0u;
    const uint32_t row_mask = row_v4 - 1u;
    const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
    const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));

    // Phase 1: Encode int8_g32 f16s, stage locally + 1:1 cross-island posted push to (rank ^ 4),
    //          and emit decoded values locally for exact rank_diff_bytes == 0 determinism.
    if (vA < vB) {
        G_PTR(uint8_t) d_self = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[rank]) + self_slot_b;
        G_PTR(uint8_t) d_opp = reinterpret_cast<G_PTR(uint8_t)>(ps->peer_stage_va[opp_rank]) + self_slot_b;
        uint32_t vi = vA + tid;
        if (vi < vB) {
            uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
            uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
            for (; vi < vB; vi += kP2pThreads) {
                const uint32_t g = vi >> 2;
                const uint4 x0 = in4[vi];
                float a[8];
                hix2_unpack_h2_word(x0.x, a[0], a[1]);
                hix2_unpack_h2_word(x0.y, a[2], a[3]);
                hix2_unpack_h2_word(x0.z, a[4], a[5]);
                hix2_unpack_h2_word(x0.w, a[6], a[7]);
                uint32_t qlo = 0u, qhi = 0u;
                float sc_f = 0.0f;
                uint16_t sc_h = 0u;
                hier_i8_encode_subgrp4_ex(a, true, qlo, qhi, sc_f, sc_h);
                const uint64_t q64 = static_cast<uint64_t>(qlo) | (static_cast<uint64_t>(qhi) << 32);
                __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(d_self) + vi);
                __builtin_nontemporal_store(q64, reinterpret_cast<G_PTR(uint64_t)>(d_opp) + vi);
                if (sub_l == 0u) {
                    __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(d_self + sc_off) + g);
                    __builtin_nontemporal_store(sc_h, reinterpret_cast<G_PTR(uint16_t)>(d_opp + sc_off) + g);
                }
                float dec[8];
                if (sc_f < 0.0f) {
                    dec[0] = hier_decode_nf_i8(static_cast<int8_t>(qlo & 0xFFu));
                    dec[1] = hier_decode_nf_i8(static_cast<int8_t>((qlo >> 8) & 0xFFu));
                    dec[2] = hier_decode_nf_i8(static_cast<int8_t>((qlo >> 16) & 0xFFu));
                    dec[3] = hier_decode_nf_i8(static_cast<int8_t>((qlo >> 24) & 0xFFu));
                    dec[4] = hier_decode_nf_i8(static_cast<int8_t>(qhi & 0xFFu));
                    dec[5] = hier_decode_nf_i8(static_cast<int8_t>((qhi >> 8) & 0xFFu));
                    dec[6] = hier_decode_nf_i8(static_cast<int8_t>((qhi >> 16) & 0xFFu));
                    dec[7] = hier_decode_nf_i8(static_cast<int8_t>((qhi >> 24) & 0xFFu));
                } else {
                    dec[0] = static_cast<float>(static_cast<int8_t>(qlo & 0xFFu)) * sc_f;
                    dec[1] = static_cast<float>(static_cast<int8_t>((qlo >> 8) & 0xFFu)) * sc_f;
                    dec[2] = static_cast<float>(static_cast<int8_t>((qlo >> 16) & 0xFFu)) * sc_f;
                    dec[3] = static_cast<float>(static_cast<int8_t>((qlo >> 24) & 0xFFu)) * sc_f;
                    dec[4] = static_cast<float>(static_cast<int8_t>(qhi & 0xFFu)) * sc_f;
                    dec[5] = static_cast<float>(static_cast<int8_t>((qhi >> 8) & 0xFFu)) * sc_f;
                    dec[6] = static_cast<float>(static_cast<int8_t>((qhi >> 16) & 0xFFu)) * sc_f;
                    dec[7] = static_cast<float>(static_cast<int8_t>((qhi >> 24) & 0xFFu)) * sc_f;
                }
                const uint64_t out_idx = flat_1d
                    ? (static_cast<uint64_t>(rank) * stride_v4 + vi)
                    : ((static_cast<uint64_t>(t_row) * 8ull + rank) * stride_v4 + c4);
                out4[out_idx] = make_uint4(
                    hix2_pack_h2_bits(dec[0], dec[1]),
                    hix2_pack_h2_bits(dec[2], dec[3]),
                    hix2_pack_h2_bits(dec[4], dec[5]),
                    hix2_pack_h2_bits(dec[6], dec[7]));
                if (!flat_1d) {
                    t_row += dt;
                    c4 += dc;
                    if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                }
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq, p, n_blocks, false)) {
        return;
    }

    // Phase 2: Decode partner (rank ^ 4) from local HBM, then pull & decode [stage_self, stage_peer]
    //          from the 3 intra-switch PLX peers (zero CPU-root traffic).
    if (vA < vB) {
        const uint32_t local_base = rank & ~3u;
        const uint32_t local_rank = rank & 3u;
        const uint32_t lp0 = local_base + ((local_rank + 1u) & 3u);
        const uint32_t lp1 = local_base + ((local_rank + 2u) & 3u);
        const uint32_t lp2 = local_base + ((local_rank + 3u) & 3u);
        G_CPTR(uint8_t) s_self_base = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[rank]) + p_base_b;
        G_CPTR(uint8_t) s_lp0_base = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[lp0]) + p_base_b;
        G_CPTR(uint8_t) s_lp1_base = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[lp1]) + p_base_b;
        G_CPTR(uint8_t) s_lp2_base = reinterpret_cast<G_CPTR(uint8_t)>(ps->peer_stage_va[lp2]) + p_base_b;

        auto decode_store = [&](G_CPTR(uint8_t) base_p, uint32_t slot_r, uint32_t g, uint64_t row_base, uint32_t dst_col) __attribute__((always_inline)) {
            G_CPTR(uint8_t) src_b = base_p + static_cast<uint64_t>(slot_r) * max_bytes;
            float dec[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
            hier_i8_decode_subgrp4_ex(reinterpret_cast<G_CPTR(uint2)>(src_b), src_b + sc_off, true, g, sub_l, dec);
            out4[row_base + static_cast<uint64_t>(dst_col) * stride_v4] = make_uint4(
                hix2_pack_h2_bits(dec[0], dec[1]),
                hix2_pack_h2_bits(dec[2], dec[3]),
                hix2_pack_h2_bits(dec[4], dec[5]),
                hix2_pack_h2_bits(dec[6], dec[7]));
        };

        uint32_t vi = vA + tid;
        if (vi < vB) {
            uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
            uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
            for (; vi < vB; vi += kP2pThreads) {
                const uint32_t g = vi >> 2;
                const uint64_t row_base = flat_1d ? vi : (static_cast<uint64_t>(t_row) * 8ull * stride_v4 + c4);
                decode_store(s_self_base, opp_rank, g, row_base, opp_rank);
                decode_store(s_lp0_base, lp0, g, row_base, lp0);
                decode_store(s_lp0_base, lp0 ^ 4u, g, row_base, lp0 ^ 4u);
                decode_store(s_lp1_base, lp1, g, row_base, lp1);
                decode_store(s_lp1_base, lp1 ^ 4u, g, row_base, lp1 ^ 4u);
                decode_store(s_lp2_base, lp2, g, row_base, lp2);
                decode_store(s_lp2_base, lp2 ^ 4u, g, row_base, lp2 ^ 4u);
                if (!flat_1d) {
                    t_row += dt;
                    c4 += dc;
                    if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                }
            }
        }
    }
}

// 2-Level 4+4 PLX Hierarchical AllGather (FP16, world == 8, island group_size == 4).
// Phase 1: Each rank loads in_va once, writes its own output column, stages stage_self locally
//          at slot (p, rank), and pushes ONE copy across the CPU root to its opposite-island
//          partner (rank ^ 4) at slot (p, rank) (4x less cross-root PCIe traffic vs flat W=8).
// Barrier: Single global barrier (seq = seq_base + 1, p = seq & 1) eliminates parity races across
//          consecutive calls while reusing the full max_bytes staging slot (no half-slot split).
// Phase 2: Reads stage_peer locally for (rank ^ 4), then reads [stage_self, stage_peer] from the
//          3 intra-switch PLX peers (local_base + 0..3) and writes all 8 columns via uint4 stores.
extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_hier_4x2_allgather_rows_f16(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(uint16_t);
    const uint32_t row_elems = (args.dtype != 0u) ? args.dtype : n;
    const uint32_t out_rank_stride = (args.pad != 0u) ? args.pad : row_elems;
    const bool flat_1d = (row_elems >= n);
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(uint16_t));

    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const bool aligned_io = (((args.in_va | args.out_va) & 15ull) == 0ull) &&
        ((n & (kVec - 1u)) == 0u) &&
        ((row_elems & (kVec - 1u)) == 0u) &&
        ((out_rank_stride & (kVec - 1u)) == 0u) &&
        ((ps->max_bytes & 15ull) == 0ull) &&
        n >= kVec;
    const bool fits_slot = (static_cast<uint64_t>(n) * sizeof(uint16_t)) <= ps->max_bytes;

    if (host_mb || world != 8u || ps->pace != 0u || !aligned_io || !fits_slot || args.in_va == args.out_va) {
        uint32_t fb_p = 0u;
        if (p2p_exchange_barrier<uint16_t>(ps, DirectLoad<uint16_t>{in_p}, n, n_blocks, fb_p)) {
            for (uint32_t i = gid; i < n; i += gstride) {
                const uint32_t t = flat_1d ? 0u : (i / row_elems);
                const uint32_t c = flat_1d ? i : (i - t * row_elems);
                out_p[(static_cast<uint64_t>(t) * world + rank) * out_rank_stride + c] = in_p[i];
            }
            return;
        }
        G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                                (static_cast<uint64_t>(fb_p) * world) * max_elems;
        for (uint32_t i = gid; i < n; i += gstride) {
            const uint32_t t = flat_1d ? 0u : (i / row_elems);
            const uint32_t c = flat_1d ? i : (i - t * row_elems);
            const uint64_t row_base = static_cast<uint64_t>(t) * world * out_rank_stride + c;
            for (uint32_t j = 0u; j < world; ++j) {
                const uint16_t val = (j == rank)
                    ? in_p[i]
                    : (host_mb
                        ? reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[j])[(static_cast<uint64_t>(fb_p) * world + j) * max_elems + i]
                        : mine[static_cast<uint64_t>(j) * max_elems + i]);
                out_p[row_base + static_cast<uint64_t>(j) * out_rank_stride] = val;
            }
        }
        return;
    }

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    if (tid == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t p = seq & 1u;
    const uint32_t n_vec = n / kVec;
    const uint32_t row_v4 = row_elems / kVec;
    const uint32_t stride_v4 = out_rank_stride / kVec;
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

    if (s_abort != 0u) {
        if (bid == 0u && tid == 0u) {
            __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, 8u, seq);
        }
        for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
            const uint32_t t_row = flat_1d ? 0u : (vi / row_v4);
            const uint32_t c4 = flat_1d ? vi : (vi - t_row * row_v4);
            out4[(static_cast<uint64_t>(t_row) * 8ull + rank) * stride_v4 + c4] = in4[vi];
        }
        return;
    }

    const uint32_t v_align = 32u;
    const uint32_t vpb = (((n_vec + n_blocks - 1u) / n_blocks) + (v_align - 1u)) & ~(v_align - 1u);
    const uint32_t vA = (bid * vpb < n_vec) ? (bid * vpb) : n_vec;
    const uint32_t vB = (vA + vpb < n_vec) ? (vA + vpb) : n_vec;
    const uint64_t max_u4 = max_elems / kVec;
    const uint64_t p_base_u4 = (static_cast<uint64_t>(p) * 8ull) * max_u4;
    const uint64_t self_slot_u4 = p_base_u4 + static_cast<uint64_t>(rank) * max_u4;
    const uint32_t opp_rank = rank ^ 4u;

    const bool pow2_row = (row_v4 & (row_v4 - 1u)) == 0u;
    const uint32_t row_shift = pow2_row ? static_cast<uint32_t>(__builtin_ctz(row_v4)) : 0u;
    const uint32_t row_mask = row_v4 - 1u;
    const uint32_t dt = flat_1d ? 0u : (pow2_row ? (kP2pThreads >> row_shift) : (kP2pThreads / row_v4));
    const uint32_t dc = flat_1d ? kP2pThreads : (pow2_row ? (kP2pThreads & row_mask) : (kP2pThreads - dt * row_v4));

    // Phase 1: Stage self locally + single 1:1 cross-island posted push to (rank ^ 4) + local out4 store.
    if (vA < vB) {
        G_PTR(v4u32) d_self = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[rank]) + self_slot_u4;
        G_PTR(v4u32) d_opp = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[opp_rank]) + self_slot_u4;
        uint32_t vi = vA + tid;
        if (vi < vB) {
            uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
            uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
            for (; vi < vB; vi += kP2pThreads) {
                const uint4 x0 = in4[vi];
                const v4u32 v0{x0.x, x0.y, x0.z, x0.w};
                __builtin_nontemporal_store(v0, d_self + vi);
                __builtin_nontemporal_store(v0, d_opp + vi);
                const uint64_t out_idx = flat_1d
                    ? (static_cast<uint64_t>(rank) * stride_v4 + vi)
                    : ((static_cast<uint64_t>(t_row) * 8ull + rank) * stride_v4 + c4);
                out4[out_idx] = x0;
                if (!flat_1d) {
                    t_row += dt;
                    c4 += dc;
                    if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                }
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq, p, n_blocks, false)) {
        return;
    }

    // Phase 2: Copy partner (rank ^ 4) from local HBM, then pull [stage_self, stage_peer]
    //          from each of the 3 local-island PLX peers (zero CPU-root traffic).
    if (vA < vB) {
        const uint32_t local_base = rank & ~3u;
        const uint32_t local_rank = rank & 3u;
        const uint32_t lp0 = local_base + ((local_rank + 1u) & 3u);
        const uint32_t lp1 = local_base + ((local_rank + 2u) & 3u);
        const uint32_t lp2 = local_base + ((local_rank + 3u) & 3u);

        G_CPTR(uint4) s_opp_local = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) +
                                    p_base_u4 + static_cast<uint64_t>(opp_rank) * max_u4;
        G_CPTR(uint4) s_lp0_base = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[lp0]) + p_base_u4;
        G_CPTR(uint4) s_lp1_base = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[lp1]) + p_base_u4;
        G_CPTR(uint4) s_lp2_base = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[lp2]) + p_base_u4;

        uint32_t vi = vA + tid;
        if (vi < vB) {
            uint32_t t_row = flat_1d ? 0u : (pow2_row ? (vi >> row_shift) : (vi / row_v4));
            uint32_t c4 = flat_1d ? vi : (pow2_row ? (vi & row_mask) : (vi - t_row * row_v4));
            for (; vi < vB; vi += kP2pThreads) {
                const uint64_t row_base = flat_1d ? vi : (static_cast<uint64_t>(t_row) * 8ull * stride_v4 + c4);
                out4[row_base + static_cast<uint64_t>(opp_rank) * stride_v4] = s_opp_local[vi];

                const uint4 a0 = s_lp0_base[static_cast<uint64_t>(lp0) * max_u4 + vi];
                const uint4 b0 = s_lp0_base[static_cast<uint64_t>(lp0 ^ 4u) * max_u4 + vi];
                out4[row_base + static_cast<uint64_t>(lp0) * stride_v4] = a0;
                out4[row_base + static_cast<uint64_t>(lp0 ^ 4u) * stride_v4] = b0;

                const uint4 a1 = s_lp1_base[static_cast<uint64_t>(lp1) * max_u4 + vi];
                const uint4 b1 = s_lp1_base[static_cast<uint64_t>(lp1 ^ 4u) * max_u4 + vi];
                out4[row_base + static_cast<uint64_t>(lp1) * stride_v4] = a1;
                out4[row_base + static_cast<uint64_t>(lp1 ^ 4u) * stride_v4] = b1;

                const uint4 a2 = s_lp2_base[static_cast<uint64_t>(lp2) * max_u4 + vi];
                const uint4 b2 = s_lp2_base[static_cast<uint64_t>(lp2 ^ 4u) * max_u4 + vi];
                out4[row_base + static_cast<uint64_t>(lp2) * stride_v4] = a2;
                out4[row_base + static_cast<uint64_t>(lp2 ^ 4u) * stride_v4] = b2;

                if (!flat_1d) {
                    t_row += dt;
                    c4 += dc;
                    if (c4 >= row_v4) { c4 -= row_v4; ++t_row; }
                }
            }
        }
    }
}

// Intra-island split host_pinned -> VRAM copy + PLX P2P gather (Wave 3J Track G).
// Assumes all ranks hold identical source bytes at args.in_va (e.g. Engram raw E4M3/UE8M0).
// Splits [0, n_elems/4) uint4 vectors across G ranks inside each PLX island (G=4 -> 4x less
// host_pinned->PLX upstream traffic; zero cross-switch CPU-root bulk traffic).
// Uses one global barrier (4B flag/rank) so consecutive collectives across islands can never
// suffer parity-slot reuse races.
extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_island_host_gather_u32(Hix2P2pAllReduceArgs args) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint32_t) src1 = reinterpret_cast<G_CPTR(uint32_t)>(args.in_va);
    G_PTR(uint32_t) dst1 = reinterpret_cast<G_PTR(uint32_t)>(args.out_va);
    const uint32_t count = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t bid = static_cast<uint32_t>(blockIdx.x);
    const uint32_t gid = bid * kP2pThreads + tid;
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t G = args.dtype;
    const uint32_t n_vec = count >> 2;
    const bool host_mb = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const bool valid_g = (G >= 2u) && (G <= world) && ((G & (G - 1u)) == 0u) && ((world % G) == 0u);
    const bool aligned_io = (((args.in_va | args.out_va) & 15ull) == 0ull) && ((ps->max_bytes & 15ull) == 0ull);
    const uint32_t chunk_u4 = valid_g ? ((n_vec + G - 1u) / G) : 0u;
    const bool fits_slot = (static_cast<uint64_t>(chunk_u4) * 16ull) <= ps->max_bytes;

    auto copy_local_all = [&]() __attribute__((always_inline)) {
        if (aligned_io) {
            G_CPTR(uint4) s4 = reinterpret_cast<G_CPTR(uint4)>(args.in_va);
            G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(args.out_va);
            for (uint32_t i = gid; i < n_vec; i += gstride) {
                d4[i] = s4[i];
            }
            for (uint32_t i = (n_vec << 2) + gid; i < count; i += gstride) {
                dst1[i] = src1[i];
            }
        } else {
            for (uint32_t i = gid; i < count; i += gstride) {
                dst1[i] = src1[i];
            }
        }
    };

    if (host_mb || ps->pace != 0u || !valid_g || !aligned_io || !fits_slot || n_vec == 0u || args.in_va == args.out_va) {
        copy_local_all();
        return;
    }

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    if (tid == 0u) {
        s_seq = __hip_atomic_load(seq_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_abort = (__hip_atomic_load(timeout_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t p = seq & 1u;
    if (s_abort != 0u) {
        if (bid == 0u && tid == 0u) {
            __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq);
        }
        copy_local_all();
        return;
    }

    const uint32_t local_base = (rank / G) * G;
    const uint32_t local_rank = rank - local_base;
    const uint32_t my_start = (local_rank * chunk_u4 < n_vec) ? (local_rank * chunk_u4) : n_vec;
    const uint32_t my_end = (my_start + chunk_u4 < n_vec) ? (my_start + chunk_u4) : n_vec;
    const uint32_t my_len = my_end - my_start;
    const uint64_t max_u4 = ps->max_bytes >> 4;
    const uint64_t p_base_u4 = (static_cast<uint64_t>(p) * world) * max_u4;
    const uint64_t self_slot_u4 = p_base_u4 + static_cast<uint64_t>(rank) * max_u4;

    G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(args.in_va);
    G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(args.out_va);

    // Phase 1: Pull ONLY 1/G slice from host_pinned, write local dst4, push to G-1 intra-island peers.
    if (G == 4u) {
        static constexpr uint32_t kOff[3] = {1u, 3u, 2u};
        const uint32_t p0 = local_base + ((local_rank + kOff[0]) & 3u);
        G_PTR(v4u32) d0 = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[p0]) + self_slot_u4;
        for (uint32_t i = gid; i < my_len; i += gstride) {
            const uint4 x0 = src4[my_start + i];
            dst4[my_start + i] = x0;
            __builtin_nontemporal_store(v4u32{x0.x, x0.y, x0.z, x0.w}, d0 + i);
        }
        // Read subsequent peers from local HBM dst4 so host_pinned PCIe is read once.
        #pragma unroll
        for (uint32_t s = 1u; s < 3u; ++s) {
            const uint32_t pj = local_base + ((local_rank + kOff[s]) & 3u);
            G_PTR(v4u32) dj = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[pj]) + self_slot_u4;
            for (uint32_t i = gid; i < my_len; i += gstride) {
                const uint4 x0 = dst4[my_start + i];
                __builtin_nontemporal_store(v4u32{x0.x, x0.y, x0.z, x0.w}, dj + i);
            }
        }
    } else {
        for (uint32_t i = gid; i < my_len; i += gstride) {
            const uint4 x0 = src4[my_start + i];
            dst4[my_start + i] = x0;
            const v4u32 v0{x0.x, x0.y, x0.z, x0.w};
            for (uint32_t k = 1u; k < G; ++k) {
                const uint32_t peer = local_base + ((local_rank + k) & (G - 1u));
                G_PTR(v4u32) dk = reinterpret_cast<G_PTR(v4u32)>(ps->peer_stage_va[peer]) + self_slot_u4;
                __builtin_nontemporal_store(v0, dk + i);
            }
        }
    }
    for (uint32_t t = (n_vec << 2) + gid; t < count; t += gstride) {
        dst1[t] = src1[t];
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq, p, n_blocks, false)) {
        copy_local_all();
        return;
    }

    // Phase 2: Pure local HBM-to-HBM gather from own staging slots populated by intra-island peers.
    G_CPTR(uint4) mine_p = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[rank]) + p_base_u4;
    for (uint32_t k = 1u; k < G; ++k) {
        const uint32_t peer_loc = (local_rank + k) & (G - 1u);
        const uint32_t peer = local_base + peer_loc;
        const uint32_t p_start = (peer_loc * chunk_u4 < n_vec) ? (peer_loc * chunk_u4) : n_vec;
        const uint32_t p_end = (p_start + chunk_u4 < n_vec) ? (p_start + chunk_u4) : n_vec;
        const uint32_t p_len = p_end - p_start;
        G_CPTR(uint4) s_peer = mine_p + static_cast<uint64_t>(peer) * max_u4;
        for (uint32_t i = gid; i < p_len; i += gstride) {
            dst4[p_start + i] = s_peer[i];
        }
    }
}

#include "p2p_allreduce_emit.hip"

// Six-row FITQ2 verifier only. Same barrier, peer order and intermediate
// FP16 rounding as the flat vector reduction followed by standalone mHC.
extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_tp4_oneshot_mhc_f16(Hix2P2pAllReduceMhcArgs a) {
    using Elem = KirElemTraits<0>;
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(a.p2p_state_va);
    G_CPTR(uint16_t) input = reinterpret_cast<G_CPTR(uint16_t)>(a.in_va);
    uint32_t parity = 0u;
    const bool local = p2p_exchange_barrier<uint16_t>(
        ps, DirectLoad<uint16_t>{input}, a.n_elems, a.n_blocks, parity);
    const uint32_t rank = ps->rank;
    const bool host = (ps->pad & HIX2_P2P_FLAG_HOST_MAILBOX) != 0u;
    const uint64_t pitch = ps->max_bytes / sizeof(uint4);
    G_CPTR(uint4) src[4];
    #pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        // Mailboxes are read from the sender. P2P writes land on the receiver.
        G_CPTR(uint4) stage = reinterpret_cast<G_CPTR(uint4)>(ps->peer_stage_va[host ? j : rank]);
        src[j] = j == rank ? reinterpret_cast<G_CPTR(uint4)>(input)
                            : stage + (4u * parity + j) * pitch;
    }
    const HierFastDiv fd = make_hier_fast_div(5120u);
    for (uint32_t i = blockIdx.x * kP2pThreads + threadIdx.x;
         i < a.n_elems / Elem::kVec; i += a.n_blocks * kP2pThreads) {
        float v[Elem::kVec] = {};
        if (local) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = Elem::to_f32(input[8*i+k]);
        } else {
            uint4 x[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = src[j][i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t* lanes = reinterpret_cast<const uint16_t*>(&x[j]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] += Elem::to_f32(lanes[k]);
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = Elem::to_f32(Elem::from_f32(v[k]));
        }
        hier_mhc_combine_vec8<true>(a.res_va, a.gates_va, fd, a.res_is_f32, i * 8u,
                              v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    }
}
