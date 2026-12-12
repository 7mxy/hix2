#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_p2p_common.h"

static constexpr uint32_t kP2pThreads = 256u;

__device__ __forceinline__ bool p2p_barrier_sync(
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    uint32_t p,
    uint32_t n_blocks,
    bool wait_own_flag) {
    __shared__ uint32_t s_abort;
    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;

    G_PTR(uint32_t) arrive_p = reinterpret_cast<G_PTR(uint32_t)>(ps->arrive_va);
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);

    if (t == 0u) {
        s_abort = 0u;
        (void)__atomic_fetch_add(&arrive_p[p], 1u, __ATOMIC_ACQ_REL);

        const uint64_t wait_ticks = ps->wait_ticks;
        const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;

        if (b == 0u) {
            uint32_t bar_iter = 0u;
            uint64_t t0 = 0ull;
            while (__atomic_load_n(&arrive_p[p], __ATOMIC_ACQUIRE) < n_blocks) {
                __builtin_amdgcn_s_sleep(1);
                if ((++bar_iter & 255u) != 0u) continue;
                const uint64_t now = gpu_wall_clock64();
                if (t0 == 0ull) t0 = now;
                const uint64_t dt = now - t0;
                if (dt > wait_ticks) {
                    hix2_p2p_abort_ms(timeout_p, report_p, 1u, rank, seq, dt / ticks_per_ms, 0u);
                    s_abort = 1u;
                    break;
                }
            }
            if (s_abort == 0u) {
                __atomic_store_n(&arrive_p[p], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&arrive_p[1u - p], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
                hix2_p2p_announce(ps, rank, world, seq);
            }
        }

        if (s_abort == 0u) {
            if (hix2_p2p_wait_peers(ps, rank, world, seq, b == 0u, timeout_p, report_p)) {
                s_abort = 1u;
            }
        }
        // In 2-phase RS+AG, CTAs b != 0 must not enter phase 2 (which uses arrive_p[1-p])
        // until b == 0 has zeroed arrive_p[1-p] and written peer_flags_va[rank][rank] = seq.
        if (wait_own_flag && b != 0u && s_abort == 0u) {
            G_CPTR(uint32_t) myflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);
            while (hix2_p2p_before(hix2_g_atomic_load_sys_u32(&myflags[rank]), seq)) {
                __builtin_amdgcn_s_sleep(1);
                if (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) {
                    s_abort = 1u;
                    break;
                }
            }
        }
    }
    __syncthreads();
    return s_abort != 0u;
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

    if (t == 0u) {
        s_seq = __atomic_load_n(seq_p, __ATOMIC_ACQUIRE) + 1u;
        s_abort = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t p = seq & 1u;
    out_parity = p;

    if (s_abort != 0u) {
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
            hix2_p2p_announce(ps, rank, world, seq);
        }
        return true;
    }

    const uint32_t gid = b * nt + t;
    const uint32_t gstride = n_blocks * nt;

    // 1. Staggered push of local payload into each peer's uncached staging slot for `rank`
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint64_t slot_off_elems = (static_cast<uint64_t>(p) * world + rank) * max_elems;
    if (pace == 0u && kVec > 1u && world > 1u) {
        const uint32_t n_vec = n_elems / kVec;
        for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
            uint4 pack;
            if constexpr (LoadFn::kCanVec4) {
                if (load.canVec4()) {
                    pack = load.loadVec4(vi);
                } else {
                    T* pe = reinterpret_cast<T*>(&pack);
                    const uint32_t base = vi * kVec;
                    #pragma unroll
                    for (uint32_t q = 0u; q < kVec; ++q) {
                        pe[q] = load(base + q);
                    }
                }
            } else {
                T* pe = reinterpret_cast<T*>(&pack);
                const uint32_t base = vi * kVec;
                #pragma unroll
                for (uint32_t q = 0u; q < kVec; ++q) {
                    pe[q] = load(base + q);
                }
            }
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(
                    reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems);
                d4[vi] = pack;
            }
        }
        for (uint32_t i = n_vec * kVec + gid; i < n_elems; i += gstride) {
            const T val = load(i);
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + slot_off_elems;
                dst[i] = val;
            }
        }
    } else {
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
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
    G_CPTR(T) mine_base,
    uint32_t rank,
    uint64_t max_elems,
    uint32_t n_vec,
    uint32_t gid,
    uint32_t gstride) {
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

    for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
        uint4 x[W];
        #pragma unroll
        for (int j = 0; j < W; ++j) {
            G_CPTR(uint4) src4 = (static_cast<uint32_t>(j) == rank)
                                     ? in4
                                     : reinterpret_cast<G_CPTR(uint4)>(mine_base + static_cast<uint64_t>(j) * max_elems);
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
            hix2_p2p_announce(ps, rank, world, seq1);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    const uint32_t n_vec_ceil = (n + kVec - 1u) / kVec;
    const uint32_t chunk_vecs = (n_vec_ceil + world - 1u) / world;
    const uint32_t chunk_elems = chunk_vecs * kVec;
    const bool aligned_io = ((args.in_va | args.out_va) & 15ull) == 0ull;

    // Phase 1: Reduce-Scatter push — each rank pushes only peer j's slice (1/(world) of payload).
    const uint64_t p1_slot_off = (static_cast<uint64_t>(p1) * world + rank) * max_elems;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
        const uint32_t j_start = (j * chunk_elems < n) ? (j * chunk_elems) : n;
        const uint32_t j_end = ((j + 1u) * chunk_elems < n) ? ((j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p1_slot_off;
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
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);
        for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
            float acc[kVec];
            #pragma unroll
            for (uint32_t q = 0u; q < kVec; ++q) acc[q] = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                G_CPTR(uint4) src4 = (j == rank)
                    ? in4
                    : reinterpret_cast<G_CPTR(uint4)>(mine_p1 + static_cast<uint64_t>(j) * max_elems);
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
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                    reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off);
                dst4[vi] = res;
            }
        }
        my_done = my_vec * kVec;
    }
    for (uint32_t i = my_done + gid; i < my_len; i += gstride) {
        float sum = 0.0f;
        for (uint32_t j = 0u; j < world; ++j) {
            const T val = (j == rank)
                ? in_p[my_start + i]
                : mine_p1[static_cast<uint64_t>(j) * max_elems + i];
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
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
            G_PTR(T) dst = reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_slot_off;
            dst[i] = res_val;
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq2, p2, n_blocks, false)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 3: Local All-Gather — copy reduced remote slices from local phase-2 stage to out_p.
    G_CPTR(T) mine_p2 = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(p2) * world) * max_elems;
    for (uint32_t k = 1u; k < world; ++k) {
        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
        const uint32_t j_start = (j * chunk_elems < n) ? (j * chunk_elems) : n;
        const uint32_t j_end = ((j + 1u) * chunk_elems < n) ? ((j + 1u) * chunk_elems) : n;
        const uint32_t j_len = j_end - j_start;
        G_CPTR(T) src = mine_p2 + static_cast<uint64_t>(j) * max_elems;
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
    if (world > 2u && n >= 32768u && ps->pace == 0u) {
        p2p_allreduce_rs_ag_impl<T>(args);
        return;
    }

    G_CPTR(T) in_p = reinterpret_cast<G_CPTR(T)>(args.in_va);
    G_PTR(T) out_p = reinterpret_cast<G_PTR(T)>(args.out_va);
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t gid = static_cast<uint32_t>(blockIdx.x) * kP2pThreads + static_cast<uint32_t>(threadIdx.x);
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
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(T));
    uint32_t done = 0u;
    if ((((args.in_va | args.out_va) & 15ull) == 0ull) && n >= kVec) {
        const uint32_t n_vec = n / kVec;
        if (world == 2u) {
            p2p_sum_vec<T, 2>(in_p, out_p, mine, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 4u) {
            p2p_sum_vec<T, 4>(in_p, out_p, mine, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        } else if (world == 8u) {
            p2p_sum_vec<T, 8>(in_p, out_p, mine, rank, max_elems, n_vec, gid, gstride);
            done = n_vec * kVec;
        }
    }
    for (uint32_t i = done + gid; i < n; i += gstride) {
        float sum = 0.0f;
        for (uint32_t j = 0u; j < world; ++j) {
            const T val = (j == rank) ? in_p[i] : mine[static_cast<uint64_t>(j) * max_elems + i];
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

extern "C" __global__ __launch_bounds__(256)
void hix2_p2p_allreduce_f16(Hix2P2pAllReduceArgs args) {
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
    const uint32_t gid = static_cast<uint32_t>(blockIdx.x) * kP2pThreads + static_cast<uint32_t>(threadIdx.x);
    const uint32_t gstride = n_blocks * kP2pThreads;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_elems = ps->max_bytes / sizeof(uint16_t);
    const uint32_t row_elems = (args.dtype != 0u) ? args.dtype : n;
    const uint32_t out_rank_stride = (args.pad != 0u) ? args.pad : row_elems;
    const bool flat_1d = (row_elems >= n);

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

    G_CPTR(uint16_t) mine = reinterpret_cast<G_CPTR(uint16_t)>(ps->peer_stage_va[rank]) +
                             (static_cast<uint64_t>(p) * world) * max_elems;
    constexpr uint32_t kVec = static_cast<uint32_t>(16u / sizeof(uint16_t));
    uint32_t done = 0u;
    if ((((args.in_va | args.out_va) & 15ull) == 0ull) &&
        ((row_elems & (kVec - 1u)) == 0u) &&
        ((out_rank_stride & (kVec - 1u)) == 0u) &&
        n >= kVec) {
        const uint32_t n_vec = n / kVec;
        const uint32_t row_v4 = row_elems / kVec;
        const uint32_t stride_v4 = out_rank_stride / kVec;
        G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p);
        G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p);

        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint4) src4 = (j == rank)
                                     ? in4
                                     : reinterpret_cast<G_CPTR(uint4)>(mine + static_cast<uint64_t>(j) * max_elems);
            if (flat_1d) {
                G_PTR(uint4) dst4 = out4 + static_cast<uint64_t>(j) * stride_v4;
                for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                    dst4[vi] = src4[vi];
                }
            } else {
                for (uint32_t vi = gid; vi < n_vec; vi += gstride) {
                    const uint32_t t = vi / row_v4;
                    const uint32_t c4 = vi - t * row_v4;
                    const uint64_t dst_v4 = (static_cast<uint64_t>(t) * world + j) * stride_v4 + c4;
                    out4[dst_v4] = src4[vi];
                }
            }
        }
        done = n_vec * kVec;
    }

    for (uint32_t j = 0u; j < world; ++j) {
        G_CPTR(uint16_t) src = (j == rank) ? in_p : (mine + static_cast<uint64_t>(j) * max_elems);
        for (uint32_t i = done + gid; i < n; i += gstride) {
            const uint32_t t = flat_1d ? 0u : (i / row_elems);
            const uint32_t c = flat_1d ? i : (i - t * row_elems);
            const uint64_t dst_idx = (static_cast<uint64_t>(t) * world + j) * out_rank_stride + c;
            out_p[dst_idx] = src[i];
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
    const uint32_t gid = static_cast<uint32_t>(blockIdx.x) * kP2pThreads + static_cast<uint32_t>(threadIdx.x);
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

    G_CPTR(P2pValIdxPair) mine = reinterpret_cast<G_CPTR(P2pValIdxPair)>(ps->peer_stage_va[rank]) +
                                  (static_cast<uint64_t>(p) * world) * max_elems;
    for (uint32_t i = gid; i < n; i += gstride) {
        const P2pValIdxPair m0 = mine[i];
        P2pValIdxPair best = (rank == 0u) ? loader(i) : m0;
        for (uint32_t j = 1u; j < world; ++j) {
            const P2pValIdxPair mj = mine[static_cast<uint64_t>(j) * max_elems + i];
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
