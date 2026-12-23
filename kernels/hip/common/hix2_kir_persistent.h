#pragma once
// HIX2-KIR Persistent Megakernel & Hardware Prefetch Primitives (10K Phase 3 + 10C #2)
//
// Zero hardcoded architecture constants (all bounds & cache geometries come from
// `hix2_kir::kTargetArch` in hix2_arch_spec.h). Zero `flat_load_`/`flat_store_`.
// Header-only, 100% AQL graph compatible (no eager host synchronization).

#include "hix2_arch_spec.h"
#if defined(HIX2_KIR_HOST_TEST)
#include <stddef.h>
#include <stdint.h>
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#else
#include "hix2_common.h"
#include "hix2_mega_sync.h"
#include "hix2_rdna.h"
#endif

// ---------------------------------------------------------------------------
// 1. Hardware Prefetch Macros (`10C #2`)
// ---------------------------------------------------------------------------
// Emits non-blocking scalar/L2 cache-line prefetches into K$/GL2 (L1) or GL2/MALL
// (L2, `glc dlc` on RDNA1..3) without allocating a destination GPR or emitting
// `flat_*` / `ds_*`. (Never emit fire-and-forget `global_load_* %vdst` or
// `s_load_* %sdst` with an unconsumed output: LLVM reuses the dead register
// before VMEM/LGKM returns and the async writeback corrupts live state.)
//
// Callers MUST ensure `(ptr)` lies within a valid mapped global allocation
// (never prefetch past buffer end).

#if defined(__gfx1200__) || defined(__gfx1201__)
#define HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)                                                \
    do {                                                                                 \
        const uint64_t _hix2_pf_va_s = hix2_uniform_u64<false>(                          \
            reinterpret_cast<uint64_t>(ptr));                                            \
        __builtin_amdgcn_s_prefetch_data(                                                \
            reinterpret_cast<const void*>(_hix2_pf_va_s),                                \
            static_cast<unsigned int>(hix2_kir::kTargetArch.cache_line_bytes));          \
    } while (0)

#define HIX2_KIR_PREFETCH_L2_UNIFORM(ptr) HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)
#define HIX2_KIR_PREFETCH_L1(ptr)         HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)
#define HIX2_KIR_PREFETCH_L2(ptr)         HIX2_KIR_PREFETCH_L2_UNIFORM(ptr)

#elif defined(HIX2_RDNA3) || defined(__gfx1100__) || defined(__gfx1101__) || \
      defined(__gfx1150__) || defined(__gfx1151__)
#define HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)                                                \
    do {                                                                                 \
        const uint64_t _hix2_pf_va_s = hix2_uniform_u64<false>(                          \
            reinterpret_cast<uint64_t>(ptr));                                            \
        asm volatile("s_load_b32 null, %0, 0x0"                                          \
                     :: "s"(_hix2_pf_va_s));                                             \
    } while (0)

#define HIX2_KIR_PREFETCH_L2_UNIFORM(ptr)                                                \
    do {                                                                                 \
        const uint64_t _hix2_pf_va_s = hix2_uniform_u64<false>(                          \
            reinterpret_cast<uint64_t>(ptr));                                            \
        asm volatile("s_load_b32 null, %0, 0x0 glc dlc"                                  \
                     :: "s"(_hix2_pf_va_s));                                             \
    } while (0)

#define HIX2_KIR_PREFETCH_L1(ptr) HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)
#define HIX2_KIR_PREFETCH_L2(ptr) HIX2_KIR_PREFETCH_L2_UNIFORM(ptr)

#elif defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
#define HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)                                                \
    do {                                                                                 \
        const uint64_t _hix2_pf_va_s = hix2_uniform_u64<false>(                          \
            reinterpret_cast<uint64_t>(ptr));                                            \
        asm volatile("s_load_dword null, %0, 0x0"                                       \
                     :: "s"(_hix2_pf_va_s));                                             \
    } while (0)

#define HIX2_KIR_PREFETCH_L2_UNIFORM(ptr)                                                \
    do {                                                                                 \
        const uint64_t _hix2_pf_va_s = hix2_uniform_u64<false>(                          \
            reinterpret_cast<uint64_t>(ptr));                                            \
        asm volatile("s_load_dword null, %0, 0x0 glc dlc"                               \
                     :: "s"(_hix2_pf_va_s));                                             \
    } while (0)

#define HIX2_KIR_PREFETCH_L1(ptr) HIX2_KIR_PREFETCH_L1_UNIFORM(ptr)
#define HIX2_KIR_PREFETCH_L2(ptr) HIX2_KIR_PREFETCH_L2_UNIFORM(ptr)

#else
#define HIX2_KIR_PREFETCH_L1(ptr)         ((void)(ptr))
#define HIX2_KIR_PREFETCH_L2(ptr)         ((void)(ptr))
#define HIX2_KIR_PREFETCH_L1_UNIFORM(ptr) ((void)(ptr))
#define HIX2_KIR_PREFETCH_L2_UNIFORM(ptr) ((void)(ptr))
#endif

// Opt-in direct VMEM -> LDS 32-bit prefetch (`vmem-to-lds-load-insts`, RDNA1/RDNA2 only).
// Strictly capped at 4 bytes (`b32`) — never emit CDNA `b128` `raw_buffer_load_lds`.
// Zero-LDS kernels MUST NOT invoke this macro.
#if defined(HIX2_RDNA1) || defined(HIX2_RDNA2)
#define HIX2_KIR_PREFETCH_LDS_B32(src_gptr, lds_dst_ptr)                                 \
    do {                                                                                 \
        __attribute__((address_space(3))) void* _hix2_lds_p =                            \
            reinterpret_cast<__attribute__((address_space(3))) void*>(                   \
                reinterpret_cast<uintptr_t>(lds_dst_ptr) & 0xFFFFu);                     \
        __builtin_amdgcn_global_load_lds(                                                \
            const_cast<void*>(reinterpret_cast<const void*>(src_gptr)),                  \
            _hix2_lds_p,                                                                 \
            4,                                                                           \
            0,                                                                           \
            0);                                                                          \
    } while (0)
#else
#define HIX2_KIR_PREFETCH_LDS_B32(src_gptr, lds_dst_ptr)                                 \
    do {                                                                                 \
        (void)(src_gptr);                                                                \
        (void)(lds_dst_ptr);                                                             \
    } while (0)
#endif

namespace hix2_kir {

static constexpr uint32_t kPrefetchLineBytes = static_cast<uint32_t>(kTargetArch.cache_line_bytes);
static_assert(kPrefetchLineBytes > 0u && (kPrefetchLineBytes & (kPrefetchLineBytes - 1u)) == 0u,
              "cache_line_bytes must be a positive power of 2");

template <bool UseSlc = false>
__device__ __forceinline__ void prefetch_line(const void* ptr) {
    if constexpr (UseSlc) {
        HIX2_KIR_PREFETCH_L2(ptr);
    } else {
        HIX2_KIR_PREFETCH_L1(ptr);
    }
}

__device__ __forceinline__ void prefetch_line_rt(const void* ptr, bool use_slc) {
    if (use_slc) {
        HIX2_KIR_PREFETCH_L2(ptr);
    } else {
        HIX2_KIR_PREFETCH_L1(ptr);
    }
}

template <bool UseSlc = false>
__device__ __forceinline__ void prefetch_line_uniform(const void* ptr) {
    if constexpr (UseSlc) {
        HIX2_KIR_PREFETCH_L2_UNIFORM(ptr);
    } else {
        HIX2_KIR_PREFETCH_L1_UNIFORM(ptr);
    }
}

template <bool UseSlc = false, uint32_t NumLines = 1u>
__device__ __forceinline__ void prefetch_lines(const void* base_ptr) {
    static_assert(NumLines >= 1u && NumLines <= 8u, "prefetch_lines NumLines out of bounds");
    const char* p = reinterpret_cast<const char*>(base_ptr);
    #pragma unroll
    for (uint32_t i = 0u; i < NumLines; ++i) {
        prefetch_line<UseSlc>(p + static_cast<size_t>(i) * kPrefetchLineBytes);
    }
}

// ---------------------------------------------------------------------------
// 2. Typed LDS Page Pool (`KirPagePool`)
// ---------------------------------------------------------------------------
// Replaces raw `union MegaSmem` aliases with compile-time LDS budget,
// alignment, and page-count checks derived directly from `kTargetArch`.

template <size_t TotalLdsBytes, size_t PageBytes = 256u>
struct KirPagePool {
    static_assert(TotalLdsBytes > 0u, "KirPagePool requires positive LDS budget");
    static_assert(PageBytes >= 16u && (PageBytes & (PageBytes - 1u)) == 0u,
                  "PageBytes must be a power of two >= 16");
    static_assert((TotalLdsBytes % PageBytes) == 0u,
                  "TotalLdsBytes must be an exact multiple of PageBytes");
    static_assert(TotalLdsBytes <= static_cast<size_t>(kTargetArch.lds_per_cu_bytes),
                  "KirPagePool exceeds target CU LDS capacity");

    static constexpr size_t kTotalBytes   = TotalLdsBytes;
    static constexpr size_t kPageBytes    = PageBytes;
    static constexpr size_t kNumPages     = TotalLdsBytes / PageBytes;
    static constexpr size_t kStorageAlign = (PageBytes <= 256u) ? PageBytes : 256u;

    struct alignas(kStorageAlign) Storage {
        uint8_t bytes[TotalLdsBytes];
    };

    template <typename T>
    static constexpr bool supports_type() {
        return alignof(T) <= alignof(Storage) && alignof(T) <= kPageBytes;
    }

    template <typename T, size_t NumPages>
    struct PageHandle {
        static_assert(NumPages >= 1u && NumPages <= kNumPages, "PageHandle page count out of range");
        static_assert(sizeof(T) <= NumPages * kPageBytes, "Type exceeds allocated LDS pages");
        static_assert(supports_type<T>(), "Type alignment exceeds Storage/PageBytes alignment");

        void* raw;

        __device__ __forceinline__ T* ptr() const {
            return reinterpret_cast<T*>(raw);
        }

        __device__ __forceinline__ const T* cptr() const {
            return reinterpret_cast<const T*>(raw);
        }

        __device__ __forceinline__ T& ref() const {
            return *reinterpret_cast<T*>(raw);
        }
    };

    template <typename T, size_t StartPage, size_t NumPages = (sizeof(T) + kPageBytes - 1u) / kPageBytes>
    __device__ __forceinline__ static PageHandle<T, NumPages> window(Storage& storage) {
        static_assert(StartPage + NumPages <= kNumPages, "KirPagePool::window overflows TotalLdsBytes");
        return PageHandle<T, NumPages>{&storage.bytes[StartPage * kPageBytes]};
    }

    struct ScopedCursor {
        Storage& storage;
        size_t   next_page;

        __device__ __forceinline__ explicit ScopedCursor(Storage& s, size_t base_page = 0u)
            : storage(s), next_page((base_page <= kNumPages) ? base_page : kNumPages) {}

        template <typename T>
        __device__ __forceinline__ bool can_acquire() const {
            constexpr size_t need_pages = (sizeof(T) + kPageBytes - 1u) / kPageBytes;
            return next_page <= kNumPages && need_pages <= (kNumPages - next_page);
        }

        template <typename T>
        __device__ __forceinline__ T* acquire() {
            constexpr size_t need_pages = (sizeof(T) + kPageBytes - 1u) / kPageBytes;
            static_assert(need_pages >= 1u && need_pages <= kNumPages, "Acquired type exceeds pool");
            static_assert(supports_type<T>(), "Type alignment exceeds Storage/PageBytes alignment");
            const size_t cur = next_page;
            if (cur > kNumPages || need_pages > (kNumPages - cur)) {
                next_page = kNumPages;
                return nullptr;
            }
            next_page = cur + need_pages;
            return reinterpret_cast<T*>(&storage.bytes[cur * kPageBytes]);
        }

        __device__ __forceinline__ size_t checkpoint() const { return next_page; }
        __device__ __forceinline__ void restore(size_t mark) {
            next_page = (mark <= kNumPages) ? mark : kNumPages;
        }
        __device__ __forceinline__ size_t used_bytes() const { return next_page * kPageBytes; }
    };
};

#if !defined(HIX2_KIR_HOST_TEST)
// ---------------------------------------------------------------------------
// 3. In-Kernel Profiler (`Hix2KirProfiler`)
// ---------------------------------------------------------------------------
// Per-CTA timestamp accumulator built over `gpu_wall_clock64()` (`hix2_rdna.h`).

template <uint32_t Slots>
struct Hix2KirProfiler {
    static_assert(Slots > 0u, "Hix2KirProfiler requires at least 1 slot");

    G_PTR(uint64_t) out_cta_slots;
    uint32_t        cta_idx;
    bool            is_leader;

    __device__ __forceinline__ Hix2KirProfiler(uint64_t prof_va, uint32_t cta, uint32_t tid)
        : out_cta_slots(reinterpret_cast<G_PTR(uint64_t)>(hix2_uniform_u64<false>(prof_va))),
          cta_idx(hix2_uniform_u32<false>(cta)),
          is_leader(tid == 0u) {}

    __device__ __forceinline__ bool enabled() const {
        return out_cta_slots != nullptr;
    }

    __device__ __forceinline__ void record_delta(uint32_t slot, uint64_t dt_ticks) const {
        if (enabled() && is_leader && slot < Slots) {
            out_cta_slots[static_cast<size_t>(cta_idx) * Slots + slot] += dt_ticks;
        }
    }

    struct Scope {
        const Hix2KirProfiler& prof;
        uint32_t               slot;
        uint64_t               t0;

        __device__ __forceinline__ Scope(const Hix2KirProfiler& p, uint32_t s)
            : prof(p), slot(s), t0((p.enabled() && p.is_leader) ? gpu_wall_clock64() : 0ull) {}

        __device__ __forceinline__ void finish() {
            if (prof.enabled() && prof.is_leader) {
                const uint64_t t1 = gpu_wall_clock64();
                prof.record_delta(slot, t1 - t0);
                t0 = t1;
            }
        }
    };
};

// ---------------------------------------------------------------------------
// 4. Compact Static Descriptor Tape (`Hix2MegaTapeOp` / `MegaTapeCursor`)
// ---------------------------------------------------------------------------

struct alignas(16) Hix2MegaTapeOp {
    uint32_t opcode;
    uint32_t flags;
    uint32_t layer;
    uint32_t n_tiles_m;
    uint32_t n_tiles_n;
    uint32_t n_tiles_k;
    uint32_t arg0;
    uint32_t arg1;
    uint64_t desc_va;
    uint64_t in_va;
    uint64_t aux_va;
    uint64_t out_va;
};
static_assert(sizeof(Hix2MegaTapeOp) == 64u, "Hix2MegaTapeOp must stay 64 bytes");

enum Hix2MegaTapeFlags : uint32_t {
    kMegaFlagSlc         = 1u << 0,
    kMegaFlagGridSync    = 1u << 1,
    kMegaFlagP2pSync     = 1u << 2,
    kMegaFlagPrefetch    = 1u << 3,
    kMegaFlagTerminal    = 1u << 4,
};

template <typename OpT = Hix2MegaTapeOp>
struct MegaTapeCursor {
    static_assert(sizeof(OpT) >= 16u && (sizeof(OpT) % 16u) == 0u,
                  "MegaTapeCursor OpT must be 16-byte aligned POD");

    G_CPTR(OpT) ops;
    uint32_t    count;
    uint32_t    idx;

    __device__ __forceinline__ MegaTapeCursor(uint64_t tape_va, uint32_t n_ops)
        : ops(reinterpret_cast<G_CPTR(OpT)>(hix2_uniform_u64<false>(tape_va))),
          count(hix2_uniform_u32<false>(n_ops)),
          idx(0u) {
        if (ops != nullptr && count > 0u) {
            HIX2_KIR_PREFETCH_L1_UNIFORM(ops);
        }
    }

    __device__ __forceinline__ bool has_next() const {
        return idx < count;
    }

    __device__ __forceinline__ uint32_t pc() const {
        return idx;
    }

    __device__ __forceinline__ G_CPTR(OpT) peek() const {
        return ops + idx;
    }

    __device__ __forceinline__ G_CPTR(OpT) next() {
        G_CPTR(OpT) cur = ops + idx;
        ++idx;
        if (idx < count) {
            HIX2_KIR_PREFETCH_L1_UNIFORM(ops + idx);
        }
        return cur;
    }
};

// ---------------------------------------------------------------------------
// 5. Work Queues (`AtomicWorkQueue` & `RingWorkQueue`)
// ---------------------------------------------------------------------------

struct AtomicWorkQueue {
    G_PTR(uint32_t) cursor;
    uint32_t        total_items;
    uint32_t*       lds_shared_idx;

    __device__ __forceinline__ AtomicWorkQueue(uint64_t cursor_va, uint32_t total, uint32_t* lds_slot)
        : cursor(reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(cursor_va))),
          total_items(hix2_uniform_u32<false>(total)),
          lds_shared_idx(lds_slot) {}

    // Claim a chunk of `chunk_size` work items CTA-uniformly.
    __device__ __forceinline__ bool claim_cta(
        uint32_t tid,
        uint32_t chunk_size,
        uint32_t& out_begin,
        uint32_t& out_end) const {
        __syncthreads();
        if (tid == 0u) {
            const uint32_t raw = __atomic_fetch_add(cursor, chunk_size, __ATOMIC_RELAXED);
            *lds_shared_idx = raw;
        }
        __syncthreads();
        const uint32_t begin = hix2_uniform_u32<false>(*lds_shared_idx);
        if (begin >= total_items) {
            out_begin = total_items;
            out_end = total_items;
            return false;
        }
        const uint32_t end = begin + chunk_size;
        out_begin = begin;
        out_end = (end < total_items) ? end : total_items;
        return true;
    }

    // Claim a single work item per Wave32 without CTA barrier synchronization.
    __device__ __forceinline__ bool claim_wave(
        uint32_t lane,
        uint32_t chunk_size,
        uint32_t& out_begin,
        uint32_t& out_end) const {
        uint32_t raw = 0u;
        if (lane == 0u) {
            raw = __atomic_fetch_add(cursor, chunk_size, __ATOMIC_RELAXED);
        }
        const uint32_t begin = hix2_uniform_u32<false>(raw);
        if (begin >= total_items) {
            out_begin = total_items;
            out_end = total_items;
            return false;
        }
        const uint32_t end = begin + chunk_size;
        out_begin = begin;
        out_end = (end < total_items) ? end : total_items;
        return true;
    }
};

template <typename OpT, uint32_t Capacity>
struct RingWorkQueue {
    static_assert(Capacity >= 2u && (Capacity & (Capacity - 1u)) == 0u,
                  "RingWorkQueue Capacity must be a power of 2 >= 2");
    static constexpr uint32_t kMask = Capacity - 1u;

    G_CPTR(OpT)     slots;
    G_PTR(uint32_t) head;
    G_PTR(uint32_t) tail;
    uint32_t        local_head;

    __device__ __forceinline__ RingWorkQueue(uint64_t slots_va, uint64_t head_va, uint64_t tail_va, uint32_t init_head = 0u)
        : slots(reinterpret_cast<G_CPTR(OpT)>(hix2_uniform_u64<false>(slots_va))),
          head(reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(head_va))),
          tail(reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(tail_va))),
          local_head(init_head) {}

    __device__ __forceinline__ uint32_t poll_tail_cta(uint32_t tid, uint32_t* lds_tmp) const {
        if (tid == 0u) {
            *lds_tmp = hix2_load_u32_glc(tail);
        }
        __syncthreads();
        return hix2_uniform_u32<false>(*lds_tmp);
    }

    __device__ __forceinline__ G_CPTR(OpT) slot_ptr(uint32_t seq) const {
        return slots + (seq & kMask);
    }

    __device__ __forceinline__ void prefetch_next(uint32_t seq) const {
        HIX2_KIR_PREFETCH_L1_UNIFORM(slot_ptr(seq));
    }
};

// ---------------------------------------------------------------------------
// 6. Persistent Grid Execution Helper (`PersistentGrid`)
// ---------------------------------------------------------------------------

struct PersistentGrid {
    static constexpr uint32_t kWaveSize = static_cast<uint32_t>(kTargetArch.wave_size);
    static_assert(kWaveSize == 32u, "PersistentGrid expects Wave32 RDNA execution");

    uint32_t cta;
    uint32_t mega_ctas;
    uint32_t tid;
    uint32_t wave;
    uint32_t lane;

    __device__ __forceinline__ PersistentGrid(uint32_t active_ctas = 0u)
        : cta(hix2_uniform_u32<false>(static_cast<uint32_t>(blockIdx.x))),
          mega_ctas(hix2_uniform_u32<false>((active_ctas != 0u) ? active_ctas : static_cast<uint32_t>(gridDim.x))),
          tid(static_cast<uint32_t>(threadIdx.x)),
          wave(static_cast<uint32_t>(threadIdx.x) >> 5),
          lane(static_cast<uint32_t>(threadIdx.x) & (kWaveSize - 1u)) {}

    static constexpr uint32_t max_ctas_per_cu(uint32_t block_threads, uint32_t tile_lds_bytes = 0u) {
        const uint32_t waves_per_cta = (block_threads + kWaveSize - 1u) / kWaveSize;
        const uint32_t max_waves_cu  = static_cast<uint32_t>(kTargetArch.max_waves_per_simd * kTargetArch.simds_per_cu);
        const uint32_t by_waves      = (waves_per_cta > 0u) ? (max_waves_cu / waves_per_cta) : 1u;
        if (tile_lds_bytes == 0u) {
            return (by_waves > 0u) ? by_waves : 1u;
        }
        const uint32_t gran = static_cast<uint32_t>(kTargetArch.lds_alloc_granule);
        const uint32_t alloc_lds = ((tile_lds_bytes + gran - 1u) / gran) * gran;
        const uint32_t by_lds = static_cast<uint32_t>(kTargetArch.lds_per_cu_bytes) / ((alloc_lds > 0u) ? alloc_lds : 1u);
        const uint32_t res = (by_waves < by_lds) ? by_waves : by_lds;
        return (res > 0u) ? res : 1u;
    }

    template <typename Fn>
    __device__ __forceinline__ void for_each_tile(uint32_t total_tiles, Fn&& fn) const {
        for (uint32_t tile = cta; tile < total_tiles; tile += mega_ctas) {
            fn(tile);
        }
    }

    template <
        typename StateT,
        bool InvVec = true,
        bool InvSmem = true,
        uint32_t FallbackCtas = 0u,
        bool PinSgpr = true,
        bool IsIdleSync = false>
    __device__ __forceinline__ void grid_sync(uint64_t state_va, uint32_t* lds_step_gen) const {
        hix2_mega_grid_sync<StateT, InvVec, InvSmem, FallbackCtas, PinSgpr, IsIdleSync>(
            state_va, lds_step_gen);
    }

    __device__ __forceinline__ bool p2p_sync(
        uint64_t barrier_ctr_va,
        uint64_t barrier_gen_va,
        uint64_t p2p_state_va,
        uint32_t seq,
        uint32_t* lds_gen,
        uint64_t timeout_ticks_override = 0ull) const {
        return hix2_mega_p2p_sync_fused(
            reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(barrier_ctr_va)),
            reinterpret_cast<G_PTR(uint32_t)>(hix2_uniform_u64<false>(barrier_gen_va)),
            mega_ctas,
            lds_gen,
            reinterpret_cast<G_CPTR(Hix2P2pState)>(hix2_uniform_u64<false>(p2p_state_va)),
            seq,
            timeout_ticks_override);
    }

    // Persistent doorbell / AQL step driver: executes `step_fn(uint32_t step_seq)`
    // once when `RunOnce == true`, or loops over doorbell generations until abort bit
    // (`kHix2MegaAbortBit`) without returning to host.
    template <bool RunOnce, typename StepFn>
    __device__ __forceinline__ void run_doorbell_step_loop(
        uint64_t doorbell_va,
        uint64_t abort_flag_va,
        uint32_t* lds_doorbell,
        StepFn&& step_fn) const {
        if constexpr (RunOnce) {
            (void)doorbell_va;
            (void)abort_flag_va;
            (void)lds_doorbell;
            step_fn(1u);
            return;
        }
        G_CPTR(uint32_t) db_ptr = reinterpret_cast<G_CPTR(uint32_t)>(hix2_uniform_u64<false>(doorbell_va));
        G_CPTR(uint32_t) abort_ptr = reinterpret_cast<G_CPTR(uint32_t)>(hix2_uniform_u64<false>(abort_flag_va));
        uint32_t cur_seq = 0u;
        while (true) {
            if (tid == 0u) {
                uint32_t spins = 0u;
                while (true) {
                    const uint32_t val = hix2_load_u32_glc(db_ptr);
                    if ((val & kHix2MegaAbortBit) != 0u) {
                        *lds_doorbell = kHix2MegaAbortBit;
                        break;
                    }
                    if (val != cur_seq) {
                        *lds_doorbell = val;
                        break;
                    }
                    ++spins;
                    if ((spins & 0xFFu) == 0u && abort_ptr != nullptr &&
                        hix2_load_u32_glc(abort_ptr) != 0u) {
                        *lds_doorbell = kHix2MegaAbortBit;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(0);
                }
            }
            __syncthreads();
            const uint32_t next_seq = hix2_uniform_u32<false>(*lds_doorbell);
            if (hix2_mega_sync_aborted(next_seq)) break;
            asm volatile("buffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
            cur_seq = next_seq;
            step_fn(cur_seq);
        }
    }
};
#endif // !HIX2_KIR_HOST_TEST

} // namespace hix2_kir

namespace kir = hix2_kir;
