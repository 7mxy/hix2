#pragma once
// HIX2-KIR Header-Only Scheduling, Buffer Load, Rasterization & Double-Buffer Primitives

#include "hix2_kir_tiles.h"
#include "hix2_arch_spec.h"
#include "hix2_common.h"

namespace hix2_kir {

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

template <
    int BM_,
    int BN_,
    int BK_,
    int TM_,
    int TN_,
    int NBUF_,
    int PAD_,
    int RAST_,
    bool SWZ_,
    int BROT_,
    int SRP_OVERRIDE_ = 0>
struct KirTileSchedule {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static constexpr int BK = BK_;
    static constexpr int TM = TM_;
    static constexpr int TN = TN_;
    static constexpr int NBUF = NBUF_;
    static constexpr int PAD = PAD_;
    static constexpr int RAST = RAST_;
    static constexpr bool SWZ = SWZ_;
    static constexpr int BROT = BROT_;

    static constexpr int TX = BN / TN;
    static constexpr int TY = BM / TM;
    static constexpr int T = TX * TY;
    static constexpr int WAVES = T / kTargetArch.wave_size;
    static constexpr int MWAVES = (WAVES == 8 && BM >= BN) ? 4 : 2;
    static constexpr int NWAVES = WAVES / MWAVES;
    static constexpr int WM = (BM / MWAVES) / 16;
    static constexpr int WN = (BN / NWAVES) / 16;

    static constexpr int LD = BK + PAD;
    static constexpr int CH = 8;
    static constexpr int CPR = BK / CH;
    static constexpr int A_CHUNKS = BM * CPR;
    static constexpr int B_CHUNKS = BN * CPR;
    static constexpr int A_PER_T = (A_CHUNKS + T - 1) / T;
    static constexpr int B_PER_T = (B_CHUNKS + T - 1) / T;
    static constexpr int A_LDS = BM * LD;
    static constexpr int B_LDS = BN * LD;
    static constexpr int STAGE = A_LDS + B_LDS;
    static constexpr int KSTEP = (SRP_OVERRIDE_ > 0) ? 8 : 4;
    static constexpr int ND = KSTEP / 2;
    static constexpr int SRP = (SRP_OVERRIDE_ > 0) ? SRP_OVERRIDE_ : ((CPR <= 8) ? (8 / CPR) : 1);
    static constexpr int LDS_BYTES = NBUF * STAGE * 2;

    static_assert(!SWZ || (PAD == 0 && (CPR == 2 || CPR == 4 || CPR == 8) && (TX % 8 == 0) && (TY % 8 == 0)), "SWZ constraints");
    static_assert((BK % KSTEP == 0) && (BK % CH == 0) && (LD % 8 == 0), "BK/LD alignment");
    static_assert((BM % TM == 0) && (BN % TN == 0), "tile divisibility");
    static_assert(T >= 32 && T <= 1024 && (T % kTargetArch.wave_size == 0), "Wave32 block size");
    static_assert(WAVES == 4 || WAVES == 8, "Wave32 count must be 4 or 8");
    static_assert(NBUF == 1 || NBUF == 2, "NBUF");
    static_assert(LDS_BYTES <= kTargetArch.lds_per_cu_bytes, "LDS exceeds arch budget");

    __device__ __forceinline__ static int store_off(int r, int kcc) {
        if constexpr (SWZ) {
            return r * LD * 2 + ((kcc ^ ((r / SRP) & (CPR - 1))) << 4);
        } else {
            return (r * LD + kcc * CH) * 2;
        }
    }

    __device__ __forceinline__ static int frag_off(int kk, int sw) {
        if constexpr (SWZ) {
            return (((kk >> 3) ^ sw) << 4) + ((kk & 7) << 1);
        } else {
            return kk * 2;
        }
    }
};

template <int RAST>
__device__ __forceinline__ void kir_rasterize_tile(int lb, int ntm, int ntn, int& tm, int& tn) {
    if constexpr (RAST == 0) {
        tn = lb % ntn;
        tm = lb / ntn;
    } else {
        const int per_group = RAST * ntn;
        const int group = lb / per_group;
        const int first_m = group * RAST;
        const int rem = ntm - first_m;
        const int gsz = (rem < RAST) ? rem : RAST;
        const int in_grp = lb % per_group;
        tm = first_m + (in_grp % gsz);
        tn = in_grp / gsz;
    }
}

__device__ __forceinline__ void kir_rasterize_tile_runtime(int lb, int ntm, int ntn, int rast_m, int& tm, int& tn) {
    if (rast_m <= 1 || ntm <= 1 || ntn <= 1) {
        tn = lb % ntn;
        tm = lb / ntn;
    } else {
        const int per_group = rast_m * ntn;
        const int group = lb / per_group;
        const int first_m = group * rast_m;
        const int rem = ntm - first_m;
        const int gsz = (rem < rast_m) ? rem : rast_m;
        const int in_grp = lb % per_group;
        tm = first_m + (in_grp % gsz);
        const int col_in_grp = in_grp / gsz;
        tn = ((group & 1) == 0) ? col_in_grp : (ntn - 1 - col_in_grp);
    }
}

template <int RastM>
__device__ __forceinline__ void kir_rasterize_2d_serpentine(
    uint32_t& bm,
    uint32_t& bn,
    uint32_t ntm,
    uint32_t ntn) {
    if constexpr (RastM > 1) {
        if (ntm > 1u && ntn > 1u) {
            const uint32_t lin = bm * ntn + bn;
            const uint32_t per_grp = static_cast<uint32_t>(RastM) * ntn;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * static_cast<uint32_t>(RastM);
            const uint32_t m_rem = ntm - m_grp;
            const uint32_t gsz = (m_rem < static_cast<uint32_t>(RastM)) ? m_rem : static_cast<uint32_t>(RastM);
            bm = m_grp + (in_grp % gsz);
            const uint32_t col_in_grp = in_grp / gsz;
            bn = ((grp & 1u) != 0u) ? (ntn - 1u - col_in_grp) : col_in_grp;
        }
    }
}

__device__ __forceinline__ void kir_split_k_range(int nk_total, int split_k, int z, int& kt0, int& kt1) {
    kt0 = (z * nk_total) / split_k;
    kt1 = ((z + 1) * nk_total) / split_k;
}

__device__ __forceinline__ auto kir_make_buffer_rsrc(uint64_t va, uint32_t size_bytes) {
    return kir_uniform_srsrc(va, size_bytes);
}

// ---------------------------------------------------------------------------
// Wave32 Instruction Scheduling, Priority & Partial Counter Drain Primitives
//   - Zero gfx1250-only s_setreg encodings (portable SOPP s_setprio only).
//   - Guards GFX11 (RDNA3) VALUTransUseHazard on sched_group_barrier.
// ---------------------------------------------------------------------------
namespace kir_sched_mask {
inline constexpr int kNone = 0x0000;
inline constexpr int kAllAlu = 0x0001;
inline constexpr int kValu = 0x0002;      // Covers v_dot2_f32_f16 / sdot4 / dot8 on RDNA1/2.
inline constexpr int kSalu = 0x0004;
inline constexpr int kWmma = 0x0008;      // Covers v_wmma_* on RDNA3+ (MFMA on CDNA).
inline constexpr int kVmem = 0x0010;
inline constexpr int kVmemRead = 0x0020;
inline constexpr int kVmemWrite = 0x0040;
inline constexpr int kDs = 0x0080;
inline constexpr int kDsRead = 0x0100;
inline constexpr int kDsWrite = 0x0200;
inline constexpr int kTrans = 0x0400;
} // namespace kir_sched_mask

constexpr bool kir_has_valu_trans_hazard(const ArchSpec& arch = kTargetArch) {
    // RDNA3 (GFX11, vcn_major == 4) requires VA_VDST drain between inline-asm TRANS and VALU.
    return arch.has_wmma_f16 && (arch.vcn.vcn_major == 4);
}

constexpr int kir_mma_sched_mask(const ArchSpec& arch = kTargetArch) {
    return arch.has_wmma_f16 ? kir_sched_mask::kWmma : kir_sched_mask::kValu;
}

template <int Mask, int Count, int SyncId = 0>
__device__ __forceinline__ void kir_sched_group() {
    static_assert(Count >= 0, "kir_sched_group Count must be non-negative");
    static_assert(
        !(kir_has_valu_trans_hazard() &&
          ((Mask & kir_sched_mask::kTrans) != 0) &&
          ((Mask & (kir_sched_mask::kValu | kir_sched_mask::kAllAlu)) != 0)),
        "GFX11 VALUTransUseHazard: do not combine TRANS and VALU in one kir_sched_group");
#if defined(HIX2_RDNA)
    __builtin_amdgcn_sched_group_barrier(Mask, Count, SyncId);
#endif
}

// Portable SOPP s_setprio RAII guard (RDNA1/2/3). Always restores priority 0 on scope exit.
template <int HighPrio = 1>
struct KirSetPrioScope {
    static_assert(HighPrio >= 0 && HighPrio <= 3, "SOPP s_setprio immediate must be in 0..3");
    static constexpr bool kUsesGfx1250Setreg = false;

    __device__ __forceinline__ KirSetPrioScope() {
#if defined(HIX2_RDNA)
        if constexpr (HighPrio > 0) {
            __builtin_amdgcn_s_setprio(static_cast<short>(HighPrio));
        }
#endif
    }

    __device__ __forceinline__ ~KirSetPrioScope() {
#if defined(HIX2_RDNA)
        if constexpr (HighPrio > 0) {
            __builtin_amdgcn_s_setprio(0);
        }
#endif
    }

    KirSetPrioScope(const KirSetPrioScope&) = delete;
    KirSetPrioScope& operator=(const KirSetPrioScope&) = delete;
};

// Partial hardware wait counters (replaces blanket vmcnt(0)/lgkmcnt(0) drains in pipelined loops).
template <int K>
__device__ __forceinline__ void kir_wait_vmcnt() {
    static_assert(K >= 0 && K <= 63, "vmcnt immediate must be in 0..63");
#if defined(HIX2_RDNA)
    asm volatile("s_waitcnt vmcnt(%0)" :: "n"(K) : "memory");
#endif
}

template <int K>
__device__ __forceinline__ void kir_wait_lgkmcnt() {
    static_assert(K >= 0 && K <= 63, "lgkmcnt immediate must be in 0..63");
#if defined(HIX2_RDNA)
    asm volatile("s_waitcnt lgkmcnt(%0)" :: "n"(K) : "memory");
#endif
}

template <int K>
__device__ __forceinline__ void kir_wait_vscnt() {
    static_assert(K >= 0 && K <= 63, "vscnt immediate must be in 0..63");
#if defined(HIX2_RDNA)
    asm volatile("s_waitcnt_vscnt null, %0" :: "n"(K) : "memory");
#endif
}

template <int VmK, int LgkmK>
__device__ __forceinline__ void kir_wait_vmcnt_lgkmcnt() {
    static_assert(VmK >= 0 && VmK <= 63, "vmcnt immediate must be in 0..63");
    static_assert(LgkmK >= 0 && LgkmK <= 63, "lgkmcnt immediate must be in 0..63");
#if defined(HIX2_RDNA)
    asm volatile("s_waitcnt vmcnt(%0) lgkmcnt(%1)" :: "n"(VmK), "n"(LgkmK) : "memory");
#endif
}

// ---------------------------------------------------------------------------
// DLC-only BYPASS_MALL_KEEP_L2 Global Loads (keeps L2 coalescing, protects L3/MALL)
//   Use for single-use m=1 cold weights when kTargetArch.l3_infinity_cache_mb > 0.
//   Degrades cleanly to cached loads on RDNA1 (no L3/MALL) and host stubs.
//   Inline-asm branches declare volatile + "memory" and drain vmcnt(0) so standalone
//   callers never read uncompleted registers or suffer CSE across stores; hot loops
//   needing issue-ahead overlap should use kir_gl::try_make_srsrc() +
//   kir_raw_buffer_load_{b32,b128}<KirCoherency::BYPASS_MALL_KEEP_L2>().
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t kir_load_u32_dlc(G_CPTR(uint32_t) p) {
#if defined(HIX2_RDNA2)
    if constexpr (kTargetArch.l3_infinity_cache_mb > 0) {
        uint32_t v;
        asm volatile(
            "global_load_dword %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(p) : "memory");
        return v;
    }
    return *p;
#elif defined(HIX2_RDNA3)
    if constexpr (kTargetArch.l3_infinity_cache_mb > 0) {
        uint32_t v;
        asm volatile(
            "global_load_b32 %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(p) : "memory");
        return v;
    }
    return *p;
#else
    return *p;
#endif
}

__device__ __forceinline__ kir_u32x4 kir_load_u4_dlc(G_CPTR(kir_u32x4) p) {
#if defined(HIX2_RDNA2)
    if constexpr (kTargetArch.l3_infinity_cache_mb > 0) {
        kir_u32x4 v;
        asm volatile(
            "global_load_dwordx4 %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(p) : "memory");
        return v;
    }
    return *p;
#elif defined(HIX2_RDNA3)
    if constexpr (kTargetArch.l3_infinity_cache_mb > 0) {
        kir_u32x4 v;
        asm volatile(
            "global_load_b128 %0, %1, off dlc\n\ts_waitcnt vmcnt(0)"
            : "=v"(v) : "v"(p) : "memory");
        return v;
    }
    return *p;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint4 kir_load_uint4_dlc(G_CPTR(uint4) p) {
    const kir_u32x4 v = kir_load_u4_dlc(reinterpret_cast<G_CPTR(kir_u32x4)>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// hint_bits matches Hix2V5GemvA8Args::use_slc: bit 0 = SLC, bit 1 = disable CID18,
// bit 2 = HIX2_V5_KIR_PREFETCH_BIT (#242), bit 3 = DLC-only (BYPASS_MALL_KEEP_L2).
// Standalone synchronous fallback: hot loops MUST use kir_load_u32_policy_view() /
// kir_raw_buffer_load_{b32,b128}<BYPASS_MALL_KEEP_L2>() so loads stay asynchronous.
inline constexpr uint32_t kKirCacheHintSlc = 1u << 0;
inline constexpr uint32_t kKirCacheHintDlc = 1u << 3;

// Asynchronous wave-uniform raw-buffer view for compiler-tracked DLC-only (BYPASS_MALL_KEEP_L2)
// weight loops (zero s_waitcnt vmcnt(0) stalls; views > 4 GiB-1 cleanly degrade to async cached loads).
struct KirRawBufferView {
    uint64_t base_va;
    decltype(kir_uniform_srsrc(0ull, 0u)) srsrc;
    bool valid;
};

__device__ __forceinline__ uint32_t kir_dlc_srsrc_bytes32(uint64_t size_bytes, bool enable) {
    const bool ok = enable &&
                    (size_bytes > 0ull) &&
                    (size_bytes <= 0xFFFFFFFFull) &&
                    (kTargetArch.l3_infinity_cache_mb > 0);
    return ok ? static_cast<uint32_t>(size_bytes) : 0u;
}

__device__ __forceinline__ KirRawBufferView kir_make_raw_buffer_view(
    uint64_t base_va,
    uint64_t size_bytes,
    bool enable) {
    const uint32_t bytes32 = kir_dlc_srsrc_bytes32(size_bytes, enable);
    const bool ok = (bytes32 != 0u);
    return KirRawBufferView{
        base_va,
        kir_uniform_srsrc(ok ? base_va : 0ull, bytes32),
        ok,
    };
}

__device__ __forceinline__ uint32_t kir_load_u32_nt_view(
    G_CPTR(uint32_t) __restrict__ p,
    const KirRawBufferView& view,
    uint32_t use_slc) {
    if (use_slc != 0u) {
        if (view.valid) {
            const uint64_t byte_off = reinterpret_cast<uint64_t>(p) - view.base_va;
            return kir_raw_buffer_load_b32<KirCoherency::NON_TEMPORAL>(
                view.srsrc, static_cast<uint32_t>(byte_off));
        }
#if defined(HIX2_RDNA)
        return __builtin_nontemporal_load(p);
#endif
    }
    return *p;
}

__device__ __forceinline__ int32_t kir_load_i32_nt_view(
    G_CPTR(int32_t) __restrict__ p,
    const KirRawBufferView& view,
    uint32_t use_slc) {
    return static_cast<int32_t>(
        kir_load_u32_nt_view(reinterpret_cast<G_CPTR(uint32_t)>(p), view, use_slc));
}

__device__ __forceinline__ kir_u32x4 kir_load_u4_nt_view(
    G_CPTR(kir_u32x4) __restrict__ p,
    const KirRawBufferView& view,
    uint32_t use_slc) {
    if (use_slc != 0u) {
        if (view.valid) {
            const uint64_t byte_off = reinterpret_cast<uint64_t>(p) - view.base_va;
            return kir_raw_buffer_load_b128<KirCoherency::NON_TEMPORAL>(
                view.srsrc, static_cast<uint32_t>(byte_off));
        }
#if defined(HIX2_RDNA)
        return __builtin_nontemporal_load(p);
#endif
    }
    return *p;
}

__device__ __forceinline__ uint32_t kir_load_u32_policy_view(
    G_CPTR(uint32_t) __restrict__ p,
    const KirRawBufferView& view,
    uint32_t hint_bits) {
    if ((hint_bits & kKirCacheHintSlc) != 0u) {
        return kir_load_u32_nt_view(p, view, 1u);
    }
    if ((hint_bits & kKirCacheHintDlc) != 0u && view.valid) {
        const uint64_t byte_off = reinterpret_cast<uint64_t>(p) - view.base_va;
        return kir_raw_buffer_load_b32<KirCoherency::BYPASS_MALL_KEEP_L2>(
            view.srsrc, static_cast<uint32_t>(byte_off));
    }
    return *p;
}

__device__ __forceinline__ uint32_t kir_load_u32_policy(G_CPTR(uint32_t) p, uint32_t hint_bits) {
    if ((hint_bits & kKirCacheHintSlc) != 0u) {
#if defined(HIX2_RDNA)
        return __builtin_nontemporal_load(p);
#else
        return *p;
#endif
    }
    if ((hint_bits & kKirCacheHintDlc) != 0u) {
        return kir_load_u32_dlc(p);
    }
    return *p;
}

__device__ __forceinline__ kir_u32x4 kir_load_u4_policy(G_CPTR(kir_u32x4) p, uint32_t hint_bits) {
    if ((hint_bits & kKirCacheHintSlc) != 0u) {
#if defined(HIX2_RDNA)
        return __builtin_nontemporal_load(p);
#else
        return *p;
#endif
    }
    if ((hint_bits & kKirCacheHintDlc) != 0u) {
        return kir_load_u4_dlc(p);
    }
    return *p;
}

#if defined(HIX2_RDNA)
template <int Aux = 0>
__device__ __forceinline__ u32x4 kir_buffer_load_b128(
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t voff,
    uint32_t soff,
    bool valid) {
    const u32x4 q = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, soff, Aux);
    return valid ? q : u32x4{0u, 0u, 0u, 0u};
}

template <class P, int AuxA = 0, int AuxB = 0, bool KTailed = true>
__device__ __forceinline__ void kir_load_tile_ab(
    const __amdgpu_buffer_rsrc_t& rsa,
    const __amdgpu_buffer_rsrc_t& rsb,
    const uint32_t (&aoff)[P::A_PER_T],
    const uint32_t (&boff)[P::B_PER_T],
    u32x4 (&ra)[P::A_PER_T],
    u32x4 (&rb)[P::B_PER_T],
    int tid,
    int kt,
    int K,
    bool k_tail) {
    const uint32_t kb = static_cast<uint32_t>(kt * P::BK * 2);
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        if (P::A_PER_T * P::T == P::A_CHUNKS || tid + v * P::T < P::A_CHUNKS) {
            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
            const bool ok = !KTailed || !k_tail || (kt * P::BK + kc < K);
            ra[v] = kir_buffer_load_b128<AuxA>(rsa, aoff[v], kb, ok);
        }
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        if (P::B_PER_T * P::T == P::B_CHUNKS || tid + v * P::T < P::B_CHUNKS) {
            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
            const bool ok = !KTailed || !k_tail || (kt * P::BK + kc < K);
            rb[v] = kir_buffer_load_b128<AuxB>(rsb, boff[v], kb, ok);
        }
    }
}

template <class P, int AuxA = 0, int AuxB1 = 0, int AuxB2 = 0, bool KTailed = true>
__device__ __forceinline__ void kir_load_tile_abb(
    const __amdgpu_buffer_rsrc_t& rsa,
    const __amdgpu_buffer_rsrc_t& rsb1,
    const __amdgpu_buffer_rsrc_t& rsb2,
    const uint32_t (&aoff)[P::A_PER_T],
    const uint32_t (&boff)[P::B_PER_T],
    u32x4 (&ra)[P::A_PER_T],
    u32x4 (&rb1)[P::B_PER_T],
    u32x4 (&rb2)[P::B_PER_T],
    int tid,
    int kt,
    int K,
    bool k_tail) {
    const uint32_t kb = static_cast<uint32_t>(kt * P::BK * 2);
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        if (P::A_PER_T * P::T == P::A_CHUNKS || tid + v * P::T < P::A_CHUNKS) {
            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
            const bool ok = !KTailed || !k_tail || (kt * P::BK + kc < K);
            ra[v] = kir_buffer_load_b128<AuxA>(rsa, aoff[v], kb, ok);
        }
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        if (P::B_PER_T * P::T == P::B_CHUNKS || tid + v * P::T < P::B_CHUNKS) {
            const int kc = ((tid + v * P::T) % P::CPR) * P::CH;
            const bool ok = !KTailed || !k_tail || (kt * P::BK + kc < K);
            rb1[v] = kir_buffer_load_b128<AuxB1>(rsb1, boff[v], kb, ok);
            rb2[v] = kir_buffer_load_b128<AuxB2>(rsb2, boff[v], kb, ok);
        }
    }
}
#endif

template <class P>
__device__ __forceinline__ void kir_store_tile_a_lds(
    char* as,
    const u32x4 (&ra)[P::A_PER_T],
    int tid) {
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        if (P::A_PER_T * P::T == P::A_CHUNKS || c < P::A_CHUNKS) {
            *reinterpret_cast<u32x4*>(as + P::store_off(c / P::CPR, c % P::CPR)) = ra[v];
        }
    }
}

template <class P>
__device__ __forceinline__ void kir_store_b_chunk_lds(
    char* dst,
    const u32x4& q) {
#if defined(HIX2_RDNA3)
    *reinterpret_cast<u32x4*>(dst) = q;
#else
    if constexpr (P::BROT == 0) {
        *reinterpret_cast<u32x4*>(dst) = q;
    } else {
        *reinterpret_cast<u32x4*>(dst) = u32x4{q[1], q[0], q[3], q[2]};
    }
#endif
}

template <class P>
__device__ __forceinline__ void kir_store_tile_ab_lds(
    char* lds_base,
    int buf,
    const u32x4 (&ra)[P::A_PER_T],
    const u32x4 (&rb)[P::B_PER_T],
    int tid) {
    char* as = lds_base + buf * P::STAGE * 2;
    char* bs = as + P::A_LDS * 2;
    kir_store_tile_a_lds<P>(as, ra, tid);
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        if (P::B_PER_T * P::T == P::B_CHUNKS || c < P::B_CHUNKS) {
            kir_store_b_chunk_lds<P>(bs + P::store_off(c / P::CPR, c % P::CPR), rb[v]);
        }
    }
}

template <class P>
__device__ __forceinline__ void kir_store_tile_abb_lds(
    char* lds_base,
    int buf,
    const u32x4 (&ra)[P::A_PER_T],
    const u32x4 (&rb1)[P::B_PER_T],
    const u32x4 (&rb2)[P::B_PER_T],
    int tid) {
    constexpr int kStageAbb = P::A_LDS + 2 * P::B_LDS;
    char* as = lds_base + buf * kStageAbb * 2;
    char* b1s = as + P::A_LDS * 2;
    char* b2s = b1s + P::B_LDS * 2;
    kir_store_tile_a_lds<P>(as, ra, tid);
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        if (P::B_PER_T * P::T == P::B_CHUNKS || c < P::B_CHUNKS) {
            const int off = P::store_off(c / P::CPR, c % P::CPR);
            kir_store_b_chunk_lds<P>(b1s + off, rb1[v]);
            kir_store_b_chunk_lds<P>(b2s + off, rb2[v]);
        }
    }
}

template <int BM, int NBUF, class GLoadFn, class LStoreFn, class ComputeFn>
__device__ __forceinline__ void kir_run_k_loop(
    int kt0,
    int kt1,
    GLoadFn&& gload,
    LStoreFn&& lstore,
    ComputeFn&& compute) {
    if constexpr (NBUF == 2) {
        if (kt0 >= kt1) return;
        gload(kt0);
        lstore(0);
        __syncthreads();
        int kt = kt0;
        if constexpr (BM >= 128) {
            for (; kt + 1 < kt1; kt += 2) {
                gload(kt + 1);
                compute(0);
                lstore(1);
                __syncthreads();
                if (kt + 2 < kt1) gload(kt + 2);
                compute(1);
                if (kt + 2 < kt1) lstore(0);
                __syncthreads();
            }
            if (kt < kt1) compute(0);
        } else {
            for (; kt + 2 < kt1; kt += 2) {
                gload(kt + 1);
                compute(0);
                lstore(1);
                __syncthreads();
                gload(kt + 2);
                compute(1);
                lstore(0);
                __syncthreads();
            }
            if (kt + 1 < kt1) {
                gload(kt + 1);
                compute(0);
                lstore(1);
                __syncthreads();
                compute(1);
            } else {
                compute(0);
            }
        }
    } else {
        for (int kt = kt0; kt < kt1; ++kt) {
            gload(kt);
            lstore(0);
            __syncthreads();
            compute(0);
            if (kt + 1 < kt1) __syncthreads();
        }
    }
}

// 4-wave/CU (or 8-wave/WGP) Ping-Pong Double-Buffer K-loop for RDNA Wave32:
//   - No warp specialization / setmaxnreg / mbarrier (uniform VGPR/WG budget on RDNA).
//   - Upper wave half staggers by 1 barrier so math (s_setprio(1)) overlaps peer VMEM/LDS.
//   - Barrier count is strictly identical (2 + 2 * (kt1 - kt0)) on both halves; zero race
//     because lstore(next) always targets the opposite buffer from compute(cur).
template <int BlockWaves, int VmWait = 0, class GLoadFn, class LStoreFn, class ComputeFn>
__device__ __forceinline__ void kir_run_k_loop_pingpong(
    int kt0,
    int kt1,
    int wave,
    GLoadFn&& gload,
    LStoreFn&& lstore,
    ComputeFn&& compute) {
    static_assert(kTargetArch.simds_per_cu == 2, "RDNA ping-pong assumes 2 SIMDs per CU");
    static_assert(
        BlockWaves == 4 || BlockWaves == 8,
        "Use 4 waves/CU (2 w/SIMD) or 8 waves/WGP (2 w/SIMD across 2 CUs)");
    if (kt0 >= kt1) return;

    const bool upper_half = (wave >= (BlockWaves / 2));
    gload(kt0);
    kir_wait_vmcnt<VmWait>();
    lstore(0);
    __syncthreads();

    if (upper_half) {
        __syncthreads();
    }

    int cur = 0;
    for (int kt = kt0; kt < kt1; ++kt) {
        const bool has_next = (kt + 1 < kt1);
        const int next = cur ^ 1;
        if (has_next) {
            gload(kt + 1);
        }
        __syncthreads();
        {
            KirSetPrioScope<1> prio_math;
            compute(cur);
        }
        if (has_next) {
            kir_wait_vmcnt<VmWait>();
            lstore(next);
        }
        __syncthreads();
        cur = next;
    }

    if (!upper_half) {
        __syncthreads();
    }
}

} // namespace hix2_kir
