#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "hix2_common.h"
#include "hix2_p2p_common.h"

static constexpr uint32_t HIX2_CODED_U4_TILE_ELEMS = 32u;
static constexpr uint32_t HIX2_CODED_U4_TILE_WORDS = 17u; // 68 bytes (4B hdr + up to 64B raw)
static constexpr uint32_t HIX2_CODED_U4_TILE_BYTES = 68u;
static constexpr uint32_t HIX2_WHT6_TILE_ELEMS = 64u;
static constexpr uint32_t HIX2_WHT6_TILE_WORDS = 13u; // 52 bytes (4B bf16 scale + 12 * 4B bit-planes)
static constexpr uint32_t HIX2_WHT6_TILE_BYTES = 52u;

template <int DtypeTag>
struct KirElemTraits;

template <>
struct KirElemTraits<0> {
    using Storage = uint16_t;
    static constexpr uint32_t kVec = 8u;
    __device__ __forceinline__ static float to_f32(uint16_t v) { return hix2_h_bits2f(v); }
    __device__ __forceinline__ static uint16_t from_f32(float v) { return hix2_f2h_bits(v); }
};

template <>
struct KirElemTraits<1> {
    using Storage = float;
    static constexpr uint32_t kVec = 4u;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
};

template <>
struct KirElemTraits<2> {
    using Storage = uint16_t;
    static constexpr uint32_t kVec = 8u;
    __device__ __forceinline__ static float to_f32(uint16_t v) { return hix2_bf16_bits2f(v); }
    __device__ __forceinline__ static uint16_t from_f32(float v) { return hix2_f2bf16_rtne_bits(v); }
};

// Computes [piece_start, piece_end) inside shard [s_lo, s_hi) aligned to unit_elems,
// using pure 32-bit integer arithmetic (no 64-bit div/mod on AMDGCN).
__device__ __forceinline__ void kir_piece_bounds(
    uint32_t s_lo,
    uint32_t s_hi,
    uint32_t unit_elems,
    uint32_t pi,
    uint32_t n_pieces,
    uint32_t& out_start,
    uint32_t& out_end) {
    if (n_pieces <= 1u) {
        out_start = s_lo;
        out_end = s_hi;
        return;
    }
    const uint32_t s_len = s_hi - s_lo;
    const uint32_t s_units = s_len / unit_elems;
    const uint32_t q = s_units / n_pieces;
    const uint32_t r = s_units % n_pieces;
    const uint32_t u0 = pi * q + ((pi < r) ? pi : r);
    const uint32_t u1 = (pi + 1u) * q + (((pi + 1u) < r) ? (pi + 1u) : r);
    out_start = s_lo + u0 * unit_elems;
    out_end = (pi + 1u == n_pieces) ? s_hi : (s_lo + u1 * unit_elems);
}

template <int DtypeTag, bool HostMb>
__device__ __forceinline__ void kir_twoshot_pipe_phase2_vec(
    G_CPTR(typename KirElemTraits<DtypeTag>::Storage) in_p,
    G_PTR(typename KirElemTraits<DtypeTag>::Storage) out_p,
    G_CPTR(Hix2P2pState) ps,
    uint64_t p1_base_off,
    uint64_t p2_base_off,
    uint32_t my_start,
    uint32_t my_vec,
    uint64_t max_elems,
    uint32_t rank,
    uint32_t world,
    uint32_t gid,
    uint32_t gstride) {
    using Traits = KirElemTraits<DtypeTag>;
    using T = typename Traits::Storage;
    constexpr uint32_t kVec = Traits::kVec;

    G_CPTR(uint4) in4 = reinterpret_cast<G_CPTR(uint4)>(in_p + my_start);
    G_PTR(uint4) out4 = reinterpret_cast<G_PTR(uint4)>(out_p + my_start);

    for (uint32_t vi = gid; vi < my_vec; vi += gstride) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint4) src4;
            if (j == rank) {
                src4 = in4;
            } else if constexpr (HostMb) {
                src4 = reinterpret_cast<G_CPTR(uint4)>(
                    reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j]) + p1_base_off +
                    static_cast<uint64_t>(rank) * max_elems);
            } else {
                src4 = reinterpret_cast<G_CPTR(uint4)>(
                    reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) + p1_base_off +
                    static_cast<uint64_t>(j) * max_elems);
            }
            const uint4 xj = src4[vi];
            if constexpr (kVec == 4u) {
                const float* fp = reinterpret_cast<const float*>(&xj);
                acc0 += fp[0];
                acc1 += fp[1];
                acc2 += fp[2];
                acc3 += fp[3];
            } else {
                const uint16_t* hp = reinterpret_cast<const uint16_t*>(&xj);
                acc0 += Traits::to_f32(hp[0]);
                acc1 += Traits::to_f32(hp[1]);
                acc2 += Traits::to_f32(hp[2]);
                acc3 += Traits::to_f32(hp[3]);
                acc4 += Traits::to_f32(hp[4]);
                acc5 += Traits::to_f32(hp[5]);
                acc6 += Traits::to_f32(hp[6]);
                acc7 += Traits::to_f32(hp[7]);
            }
        }

        uint4 res;
        if constexpr (kVec == 4u) {
            float* fp = reinterpret_cast<float*>(&res);
            fp[0] = acc0;
            fp[1] = acc1;
            fp[2] = acc2;
            fp[3] = acc3;
        } else {
            uint16_t* hp = reinterpret_cast<uint16_t*>(&res);
            hp[0] = Traits::from_f32(acc0);
            hp[1] = Traits::from_f32(acc1);
            hp[2] = Traits::from_f32(acc2);
            hp[3] = Traits::from_f32(acc3);
            hp[4] = Traits::from_f32(acc4);
            hp[5] = Traits::from_f32(acc5);
            hp[6] = Traits::from_f32(acc6);
            hp[7] = Traits::from_f32(acc7);
        }

        out4[vi] = res;
        if constexpr (HostMb) {
            // Single NUMA-local host-mailbox write for reduced shard `rank`.
            G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + p2_base_off +
                static_cast<uint64_t>(rank) * max_elems);
            dst4[vi] = res;
        } else {
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(
                    reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p2_base_off +
                    static_cast<uint64_t>(rank) * max_elems);
                dst4[vi] = res;
            }
        }
    }
}

template <int DtypeTag, bool HostMb>
__device__ __forceinline__ void kir_p2p_twoshot_exact_body(const Hix2P2pAllReducePipeArgs& args) {
    using Traits = KirElemTraits<DtypeTag>;
    using T = typename Traits::Storage;
    constexpr uint32_t kVec = Traits::kVec;

    __shared__ uint32_t s_seq_base;
    __shared__ uint32_t s_abort;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(T) in_p = reinterpret_cast<G_CPTR(T)>(args.in_va);
    G_PTR(T) out_p = reinterpret_cast<G_PTR(T)>(args.out_va);

    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t gid = b * 256u + t;
    const uint32_t gstride = n_blocks * 256u;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t n_pieces = (args.n_pieces > 0u) ? args.n_pieces : 1u;
    const uint64_t max_elems = ps->max_bytes / sizeof(T);
    const bool aligned_io = ((args.in_va | args.out_va) & 15ull) == 0ull;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq_base = __atomic_load_n(seq_p, __ATOMIC_ACQUIRE);
        s_abort = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    if (s_abort != 0u) {
        const uint32_t seq_bail = s_seq_base + 1u;
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq_bail, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq_bail);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    const uint32_t seq_base = s_seq_base;
    for (uint32_t pi = 0u; pi < n_pieces; ++pi) {
        const uint32_t seq1 = seq_base + 1u + 2u * pi;
        const uint32_t p1 = seq1 & 1u;
        const uint32_t seq2 = seq1 + 1u;
        const uint32_t p2 = seq2 & 1u;
        const uint64_t p1_base = static_cast<uint64_t>(p1) * world * max_elems;
        const uint64_t p2_base = static_cast<uint64_t>(p2) * world * max_elems;

        // Phase 1: push each peer j's piece slice.
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
            uint32_t j_start = 0u, j_end = 0u;
            kir_piece_bounds(args.shard_off[j], args.shard_off[j + 1u], kVec, pi, n_pieces, j_start, j_end);
            const uint32_t j_len = j_end - j_start;
            G_PTR(T) dst = HostMb
                ? (reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank]) + p1_base + static_cast<uint64_t>(j) * max_elems)
                : (reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j]) + p1_base + static_cast<uint64_t>(rank) * max_elems);
            uint32_t done = 0u;
            if (aligned_io && j_len >= kVec) {
                const uint32_t j_vec = j_len / kVec;
                G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(in_p + j_start);
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(dst);
                for (uint32_t vi = gid; vi < j_vec; vi += gstride) dst4[vi] = src4[vi];
                done = j_vec * kVec;
            }
            for (uint32_t i = done + gid; i < j_len; i += gstride) dst[i] = in_p[j_start + i];
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        __syncthreads();

        if (p2p_barrier_sync(ps, seq1, p1, n_blocks, true)) {
            for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
            return;
        }

        // Phase 2: reduce local rank's piece slice and write out + phase-2 broadcast.
        uint32_t my_start = 0u, my_end = 0u;
        kir_piece_bounds(args.shard_off[rank], args.shard_off[rank + 1u], kVec, pi, n_pieces, my_start, my_end);
        const uint32_t my_len = my_end - my_start;
        uint32_t my_done = 0u;
        if (aligned_io && my_len >= kVec) {
            const uint32_t my_vec = my_len / kVec;
            kir_twoshot_pipe_phase2_vec<DtypeTag, HostMb>(
                in_p, out_p, ps, p1_base, p2_base, my_start, my_vec, max_elems, rank, world, gid, gstride);
            my_done = my_vec * kVec;
        }
        for (uint32_t i = my_done + gid; i < my_len; i += gstride) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                T val;
                if (j == rank) {
                    val = in_p[my_start + i];
                } else if constexpr (HostMb) {
                    val = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j])[p1_base + static_cast<uint64_t>(rank) * max_elems + i];
                } else {
                    val = reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank])[p1_base + static_cast<uint64_t>(j) * max_elems + i];
                }
                sum += Traits::to_f32(val);
            }
            const T res_val = Traits::from_f32(sum);
            out_p[my_start + i] = res_val;
            if constexpr (HostMb) {
                reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[rank])[p2_base + static_cast<uint64_t>(rank) * max_elems + i] = res_val;
            } else {
                for (uint32_t k = 1u; k < world; ++k) {
                    const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                    reinterpret_cast<G_PTR(T)>(ps->peer_stage_va[j])[p2_base + static_cast<uint64_t>(rank) * max_elems + i] = res_val;
                }
            }
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        __syncthreads();

        if (p2p_barrier_sync(ps, seq2, p2, n_blocks, false)) {
            for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
            return;
        }

        // Phase 3: local All-Gather of reduced peers' piece slices.
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
            uint32_t j_start = 0u, j_end = 0u;
            kir_piece_bounds(args.shard_off[j], args.shard_off[j + 1u], kVec, pi, n_pieces, j_start, j_end);
            const uint32_t j_len = j_end - j_start;
            G_CPTR(T) src = HostMb
                ? (reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[j]) + p2_base + static_cast<uint64_t>(j) * max_elems)
                : (reinterpret_cast<G_CPTR(T)>(ps->peer_stage_va[rank]) + p2_base + static_cast<uint64_t>(j) * max_elems);
            uint32_t done = 0u;
            if (((args.out_va & 15ull) == 0ull) && j_len >= kVec) {
                const uint32_t j_vec = j_len / kVec;
                G_CPTR(uint4) src4 = reinterpret_cast<G_CPTR(uint4)>(src);
                G_PTR(uint4) dst4 = reinterpret_cast<G_PTR(uint4)>(out_p + j_start);
                for (uint32_t vi = gid; vi < j_vec; vi += gstride) dst4[vi] = src4[vi];
                done = j_vec * kVec;
            }
            for (uint32_t i = done + gid; i < j_len; i += gstride) out_p[j_start + i] = src[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Lossless exponent-delta coded Wave32 helpers (`coded_u4`) for BF16 & FP16
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t kir_umin(uint32_t a, uint32_t b) { return (a < b) ? a : b; }
__device__ __forceinline__ uint32_t kir_umax(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

template <bool IsBf16>
__device__ __forceinline__ void kir_coded_u4_encode_wave(
    uint16_t val16,
    uint32_t lane,
    G_PTR(uint32_t) dst_tile) {
    uint32_t sign, exp, mant;
    bool bad;
    if constexpr (IsBf16) {
        sign = (static_cast<uint32_t>(val16) >> 15) & 1u;
        exp = (static_cast<uint32_t>(val16) >> 7) & 0xFFu;
        mant = static_cast<uint32_t>(val16) & 0x7Fu;
        bad = (exp == 0u || exp == 255u);
    } else {
        sign = (static_cast<uint32_t>(val16) >> 15) & 1u;
        exp = (static_cast<uint32_t>(val16) >> 10) & 0x1Fu;
        mant = static_cast<uint32_t>(val16) & 0x3FFu;
        bad = (exp == 0u || exp == 31u);
    }

    const bool any_bad = (static_cast<uint32_t>(__ballot(bad ? 1 : 0)) != 0u);
    uint32_t min_e = exp;
    uint32_t max_e = exp;
    min_e = kir_umin(min_e, hix2_shfl_xor_u32<16>(min_e)); max_e = kir_umax(max_e, hix2_shfl_xor_u32<16>(max_e));
    min_e = kir_umin(min_e, hix2_shfl_xor_u32<8>(min_e));  max_e = kir_umax(max_e, hix2_shfl_xor_u32<8>(max_e));
    min_e = kir_umin(min_e, hix2_shfl_xor_u32<4>(min_e));  max_e = kir_umax(max_e, hix2_shfl_xor_u32<4>(max_e));
    min_e = kir_umin(min_e, hix2_shfl_xor_u32<2>(min_e));  max_e = kir_umax(max_e, hix2_shfl_xor_u32<2>(max_e));
    min_e = kir_umin(min_e, hix2_shfl_xor_u32<1>(min_e));  max_e = kir_umax(max_e, hix2_shfl_xor_u32<1>(max_e));
    const uint32_t delta_e = max_e - min_e;

    const uint32_t max_fit = IsBf16 ? 15u : 7u;
    if (any_bad || delta_e > max_fit) {
        const uint32_t partner = hix2_shfl_xor_u32<1>(static_cast<uint32_t>(val16));
        const uint32_t pair_u32 = static_cast<uint32_t>(val16) | (partner << 16);
        if (lane == 0u) dst_tile[0] = 0xFFFFu;
        if ((lane & 1u) == 0u) dst_tile[1u + (lane >> 1)] = pair_u32;
        return;
    }

    uint32_t mode, n_planes, code;
    if constexpr (IsBf16) {
        mode = (delta_e <= 3u) ? 0u : 1u;
        n_planes = (mode == 0u) ? 10u : 12u;
        code = ((exp - min_e) << 8) | (sign << 7) | mant;
    } else {
        mode = (delta_e <= 3u) ? 0u : 1u;
        n_planes = (mode == 0u) ? 13u : 14u;
        code = ((exp - min_e) << 11) | (sign << 10) | mant;
    }

    uint32_t out_word = 0u;
    constexpr uint32_t kMaxPlanes = IsBf16 ? 12u : 14u;
    #pragma unroll
    for (uint32_t bit = 0u; bit < kMaxPlanes; ++bit) {
        if (bit < n_planes) {
            const uint32_t pw = static_cast<uint32_t>(__ballot((code >> bit) & 1u));
            if (lane == bit) out_word = pw;
        }
    }
    if (lane == 0u) dst_tile[0] = (min_e & 0xFFu) | (mode << 8);
    if (lane < n_planes) dst_tile[1u + lane] = out_word;
}

template <bool IsBf16>
__device__ __forceinline__ uint16_t kir_coded_u4_decode_wave(
    G_CPTR(uint32_t) src_tile,
    uint32_t lane) {
    const uint32_t hdr = src_tile[0];
    const uint32_t base_e = hdr & 0xFFu;
    const uint32_t mode = (hdr >> 8) & 0xFFu;
    if (mode == 0xFFu) {
        const uint32_t w = src_tile[1u + (lane >> 1)];
        return static_cast<uint16_t>((w >> ((lane & 1u) * 16u)) & 0xFFFFu);
    }

    uint32_t n_planes;
    if constexpr (IsBf16) {
        n_planes = (mode == 0u) ? 10u : 12u;
    } else {
        n_planes = (mode == 0u) ? 13u : 14u;
    }
    const uint32_t in_word = (lane < n_planes) ? src_tile[1u + lane] : 0u;
    uint32_t code = 0u;
    constexpr uint32_t kMaxPlanes = IsBf16 ? 12u : 14u;
    #pragma unroll
    for (uint32_t bit = 0u; bit < kMaxPlanes; ++bit) {
        if (bit < n_planes) {
            const uint32_t pw = static_cast<uint32_t>(__shfl(static_cast<int>(in_word), static_cast<int>(bit), 32));
            code |= ((pw >> lane) & 1u) << bit;
        }
    }
    if constexpr (IsBf16) {
        const uint32_t de = (code >> 8) & 0xFu;
        const uint32_t sm = code & 0xFFu;
        const uint32_t sign = (sm >> 7) & 1u;
        const uint32_t mant = sm & 0x7Fu;
        return static_cast<uint16_t>((sign << 15) | ((base_e + de) << 7) | mant);
    } else {
        const uint32_t de = (code >> 11) & 0x7u;
        const uint32_t sm = code & 0x7FFu;
        const uint32_t sign = (sm >> 10) & 1u;
        const uint32_t mant = sm & 0x3FFu;
        return static_cast<uint16_t>((sign << 15) | ((base_e + de) << 10) | mant);
    }
}

__device__ __forceinline__ void kir_store_wave32_u16_vec4(
    G_PTR(uint16_t) dst,
    uint16_t val16,
    uint32_t lane) {
    const uint32_t partner1 = hix2_shfl_xor_u32<1>(static_cast<uint32_t>(val16));
    const uint32_t u32_lo = ((lane & 1u) == 0u)
        ? (static_cast<uint32_t>(val16) | (partner1 << 16))
        : 0u;
    const uint32_t u32_1 = hix2_shfl_xor_u32<2>(u32_lo);
    const uint32_t u32_2 = hix2_shfl_xor_u32<4>(u32_lo);
    const uint32_t u32_3 = hix2_shfl_xor_u32<4>(u32_1);
    if ((lane & 7u) == 0u) {
        const uint4 v4 = { u32_lo, u32_1, u32_2, u32_3 };
        *reinterpret_cast<G_PTR(uint4)>(dst + lane) = v4;
    }
}

template <int DtypeTag, bool HostMb>
__device__ __forceinline__ void kir_p2p_coded_u4_body(const Hix2P2pAllReducePipeArgs& args) {
    static_assert(DtypeTag == 0 || DtypeTag == 2, "coded_u4 requires FP16 (0) or BF16 (2)");
    constexpr bool kIsBf16 = (DtypeTag == 2);
    using Traits = KirElemTraits<DtypeTag>;

    __shared__ uint32_t s_seq_base;
    __shared__ uint32_t s_abort;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = t & 31u;
    const uint32_t wave_id = b * 8u + (t >> 5);
    const uint32_t n_waves = args.n_blocks * 8u;
    const uint32_t gid = b * 256u + t;
    const uint32_t gstride = args.n_blocks * 256u;
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint32_t n_pieces = (args.n_pieces > 0u) ? args.n_pieces : 1u;
    const uint64_t slot_u32s = ps->max_bytes / sizeof(uint32_t);
    const bool out_aligned16 = (args.out_va & 15ull) == 0ull;

    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);

    if (t == 0u) {
        s_seq_base = __atomic_load_n(seq_p, __ATOMIC_ACQUIRE);
        s_abort = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u) ? 1u : 0u;
    }
    __syncthreads();

    if (s_abort != 0u) {
        const uint32_t seq_bail = s_seq_base + 1u;
        if (b == 0u && t == 0u) {
            __atomic_store_n(seq_p, seq_bail, __ATOMIC_RELEASE);
            hix2_p2p_announce_fast<false>(ps, rank, world, seq_bail);
        }
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    const uint32_t seq_base = s_seq_base;
    for (uint32_t pi = 0u; pi < n_pieces; ++pi) {
        const uint32_t seq1 = seq_base + 1u + 2u * pi;
        const uint32_t p1 = seq1 & 1u;
        const uint32_t seq2 = seq1 + 1u;
        const uint32_t p2 = seq2 & 1u;
        const uint64_t p1_base = static_cast<uint64_t>(p1) * world * slot_u32s;
        const uint64_t p2_base = static_cast<uint64_t>(p2) * world * slot_u32s;

        // Phase 1: encode peer shards into coded_u4 tiles (+ exact raw tail after tiles).
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
            uint32_t j_start = 0u, j_end = 0u;
            kir_piece_bounds(args.shard_off[j], args.shard_off[j + 1u], HIX2_CODED_U4_TILE_ELEMS, pi, n_pieces, j_start, j_end);
            const uint32_t j_len = j_end - j_start;
            const uint32_t n_tiles = j_len / HIX2_CODED_U4_TILE_ELEMS;
            const uint32_t tail_off = n_tiles * HIX2_CODED_U4_TILE_ELEMS;
            G_PTR(uint32_t) dst_words = HostMb
                ? (reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[rank]) + p1_base + static_cast<uint64_t>(j) * slot_u32s)
                : (reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[j]) + p1_base + static_cast<uint64_t>(rank) * slot_u32s);
            for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
                const uint16_t v = in_p[j_start + g * HIX2_CODED_U4_TILE_ELEMS + lane];
                kir_coded_u4_encode_wave<kIsBf16>(v, lane, dst_words + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS);
            }
            if (j_len > tail_off) {
                G_PTR(uint16_t) dst_tail = reinterpret_cast<G_PTR(uint16_t)>(
                    dst_words + static_cast<uint64_t>(n_tiles) * HIX2_CODED_U4_TILE_WORDS);
                for (uint32_t i = tail_off + gid; i < j_len; i += gstride) {
                    dst_tail[i - tail_off] = in_p[j_start + i];
                }
            }
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        __syncthreads();

        if (p2p_barrier_sync(ps, seq1, p1, n_blocks, true)) {
            for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
            return;
        }

        // Phase 2: decode peer coded_u4 tiles for local shard `rank`, reduce in fp32,
        // store reduced result to `out_p` (vectorized uint4 when aligned) & re-encode Phase 2.
        uint32_t my_start = 0u, my_end = 0u;
        kir_piece_bounds(args.shard_off[rank], args.shard_off[rank + 1u], HIX2_CODED_U4_TILE_ELEMS, pi, n_pieces, my_start, my_end);
        const uint32_t my_len = my_end - my_start;
        const uint32_t my_tiles = my_len / HIX2_CODED_U4_TILE_ELEMS;
        const uint32_t my_tail_off = my_tiles * HIX2_CODED_U4_TILE_ELEMS;

        for (uint32_t g = wave_id; g < my_tiles; g += n_waves) {
            const uint32_t elem_idx = my_start + g * HIX2_CODED_U4_TILE_ELEMS + lane;
            const uint64_t tile_w_off = static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                uint16_t vj;
                if (j == rank) {
                    vj = in_p[elem_idx];
                } else {
                    G_CPTR(uint32_t) src_w = HostMb
                        ? (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[j]) + p1_base + static_cast<uint64_t>(rank) * slot_u32s)
                        : (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[rank]) + p1_base + static_cast<uint64_t>(j) * slot_u32s);
                    vj = kir_coded_u4_decode_wave<kIsBf16>(src_w + tile_w_off, lane);
                }
                acc += Traits::to_f32(vj);
            }
            const uint16_t res16 = Traits::from_f32(acc);
            if (out_aligned16) {
                kir_store_wave32_u16_vec4(out_p + my_start + g * HIX2_CODED_U4_TILE_ELEMS, res16, lane);
            } else {
                out_p[elem_idx] = res16;
            }
            if constexpr (HostMb) {
                G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[rank]) +
                                        p2_base + static_cast<uint64_t>(rank) * slot_u32s;
                kir_coded_u4_encode_wave<kIsBf16>(res16, lane, dst_w + tile_w_off);
            } else {
                for (uint32_t k = 1u; k < world; ++k) {
                    const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                    G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[j]) +
                                            p2_base + static_cast<uint64_t>(rank) * slot_u32s;
                    kir_coded_u4_encode_wave<kIsBf16>(res16, lane, dst_w + tile_w_off);
                }
            }
        }
        if (my_len > my_tail_off) {
            for (uint32_t i = my_tail_off + gid; i < my_len; i += gstride) {
                float sum = 0.0f;
                for (uint32_t j = 0u; j < world; ++j) {
                    uint16_t vj;
                    if (j == rank) {
                        vj = in_p[my_start + i];
                    } else {
                        G_CPTR(uint32_t) peer_w = HostMb
                            ? (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[j]) + p1_base + static_cast<uint64_t>(rank) * slot_u32s)
                            : (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[rank]) + p1_base + static_cast<uint64_t>(j) * slot_u32s);
                        G_CPTR(uint16_t) peer_tail = reinterpret_cast<G_CPTR(uint16_t)>(
                            peer_w + static_cast<uint64_t>(my_tiles) * HIX2_CODED_U4_TILE_WORDS);
                        vj = peer_tail[i - my_tail_off];
                    }
                    sum += Traits::to_f32(vj);
                }
                const uint16_t res16 = Traits::from_f32(sum);
                out_p[my_start + i] = res16;
                if constexpr (HostMb) {
                    G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[rank]) +
                                            p2_base + static_cast<uint64_t>(rank) * slot_u32s;
                    reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(my_tiles) * HIX2_CODED_U4_TILE_WORDS)[i - my_tail_off] = res16;
                } else {
                    for (uint32_t k = 1u; k < world; ++k) {
                        const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                        G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[j]) +
                                                p2_base + static_cast<uint64_t>(rank) * slot_u32s;
                        reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(my_tiles) * HIX2_CODED_U4_TILE_WORDS)[i - my_tail_off] = res16;
                    }
                }
            }
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        __syncthreads();

        if (p2p_barrier_sync(ps, seq2, p2, n_blocks, false)) {
            for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
            return;
        }

        // Phase 3: decode reduced peer shards into out_p.
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
            uint32_t j_start = 0u, j_end = 0u;
            kir_piece_bounds(args.shard_off[j], args.shard_off[j + 1u], HIX2_CODED_U4_TILE_ELEMS, pi, n_pieces, j_start, j_end);
            const uint32_t j_len = j_end - j_start;
            const uint32_t j_tiles = j_len / HIX2_CODED_U4_TILE_ELEMS;
            const uint32_t j_tail_off = j_tiles * HIX2_CODED_U4_TILE_ELEMS;
            G_CPTR(uint32_t) src_w = HostMb
                ? (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[j]) + p2_base + static_cast<uint64_t>(j) * slot_u32s)
                : (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[rank]) + p2_base + static_cast<uint64_t>(j) * slot_u32s);
            for (uint32_t g = wave_id; g < j_tiles; g += n_waves) {
                const uint16_t vj = kir_coded_u4_decode_wave<kIsBf16>(
                    src_w + static_cast<uint64_t>(g) * HIX2_CODED_U4_TILE_WORDS, lane);
                if (out_aligned16) {
                    kir_store_wave32_u16_vec4(out_p + j_start + g * HIX2_CODED_U4_TILE_ELEMS, vj, lane);
                } else {
                    out_p[j_start + g * HIX2_CODED_U4_TILE_ELEMS + lane] = vj;
                }
            }
            if (j_len > j_tail_off) {
                G_CPTR(uint16_t) src_tail = reinterpret_cast<G_CPTR(uint16_t)>(
                    src_w + static_cast<uint64_t>(j_tiles) * HIX2_CODED_U4_TILE_WORDS);
                for (uint32_t i = j_tail_off + gid; i < j_len; i += gstride) {
                    out_p[j_start + i] = src_tail[i - j_tail_off];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Rotated 6-bit WHT64 one-shot collective (`wht6`) for FP16 / BF16
// ---------------------------------------------------------------------------
template <int Mask>
__device__ __forceinline__ float kir_wht_bfly(float x, uint32_t lane) {
    const float p = hix2_shfl_xor_f32<Mask>(x);
    return ((lane & static_cast<uint32_t>(Mask)) == 0u) ? (x + p) : (p - x);
}

__device__ __forceinline__ void kir_wht64_wave(float& x0, float& x1, uint32_t lane) {
    x0 = kir_wht_bfly<1>(x0, lane);  x1 = kir_wht_bfly<1>(x1, lane);
    x0 = kir_wht_bfly<2>(x0, lane);  x1 = kir_wht_bfly<2>(x1, lane);
    x0 = kir_wht_bfly<4>(x0, lane);  x1 = kir_wht_bfly<4>(x1, lane);
    x0 = kir_wht_bfly<8>(x0, lane);  x1 = kir_wht_bfly<8>(x1, lane);
    x0 = kir_wht_bfly<16>(x0, lane); x1 = kir_wht_bfly<16>(x1, lane);
    const float a = (x0 + x1) * 0.125f;
    const float b = (x0 - x1) * 0.125f;
    x0 = a;
    x1 = b;
}

__device__ __forceinline__ void kir_wht6_encode_wave(
    float x0,
    float x1,
    uint32_t lane,
    G_PTR(uint32_t) dst_tile) {
    kir_wht64_wave(x0, x1, lane);
    const float amax = hix2_wave_max_f32(fmaxf(fabsf(x0), fabsf(x1)));
    const float inv_step = (amax > 0.0f) ? (31.0f / amax) : 0.0f;
    const uint16_t sc_bf16 = hix2_f2bf16_rtne_bits(amax / 31.0f);

    const int32_t q0 = static_cast<int32_t>(fminf(fmaxf(rintf(x0 * inv_step), -31.0f), 31.0f));
    const int32_t q1 = static_cast<int32_t>(fminf(fmaxf(rintf(x1 * inv_step), -31.0f), 31.0f));
    const uint32_t code = static_cast<uint32_t>(q0 + 31) | (static_cast<uint32_t>(q1 + 31) << 6);

    uint32_t out_word = 0u;
    #pragma unroll
    for (uint32_t bit = 0u; bit < 12u; ++bit) {
        const uint32_t pw = static_cast<uint32_t>(__ballot((code >> bit) & 1u));
        if (lane == bit) out_word = pw;
    }
    if (lane == 0u) dst_tile[0] = static_cast<uint32_t>(sc_bf16);
    if (lane < 12u) dst_tile[1u + lane] = out_word;
}

__device__ __forceinline__ void kir_wht6_decode_wave(
    G_CPTR(uint32_t) src_tile,
    uint32_t lane,
    float& out_x0,
    float& out_x1) {
    const uint16_t sc_bf16 = static_cast<uint16_t>(src_tile[0] & 0xFFFFu);
    const float sc = hix2_bf16_bits2f(sc_bf16);
    const uint32_t in_word = (lane < 12u) ? src_tile[1u + lane] : 0u;
    uint32_t code = 0u;
    #pragma unroll
    for (uint32_t bit = 0u; bit < 12u; ++bit) {
        const uint32_t pw = static_cast<uint32_t>(__shfl(static_cast<int>(in_word), static_cast<int>(bit), 32));
        code |= ((pw >> lane) & 1u) << bit;
    }
    const int32_t q0 = static_cast<int32_t>(code & 63u) - 31;
    const int32_t q1 = static_cast<int32_t>((code >> 6) & 63u) - 31;
    float x0 = static_cast<float>(q0) * sc;
    float x1 = static_cast<float>(q1) * sc;
    kir_wht64_wave(x0, x1, lane);
    out_x0 = x0;
    out_x1 = x1;
}

template <int DtypeTag, bool HostMb>
__device__ __forceinline__ void kir_p2p_wht6_body(const Hix2P2pAllReducePipeArgs& args) {
    static_assert(DtypeTag == 0 || DtypeTag == 2, "wht6 requires FP16 (0) or BF16 (2)");
    using Traits = KirElemTraits<DtypeTag>;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_abort;

    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(args.p2p_state_va);
    G_CPTR(uint16_t) in_p = reinterpret_cast<G_CPTR(uint16_t)>(args.in_va);
    G_PTR(uint16_t) out_p = reinterpret_cast<G_PTR(uint16_t)>(args.out_va);

    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const uint32_t b = static_cast<uint32_t>(blockIdx.x);
    const uint32_t lane = t & 31u;
    const uint32_t wave_id = b * 8u + (t >> 5);
    const uint32_t n_waves = args.n_blocks * 8u;
    const uint32_t gid = b * 256u + t;
    const uint32_t gstride = args.n_blocks * 256u;
    const uint32_t n = args.n_elems;
    const uint32_t n_blocks = args.n_blocks;
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t slot_u32s = ps->max_bytes / sizeof(uint32_t);
    const bool out_aligned16 = (args.out_va & 15ull) == 0ull;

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

    const uint64_t p1_base = static_cast<uint64_t>(p1) * world * slot_u32s;
    const uint32_t n_tiles = n / HIX2_WHT6_TILE_ELEMS;
    const uint32_t tail_off = n_tiles * HIX2_WHT6_TILE_ELEMS;

    // Phase 1: WHT64-encode full 64-element tiles (+ exact raw tail).
    // Note: in !HostMb mode we write to all targets including local `rank` so every rank
    // runs the identical `0..world-1` decode reduction and stays 0-ULP consistent across ranks.
    for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
        const uint32_t base = g * HIX2_WHT6_TILE_ELEMS;
        const float x0 = Traits::to_f32(in_p[base + lane]);
        const float x1 = Traits::to_f32(in_p[base + 32u + lane]);
        const uint64_t tile_w_off = static_cast<uint64_t>(g) * HIX2_WHT6_TILE_WORDS;
        if constexpr (HostMb) {
            G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[rank]) +
                                    p1_base + static_cast<uint64_t>(rank) * slot_u32s;
            kir_wht6_encode_wave(x0, x1, lane, dst_w + tile_w_off);
        } else {
            for (uint32_t k = 0u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[j]) +
                                        p1_base + static_cast<uint64_t>(rank) * slot_u32s;
                kir_wht6_encode_wave(x0, x1, lane, dst_w + tile_w_off);
            }
        }
    }
    if (n > tail_off) {
        if constexpr (HostMb) {
            G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[rank]) +
                                    p1_base + static_cast<uint64_t>(rank) * slot_u32s;
            G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(n_tiles) * HIX2_WHT6_TILE_WORDS);
            for (uint32_t i = tail_off + gid; i < n; i += gstride) dst_t[i - tail_off] = in_p[i];
        } else {
            for (uint32_t k = 1u; k < world; ++k) {
                const uint32_t j = (rank + k < world) ? (rank + k) : (rank + k - world);
                G_PTR(uint32_t) dst_w = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_stage_va[j]) +
                                        p1_base + static_cast<uint64_t>(rank) * slot_u32s;
                G_PTR(uint16_t) dst_t = reinterpret_cast<G_PTR(uint16_t)>(dst_w + static_cast<uint64_t>(n_tiles) * HIX2_WHT6_TILE_WORDS);
                for (uint32_t i = tail_off + gid; i < n; i += gstride) dst_t[i - tail_off] = in_p[i];
            }
        }
    }
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();

    if (p2p_barrier_sync(ps, seq1, p1, n_blocks, true)) {
        for (uint32_t i = gid; i < n; i += gstride) out_p[i] = in_p[i];
        return;
    }

    // Phase 2: decode and accumulate all ranks in deterministic ascending rank order 0..world-1.
    for (uint32_t g = wave_id; g < n_tiles; g += n_waves) {
        const uint32_t base = g * HIX2_WHT6_TILE_ELEMS;
        const uint64_t tile_w_off = static_cast<uint64_t>(g) * HIX2_WHT6_TILE_WORDS;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t j = 0u; j < world; ++j) {
            G_CPTR(uint32_t) src_w = HostMb
                ? (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[j]) + p1_base + static_cast<uint64_t>(j) * slot_u32s)
                : (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[rank]) + p1_base + static_cast<uint64_t>(j) * slot_u32s);
            float d0 = 0.0f, d1 = 0.0f;
            kir_wht6_decode_wave(src_w + tile_w_off, lane, d0, d1);
            acc0 += d0;
            acc1 += d1;
        }
        const uint16_t r0 = Traits::from_f32(acc0);
        const uint16_t r1 = Traits::from_f32(acc1);
        if (out_aligned16) {
            kir_store_wave32_u16_vec4(out_p + base, r0, lane);
            kir_store_wave32_u16_vec4(out_p + base + 32u, r1, lane);
        } else {
            out_p[base + lane] = r0;
            out_p[base + 32u + lane] = r1;
        }
    }
    if (n > tail_off) {
        for (uint32_t i = tail_off + gid; i < n; i += gstride) {
            float sum = 0.0f;
            for (uint32_t j = 0u; j < world; ++j) {
                uint16_t vj;
                if (!HostMb && j == rank) {
                    vj = in_p[i];
                } else {
                    G_CPTR(uint32_t) src_w = HostMb
                        ? (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[j]) + p1_base + static_cast<uint64_t>(j) * slot_u32s)
                        : (reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_stage_va[rank]) + p1_base + static_cast<uint64_t>(j) * slot_u32s);
                    G_CPTR(uint16_t) src_t = reinterpret_cast<G_CPTR(uint16_t)>(src_w + static_cast<uint64_t>(n_tiles) * HIX2_WHT6_TILE_WORDS);
                    vj = src_t[i - tail_off];
                }
                sum += Traits::to_f32(vj);
            }
            out_p[i] = Traits::from_f32(sum);
        }
    }
}

// Standalone mHC executes four FP32 FMAs, then rounds the result to
// half. Prevent LLVM selecting a directly half-rounded v_fma_mixlo.
__device__ __forceinline__ void kir_mhc_f32_boundary(float& a, float& b, float& c, float& d) {
    asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
}
