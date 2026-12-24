#pragma once

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_epilogue.h"
#include "hix2_kir_sched.h"
#include "hix2_rdna.h"
#include "hix2_wmma.h"
#include "hix2_kir_tiles.h"
#include "common/hix2_quant_abi.h"

namespace hix2_kir {

inline constexpr int kV6SchedValu = 0x0002;
inline constexpr int kV6SchedWmma = 0x0008;
inline constexpr int kV6SchedDsRead = 0x0100;
inline constexpr int kV6SchedMma = kTargetArch.has_wmma_f16 ? kV6SchedWmma : kV6SchedValu;

template <int HighPrio = 1>
struct V6SetPrioScope {
    __device__ __forceinline__ V6SetPrioScope() {
#if defined(HIX2_RDNA)
        if constexpr (HighPrio > 0) {
            __builtin_amdgcn_s_setprio(static_cast<short>(HighPrio));
        }
#endif
    }
    __device__ __forceinline__ ~V6SetPrioScope() {
#if defined(HIX2_RDNA)
        if constexpr (HighPrio > 0) {
            __builtin_amdgcn_s_setprio(0);
        }
#endif
    }
    V6SetPrioScope(const V6SetPrioScope&) = delete;
    V6SetPrioScope& operator=(const V6SetPrioScope&) = delete;
};

template <int Mask, int Count, int SyncId = 1>
__device__ __forceinline__ void v6_sched_group() {
#if defined(HIX2_RDNA)
    __builtin_amdgcn_sched_group_barrier(Mask, Count, SyncId);
#endif
}

// Pass 1 (non-SoA / mixed CIDs / cb3): cooperative Wave32 tile decode into row-major int8[ns, K].
__device__ __forceinline__ void kir_v6_decode_to_i8_nosoa_impl(Hix2V6DecodeToI8Args args) {
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_local = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t n_kt = args.n_kt;
    const uint32_t n_rt = (args.ns + 15u) >> 4;
    if (tile_local >= n_rt * n_kt) return;

    const uint32_t rt_local = tile_local / n_kt;
    const uint32_t kt = tile_local - rt_local * n_kt;
    const uint32_t rt = (args.r0 >> 4) + rt_local;
    const uint32_t tid_tile = rt * n_kt + kt;

    G_CPTR(uint32_t) tile_off = reinterpret_cast<G_CPTR(uint32_t)>(desc->tile_off_va);
    G_CPTR(uint8_t) tile_cid = reinterpret_cast<G_CPTR(uint8_t)>(desc->tile_cid_va);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);

    const uint32_t off = tile_off[tid_tile];
    const int cid = static_cast<int>(tile_cid[tid_tile]);
    uint32_t q0 = 0u;
    uint32_t q1 = 0u;
    hix2_v6_decode_tile_coop_w32<false, true>(desc, codes + off, cid, lane, q0, q1);

    const uint32_t row_local = rt_local * 16u + (lane >> 1);
    if (row_local < args.ns) {
        const uint32_t K = n_kt * 16u;
        const uint32_t col = kt * 16u + (lane & 1u) * 8u;
        G_PTR(uint2) dst = reinterpret_cast<G_PTR(uint2)>(
            args.out_i8_va + static_cast<uint64_t>(row_local) * K + col);
        *dst = make_uint2(q0, q1);
    }
}

// Pass 1 (SoA uniform non-plain8): 1 thread per 16x16 tile, coalesced across kt -> int8[ns, K].
__device__ __forceinline__ void kir_v6_decode_to_i8_soa_impl(Hix2V6DecodeToI8Args args) {
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    const uint32_t tile_local = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t n_kt = args.n_kt;
    const uint32_t n_rt = (args.ns + 15u) >> 4;
    if (tile_local >= n_rt * n_kt) return;

    const uint32_t rt_local = tile_local / n_kt;
    const uint32_t kt = tile_local - rt_local * n_kt;
    const uint32_t rt = (args.r0 >> 4) + rt_local;
    const uint32_t K = n_kt * 16u;
    const uint32_t rem_rows = args.ns - rt_local * 16u;
    G_PTR(int8_t) out_base = reinterpret_cast<G_PTR(int8_t)>(args.out_i8_va)
        + static_cast<uint64_t>(rt_local * 16u) * K
        + static_cast<uint64_t>(kt) * 16u;

    hix2_v6_visit_slice_soa<16, false, true, false>(
        desc,
        static_cast<int>(rt),
        static_cast<int>(kt),
        static_cast<int>(n_kt),
        0,
        [&](int r_sub, uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) __attribute__((always_inline)) {
            if (static_cast<uint32_t>(r_sub) < rem_rows) {
                G_PTR(uint4) dst = reinterpret_cast<G_PTR(uint4)>(
                    out_base + static_cast<uint64_t>(r_sub) * K);
                *dst = make_uint4(q0, q1, q2, q3);
            }
        });
}

// Pass 1 (SoA cooperative Wave32): 1 Wave32 per 16x16 tile -> row-major int8[ns, K].
__device__ __forceinline__ void kir_v6_decode_to_i8_soa_coop_impl(Hix2V6DecodeToI8Args args) {
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.desc_va);
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_local = static_cast<uint32_t>(blockIdx.x) * 8u + wave;
    const uint32_t n_kt = args.n_kt;
    const uint32_t n_rt = (args.ns + 15u) >> 4;
    if (tile_local >= n_rt * n_kt) return;

    const uint32_t rt_local = tile_local / n_kt;
    const uint32_t kt = tile_local - rt_local * n_kt;
    const uint32_t rt = (args.r0 >> 4) + rt_local;
    const uint32_t nw = desc->n_words;
    const int cid = desc->uniform_cid;
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    G_CPTR(uint32_t) tile_ptr = codes + (static_cast<size_t>(rt) * nw) * n_kt + kt;

    uint32_t q0 = 0u;
    uint32_t q1 = 0u;
    hix2_v6_decode_tile_coop_w32_strided<false, true>(desc, tile_ptr, n_kt, cid, lane, q0, q1);

    const uint32_t row_local = rt_local * 16u + (lane >> 1);
    if (row_local < args.ns) {
        const uint32_t K = n_kt * 16u;
        const uint32_t col = kt * 16u + (lane & 1u) * 8u;
        G_PTR(uint2) dst = reinterpret_cast<G_PTR(uint2)>(
            args.out_i8_va + static_cast<uint64_t>(row_local) * K + col);
        *dst = make_uint2(q0, q1);
    }
}

// Pass 2: 64x128x64 Wave32 large-M GEMM consuming cached int8 W[ns, K] + int8 X[M, K].
// RDNA2 uses v_dot4c_i32_i8 (sdot4_i8) with XOR-swizzled conflict-free LDS.
// RDNA3 uses v_wmma_i32_16x16x16_iu8_w32 (hix2_wmma_i32_s8).
template <bool HAS_BLK_SCALE, bool SPLIT_K>
__device__ __forceinline__ void kir_v6_pf_dot4_64x128x64_impl(Hix2V6PfDot4Args args) {
    const int M = static_cast<int>(args.M);
    const int N = static_cast<int>(args.ns);
    const int K = static_cast<int>(args.K);
    const int tiles_m = (M + 63) >> 6;
    const int tiles_n = (N + 127) >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    if (bid >= tiles_m * tiles_n) return;

    // kGroupM serpentine CTA swizzle for L2/L3 reuse of both A and W tiles.
    constexpr int kGroupM = kTargetArch.default_rast_m(8, 4);
    const int group_blocks = kGroupM * tiles_n;
    const int group_id = bid / group_blocks;
    const int id_in_group = bid - group_id * group_blocks;
    const int first_bm = group_id * kGroupM;
    const int gm = (tiles_m - first_bm < kGroupM) ? (tiles_m - first_bm) : kGroupM;
    const int bm = first_bm + (id_in_group % gm);
    const int col_in_gm = id_in_group / gm;
    const int bn = ((bm & 1) == 0) ? col_in_gm : (tiles_n - 1 - col_in_gm);
    const int m_base = bm * 64;
    const int n_base = bn * 128;

    const int n_k64 = (K + 63) >> 6;
    int kt0 = 0;
    int kt1 = n_k64;
    if constexpr (SPLIT_K) {
        const int sk = static_cast<int>(args.split_k);
        const int ks = static_cast<int>(blockIdx.z);
        const int k_per = (n_k64 + sk - 1) / sk;
        kt0 = ks * k_per;
        const int kt1_raw = kt0 + k_per;
        kt1 = (kt1_raw < n_k64) ? kt1_raw : n_k64;
    }
    if (kt0 >= kt1) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    G_CPTR(int8_t) x_q = reinterpret_cast<G_CPTR(int8_t)>(args.x_q_va);
    G_CPTR(int8_t) w_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.w_i8_va);

    const int a_row_l = tid >> 2;
    const int a_k4 = tid & 3;
    const int a_row_g = m_base + a_row_l;
    const bool a_valid = (a_row_g < M);

    const int w_row_l0 = tid >> 2;
    const int w_row_l1 = w_row_l0 + 64;
    const int w_k4 = tid & 3;
    const int w_row_g0 = n_base + w_row_l0;
    const int w_row_g1 = n_base + w_row_l1;
    const bool w_valid0 = (w_row_g0 < N);
    const bool w_valid1 = (w_row_g1 < N);

    // Single-use W_i8 (tiles_m == 1) bypasses MALL/L3 via compiler-tracked raw_buffer_load
    // DLC-only (preserving L2 coalescing & async vmcnt overlap without serializing vmcnt(0)).
    // Views > 4 GiB-1 fail the checked byte bound and fall back cleanly to cached global loads.
    // Construct __amdgpu_buffer_rsrc_t directly (Clang 24 rejects `{}` brace-init on it).
    const bool want_w_dlc = (tiles_m == 1) && (kTargetArch.l3_infinity_cache_mb > 0);
    kir_gl<int8_t, 1, 1, -1, -1, false> g_w_i8(
        w_i8, 1u, 1u, static_cast<uint32_t>(N), static_cast<uint32_t>(K));
    uint64_t w_total_bytes = 0ull;
    const bool w_dlc_sr = want_w_dlc &&
                          g_w_i8.checked_total_bytes(w_total_bytes) &&
                          (w_total_bytes > 0ull) &&
                          (w_total_bytes <= decltype(g_w_i8)::kMaxBufferRsrcBytes);
    const auto w_srsrc = kir_uniform_srsrc(
        w_dlc_sr ? reinterpret_cast<uint64_t>(w_i8) : 0ull,
        w_dlc_sr ? static_cast<uint32_t>(w_total_bytes) : 0u);
    auto load_w_u4 = [&](int row_g, int col_k) __attribute__((always_inline)) -> uint4 {
        const uint64_t byte_off = static_cast<uint64_t>(row_g) * static_cast<uint64_t>(K) + static_cast<uint64_t>(col_k);
        if (w_dlc_sr) {
            const kir_u32x4 q = kir_raw_buffer_load_b128<KirCoherency::BYPASS_MALL_KEEP_L2>(
                w_srsrc, static_cast<uint32_t>(byte_off));
            return make_uint4(q[0], q[1], q[2], q[3]);
        }
        return *reinterpret_cast<G_CPTR(uint4)>(w_i8 + byte_off);
    };

    auto prefetch_k64 = [&](int kt64, uint4& av, uint4& wv0, uint4& wv1) __attribute__((always_inline)) {
        const int ka = kt64 * 64 + a_k4 * 16;
        if (a_valid && ka < K) {
            av = *reinterpret_cast<G_CPTR(uint4)>(x_q + static_cast<uint64_t>(a_row_g) * K + ka);
        } else {
            av = make_uint4(0u, 0u, 0u, 0u);
        }
        const int kw = kt64 * 64 + w_k4 * 16;
        if (w_valid0 && kw < K) {
            wv0 = load_w_u4(w_row_g0, kw);
        } else {
            wv0 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_valid1 && kw < K) {
            wv1 = load_w_u4(w_row_g1, kw);
        } else {
            wv1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(args.blk_scale_va) : nullptr;
    const int n_blk = HAS_BLK_SCALE ? static_cast<int>(args.n_blk) : 1;
    const int k64_per_blk = HAS_BLK_SCALE ? static_cast<int>(args.blk_k >> 6) : 1;
    int blk_idx = HAS_BLK_SCALE ? (kt0 / k64_per_blk) : 0;
    int next_blk_k64 = HAS_BLK_SCALE ? ((blk_idx + 1) * k64_per_blk) : 0;

#if defined(HIX2_RDNA3)
    __shared__ uint32_t sA_w[64][16];
    __shared__ uint32_t sW_w[128][16];

    auto store_lds = [&](const uint4& av, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        const int sa_off = (a_k4 ^ (a_row_l & 3)) << 2;
        *reinterpret_cast<uint4*>(&sA_w[a_row_l][sa_off]) = av;
        const int sw_off0 = (w_k4 ^ (w_row_l0 & 3)) << 2;
        *reinterpret_cast<uint4*>(&sW_w[w_row_l0][sw_off0]) = wv0;
        const int sw_off1 = (w_k4 ^ (w_row_l1 & 3)) << 2;
        *reinterpret_cast<uint4*>(&sW_w[w_row_l1][sw_off1]) = wv1;
    };

    uint4 a_pref, w_pref0, w_pref1;
    prefetch_k64(kt0, a_pref, w_pref0, w_pref1);
    store_lds(a_pref, w_pref0, w_pref1);
    __syncthreads();

    hix2_i32x8 acc[2][2];
    float facc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (HAS_BLK_SCALE) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) facc[mi][ni][i] = 0.0f;
            }
        }
    }

    const int l16 = lane & 15;
    const int sw_l16 = l16 & 3;
    const int m0_w = wm * 32 + l16;
    const int n0_w = wn * 32 + l16;

    for (int kt64 = kt0; kt64 < kt1; ++kt64) {
        const bool has_next = (kt64 + 1 < kt1);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref0, w_pref1);
        }

        {
            KirSetPrioScope<1> prio_wmma;
            #pragma nounroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k_off = (kk ^ sw_l16) << 2;
                const uint4 av0 = *reinterpret_cast<const uint4*>(&sA_w[m0_w + 0][k_off]);
                const uint4 av1 = *reinterpret_cast<const uint4*>(&sA_w[m0_w + 16][k_off]);
                const uint4 wv0 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 0][k_off]);
                const uint4 wv1 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 16][k_off]);
                const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                kir_sched_group<kir_sched_mask::kDsRead, 4, 1>();
                acc[0][0] = hix2_wmma_i32_s8(a0, b0, acc[0][0]);
                acc[0][1] = hix2_wmma_i32_s8(a0, b1, acc[0][1]);
                acc[1][0] = hix2_wmma_i32_s8(a1, b0, acc[1][0]);
                acc[1][1] = hix2_wmma_i32_s8(a1, b1, acc[1][1]);
                kir_sched_group<kir_mma_sched_mask(), 4, 1>();
            }
        }

        if constexpr (HAS_BLK_SCALE) {
            if ((kt64 + 1 == next_blk_k64) || !has_next) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
                    const float bs = (col < N)
                        ? hix2_h_bits2f(blk_scale[static_cast<uint64_t>(col) * n_blk + blk_idx])
                        : 0.0f;
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            facc[mi][ni][i] += static_cast<float>(acc[mi][ni][i]) * bs;
                        }
                        acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
                    }
                }
                blk_idx += 1;
                next_blk_k64 += k64_per_blk;
            }
        }

        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref0, w_pref1);
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(M) * args.out_stride;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = m_base + wm * 32 + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            const float val = HAS_BLK_SCALE ? facc[mi][ni][i] : static_cast<float>(acc[mi][ni][i]);
                            part[static_cast<uint64_t>(row) * args.out_stride + col] = val;
                        }
                    }
                }
            }
        }
    } else {
        const bool apply_rs = (args.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
        const bool out_f32 = (args.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(args.row_scale_va);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
            if (col < N) {
                const float rs = (apply_rs && row_scale != nullptr) ? row_scale[col] : 1.0f;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = m_base + wm * 32 + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            const float xs = (x_sc != nullptr) ? x_sc[row] : 1.0f;
                            const float raw = HAS_BLK_SCALE ? facc[mi][ni][i] : static_cast<float>(acc[mi][ni][i]);
                            const float prod = raw * (rs * xs);
                            const uint64_t off = static_cast<uint64_t>(row) * args.out_stride + col;
                            if (out_f32) {
                                reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                            } else {
                                reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                            }
                        }
                    }
                }
            }
        }
    }
#else
    // RDNA2 (gfx1030): conflict-free XOR-swizzled sA[16][64] + sW[16][128] (12 KiB LDS) + sdot4_i8.
    __shared__ uint32_t sA[16][64];
    __shared__ uint32_t sW[16][128];

    auto swz_idx = [](int kk, int idx) __attribute__((always_inline)) -> int {
        return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3);
    };

    const int swz_0 = (((a_row_l >> 2) ^ (a_k4 << 1)) << 2) | (a_row_l & 3);

    auto store_lds = [&](const uint4& av, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        const int ka0 = a_k4 * 4;
        sA[ka0 + 0][swz_0] = av.x;
        sA[ka0 + 1][swz_0] = av.y;
        sA[ka0 + 2][swz_0] = av.z;
        sA[ka0 + 3][swz_0] = av.w;
        sW[ka0 + 0][swz_0] = wv0.x;
        sW[ka0 + 1][swz_0] = wv0.y;
        sW[ka0 + 2][swz_0] = wv0.z;
        sW[ka0 + 3][swz_0] = wv0.w;
        sW[ka0 + 0][swz_0 + 64] = wv1.x;
        sW[ka0 + 1][swz_0 + 64] = wv1.y;
        sW[ka0 + 2][swz_0 + 64] = wv1.z;
        sW[ka0 + 3][swz_0 + 64] = wv1.w;
    };

    uint4 a_pref, w_pref0, w_pref1;
    prefetch_k64(kt0, a_pref, w_pref0, w_pref1);
    store_lds(a_pref, w_pref0, w_pref1);
    __syncthreads();

    int tmp[4][8];
    float facc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            tmp[r][c] = 0;
            if constexpr (HAS_BLK_SCALE) facc[r][c] = 0.0f;
        }
    }

    const int lm = lane & 7;
    const int ln = lane >> 3;
    const int m_lds = wm * 32 + lm * 4;
    const int n_lds0 = wn * 32 + ln * 8;
    const int n_lds1 = n_lds0 + 4;

    for (int kt64 = kt0; kt64 < kt1; ++kt64) {
        const bool has_next = (kt64 + 1 < kt1);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref0, w_pref1);
        }

        // Wave32 scheduled sdot4 loop: boost compute window with SOPP s_setprio(1) and pin
        // DS_READ (3x b128) : VALU (32x sdot4) issue ratio so prefetch_k64 overlaps kt64+1.
        {
            KirSetPrioScope<1> prio_sdot;
            #pragma unroll 4
            for (int kk = 0; kk < 16; ++kk) {
                const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sA[kk][swz_idx(kk, m_lds)]);
                const uint4 wr0 = *reinterpret_cast<const uint4*>(&sW[kk][swz_idx(kk, n_lds0)]);
                const uint4 wr1 = *reinterpret_cast<const uint4*>(&sW[kk][swz_idx(kk, n_lds1)]);
                kir_sched_group<kir_sched_mask::kDsRead, 3, 1>();
                const int av[4] = {
                    static_cast<int>(ar_cur.x), static_cast<int>(ar_cur.y),
                    static_cast<int>(ar_cur.z), static_cast<int>(ar_cur.w),
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][0] = sdot4_i8(static_cast<int>(wr0.x), av[r], tmp[r][0]);
                    tmp[r][1] = sdot4_i8(static_cast<int>(wr0.y), av[r], tmp[r][1]);
                    tmp[r][2] = sdot4_i8(static_cast<int>(wr0.z), av[r], tmp[r][2]);
                    tmp[r][3] = sdot4_i8(static_cast<int>(wr0.w), av[r], tmp[r][3]);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][4] = sdot4_i8(static_cast<int>(wr1.x), av[r], tmp[r][4]);
                    tmp[r][5] = sdot4_i8(static_cast<int>(wr1.y), av[r], tmp[r][5]);
                    tmp[r][6] = sdot4_i8(static_cast<int>(wr1.z), av[r], tmp[r][6]);
                    tmp[r][7] = sdot4_i8(static_cast<int>(wr1.w), av[r], tmp[r][7]);
                }
                kir_sched_group<kir_mma_sched_mask(), 32, 1>();
            }
        }

        if constexpr (HAS_BLK_SCALE) {
            if ((kt64 + 1 == next_blk_k64) || !has_next) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = n_base + wn * 32 + ln * 8 + c;
                    const float bs = (col < N)
                        ? hix2_h_bits2f(blk_scale[static_cast<uint64_t>(col) * n_blk + blk_idx])
                        : 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        facc[r][c] += static_cast<float>(tmp[r][c]) * bs;
                        tmp[r][c] = 0;
                    }
                }
                blk_idx += 1;
                next_blk_k64 += k64_per_blk;
            }
        }

        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref0, w_pref1);
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(M) * args.out_stride;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = m_base + wm * 32 + lm * 4 + r;
            if (row < M) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = n_base + wn * 32 + ln * 8 + c;
                    if (col < N) {
                        const float val = HAS_BLK_SCALE ? facc[r][c] : static_cast<float>(tmp[r][c]);
                        part[static_cast<uint64_t>(row) * args.out_stride + col] = val;
                    }
                }
            }
        }
    } else {
        const bool apply_rs = (args.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
        const bool out_f32 = (args.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(args.row_scale_va);
        float rs_c[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int col = n_base + wn * 32 + ln * 8 + c;
            rs_c[c] = (apply_rs && row_scale != nullptr && col < N) ? row_scale[col] : 1.0f;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = m_base + wm * 32 + lm * 4 + r;
            if (row < M) {
                const float xs = (x_sc != nullptr) ? x_sc[row] : 1.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = n_base + wn * 32 + ln * 8 + c;
                    if (col < N) {
                        const float raw = HAS_BLK_SCALE ? facc[r][c] : static_cast<float>(tmp[r][c]);
                        const kir_epilogue_chain<KirEpiScale> epi{{rs_c[c] * xs}, {}};
                        if (out_f32) {
                            kir_epilogue_store_f32(
                                epi, reinterpret_cast<G_PTR(float)>(args.out_va), args.out_stride, row, col, raw);
                        } else {
                            kir_epilogue_store_f16(
                                epi, reinterpret_cast<G_PTR(uint16_t)>(args.out_va), args.out_stride, row, col, raw);
                        }
                    }
                }
            }
        }
    }
#endif
}

// Pass 2 (MoE prefill): 32x128x64 Wave32 GEMM consuming cached int8 W[ns, K] + int8 X[M, K].
// Exact match for EP=8 DeepSeek-V4.1 expected tokens/expert (2048 * 6 / 384 = 32, zero wasted M-lanes).
// 256 threads (2x4 Wave32 layout: 16x32 output/wave).
// RDNA1/2: 10 KiB conflict-free XOR-swizzled sA[16][32] + sW[16][128] + sdot4_i8 (tmp[4][4] = 16 VGPRs).
// RDNA3: 10 KiB sA_w[32][16] + sW_w[128][16] + v_wmma_i32_16x16x16_iu8_w32 (acc[2] = 16 VGPRs).
template <bool HAS_BLK_SCALE, bool SPLIT_K>
__device__ __forceinline__ void kir_v6_pf_dot4_32x128x64_impl(Hix2V6PfDot4Args args) {
    const int M = static_cast<int>(args.M);
    const int N = static_cast<int>(args.ns);
    const int K = static_cast<int>(args.K);
    const int tiles_m = (M + 31) >> 5;
    const int tiles_n = (N + 127) >> 7;
    const int bid = static_cast<int>(blockIdx.x);
    if (bid >= tiles_m * tiles_n) return;

    // kGroupM serpentine CTA swizzle for L2/L3 reuse when tiles_m > 1 (collapses to bn=bid when tiles_m==1).
    constexpr int kGroupM = kTargetArch.default_rast_m(8, 4);
    const int group_blocks = kGroupM * tiles_n;
    const int group_id = bid / group_blocks;
    const int id_in_group = bid - group_id * group_blocks;
    const int first_bm = group_id * kGroupM;
    const int gm = (tiles_m - first_bm < kGroupM) ? (tiles_m - first_bm) : kGroupM;
    const int bm = first_bm + (id_in_group % gm);
    const int col_in_gm = id_in_group / gm;
    const int bn = ((bm & 1) == 0) ? col_in_gm : (tiles_n - 1 - col_in_gm);
    const int m_base = bm * 32;
    const int n_base = bn * 128;

    const int n_k64 = (K + 63) >> 6;
    int kt0 = 0;
    int kt1 = n_k64;
    if constexpr (SPLIT_K) {
        const int sk = static_cast<int>(args.split_k);
        const int ks = static_cast<int>(blockIdx.z);
        const int k_per = (n_k64 + sk - 1) / sk;
        kt0 = ks * k_per;
        const int kt1_raw = kt0 + k_per;
        kt1 = (kt1_raw < n_k64) ? kt1_raw : n_k64;
    }
    if (kt0 >= kt1) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2; // 0..1 (16 M-rows/wave)
    const int wn = wave & 3;  // 0..3 (32 N-cols/wave)

    G_CPTR(int8_t) x_q = reinterpret_cast<G_CPTR(int8_t)>(args.x_q_va);
    G_CPTR(int8_t) w_i8 = reinterpret_cast<G_CPTR(int8_t)>(args.w_i8_va);

    // A[32, 64] = 128 uint4 loads (tid < 128); W[128, 64] = 512 uint4 loads (2 per thread).
    const int a_row_l = tid >> 2;
    const int a_k4 = tid & 3;
    const int a_row_g = m_base + a_row_l;
    const bool a_active = (tid < 128);
    const bool a_valid = a_active && (a_row_g < M);

    const int w_row_l0 = tid >> 2;
    const int w_row_l1 = w_row_l0 + 64;
    const int w_k4 = tid & 3;
    const int w_row_g0 = n_base + w_row_l0;
    const int w_row_g1 = n_base + w_row_l1;
    const bool w_valid0 = (w_row_g0 < N);
    const bool w_valid1 = (w_row_g1 < N);

    // Single-use weight streaming (tiles_m == 1) bypasses MALL/L3 via DLC-only raw_buffer_load_b128.
    const bool want_w_dlc = (tiles_m == 1) && (kTargetArch.l3_infinity_cache_mb > 0);
    kir_gl<int8_t, 1, 1, -1, -1, false> g_w_i8(
        w_i8, 1u, 1u, static_cast<uint32_t>(N), static_cast<uint32_t>(K));
    uint64_t w_total_bytes = 0ull;
    const bool w_dlc_sr = want_w_dlc &&
                          g_w_i8.checked_total_bytes(w_total_bytes) &&
                          (w_total_bytes > 0ull) &&
                          (w_total_bytes <= decltype(g_w_i8)::kMaxBufferRsrcBytes);
    const auto w_srsrc = kir_uniform_srsrc(
        w_dlc_sr ? reinterpret_cast<uint64_t>(w_i8) : 0ull,
        w_dlc_sr ? static_cast<uint32_t>(w_total_bytes) : 0u);
    auto load_w_u4 = [&](int row_g, int col_k) __attribute__((always_inline)) -> uint4 {
        const uint64_t byte_off = static_cast<uint64_t>(row_g) * static_cast<uint64_t>(K) + static_cast<uint64_t>(col_k);
        if (w_dlc_sr) {
            const kir_u32x4 q = kir_raw_buffer_load_b128<KirCoherency::BYPASS_MALL_KEEP_L2>(
                w_srsrc, static_cast<uint32_t>(byte_off));
            return make_uint4(q[0], q[1], q[2], q[3]);
        }
        return *reinterpret_cast<G_CPTR(uint4)>(w_i8 + byte_off);
    };

    auto prefetch_k64 = [&](int kt64, uint4& av, uint4& wv0, uint4& wv1) __attribute__((always_inline)) {
        const int ka = kt64 * 64 + a_k4 * 16;
        if (a_valid && ka < K) {
            av = *reinterpret_cast<G_CPTR(uint4)>(x_q + static_cast<uint64_t>(a_row_g) * K + ka);
        } else {
            av = make_uint4(0u, 0u, 0u, 0u);
        }
        const int kw = kt64 * 64 + w_k4 * 16;
        if (w_valid0 && kw < K) {
            wv0 = load_w_u4(w_row_g0, kw);
        } else {
            wv0 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_valid1 && kw < K) {
            wv1 = load_w_u4(w_row_g1, kw);
        } else {
            wv1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    G_CPTR(uint16_t) blk_scale = HAS_BLK_SCALE ? reinterpret_cast<G_CPTR(uint16_t)>(args.blk_scale_va) : nullptr;
    const int n_blk = HAS_BLK_SCALE ? static_cast<int>(args.n_blk) : 1;
    const int k64_per_blk = HAS_BLK_SCALE ? static_cast<int>(args.blk_k >> 6) : 1;
    int blk_idx = HAS_BLK_SCALE ? (kt0 / k64_per_blk) : 0;
    int next_blk_k64 = HAS_BLK_SCALE ? ((blk_idx + 1) * k64_per_blk) : 0;

#if defined(HIX2_RDNA3)
    __shared__ uint32_t sA_w[32][16];
    __shared__ uint32_t sW_w[128][16];

    auto store_lds = [&](const uint4& av, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        if (a_active) {
            const int sa_off = (a_k4 ^ (a_row_l & 3)) << 2;
            *reinterpret_cast<uint4*>(&sA_w[a_row_l][sa_off]) = av;
        }
        const int sw_off0 = (w_k4 ^ (w_row_l0 & 3)) << 2;
        *reinterpret_cast<uint4*>(&sW_w[w_row_l0][sw_off0]) = wv0;
        const int sw_off1 = (w_k4 ^ (w_row_l1 & 3)) << 2;
        *reinterpret_cast<uint4*>(&sW_w[w_row_l1][sw_off1]) = wv1;
    };

    uint4 a_pref, w_pref0, w_pref1;
    prefetch_k64(kt0, a_pref, w_pref0, w_pref1);
    store_lds(a_pref, w_pref0, w_pref1);
    __syncthreads();

    hix2_i32x8 acc[2];
    float facc[2][8];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};
        if constexpr (HAS_BLK_SCALE) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) facc[ni][i] = 0.0f;
        }
    }

    const int l16 = lane & 15;
    const int sw_l16 = l16 & 3;
    const int m0_w = wm * 16 + l16;
    const int n0_w = wn * 32 + l16;

    for (int kt64 = kt0; kt64 < kt1; ++kt64) {
        const bool has_next = (kt64 + 1 < kt1);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref0, w_pref1);
        }

        {
            V6SetPrioScope<1> prio_wmma;
            #pragma nounroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k_off = (kk ^ sw_l16) << 2;
                const uint4 av0 = *reinterpret_cast<const uint4*>(&sA_w[m0_w][k_off]);
                const uint4 wv0 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 0][k_off]);
                const uint4 wv1 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 16][k_off]);
                const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                v6_sched_group<kV6SchedDsRead, 3, 1>();
                acc[0] = hix2_wmma_i32_s8(a0, b0, acc[0]);
                acc[1] = hix2_wmma_i32_s8(a0, b1, acc[1]);
                v6_sched_group<kV6SchedMma, 2, 1>();
            }
        }

        if constexpr (HAS_BLK_SCALE) {
            if ((kt64 + 1 == next_blk_k64) || !has_next) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
                    const float bs = (col < N)
                        ? hix2_h_bits2f(blk_scale[static_cast<uint64_t>(col) * n_blk + blk_idx])
                        : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        facc[ni][i] += static_cast<float>(acc[ni][i]) * bs;
                    }
                    acc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};
                }
                blk_idx += 1;
                next_blk_k64 += k64_per_blk;
            }
        }

        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref0, w_pref1);
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(M) * args.out_stride;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
            if (col < N) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + wm * 16 + hix2_wmma_row(lane, i);
                    if (row < M) {
                        const float val = HAS_BLK_SCALE ? facc[ni][i] : static_cast<float>(acc[ni][i]);
                        part[static_cast<uint64_t>(row) * args.out_stride + col] = val;
                    }
                }
            }
        }
    } else {
        const bool apply_rs = (args.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
        const bool out_f32 = (args.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(args.row_scale_va);
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
            if (col < N) {
                const float rs = (apply_rs && row_scale != nullptr) ? row_scale[col] : 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + wm * 16 + hix2_wmma_row(lane, i);
                    if (row < M) {
                        const float xs = (x_sc != nullptr) ? x_sc[row] : 1.0f;
                        const float raw = HAS_BLK_SCALE ? facc[ni][i] : static_cast<float>(acc[ni][i]);
                        const float prod = raw * (rs * xs);
                        const uint64_t off = static_cast<uint64_t>(row) * args.out_stride + col;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
#else
    // RDNA1/2 (gfx1011/gfx1030): conflict-free XOR-swizzled sA[16][32] + sW[16][128] (10 KiB LDS) + sdot4_i8.
    __shared__ uint32_t sA[16][32];
    __shared__ uint32_t sW[16][128];

    auto swz_idx = [](int kk, int idx) __attribute__((always_inline)) -> int {
        return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3);
    };

    const int swz_0 = (((w_row_l0 >> 2) ^ (w_k4 << 1)) << 2) | (w_row_l0 & 3);

    auto store_lds = [&](const uint4& av, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        const int ka0 = w_k4 * 4;
        if (a_active) {
            const int swz_a = (((a_row_l >> 2) ^ (a_k4 << 1)) << 2) | (a_row_l & 3);
            sA[ka0 + 0][swz_a] = av.x;
            sA[ka0 + 1][swz_a] = av.y;
            sA[ka0 + 2][swz_a] = av.z;
            sA[ka0 + 3][swz_a] = av.w;
        }
        sW[ka0 + 0][swz_0] = wv0.x;
        sW[ka0 + 1][swz_0] = wv0.y;
        sW[ka0 + 2][swz_0] = wv0.z;
        sW[ka0 + 3][swz_0] = wv0.w;
        sW[ka0 + 0][swz_0 + 64] = wv1.x;
        sW[ka0 + 1][swz_0 + 64] = wv1.y;
        sW[ka0 + 2][swz_0 + 64] = wv1.z;
        sW[ka0 + 3][swz_0 + 64] = wv1.w;
    };

    uint4 a_pref, w_pref0, w_pref1;
    prefetch_k64(kt0, a_pref, w_pref0, w_pref1);
    store_lds(a_pref, w_pref0, w_pref1);
    __syncthreads();

    int tmp[4][4];
    float facc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            tmp[r][c] = 0;
            if constexpr (HAS_BLK_SCALE) facc[r][c] = 0.0f;
        }
    }

    const int lm = lane & 3;  // 0..3 -> 16 M-rows/wave (4 rows/thread)
    const int ln = lane >> 2; // 0..7 -> 32 N-cols/wave (4 cols/thread)
    const int m_lds = wm * 16 + lm * 4;
    const int n_lds = wn * 32 + ln * 4;

    for (int kt64 = kt0; kt64 < kt1; ++kt64) {
        const bool has_next = (kt64 + 1 < kt1);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref0, w_pref1);
        }

        {
            V6SetPrioScope<1> prio_sdot;
            #pragma unroll 2
            for (int kk = 0; kk < 16; ++kk) {
                uint4 ar_cur = *reinterpret_cast<const uint4*>(&sA[kk][swz_idx(kk, m_lds)]);
                uint4 wr = *reinterpret_cast<const uint4*>(&sW[kk][swz_idx(kk, n_lds)]);
                if constexpr (HAS_BLK_SCALE) {
                    asm volatile("" : "+v"(ar_cur.x), "+v"(ar_cur.y), "+v"(ar_cur.z), "+v"(ar_cur.w),
                                      "+v"(wr.x), "+v"(wr.y), "+v"(wr.z), "+v"(wr.w));
                }
                v6_sched_group<kV6SchedDsRead, 2, 1>();
                const int av[4] = {
                    static_cast<int>(ar_cur.x), static_cast<int>(ar_cur.y),
                    static_cast<int>(ar_cur.z), static_cast<int>(ar_cur.w),
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][0] = sdot4_i8(static_cast<int>(wr.x), av[r], tmp[r][0]);
                    tmp[r][1] = sdot4_i8(static_cast<int>(wr.y), av[r], tmp[r][1]);
                    tmp[r][2] = sdot4_i8(static_cast<int>(wr.z), av[r], tmp[r][2]);
                    tmp[r][3] = sdot4_i8(static_cast<int>(wr.w), av[r], tmp[r][3]);
                }
                v6_sched_group<kV6SchedMma, 16, 1>();
            }
        }

        if constexpr (HAS_BLK_SCALE) {
            if ((kt64 + 1 == next_blk_k64) || !has_next) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = n_base + wn * 32 + ln * 4 + c;
                    const float bs = (col < N)
                        ? hix2_h_bits2f(blk_scale[static_cast<uint64_t>(col) * n_blk + blk_idx])
                        : 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        facc[r][c] += static_cast<float>(tmp[r][c]) * bs;
                        tmp[r][c] = 0;
                    }
                }
                blk_idx += 1;
                next_blk_k64 += k64_per_blk;
            }
        }

        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref0, w_pref1);
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K) {
        G_PTR(float) part = reinterpret_cast<G_PTR(float)>(args.out_va)
            + static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(M) * args.out_stride;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = m_base + wm * 16 + lm * 4 + r;
            if (row < M) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = n_base + wn * 32 + ln * 4 + c;
                    if (col < N) {
                        const float val = HAS_BLK_SCALE ? facc[r][c] : static_cast<float>(tmp[r][c]);
                        part[static_cast<uint64_t>(row) * args.out_stride + col] = val;
                    }
                }
            }
        }
    } else {
        const bool apply_rs = (args.flags & HIX2_V6_PF_FLAG_APPLY_RS) != 0u;
        const bool out_f32 = (args.flags & HIX2_V6_PF_FLAG_OUT_F32) != 0u;
        G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
        G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(args.row_scale_va);
        float rs_c[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = n_base + wn * 32 + ln * 4 + c;
            rs_c[c] = (apply_rs && row_scale != nullptr && col < N) ? row_scale[col] : 1.0f;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = m_base + wm * 16 + lm * 4 + r;
            if (row < M) {
                const float xs = (x_sc != nullptr) ? x_sc[row] : 1.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = n_base + wn * 32 + ln * 4 + c;
                    if (col < N) {
                        const float raw = HAS_BLK_SCALE ? facc[r][c] : static_cast<float>(tmp[r][c]);
                        const float prod = raw * (rs_c[c] * xs);
                        const uint64_t off = static_cast<uint64_t>(row) * args.out_stride + col;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
#endif
}

// Direct-load cid=23 (plain8) 64x128x64 Wave32 GEMM: streams SoA int8 codes directly into
// 12 KiB XOR-swizzled LDS (zero Pass-1, zero readlane, s_setprio(1) + sched_group, DLC on tiles_m==1).
__device__ __forceinline__ void kir_v6_pf_dot4_64x128x64_plain8_impl(Hix2V5GemmA8Args args) {
    if (args.cta_info_va != 0ull) return;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);
    if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u || desc->uniform_cid != 23) return;
    if (desc->blk_scale_va != 0ull && desc->blk_k > 0u) return;

    const int M = static_cast<int>(args.pairs);
    const int N = static_cast<int>(desc->r_total);
    const int K = static_cast<int>(desc->k_cols);
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int tiles_m = (M + 63) >> 6;
    const int tiles_n = (N + 127) >> 7;
    const int bid = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    if (bid >= tiles_m * tiles_n) return;

    constexpr int kGroupM = kTargetArch.default_rast_m(8, 4);
    const int group_blocks = kGroupM * tiles_n;
    const int group_id = bid / group_blocks;
    const int id_in_group = bid - group_id * group_blocks;
    const int first_bm = group_id * kGroupM;
    const int gm = (tiles_m - first_bm < kGroupM) ? (tiles_m - first_bm) : kGroupM;
    const int bm = first_bm + (id_in_group % gm);
    const int col_in_gm = id_in_group / gm;
    const int bn = ((bm & 1) == 0) ? col_in_gm : (tiles_n - 1 - col_in_gm);
    const int m_base = bm * 64;
    const int n_base = bn * 128;

    const int n_rt = N >> 4;
    const int n_kt = K >> 4;
    const int n_k64 = (K + 63) >> 6;
    if (n_k64 <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    G_CPTR(int8_t) x_q = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);

    const int a_row_l = tid >> 2;
    const int a_k4 = tid & 3;
    const int a_row_g = m_base + a_row_l;
    const bool a_valid = (a_row_g < M);
    const int a_xrow_g = (args.x_src_div > 1u) ? (a_row_g / static_cast<int>(args.x_src_div)) : a_row_g;

    const int w_n_local0 = tid >> 2;        // 0..63 -> n_base + 0..63
    const int w_n_local1 = w_n_local0 + 64; // 64..127 -> n_base + 64..127
    const int w_kt_in = tid & 3;            // 0..3 -> 4 contiguous kt tiles along K64
    const int w_row_g0 = n_base + w_n_local0;
    const int w_row_g1 = n_base + w_n_local1;
    const bool w_valid0 = (w_row_g0 < N);
    const bool w_valid1 = (w_row_g1 < N);

    const bool want_w_dlc = (tiles_m == 1) && (kTargetArch.l3_infinity_cache_mb > 0);
    const uint64_t w_total_bytes = static_cast<uint64_t>(n_rt) * 64ull * static_cast<uint64_t>(n_kt) * 4ull;
    const bool w_dlc_sr = want_w_dlc && (w_total_bytes > 0ull) && (w_total_bytes <= 0xFFFFFFFFull);
    const auto w_srsrc = kir_uniform_srsrc(
        w_dlc_sr ? reinterpret_cast<uint64_t>(codes) : 0ull,
        w_dlc_sr ? static_cast<uint32_t>(w_total_bytes) : 0u);

    // Coalesced plain8 weight load: 4 adjacent lanes (w_kt_in = tid & 3) read 4 contiguous u32s
    // along kt, touching 4x fewer cache lines than n_kt-strided uint4 loads and storing to sW
    // with zero LDS bank conflicts (w_kt_in maps directly to XOR-swizzled kk block).
    auto load_plain8_kt4 = [&](int w_row_g, int kt64) __attribute__((always_inline)) -> uint4 {
        const int kt_idx = kt64 * 4 + w_kt_in;
        if (kt_idx >= n_kt) return make_uint4(0u, 0u, 0u, 0u);
        const uint64_t row_off = (static_cast<uint64_t>(w_row_g) * 4ull) * static_cast<uint64_t>(n_kt) +
                                 static_cast<uint64_t>(kt_idx);
        const uint64_t st = static_cast<uint64_t>(n_kt);
        auto ld_u32 = [&](uint64_t k4) __attribute__((always_inline)) -> uint32_t {
            const uint64_t off = row_off + k4 * st;
            if (w_dlc_sr) {
                return kir_raw_buffer_load_b32<KirCoherency::BYPASS_MALL_KEEP_L2>(
                    w_srsrc, static_cast<uint32_t>(off * 4ull));
            }
            return codes[off];
        };
        return make_uint4(ld_u32(0ull), ld_u32(1ull), ld_u32(2ull), ld_u32(3ull));
    };

    const uint32_t x_stride_k16 = (hix2_readfirst_u32(args.out_f32) >> HIX2_V5_GEMM_X_STRIDE_K16_SHIFT) & HIX2_V5_GEMM_X_STRIDE_K16_MASK;
    const int x_row_stride = (x_stride_k16 != 0u) ? static_cast<int>(x_stride_k16 << 4) : K;

    auto load_act_k16 = [&](int ka) __attribute__((always_inline)) -> uint4 {
        if (!a_valid || ka >= K) return make_uint4(0u, 0u, 0u, 0u);
        G_CPTR(int8_t) ap = x_q + static_cast<uint64_t>(a_xrow_g) * x_row_stride + ka;
        if ((ka + 16) <= K && ((reinterpret_cast<uintptr_t>(ap) & 15ull) == 0ull)) {
            return *reinterpret_cast<G_CPTR(uint4)>(ap);
        }
        uint32_t u[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (ka + s * 4 + 3 < K) {
                u[s] = *reinterpret_cast<G_CPTR(uint32_t)>(ap + s * 4);
            }
        }
        return make_uint4(u[0], u[1], u[2], u[3]);
    };

    auto prefetch_k64 = [&](int kt64, uint4& av, uint4& wv0, uint4& wv1) __attribute__((always_inline)) {
        av = load_act_k16(kt64 * 64 + a_k4 * 16);
        wv0 = w_valid0 ? load_plain8_kt4(w_row_g0, kt64) : make_uint4(0u, 0u, 0u, 0u);
        wv1 = w_valid1 ? load_plain8_kt4(w_row_g1, kt64) : make_uint4(0u, 0u, 0u, 0u);
    };

#if defined(HIX2_RDNA3)
    __shared__ uint32_t sA_w[64][16];
    __shared__ uint32_t sW_w[128][16];

    auto store_lds = [&](const uint4& av, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        const int sa_off = (a_k4 ^ (a_row_l & 3)) << 2;
        *reinterpret_cast<uint4*>(&sA_w[a_row_l][sa_off]) = av;
        const int sw0_off = (w_kt_in ^ (w_n_local0 & 3)) << 2;
        *reinterpret_cast<uint4*>(&sW_w[w_n_local0][sw0_off]) = wv0;
        *reinterpret_cast<uint4*>(&sW_w[w_n_local1][sw0_off]) = wv1;
    };

    uint4 a_pref, w_pref0, w_pref1;
    prefetch_k64(0, a_pref, w_pref0, w_pref1);
    store_lds(a_pref, w_pref0, w_pref1);
    __syncthreads();

    hix2_i32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const int l16 = lane & 15;
    const int sw_l16 = l16 & 3;
    const int m0_w = wm * 32 + l16;
    const int n0_w = wn * 32 + l16;

    for (int kt64 = 0; kt64 < n_k64; ++kt64) {
        const bool has_next = (kt64 + 1 < n_k64);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref0, w_pref1);
        }
        {
            V6SetPrioScope<1> prio_wmma;
            #pragma nounroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k_off = (kk ^ sw_l16) << 2;
                const uint4 av0 = *reinterpret_cast<const uint4*>(&sA_w[m0_w + 0][k_off]);
                const uint4 av1 = *reinterpret_cast<const uint4*>(&sA_w[m0_w + 16][k_off]);
                const uint4 wv0 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 0][k_off]);
                const uint4 wv1 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 16][k_off]);
                const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                const hix2_i32x4 a1 = {static_cast<int>(av1.x), static_cast<int>(av1.y), static_cast<int>(av1.z), static_cast<int>(av1.w)};
                const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                v6_sched_group<kV6SchedDsRead, 4, 1>();
                acc[0][0] = hix2_wmma_i32_s8(a0, b0, acc[0][0]);
                acc[0][1] = hix2_wmma_i32_s8(a0, b1, acc[0][1]);
                acc[1][0] = hix2_wmma_i32_s8(a1, b0, acc[1][0]);
                acc[1][1] = hix2_wmma_i32_s8(a1, b1, acc[1][1]);
                v6_sched_group<kV6SchedMma, 4, 1>();
            }
        }
        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref0, w_pref1);
            __syncthreads();
        }
    }

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u;
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
        if (col < N) {
            const float rs = (apply_rs && row_scale != nullptr) ? row_scale[col] : 1.0f;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + wm * 32 + mi * 16 + hix2_wmma_row(lane, i);
                    if (row < M) {
                        const int xrow = (args.x_src_div > 1u) ? (row / static_cast<int>(args.x_src_div)) : row;
                        const float xs = (x_sc != nullptr) ? x_sc[xrow] : 1.0f;
                        const float prod = static_cast<float>(acc[mi][ni][i]) * (rs * xs);
                        const uint64_t off = static_cast<uint64_t>(row) * args.out_stride + col;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
#else
    __shared__ uint32_t sA[16][64];
    __shared__ uint32_t sW[16][128];

    auto swz_idx = [](int kk, int idx) __attribute__((always_inline)) -> int {
        return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3);
    };

    const int swz_a = (((a_row_l >> 2) ^ (a_k4 << 1)) << 2) | (a_row_l & 3);
    const int swz_w = (((w_n_local0 >> 2) ^ (w_kt_in << 1)) << 2) | (w_n_local0 & 3);

    auto store_lds = [&](const uint4& av, const uint4& wv0, const uint4& wv1) __attribute__((always_inline)) {
        const int ka0 = a_k4 * 4;
        sA[ka0 + 0][swz_a] = av.x;
        sA[ka0 + 1][swz_a] = av.y;
        sA[ka0 + 2][swz_a] = av.z;
        sA[ka0 + 3][swz_a] = av.w;
        const int kw0 = w_kt_in * 4;
        sW[kw0 + 0][swz_w] = wv0.x;
        sW[kw0 + 1][swz_w] = wv0.y;
        sW[kw0 + 2][swz_w] = wv0.z;
        sW[kw0 + 3][swz_w] = wv0.w;
        sW[kw0 + 0][swz_w + 64] = wv1.x;
        sW[kw0 + 1][swz_w + 64] = wv1.y;
        sW[kw0 + 2][swz_w + 64] = wv1.z;
        sW[kw0 + 3][swz_w + 64] = wv1.w;
    };

    uint4 a_pref, w_pref0, w_pref1;
    prefetch_k64(0, a_pref, w_pref0, w_pref1);
    store_lds(a_pref, w_pref0, w_pref1);
    __syncthreads();

    int tmp[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            tmp[r][c] = 0;
        }
    }

    const int lm = lane & 7;
    const int ln = lane >> 3;
    const int m_lds = wm * 32 + lm * 4;
    const int n_lds0 = wn * 32 + ln * 8;
    const int n_lds1 = n_lds0 + 4;

    auto sdot_half = [&](const uint4& av_q, const uint4& wr_q, int col_off) __attribute__((always_inline)) {
        const int av[4] = {
            static_cast<int>(av_q.x), static_cast<int>(av_q.y),
            static_cast<int>(av_q.z), static_cast<int>(av_q.w),
        };
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            tmp[r][col_off + 0] = sdot4_i8(static_cast<int>(wr_q.x), av[r], tmp[r][col_off + 0]);
            tmp[r][col_off + 1] = sdot4_i8(static_cast<int>(wr_q.y), av[r], tmp[r][col_off + 1]);
            tmp[r][col_off + 2] = sdot4_i8(static_cast<int>(wr_q.z), av[r], tmp[r][col_off + 2]);
            tmp[r][col_off + 3] = sdot4_i8(static_cast<int>(wr_q.w), av[r], tmp[r][col_off + 3]);
        }
    };

    for (int kt64 = 0; kt64 < n_k64; ++kt64) {
        const bool has_next = (kt64 + 1 < n_k64);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref0, w_pref1);
        }
        {
            V6SetPrioScope<1> prio_sdot;
            #pragma unroll 1
            for (int k4 = 0; k4 < 4; ++k4) {
                const int kk_base = k4 << 2;
                const int swz_xor = k4 << 3;
                const int m_swz = m_lds ^ swz_xor;
                const int n_swz0 = n_lds0 ^ swz_xor;
                #pragma unroll 2
                for (int kc = 0; kc < 4; ++kc) {
                    const int kk = kk_base + kc;
                    const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sA[kk][m_swz]);
                    {
                        const uint4 wr0 = *reinterpret_cast<const uint4*>(&sW[kk][n_swz0]);
                        sdot_half(ar_cur, wr0, 0);
                    }
                    {
                        const uint4 wr1 = *reinterpret_cast<const uint4*>(&sW[kk][n_swz0 + 4]);
                        v6_sched_group<kV6SchedDsRead, 2, 1>();
                        sdot_half(ar_cur, wr1, 4);
                        v6_sched_group<kV6SchedMma, 32, 1>();
                    }
                }
            }
        }
        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref0, w_pref1);
            __syncthreads();
        }
    }

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u;
    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    float rs_c[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int col = n_base + wn * 32 + ln * 8 + c;
        rs_c[c] = (apply_rs && row_scale != nullptr && col < N) ? row_scale[col] : 1.0f;
    }
    const int col_base = n_base + wn * 32 + ln * 8;
    const bool full_8_cols = (col_base + 7 < N) && ((args.out_stride & 3u) == 0u) && ((args.out_va & 7ull) == 0ull);
    const bool full_f32_aligned = full_8_cols && ((args.out_va & 15ull) == 0ull);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = m_base + wm * 32 + lm * 4 + r;
        if (row < M) {
            const int xrow = (args.x_src_div > 1u) ? (row / static_cast<int>(args.x_src_div)) : row;
            const float xs = (x_sc != nullptr) ? x_sc[xrow] : 1.0f;
            const uint64_t row_off = static_cast<uint64_t>(row) * args.out_stride + col_base;
            if (out_f32 && full_f32_aligned) {
                float p0[4], p1[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    p0[c] = static_cast<float>(tmp[r][c + 0]) * (rs_c[c + 0] * xs);
                    p1[c] = static_cast<float>(tmp[r][c + 4]) * (rs_c[c + 4] * xs);
                }
                *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + row_off + 0) =
                    make_float4(p0[0], p0[1], p0[2], p0[3]);
                *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + row_off + 4) =
                    make_float4(p1[0], p1[1], p1[2], p1[3]);
            } else if (!out_f32 && full_8_cols) {
                uint16_t h[8];
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    h[c] = hix2_f2h_bits(static_cast<float>(tmp[r][c]) * (rs_c[c] * xs));
                }
                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + row_off + 0) = make_uint2(
                    static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16),
                    static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16));
                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + row_off + 4) = make_uint2(
                    static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16),
                    static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16));
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col = col_base + c;
                    if (col < N) {
                        const float prod = static_cast<float>(tmp[r][c]) * (rs_c[c] * xs);
                        const uint64_t off = static_cast<uint64_t>(row) * args.out_stride + col;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
#endif
}

template <int CID_MODE, typename LoadWFn, typename LoadAFn>
__device__ __forceinline__ void kir_v6_pf_dot4_32x128x64_soa_run_loop(
    G_CPTR(Hix2Hi2V6Desc) desc,
    bool has_cb3,
    int cid_rt,
    uint32_t nw_u,
    int n_rt,
    int n_base,
    int n_k64,
    int wave,
    uint32_t lane,
    int wm,
    int wn,
    bool a_active,
    int a_row_l,
    int a_k4,
    LoadAFn&& load_act_k16,
    LoadWFn&& load_soa_kt4,
#if defined(HIX2_RDNA3)
    uint32_t (&sA_w)[32][16],
    uint32_t (&sW_w)[128][16],
    hix2_i32x8 (&acc)[2]
#else
    uint32_t (&sA)[16][32],
    uint32_t (&sW)[16][128],
    int (&tmp)[4][4]
#endif
) {
    constexpr bool IS_GENERIC = (CID_MODE == 0);
    constexpr bool IS_FAST_DSV41 = (CID_MODE == -2);
    const int rt_w = (n_base >> 4) + wave;
    const bool rt_live = (rt_w < n_rt);

    auto decode_ks = [&](uint32_t ln, uint32_t w_lo_k, uint32_t w_hi_k, uint32_t& q0, uint32_t& q1) __attribute__((always_inline)) {
        if constexpr (CID_MODE == 1) {
            hix2_v6_decode_cid1_pre(ln, w_lo_k, q0, q1);
        } else if constexpr (CID_MODE == 2) {
            hix2_v6_decode_cid2_pre(ln, w_lo_k, q0, q1);
        } else if constexpr (CID_MODE == 5) {
            hix2_v6_decode_cid5_pre(ln, w_lo_k, q0, q1);
        } else if constexpr (CID_MODE == 6) {
            hix2_v6_decode_cid6_pre(ln, w_lo_k, q0, q1);
        } else if constexpr (CID_MODE == 17) {
            hix2_v6_decode_cid17_pre(ln, w_lo_k, q0, q1);
        } else if constexpr (CID_MODE == 33) {
            hix2_v6_decode_cid33_pre(ln, w_lo_k, q0, q1);
        } else if constexpr (IS_FAST_DSV41) {
            // Single shared decode loop for all DeepSeek-V4.1 MoE shard CIDs {1,2,5,6,17,33} (nw_u <= 26, zero wv_hi).
            // cid_rt is CTA-uniform so branch cost is ~1 s_cbranch per step while keeping I-cache & VGPRs minimal.
            const uint32_t h = ln & 1u;
            const uint32_t k0 = h ? 0xBE79B1u : 0x9C08B7u;
            const uint32_t k1 = h ? 0x93FDEDu : 0x21C301u;
            uint32_t x0 = 0u, x1 = 0u;
            uint32_t f0 = 0u, f1 = 0u;
            uint32_t bias = 0x80808080u;
            if (cid_rt == 5) {
                hix2_v6_extract_ksc7_pair(w_lo_k, ln, x0, x1);
                const uint32_t f_raw = hix2_v6_shfl_u32(w_lo_k, 14u + (ln >> 2));
                const uint32_t f_sh = f_raw >> ((ln & 3u) * 2u);
                f0 = (f_sh << 3) & 0x08080808u;
                f1 = (f_sh << 2) & 0x08080808u;
                bias = 0x7C7C7C7Cu;
            } else if (cid_rt == 6 || cid_rt == 1) {
                hix2_v6_extract_ksc8_pair(w_lo_k, ln, x0, x1);
                if (cid_rt == 6) {
                    const uint32_t f_raw = hix2_v6_shfl_u32(w_lo_k, 16u + (ln >> 2));
                    const uint32_t f_sh = f_raw >> ((ln & 3u) * 2u);
                    f0 = (f_sh & 0x01010101u) * 6u;
                    f1 = ((f_sh >> 1) & 0x01010101u) * 6u;
                    bias = 0x7D7D7D7Du;
                }
            } else if (cid_rt == 2) {
                int s0 = static_cast<int>(2u * ln + 1u) * 10 - 24;
                if (s0 < 0) s0 += 640;
                const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
                const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
                const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
                const uint32_t wa = hix2_v6_shfl_u32(w_lo_k, wi0);
                const uint32_t wb = hix2_v6_shfl_u32(w_lo_k, wi1);
                x0 = ((sb0 <= 8u) ? (wa >> (8u - sb0)) : __builtin_amdgcn_alignbit(wa, wb, 40u - sb0)) & 0xFFFFFFu;
                x1 = __builtin_amdgcn_alignbit(wa, wb, 30u - sb0) & 0xFFFFFFu;
            } else {
                hix2_v6_extract_ksc9_pair(w_lo_k, ln, x0, x1);
                if (cid_rt == 17) {
                    const uint32_t f_raw = hix2_v6_shfl_u32(w_lo_k, 18u + (ln >> 2));
                    const uint32_t f_sh = f_raw >> ((ln & 3u) * 2u);
                    const uint32_t vz = hix2_v6_vz_from_v(w_lo_k);
                    const uint32_t a1 = 0x66544A43u ^ vz;
                    const uint32_t b1 = 0x554B4541u ^ vz;
                    q0 = hix2_v6_decode_cid17_k_fw1(x0, f_sh & 0x01010101u, k0, a1, b1, vz);
                    q1 = hix2_v6_decode_cid17_k_fw1(x1, (f_sh >> 1) & 0x01010101u, k1, a1, b1, vz);
                    return;
                }
            }
            const uint32_t a0 = hix2_v6_umul24(x0, k0);
            q0 = ((((a0 >> 4) & 0x0F0F0F0Fu) + f0 + bias) - (a0 & 0x0F0F0F0Fu)) ^ 0x80808080u;
            const uint32_t a1 = hix2_v6_umul24(x1, k1);
            q1 = ((((a1 >> 4) & 0x0F0F0F0Fu) + f1 + bias) - (a1 & 0x0F0F0F0Fu)) ^ 0x80808080u;
        } else {
            hix2_v6_decode_tile_coop_w32_generic_w_fn(
                [&]() __attribute__((always_inline)) { return desc; },
                has_cb3, cid_rt, ln, w_lo_k, w_hi_k, q0, q1);
        }
    };

    auto prefetch_k64 = [&](int kt64, uint4& av, uint4& wv_lo, uint4& wv_hi) __attribute__((always_inline)) {
        av = load_act_k16(kt64 * 64 + a_k4 * 16);
        wv_lo = (rt_live && (lane < nw_u)) ? load_soa_kt4(rt_w, lane, kt64) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (IS_GENERIC) {
            wv_hi = (rt_live && nw_u > 32u && (32u + lane < nw_u))
                ? load_soa_kt4(rt_w, 32u + lane, kt64)
                : make_uint4(0u, 0u, 0u, 0u);
        } else {
            wv_hi = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto swz_idx = [](int kk, int idx) __attribute__((always_inline)) -> int {
        return (((idx >> 2) ^ ((kk >> 2) << 1)) << 2) | (idx & 3);
    };

    auto store_lds = [&](const uint4& av, const uint4& wv_lo, const uint4& wv_hi) __attribute__((always_inline)) {
#if defined(HIX2_RDNA3)
        if (a_active) {
            const int sa_off = (a_k4 ^ (a_row_l & 3)) << 2;
            *reinterpret_cast<uint4*>(&sA_w[a_row_l][sa_off]) = av;
        }
        if (rt_live) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int col_n = wave * 16 + static_cast<int>(ln >> 1);
            const int h2 = static_cast<int>(ln & 1u) * 2;
            auto step_ks = [&](int ks, uint32_t wlo_k, uint32_t whi_k) __attribute__((always_inline)) {
                uint32_t q0 = 0u, q1 = 0u;
                decode_ks(ln, wlo_k, whi_k, q0, q1);
                const int k_base = (ks ^ (col_n & 3)) << 2;
                sW_w[col_n][k_base + h2 + 0] = q0;
                sW_w[col_n][k_base + h2 + 1] = q1;
            };
            if constexpr (IS_GENERIC || IS_FAST_DSV41) {
                #pragma nounroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t wlo_k = (ks == 0) ? wv_lo.x : ((ks == 1) ? wv_lo.y : ((ks == 2) ? wv_lo.z : wv_lo.w));
                    const uint32_t whi_k = IS_GENERIC
                        ? ((ks == 0) ? wv_hi.x : ((ks == 1) ? wv_hi.y : ((ks == 2) ? wv_hi.z : wv_hi.w)))
                        : 0u;
                    step_ks(ks, wlo_k, whi_k);
                }
            } else {
                step_ks(0, wv_lo.x, 0u);
                step_ks(1, wv_lo.y, 0u);
                step_ks(2, wv_lo.z, 0u);
                step_ks(3, wv_lo.w, 0u);
            }
        }
#else
        if (a_active) {
            const int ka0 = a_k4 * 4;
            const int swz_a = (((a_row_l >> 2) ^ (a_k4 << 1)) << 2) | (a_row_l & 3);
            sA[ka0 + 0][swz_a] = av.x;
            sA[ka0 + 1][swz_a] = av.y;
            sA[ka0 + 2][swz_a] = av.z;
            sA[ka0 + 3][swz_a] = av.w;
        }
        if (rt_live) {
            uint32_t ln = lane;
            asm volatile("" : "+v"(ln));
            const int col_n = wave * 16 + static_cast<int>(ln >> 1);
            const int h2 = static_cast<int>(ln & 1u) * 2;
            auto step_ks = [&](int ks, uint32_t wlo_k, uint32_t whi_k) __attribute__((always_inline)) {
                uint32_t q0 = 0u, q1 = 0u;
                decode_ks(ln, wlo_k, whi_k, q0, q1);
                const int ka_base = ks * 4 + h2;
                const int swz_c = (((col_n >> 2) ^ (ks << 1)) << 2) | (col_n & 3);
                sW[ka_base + 0][swz_c] = q0;
                sW[ka_base + 1][swz_c] = q1;
            };
            if constexpr (IS_GENERIC || IS_FAST_DSV41) {
                #pragma nounroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t wlo_k = (ks == 0) ? wv_lo.x : ((ks == 1) ? wv_lo.y : ((ks == 2) ? wv_lo.z : wv_lo.w));
                    const uint32_t whi_k = IS_GENERIC
                        ? ((ks == 0) ? wv_hi.x : ((ks == 1) ? wv_hi.y : ((ks == 2) ? wv_hi.z : wv_hi.w)))
                        : 0u;
                    step_ks(ks, wlo_k, whi_k);
                }
            } else {
                step_ks(0, wv_lo.x, 0u);
                step_ks(1, wv_lo.y, 0u);
                step_ks(2, wv_lo.z, 0u);
                step_ks(3, wv_lo.w, 0u);
            }
        }
#endif
    };

    uint4 a_pref, w_pref_lo, w_pref_hi;
    prefetch_k64(0, a_pref, w_pref_lo, w_pref_hi);
    store_lds(a_pref, w_pref_lo, w_pref_hi);
    __syncthreads();

#if defined(HIX2_RDNA3)
    const int l16 = static_cast<int>(lane & 15u);
    const int sw_l16 = l16 & 3;
    const int m0_w = wm * 16 + l16;
    const int n0_w = wn * 32 + l16;

    for (int kt64 = 0; kt64 < n_k64; ++kt64) {
        const bool has_next = (kt64 + 1 < n_k64);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref_lo, w_pref_hi);
        }
        {
            V6SetPrioScope<1> prio_wmma;
            #pragma nounroll
            for (int kk = 0; kk < 4; ++kk) {
                const int k_off = (kk ^ sw_l16) << 2;
                const uint4 av0 = *reinterpret_cast<const uint4*>(&sA_w[m0_w][k_off]);
                const uint4 wv0 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 0][k_off]);
                const uint4 wv1 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 16][k_off]);
                const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
                const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
                const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
                v6_sched_group<kV6SchedDsRead, 3, 1>();
                acc[0] = hix2_wmma_i32_s8(a0, b0, acc[0]);
                acc[1] = hix2_wmma_i32_s8(a0, b1, acc[1]);
                v6_sched_group<kV6SchedMma, 2, 1>();
            }
        }
        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref_lo, w_pref_hi);
            __syncthreads();
        }
    }
#else
    const int lm = static_cast<int>(lane & 3u);
    const int ln = static_cast<int>(lane >> 2);
    const int m_lds = wm * 16 + lm * 4;
    const int n_lds = wn * 32 + ln * 4;

    for (int kt64 = 0; kt64 < n_k64; ++kt64) {
        const bool has_next = (kt64 + 1 < n_k64);
        if (has_next) {
            prefetch_k64(kt64 + 1, a_pref, w_pref_lo, w_pref_hi);
        }
        {
            V6SetPrioScope<1> prio_sdot;
            #pragma unroll 2
            for (int kk = 0; kk < 16; ++kk) {
                const uint4 ar_cur = *reinterpret_cast<const uint4*>(&sA[kk][swz_idx(kk, m_lds)]);
                const uint4 wr = *reinterpret_cast<const uint4*>(&sW[kk][swz_idx(kk, n_lds)]);
                v6_sched_group<kV6SchedDsRead, 2, 1>();
                const int av[4] = {
                    static_cast<int>(ar_cur.x), static_cast<int>(ar_cur.y),
                    static_cast<int>(ar_cur.z), static_cast<int>(ar_cur.w),
                };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][0] = sdot4_i8(static_cast<int>(wr.x), av[r], tmp[r][0]);
                    tmp[r][1] = sdot4_i8(static_cast<int>(wr.y), av[r], tmp[r][1]);
                    tmp[r][2] = sdot4_i8(static_cast<int>(wr.z), av[r], tmp[r][2]);
                    tmp[r][3] = sdot4_i8(static_cast<int>(wr.w), av[r], tmp[r][3]);
                }
                v6_sched_group<kV6SchedMma, 16, 1>();
            }
        }
        if (has_next) {
            __syncthreads();
            store_lds(a_pref, w_pref_lo, w_pref_hi);
            __syncthreads();
        }
    }
#endif
}

// Direct-decode 32x128x64 Wave32 SoA GEMM (`10 KiB` LDS):
// - CID_FILTER in {2, 5, 6, 17}: compile-time specialized DeepSeek-V4.1 shard codecs (`<= 96` VGPRs)
// - CID_FILTER == -2: single shared loop covering {1, 2, 5, 6, 17, 33} (`nw_u <= 26`, zero wv_hi, `<= 96` VGPRs)
// - CID_FILTER == -1: generic SoA fallback (`cb3` / `blk_scales` / unknown CIDs, single <0> loop)
// - DLC-only streaming when `is_routed || tiles_m == 1` on L3/MALL targets.
template <int CID_FILTER>
__device__ __forceinline__ void kir_v6_pf_dot4_32x128x64_soa_impl(Hix2V5GemmA8Args args) {
    const bool is_routed = (args.cta_info_va != 0ull);
    uint32_t nb = static_cast<uint32_t>(blockIdx.x);
    uint32_t mb = static_cast<uint32_t>(blockIdx.y);
    const uint32_t gy = is_routed
        ? hix2_readfirst_u32(*reinterpret_cast<G_CPTR(uint32_t)>(args.num_ctas_va))
        : static_cast<uint32_t>(gridDim.y);
    if (mb >= gy) return;
    {
        constexpr uint32_t kRastM = static_cast<uint32_t>(kTargetArch.default_rast_m(8, 4));
        const uint32_t gx = static_cast<uint32_t>(gridDim.x);
        if (gx > 1u && gy > 1u) {
            const uint32_t lin = mb * gx + nb;
            const uint32_t per_grp = kRastM * gx;
            const uint32_t grp = lin / per_grp;
            const uint32_t in_grp = lin - grp * per_grp;
            const uint32_t m_grp = grp * kRastM;
            const uint32_t m_rem = gy - m_grp;
            const uint32_t m_width = (m_rem < kRastM) ? m_rem : kRastM;
            const uint32_t n_idx = in_grp / m_width;
            const uint32_t m_off = in_grp - n_idx * m_width;
            mb = m_grp + m_off;
            nb = (grp & 1u) ? (gx - 1u - n_idx) : n_idx;
        }
    }

    int32_t ci_start = 0;
    int32_t ci_count = 0;
    G_CPTR(Hix2Hi2V6Desc) desc = reinterpret_cast<G_CPTR(Hix2Hi2V6Desc)>(args.descs_va);
    if (is_routed) {
        const Hix2MoeCtaInfo ci = reinterpret_cast<G_CPTR(Hix2MoeCtaInfo)>(args.cta_info_va)[mb];
        if (ci.count <= 0 || ci.eid < 0) return;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(ci.count));
        const uint32_t eid_u = hix2_readfirst_u32(static_cast<uint32_t>(ci.eid));
        desc = &desc[eid_u % args.expert_mod];
    } else {
        const uint32_t m_start = mb * 32u;
        if (m_start >= args.pairs) return;
        const uint32_t rem = args.pairs - m_start;
        ci_start = static_cast<int32_t>(__builtin_amdgcn_readfirstlane(m_start));
        ci_count = static_cast<int32_t>(__builtin_amdgcn_readfirstlane((rem < 32u) ? rem : 32u));
    }

    if ((desc->flags & HIX2_HI2V6_FLAG_SOA) == 0u || (desc->blk_scale_va != 0ull && desc->blk_k > 0u)) return;
    const int cid_rt = static_cast<int>(hix2_readfirst_u32(static_cast<uint32_t>(desc->uniform_cid)));
    const bool has_cb3 = (desc->flags & HIX2_HI2V6_FLAG_HAS_CB3) != 0u;
    if constexpr (CID_FILTER >= 0) {
        if (cid_rt != CID_FILTER) return;
        if constexpr (CID_FILTER == 17) {
            if (has_cb3) return;
        }
    } else if constexpr (CID_FILTER == -2) {
        if (has_cb3 || desc->n_words == 0u || desc->n_words > 32u) return;
        if (cid_rt != 1 && cid_rt != 2 && cid_rt != 5 && cid_rt != 6 && cid_rt != 17 && cid_rt != 33) return;
    } else {
        if (cid_rt < 0 || desc->n_words == 0u) return;
    }

    const int N = static_cast<int>(hix2_readfirst_u32(desc->r_total));
    const int K = static_cast<int>(hix2_readfirst_u32(desc->k_cols));
    const uint32_t x_stride_k16 = (hix2_readfirst_u32(args.out_f32) >> HIX2_V5_GEMM_X_STRIDE_K16_SHIFT) & HIX2_V5_GEMM_X_STRIDE_K16_MASK;
    const int x_row_stride = (x_stride_k16 != 0u) ? static_cast<int>(x_stride_k16 << 4) : K;
    const int n_rt = N >> 4;
    const int n_kt = K >> 4;
    const int n_k64 = (K + 63) >> 6;
    const int n_base = static_cast<int>(nb) * 128;
    if (n_base >= N || n_k64 <= 0) return;

#if defined(HIX2_RDNA3)
    __shared__ uint32_t sA_w[32][16];
    __shared__ uint32_t sW_w[128][16];
#else
    __shared__ uint32_t sA[16][32];
    __shared__ uint32_t sW[16][128];
#endif
    __shared__ int32_t sh_id[32];
    __shared__ int32_t sh_xrow[32];
    __shared__ float sh_xsc[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int wm = wave >> 2;
    const int wn = wave & 3;

    G_CPTR(float) x_sc = reinterpret_cast<G_CPTR(float)>(args.x_sc_va);
    if (tid < 32) {
        int32_t pid = -1;
        if (tid < ci_count) {
            pid = is_routed
                ? reinterpret_cast<G_CPTR(int32_t)>(args.sorted_ids_va)[ci_start + tid]
                : (ci_start + tid);
        }
        const bool ok = (pid >= 0 && static_cast<uint32_t>(pid) < args.pairs);
        const int32_t xrow = ok
            ? static_cast<int32_t>((args.x_src_div > 1u) ? (static_cast<uint32_t>(pid) / args.x_src_div) : static_cast<uint32_t>(pid))
            : -1;
        sh_id[tid] = ok ? pid : -1;
        sh_xrow[tid] = xrow;
        sh_xsc[tid] = (ok && x_sc != nullptr) ? x_sc[xrow] : 1.0f;
    }
    __syncthreads();

    const int a_row_l = tid >> 2;
    const int a_k4 = tid & 3;
    const bool a_active = (tid < 128);
    const int32_t a_xrow = a_active ? sh_xrow[a_row_l] : -1;
    const bool a_valid = a_active && (a_xrow >= 0);

    G_CPTR(int8_t) x_q = reinterpret_cast<G_CPTR(int8_t)>(args.x_i8_va);
    G_CPTR(uint32_t) codes = reinterpret_cast<G_CPTR(uint32_t)>(desc->codes_va);
    const uint32_t nw_u = (CID_FILTER == 2) ? 20u
        : ((CID_FILTER == 5) ? 22u
        : ((CID_FILTER == 6) ? 24u
        : ((CID_FILTER == 17) ? 26u : hix2_readfirst_u32(desc->n_words))));

    const int tiles_m_dense = (static_cast<int>(args.pairs) + 31) >> 5;
    const bool want_w_dlc = (is_routed || tiles_m_dense == 1) && (kTargetArch.l3_infinity_cache_mb > 0);
    const uint64_t w_total_bytes = static_cast<uint64_t>(n_rt) * static_cast<uint64_t>(nw_u) * static_cast<uint64_t>(n_kt) * 4ull;
    const bool w_dlc_sr = want_w_dlc && (w_total_bytes > 0ull) && (w_total_bytes <= 0xFFFFFFFFull);
    const auto w_srsrc = kir_uniform_srsrc(
        w_dlc_sr ? reinterpret_cast<uint64_t>(codes) : 0ull,
        w_dlc_sr ? static_cast<uint32_t>(w_total_bytes) : 0u);
    const bool vec4_w_ok = ((reinterpret_cast<uintptr_t>(codes) & 15ull) == 0ull) && ((n_kt & 3) == 0);

    auto load_soa_kt4 = [&](int rt_w, uint32_t word_idx, int kt64) __attribute__((always_inline)) -> uint4 {
        const uint64_t elem_off = (static_cast<uint64_t>(rt_w) * static_cast<uint64_t>(nw_u) + static_cast<uint64_t>(word_idx)) *
                                  static_cast<uint64_t>(n_kt) + static_cast<uint64_t>(kt64) * 4ull;
        if (vec4_w_ok) {
            if (w_dlc_sr) {
                const kir_u32x4 q = kir_raw_buffer_load_b128<KirCoherency::BYPASS_MALL_KEEP_L2>(
                    w_srsrc, static_cast<uint32_t>(elem_off * 4ull));
                return make_uint4(q[0], q[1], q[2], q[3]);
            }
            return *reinterpret_cast<G_CPTR(uint4)>(codes + elem_off);
        }
        const int kt_base = kt64 * 4;
        auto ld_u32 = [&](int s) __attribute__((always_inline)) -> uint32_t {
            if (kt_base + s >= n_kt) return 0u;
            const uint64_t off = elem_off + static_cast<uint64_t>(s);
            if (w_dlc_sr) {
                return kir_raw_buffer_load_b32<KirCoherency::BYPASS_MALL_KEEP_L2>(
                    w_srsrc, static_cast<uint32_t>(off * 4ull));
            }
            return codes[off];
        };
        return make_uint4(ld_u32(0), ld_u32(1), ld_u32(2), ld_u32(3));
    };

    auto load_act_k16 = [&](int ka) __attribute__((always_inline)) -> uint4 {
        if (!a_valid || ka >= K) return make_uint4(0u, 0u, 0u, 0u);
        G_CPTR(int8_t) ap = x_q + static_cast<uint64_t>(a_xrow) * x_row_stride + ka;
        if ((ka + 16) <= K && ((reinterpret_cast<uintptr_t>(ap) & 15ull) == 0ull)) {
            return *reinterpret_cast<G_CPTR(uint4)>(ap);
        }
        uint32_t u[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (ka + s * 4 + 3 < K) {
                u[s] = *reinterpret_cast<G_CPTR(uint32_t)>(ap + s * 4);
            }
        }
        return make_uint4(u[0], u[1], u[2], u[3]);
    };

#if defined(HIX2_RDNA3)
    hix2_i32x8 acc[2];
    acc[0] = {0, 0, 0, 0, 0, 0, 0, 0};
    acc[1] = {0, 0, 0, 0, 0, 0, 0, 0};
    if constexpr (CID_FILTER == -1) {
        kir_v6_pf_dot4_32x128x64_soa_run_loop<0>(
            desc, has_cb3, cid_rt, nw_u, n_rt, n_base, n_k64, wave, lane, wm, wn, a_active, a_row_l, a_k4,
            load_act_k16, load_soa_kt4, sA_w, sW_w, acc);
    } else {
        kir_v6_pf_dot4_32x128x64_soa_run_loop<CID_FILTER>(
            desc, has_cb3, cid_rt, nw_u, n_rt, n_base, n_k64, wave, lane, wm, wn, a_active, a_row_l, a_k4,
            load_act_k16, load_soa_kt4, sA_w, sW_w, acc);
    }

    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col = n_base + wn * 32 + ni * 16 + hix2_wmma_col(lane);
        if (col < N) {
            const float rs = (apply_rs && row_scale != nullptr) ? row_scale[col] : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m_loc = wm * 16 + hix2_wmma_row(lane, i);
                if (m_loc < 32) {
                    const int32_t pid = sh_id[m_loc];
                    if (pid >= 0) {
                        const float prod = static_cast<float>(acc[ni][i]) * (rs * sh_xsc[m_loc]);
                        const uint64_t off = static_cast<uint64_t>(pid) * args.out_stride + col;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
#else
    int tmp[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            tmp[r][c] = 0;
        }
    }
    if constexpr (CID_FILTER == -1) {
        kir_v6_pf_dot4_32x128x64_soa_run_loop<0>(
            desc, has_cb3, cid_rt, nw_u, n_rt, n_base, n_k64, wave, lane, wm, wn, a_active, a_row_l, a_k4,
            load_act_k16, load_soa_kt4, sA, sW, tmp);
    } else {
        kir_v6_pf_dot4_32x128x64_soa_run_loop<CID_FILTER>(
            desc, has_cb3, cid_rt, nw_u, n_rt, n_base, n_k64, wave, lane, wm, wn, a_active, a_row_l, a_k4,
            load_act_k16, load_soa_kt4, sA, sW, tmp);
    }

    const int lm = static_cast<int>(lane & 3u);
    const int ln = static_cast<int>(lane >> 2);
    const bool apply_rs = (desc->flags & HIX2_HI2V6_FLAG_APPLY_RS) != 0u;
    const bool out_f32 = (args.out_f32 & HIX2_V5_GEMM_OUT_F32_BIT) != 0u;
    G_CPTR(float) row_scale = reinterpret_cast<G_CPTR(float)>(desc->row_scale_va);
    const int col_base = n_base + wn * 32 + ln * 4;
    float rs_c[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = col_base + c;
        rs_c[c] = (apply_rs && row_scale != nullptr && col < N) ? row_scale[col] : 1.0f;
    }
    const bool full_4_cols = (col_base + 3 < N) && ((args.out_stride & 3u) == 0u) && ((args.out_va & 7ull) == 0ull);
    const bool full_f32_aligned = full_4_cols && ((args.out_va & 15ull) == 0ull);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m_loc = wm * 16 + lm * 4 + r;
        const int32_t pid = sh_id[m_loc];
        if (pid >= 0) {
            const float xs = sh_xsc[m_loc];
            const uint64_t row_off = static_cast<uint64_t>(pid) * args.out_stride + col_base;
            if (out_f32 && full_f32_aligned) {
                float p[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    p[c] = static_cast<float>(tmp[r][c]) * (rs_c[c] * xs);
                }
                *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(args.out_va) + row_off) =
                    make_float4(p[0], p[1], p[2], p[3]);
            } else if (!out_f32 && full_4_cols) {
                uint16_t h[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    h[c] = hix2_f2h_bits(static_cast<float>(tmp[r][c]) * (rs_c[c] * xs));
                }
                *reinterpret_cast<G_PTR(uint2)>(reinterpret_cast<G_PTR(uint16_t)>(args.out_va) + row_off) = make_uint2(
                    static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16),
                    static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16));
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = col_base + c;
                    if (col < N) {
                        const float prod = static_cast<float>(tmp[r][c]) * (rs_c[c] * xs);
                        const uint64_t off = static_cast<uint64_t>(pid) * args.out_stride + col;
                        if (out_f32) {
                            reinterpret_cast<G_PTR(float)>(args.out_va)[off] = prod;
                        } else {
                            reinterpret_cast<G_PTR(uint16_t)>(args.out_va)[off] = hix2_f2h_bits(prod);
                        }
                    }
                }
            }
        }
    }
#endif
}

} // namespace hix2_kir

#ifndef HIX2_NO_V6_TWOPASS_BM32_WRAPPERS
#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 10)))
#endif
void hix2_v6_pf_dot4_32x128x64(Hix2V6PfDot4Args args) {
    hix2_kir::kir_v6_pf_dot4_32x128x64_impl<false, false>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void hix2_v6_pf_dot4_32x128x64_blk(Hix2V6PfDot4Args args) {
    hix2_kir::kir_v6_pf_dot4_32x128x64_impl<true, false>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(10, 10)))
#endif
void hix2_v6_pf_dot4_32x128x64_splitk(Hix2V6PfDot4Args args) {
    hix2_kir::kir_v6_pf_dot4_32x128x64_impl<false, true>(args);
}

#if defined(HIX2_RDNA3)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void hix2_v6_pf_dot4_32x128x64_blk_splitk(Hix2V6PfDot4Args args) {
    hix2_kir::kir_v6_pf_dot4_32x128x64_impl<true, true>(args);
}
#endif
