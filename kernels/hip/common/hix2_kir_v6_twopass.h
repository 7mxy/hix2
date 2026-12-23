#pragma once

#include "hix2_arch_spec.h"
#include "hix2_common.h"
#include "hix2_kir_epilogue.h"
#include "hix2_kir_sched.h"
#include "hix2_rdna.h"
#include "hix2_wmma.h"
#include "common/hix2_quant_abi.h"

namespace hix2_kir {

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
    hix2_v6_decode_tile_coop_w32<false>(desc, codes + off, cid, lane, q0, q1);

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
    hix2_v6_decode_tile_coop_w32_strided<false>(desc, tile_ptr, n_kt, cid, lane, q0, q1);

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

    auto prefetch_k64 = [&](int kt64, uint4& av, uint4& wv0, uint4& wv1) __attribute__((always_inline)) {
        const int ka = kt64 * 64 + a_k4 * 16;
        if (a_valid && ka < K) {
            av = *reinterpret_cast<G_CPTR(uint4)>(x_q + static_cast<uint64_t>(a_row_g) * K + ka);
        } else {
            av = make_uint4(0u, 0u, 0u, 0u);
        }
        const int kw = kt64 * 64 + w_k4 * 16;
        if (w_valid0 && kw < K) {
            wv0 = *reinterpret_cast<G_CPTR(uint4)>(w_i8 + static_cast<uint64_t>(w_row_g0) * K + kw);
        } else {
            wv0 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_valid1 && kw < K) {
            wv1 = *reinterpret_cast<G_CPTR(uint4)>(w_i8 + static_cast<uint64_t>(w_row_g1) * K + kw);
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

        #pragma nounroll
        for (int kk = 0; kk < 4; ++kk) {
            const int k_off = (kk ^ sw_l16) << 2;
            const uint4 av0 = *reinterpret_cast<const uint4*>(&sA_w[m0_w][k_off]);
            const uint4 wv0 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 0][k_off]);
            const uint4 wv1 = *reinterpret_cast<const uint4*>(&sW_w[n0_w + 16][k_off]);
            const hix2_i32x4 a0 = {static_cast<int>(av0.x), static_cast<int>(av0.y), static_cast<int>(av0.z), static_cast<int>(av0.w)};
            const hix2_i32x4 b0 = {static_cast<int>(wv0.x), static_cast<int>(wv0.y), static_cast<int>(wv0.z), static_cast<int>(wv0.w)};
            const hix2_i32x4 b1 = {static_cast<int>(wv1.x), static_cast<int>(wv1.y), static_cast<int>(wv1.z), static_cast<int>(wv1.w)};
            acc[0] = hix2_wmma_i32_s8(a0, b0, acc[0]);
            acc[1] = hix2_wmma_i32_s8(a0, b1, acc[1]);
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

        #pragma unroll 2
        for (int kk = 0; kk < 16; ++kk) {
            uint4 ar_cur = *reinterpret_cast<const uint4*>(&sA[kk][swz_idx(kk, m_lds)]);
            uint4 wr = *reinterpret_cast<const uint4*>(&sW[kk][swz_idx(kk, n_lds)]);
            if constexpr (HAS_BLK_SCALE) {
                asm volatile("" : "+v"(ar_cur.x), "+v"(ar_cur.y), "+v"(ar_cur.z), "+v"(ar_cur.w),
                                  "+v"(wr.x), "+v"(wr.y), "+v"(wr.z), "+v"(wr.w));
            }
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
