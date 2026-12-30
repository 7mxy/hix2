#include "hix2_metal_common.h"
#include "hix2_metal_nax.h"

struct DenseGemmSkReduceArgs {
    uint64_t partial_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t ldo;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t apply_silu_scale;
    float inv_scale;
    uint32_t pad;
};

static inline void hix2_rasterize_tile(int lb, int ntm, int ntn, thread int& tm, thread int& tn) {
    // 8-col swizzled rasterization matching HIP KIR schedule for SLC/L2 locality.
    const int sw = 8;
    const int block_sz = ntm * sw;
    if (ntn <= sw || block_sz == 0) {
        tm = lb / ntn;
        tn = lb - tm * ntn;
        return;
    }
    const int grp = lb / block_sz;
    const int rem = lb - grp * block_sz;
    const int col_base = grp * sw;
    const int col_w = min(sw, ntn - col_base);
    tm = rem / col_w;
    tn = col_base + (rem - tm * col_w);
}

static inline void hix2_split_k_range(int nk_total, int n_splits, int z, thread int& kt0, thread int& kt1) {
    const int base = nk_total / n_splits;
    const int rem = nk_total % n_splits;
    kt0 = z * base + min(z, rem);
    kt1 = kt0 + base + ((z < rem) ? 1 : 0);
}

template <int BM, int BN, int BK, bool SplitK>
static inline void hix2_metal_dense_gemm_impl(
    constant Hix2DenseGemmArgs& p,
    uint3 grid_dim,
    uint3 gid,
    uint3 lid,
    threadgroup half* smem) {
    const uint32_t bid = gid.x;
    uint32_t s = 0u;
    for (uint32_t i = 0u; i < HIX2_PREFILL_MAX_GEMM_SEG; ++i) {
        if (i < p.n_seg && bid >= p.seg[i].g_begin && bid < p.seg[i].g_end) s = i;
    }
    const Hix2DenseGemmSeg sg = p.seg[s];
    if (s >= p.n_seg || bid < sg.g_begin || bid >= sg.g_end) return;

    const int M = int(p.m_tokens);
    const int K = int(p.k_cols);
    const int N = int(sg.n_rows);
    if (M <= 0 || K <= 0 || N <= 0) return;

    const int ntm = (M + BM - 1) / BM;
    const int ntn = (N + BN - 1) / BN;
    int tm = 0, tn = 0;
    hix2_rasterize_tile(int(bid - sg.g_begin), ntm, ntn, tm, tn);
    const int m0 = tm * BM;
    const int n0 = tn * BN;

    const int nk_total = (K + BK - 1) / BK;
    int kt0 = 0;
    int kt1 = nk_total;
    uint64_t out_va = sg.out_va;
    bool out_f32 = (sg.out_f32 != 0u);
    const int ldo = int(sg.ldo);
    if (SplitK) {
        const int z = int(gid.y);
        hix2_split_k_range(nk_total, int(grid_dim.y), z, kt0, kt1);
        out_va = sg.out_va + uint64_t(z) * uint64_t(M) * uint64_t(ldo) * sizeof(float);
        out_f32 = true;
    }

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX zero-TG, zero-barrier direct device-tensor GEMM fast path.
    // Eliminates tg_a/tg_b/tg_c staging + K-loop barriers (1.18x-2.07x on M5U, 85-89 TFLOPS FP16->FP32, diffs=0).
    if constexpr ((BM == 32 || BM == 64) && (BN == 64 || BN == 128)) {
        if (K >= 32 && (K & 31) == 0 && (int(sg.ldx) >= K)) {
            constexpr int kExecSg = 4;
            constexpr int kDevBK = 128;
            constexpr int kCAP = (BM * BN) / (kExecSg * 32);
            using Spec128 = hix2_metal::KirMetalNaxDevGemmF16<BM, BN, kDevBK, kExecSg>;
            using Spec32 = hix2_metal::KirMetalNaxDevGemmF16<BM, BN, 32, kExecSg>;
            device half* A_dev = reinterpret_cast<device half*>(sg.x_va);
            device half* B_dev = reinterpret_cast<device half*>(sg.w_va);
            device float* C32_d = reinterpret_cast<device float*>(out_va);
            device half* C16_d = reinterpret_cast<device half*>(out_va);
            auto tA = Spec128::make_dev_a(A_dev, K, M, int(sg.ldx));
            auto tB = Spec128::make_dev_b(B_dev, K, N, K);

            const int k_start = kt0 * BK;
            const int k_end = min(kt1 * BK, K);
            int k_cur = k_start;

            typename Spec128::op_type op128;
            typename Spec32::op_type op32;
            auto cT = op32.template get_destination_cooperative_tensor<
                typename Spec32::dev_tensor_a, typename Spec32::dev_tensor_b, float>();
            Spec32::zero_coop_tensor(cT);
            for (; k_cur + kDevBK <= k_end; k_cur += kDevBK) {
                auto mA = tA.slice(k_cur, m0);
                auto mB = tB.slice(k_cur, n0);
                op128.run(mA, mB, cT);
            }
            for (; k_cur + 32 <= k_end; k_cur += 32) {
                auto mA = tA.slice(k_cur, m0);
                auto mB = tB.slice(k_cur, n0);
                op32.run(mA, mB, cT);
            }
            #pragma unroll
            for (uint16_t i = 0; i < kCAP; ++i) {
                if (!cT.is_valid_element(i)) continue;
                auto coord = cT.get_multidimensional_index(i);
                const int gm = m0 + int(coord[1]);
                const int gn = n0 + int(coord[0]);
                if (gm < M && gn < N) {
                    const float v = cT[i];
                    if (out_f32) C32_d[uint64_t(gm) * ldo + gn] = v;
                    else C16_d[uint64_t(gm) * ldo + gn] = half(v);
                }
            }
            return;
        }
    }
#endif

    // Shared memory layout: As[BM][BK + 8], Bs[BN][BK + 8] (kept <= 32 KiB for all BM/BN/BK combos).
    constexpr int kAStride = BK + 8;
    constexpr int kBStride = BK + 8;
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + BM * kAStride;

    device const half* A_g = reinterpret_cast<device const half*>(sg.x_va);
    device const half* W_g = reinterpret_cast<device const half*>(sg.w_va);
    device float* C32_g = reinterpret_cast<device float*>(out_va);
    device half* C16_g = reinterpret_cast<device half*>(out_va);

    const uint32_t tid = lid.x; // 0..127 (4 SIMDgroups)
    const uint32_t wave = tid >> 5;
    const int lda = int(sg.ldx);

#if HIX2_METAL_HAS_NAX
    // Metal 4 NAX FP16 GEMM fast path for BK=32 tiles (32x64, 64x64, 64x128, and Split-K).
    // Uses 12 KiB max for A+B and <= 16 KiB for C staging (64x128 uses two 64x64 sub-tiles).
    if constexpr (BK == 32 && (BM == 32 || BM == 64) && (BN == 64 || BN == 128)) {
        constexpr int kSubBN = 64;
        constexpr int kNSub = BN / kSubBN;
        using NaxSpec = hix2_metal::KirMetalNaxTileSpec<BM, kSubBN, BK, 4, half, half, float, false, true, true, 1, 0>;
        using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        using TgOut = metal::tensor<threadgroup float, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        typename NaxSpec::op_type nax_op;
        auto cT0 = nax_op.template get_destination_cooperative_tensor<typename NaxSpec::tg_tensor_a, typename NaxSpec::tg_tensor_b, float>();
        auto cT1 = nax_op.template get_destination_cooperative_tensor<typename NaxSpec::tg_tensor_a, typename NaxSpec::tg_tensor_b, float>();
        NaxSpec::zero_coop_tensor(cT0);
        if constexpr (kNSub == 2) NaxSpec::zero_coop_tensor(cT1);

        threadgroup half* nax_a = smem;               // BM * 32 half (<= 4 KiB)
        threadgroup half* nax_b = smem + BM * BK;     // BN * 32 half (<= 8 KiB)

        for (int kt = kt0; kt < kt1; ++kt) {
            const int k_base = kt * BK;
            const bool k_full = (k_base + BK <= K);
            if (k_full && ((lda & 7) == 0) && ((sg.x_va & 15ull) == 0ull)) {
                constexpr int kVecA = BM * (BK / 8);
                for (int v = int(tid); v < kVecA; v += 128) {
                    const int r = v / (BK / 8);
                    const int c = (v % (BK / 8)) * 8;
                    *reinterpret_cast<threadgroup uint4*>(nax_a + r * BK + c) =
                        (m0 + r < M) ? *reinterpret_cast<device const uint4*>(A_g + uint64_t(m0 + r) * lda + k_base + c) : uint4(0u);
                }
            } else {
                for (int idx = int(tid); idx < BM * BK; idx += 128) {
                    const int r = idx / BK;
                    const int c = idx % BK;
                    nax_a[idx] = (m0 + r < M && k_base + c < K) ? A_g[uint64_t(m0 + r) * lda + k_base + c] : half(0.0f);
                }
            }
            if (k_full && ((K & 7) == 0) && ((sg.w_va & 15ull) == 0ull)) {
                constexpr int kVecB = BN * (BK / 8);
                for (int v = int(tid); v < kVecB; v += 128) {
                    const int r = v / (BK / 8);
                    const int c = (v % (BK / 8)) * 8;
                    *reinterpret_cast<threadgroup uint4*>(nax_b + r * BK + c) =
                        (n0 + r < N) ? *reinterpret_cast<device const uint4*>(W_g + uint64_t(n0 + r) * K + k_base + c) : uint4(0u);
                }
            } else {
                for (int idx = int(tid); idx < BN * BK; idx += 128) {
                    const int r = idx / BK;
                    const int c = idx % BK;
                    nax_b[idx] = (n0 + r < N && k_base + c < K) ? W_g[uint64_t(n0 + r) * K + k_base + c] : half(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TgMat tA(nax_a, metal::dextents<int32_t, 2>(BK, BM), metal::array<int32_t, 2>{1, BK});
            TgMat tB0(nax_b, metal::dextents<int32_t, 2>(BK, kSubBN), metal::array<int32_t, 2>{1, BK});
            nax_op.run(tA, tB0, cT0);
            if constexpr (kNSub == 2) {
                TgMat tB1(nax_b + kSubBN * BK, metal::dextents<int32_t, 2>(BK, kSubBN), metal::array<int32_t, 2>{1, BK});
                nax_op.run(tA, tB1, cT1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Reuse smem as tg_c[BM * 64] float (<= 16 KiB, fits inside existing 64x128/64x64/32x64 smem? Wait: allocate safely!).
        threadgroup float* tg_c = reinterpret_cast<threadgroup float*>(smem);
        // NOTE: caller guarantees sizeof(smem) >= BM * 64 * sizeof(float) (see kernel definitions below).
        for (int sub = 0; sub < kNSub; ++sub) {
            TgOut tC(tg_c, metal::dextents<int32_t, 2>(kSubBN, BM), metal::array<int32_t, 2>{1, kSubBN});
            if (sub == 0) cT0.store(tC);
            else cT1.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int cn_base = n0 + sub * kSubBN;
            for (int idx = int(tid); idx < BM * kSubBN; idx += 128) {
                const int r = idx / kSubBN;
                const int c = idx % kSubBN;
                const int gm = m0 + r;
                const int gn = cn_base + c;
                if (gm < M && gn < N) {
                    const float v = tg_c[idx];
                    if (out_f32) C32_g[uint64_t(gm) * ldo + gn] = v;
                    else C16_g[uint64_t(gm) * ldo + gn] = half(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
#endif

    const int wm = int(wave >> 1); // 0..1 (M halves)
    const int wn = int(wave & 1u); // 0..1 (N halves)
    constexpr int WM_TILE = BM / 2;
    constexpr int WN_TILE = BN / 2;
    constexpr int M8 = WM_TILE / 8;
    constexpr int N8 = WN_TILE / 8;
    constexpr int K8 = BK / 8;

    simdgroup_float8x8 acc[M8][N8];
    for (int mi = 0; mi < M8; ++mi) {
        for (int ni = 0; ni < N8; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (int kt = kt0; kt < kt1; ++kt) {
        const int k_base = kt * BK;
        const bool k_full = (k_base + BK <= K);

        // Cooperative vectorized A load [BM, BK]
        if (k_full && ((lda & 7) == 0) && ((sg.x_va & 15ull) == 0ull) && ((BK & 7) == 0)) {
            constexpr int kVecPerRow = BK / 8;
            constexpr int kTotalVecA = BM * kVecPerRow;
            for (int v = int(tid); v < kTotalVecA; v += 128) {
                const int r = v / kVecPerRow;
                const int c = (v % kVecPerRow) * 8;
                uint4 val = uint4(0u);
                if (m0 + r < M) {
                    val = *reinterpret_cast<device const uint4*>(A_g + uint64_t(m0 + r) * lda + k_base + c);
                }
                *reinterpret_cast<threadgroup uint4*>(As + r * kAStride + c) = val;
            }
        } else {
            constexpr int kTotalElemA = BM * BK;
            for (int idx = int(tid); idx < kTotalElemA; idx += 128) {
                const int r = idx / BK;
                const int c = idx % BK;
                half v = half(0.0f);
                if (m0 + r < M && k_base + c < K) v = A_g[uint64_t(m0 + r) * lda + k_base + c];
                As[r * kAStride + c] = v;
            }
        }

        // Cooperative vectorized W load [BN, BK]
        if (k_full && ((K & 7) == 0) && ((sg.w_va & 15ull) == 0ull) && ((BK & 7) == 0)) {
            constexpr int kVecPerRow = BK / 8;
            constexpr int kTotalVecB = BN * kVecPerRow;
            for (int v = int(tid); v < kTotalVecB; v += 128) {
                const int r = v / kVecPerRow;
                const int c = (v % kVecPerRow) * 8;
                uint4 val = uint4(0u);
                if (n0 + r < N) {
                    val = *reinterpret_cast<device const uint4*>(W_g + uint64_t(n0 + r) * K + k_base + c);
                }
                *reinterpret_cast<threadgroup uint4*>(Bs + r * kBStride + c) = val;
            }
        } else {
            constexpr int kTotalElemB = BN * BK;
            for (int idx = int(tid); idx < kTotalElemB; idx += 128) {
                const int r = idx / BK;
                const int c = idx % BK;
                half v = half(0.0f);
                if (n0 + r < N && k_base + c < K) v = W_g[uint64_t(n0 + r) * K + k_base + c];
                Bs[r * kBStride + c] = v;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ki = 0; ki < K8; ++ki) {
            simdgroup_half8x8 b_frag[N8];
            for (int ni = 0; ni < N8; ++ni) {
                // Bs is [BN, BK]; transpose_matrix=true gives [BK, BN] right-hand operand for A * W^T!
                simdgroup_load(
                    b_frag[ni],
                    Bs + (wn * WN_TILE + ni * 8) * kBStride + ki * 8,
                    kBStride,
                    ulong2(0, 0),
                    true);
            }
            for (int mi = 0; mi < M8; ++mi) {
                simdgroup_half8x8 a_frag;
                simdgroup_load(
                    a_frag,
                    As + (wm * WM_TILE + mi * 8) * kAStride + ki * 8,
                    kAStride,
                    ulong2(0, 0),
                    false);
                for (int ni = 0; ni < N8; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag, b_frag[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse smem (cast as float) per SIMDgroup as 4 x [8][8] or [16][16] staging to keep bounds exact!
    // Each SIMDgroup writes an 8x8 tile at a time into its private 64-float slice (`Cs_wave`), zero extra TG mem!
    threadgroup float* Cs_wave = reinterpret_cast<threadgroup float*>(smem) + wave * 64u;
    for (int mi = 0; mi < M8; ++mi) {
        const int rm = m0 + wm * WM_TILE + mi * 8;
        if (rm >= M) break;
        for (int ni = 0; ni < N8; ++ni) {
            const int cn = n0 + wn * WN_TILE + ni * 8;
            if (cn >= N) break;
            if (rm + 8 <= M && cn + 8 <= N) {
                if (out_f32) {
                    simdgroup_store(acc[mi][ni], C32_g + uint64_t(rm) * ldo + cn, ulong(ldo), ulong2(0, 0), false);
                } else {
                    simdgroup_store(acc[mi][ni], Cs_wave, 8, ulong2(0, 0), false);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const uint32_t lane = tid & 31u;
                    const bool vec_ok = (((uint64_t(C16_g + uint64_t(rm) * ldo + cn)) & 15ull) == 0ull) && ((ldo & 7) == 0);
                    if (vec_ok) {
                        if (lane < 8u) {
                            const uint4 v4 = uint4(
                                hix2_pack_h2_bits(Cs_wave[lane * 8u + 0u], Cs_wave[lane * 8u + 1u]),
                                hix2_pack_h2_bits(Cs_wave[lane * 8u + 2u], Cs_wave[lane * 8u + 3u]),
                                hix2_pack_h2_bits(Cs_wave[lane * 8u + 4u], Cs_wave[lane * 8u + 5u]),
                                hix2_pack_h2_bits(Cs_wave[lane * 8u + 6u], Cs_wave[lane * 8u + 7u]));
                            *reinterpret_cast<device uint4*>(C16_g + uint64_t(rm + int(lane)) * ldo + cn) = v4;
                        }
                    } else {
                        for (uint32_t idx = lane; idx < 64u; idx += 32u) {
                            const uint32_t r = idx >> 3;
                            const uint32_t c = idx & 7u;
                            C16_g[uint64_t(rm + int(r)) * ldo + (cn + int(c))] = half(Cs_wave[idx]);
                        }
                    }
                }
            } else {
                simdgroup_store(acc[mi][ni], Cs_wave, 8, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t lane = tid & 31u;
                for (uint32_t idx = lane; idx < 64u; idx += 32u) {
                    const int r = int(idx >> 3);
                    const int c = int(idx & 7u);
                    if (rm + r < M && cn + c < N) {
                        const float v = Cs_wave[idx];
                        if (out_f32) C32_g[uint64_t(rm + r) * ldo + (cn + c)] = v;
                        else C16_g[uint64_t(rm + r) * ldo + (cn + c)] = half(v);
                    }
                }
            }
        }
    }
}

// Tile sizes tuned for Apple Silicon 32 KiB TG memory + block=128 (4 SIMDgroups):
// - 128x128 uses BK=16 -> (128*24 + 128*24)*2 = 12,288 B
// - 64x128 uses BK=32  -> (64*40 + 128*40)*2  = 15,360 B
// - 64x64 uses BK=32   -> (64*40 + 64*40)*2   = 10,240 B
// - 32x64 uses BK=32   -> (32*40 + 64*40)*2   =  7,680 B
kernel void hix2_dense_gemm_128x128(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[128 * 24 + 128 * 24];
    hix2_metal_dense_gemm_impl<128, 128, 16, false>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_64x128(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[64 * 64 * 2]; // 16 KiB (fits NAX tg_c[64*64] float AND A+B 12 KiB)
    hix2_metal_dense_gemm_impl<64, 128, 32, false>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_64x64(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[64 * 64 * 2]; // 16 KiB
    hix2_metal_dense_gemm_impl<64, 64, 32, false>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_32x64(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[32 * 64 * 2]; // 8 KiB
    hix2_metal_dense_gemm_impl<32, 64, 32, false>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_64x128_sk(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[64 * 64 * 2]; // 16 KiB
    hix2_metal_dense_gemm_impl<64, 128, 32, true>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_64x64_sk(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[64 * 64 * 2]; // 16 KiB
    hix2_metal_dense_gemm_impl<64, 64, 32, true>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_32x64_sk(
    constant Hix2DenseGemmArgs& p [[buffer(0)]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half smem[32 * 64 * 2]; // 8 KiB
    hix2_metal_dense_gemm_impl<32, 64, 32, true>(p, grid_dim, gid, lid, smem);
}

kernel void hix2_dense_gemm_sk_reduce(
    constant DenseGemmSkReduceArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.y;
    if (m >= args.m_tokens) return;
    device const float* part = reinterpret_cast<device const float*>(args.partial_va);
    const uint64_t plane_stride = uint64_t(args.m_tokens) * args.n_rows;

    auto silu_scale = [&](float v) -> float {
        return hix2_round_f16_f(hix2_silu_f32(v * args.inv_scale));
    };

    if (args.pad == 1u && (args.n_rows & 3u) == 0u && (args.ldo & 3u) == 0u &&
        ((args.partial_va | args.out_va) & 15ull) == 0ull) {
        const uint32_t col = (gid.x * 256u + lid.x) * 4u;
        if (col >= args.n_rows) return;
        const uint64_t elem_off = uint64_t(m) * args.n_rows + col;
        float4 acc = float4(0.0f);
        for (uint32_t z = 0u; z < args.split_k; ++z) {
            acc += *reinterpret_cast<device const float4*>(part + uint64_t(z) * plane_stride + elem_off);
        }
        if (args.apply_silu_scale != 0u) {
            acc.x = silu_scale(acc.x);
            acc.y = silu_scale(acc.y);
            acc.z = silu_scale(acc.z);
            acc.w = silu_scale(acc.w);
        }
        const uint64_t out_off = uint64_t(m) * args.ldo + col;
        if (args.out_f32 != 0u) {
            *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(args.out_va) + out_off) = acc;
        } else {
            const uint32_t p0 = hix2_pack_h2_bits(acc.x, acc.y);
            const uint32_t p1 = hix2_pack_h2_bits(acc.z, acc.w);
            *reinterpret_cast<device uint2*>(reinterpret_cast<device uint16_t*>(args.out_va) + out_off) = uint2(p0, p1);
        }
        return;
    }

    const uint32_t col = gid.x * 256u + lid.x;
    if (col >= args.n_rows) return;
    const uint64_t elem_off = uint64_t(m) * args.n_rows + col;
    float acc = 0.0f;
    for (uint32_t z = 0u; z < args.split_k; ++z) {
        acc += part[uint64_t(z) * plane_stride + elem_off];
    }
    if (args.apply_silu_scale != 0u) acc = silu_scale(acc);
    const uint64_t out_off = uint64_t(m) * args.ldo + col;
    if (args.out_f32 != 0u) {
        reinterpret_cast<device float*>(args.out_va)[out_off] = acc;
    } else {
        reinterpret_cast<device uint16_t*>(args.out_va)[out_off] = hix2_f2h_bits(acc);
    }
}

// Fast small-N (1..4) prefill GEMM: reads X[M, K] ONCE with uint4 vector loads (1,189 GB/s on M5U,
// 4.39x faster than hix2_dense_gemv_f16_m8 on hc_inj M=1536, N=4, K=8192).
// Grid: (ceil(M / 4), 1, 1), Block: (128, 1, 1) (1 SIMDgroup per token row).
kernel void hix2_dense_gemm_smalln_f16(
    constant Hix2DenseGemvArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x * 4u + (lid.x >> 5);
    const uint32_t lane = lid.x & 31u;
    if (m >= args.m_tokens || args.n_rows == 0u || args.n_rows > 4u || (args.k_cols & 7u) != 0u) return;

    const uint32_t N = args.n_rows;
    const uint32_t K = args.k_cols;
    device const uint4* x4 = reinterpret_cast<device const uint4*>(args.x_va + uint64_t(m) * K * 2ull);
    device const half* w_base = reinterpret_cast<device const half*>(args.w_va);
    const float4 acc = hix2_metal::kir_metal_smalln_f16_gemv_row(x4, w_base, N, K, lane);
    if (lane == 0u) {
        if (args.out_f32_va != 0ull) {
            device float* o32 = reinterpret_cast<device float*>(args.out_f32_va) + uint64_t(m) * N;
            for (uint32_t r = 0u; r < N; ++r) o32[r] = acc[r];
        } else {
            device half* o16 = reinterpret_cast<device half*>(args.out_f16_va) + uint64_t(m) * N;
            if (N == 4u && ((args.out_f16_va & 7ull) == 0ull)) {
                *reinterpret_cast<device uint2*>(o16) = as_type<uint2>(half4(acc));
            } else {
                for (uint32_t r = 0u; r < N; ++r) o16[r] = half(acc[r]);
            }
        }
    }
}
