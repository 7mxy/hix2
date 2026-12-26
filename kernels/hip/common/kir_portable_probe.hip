// Zero-#ifdef write-once INT8 GEMM portability probe for RDNA1/2/3.
// One generic template emits both:
//   - hix2_kir_portable_i8_sdot4: portable Wave32 sdot4/sudot4 across gfx1011/gfx1030/gfx1100
//   - hix2_kir_portable_i8_auto:  sdot4 on RDNA1/2, v_wmma_i32_16x16x16_iu8 on RDNA3

#include "hix2_kir_mma.h"

struct Hix2PortableI8Args {
    uint64_t a_va; // int8 [M, K], K multiple of 16
    uint64_t b_va; // int8 [N, K], K multiple of 16
    uint64_t c_va; // int32 [M, N]
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
};

struct PortableI32StoreEpilogue {
    G_PTR(int32_t) out;
    int ldc;
    struct ColData {};

    __device__ __forceinline__ ColData load_col(int, int) const { return ColData{}; }
    __device__ __forceinline__ void store(int row, int col, int32_t val, ColData) const {
        out[static_cast<uint64_t>(row) * static_cast<uint64_t>(ldc) + static_cast<uint64_t>(col)] = val;
    }
};

template <class P, bool UseWmma>
__device__ __forceinline__ void kir_portable_i8_gemm_impl(const Hix2PortableI8Args& args) {
    __shared__ __attribute__((aligned(16))) char lds[P::LDS_BYTES];

    const int M = static_cast<int>(args.m_tokens);
    const int N = static_cast<int>(args.n_rows);
    const int K = static_cast<int>(args.k_cols);
    if (M <= 0 || N <= 0 || K <= 0 || args.a_va == 0ull || args.b_va == 0ull || args.c_va == 0ull) {
        return;
    }

    const int lda = (args.lda > 0u) ? static_cast<int>(args.lda) : K;
    const int ldb = (args.ldb > 0u) ? static_cast<int>(args.ldb) : K;
    const int ldc = (args.ldc > 0u) ? static_cast<int>(args.ldc) : N;

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % P::TX;
    const int ty = tid / P::TX;
    const int swa = P::SWZ ? ((ty / P::SRP) & (P::CPR - 1)) : 0;
    const int swb = P::SWZ ? ((tx / P::SRP) & (P::CPR - 1)) : 0;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int wm = wave / P::NWAVES;
    const int wn = wave % P::NWAVES;

    const int m0 = static_cast<int>(blockIdx.y) * P::BM;
    const int n0 = static_cast<int>(blockIdx.x) * P::BN;
    const int nk = (K + P::BK - 1) / P::BK;
    const bool k_tail = ((K & (P::BK - 1)) != 0);

    uint32_t aoff[P::A_PER_T];
    uint32_t boff[P::B_PER_T];
    #pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BM - 1)) ? (c / P::CPR) : (P::BM - 1);
        const int kc = (c % P::CPR) * P::CH;
        const int grow = ((m0 + row) < (M - 1)) ? (m0 + row) : (M - 1);
        aoff[v] = static_cast<uint32_t>(grow * lda + kc);
    }
    #pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) {
        const int c = tid + v * P::T;
        const int row = ((c / P::CPR) < (P::BN - 1)) ? (c / P::CPR) : (P::BN - 1);
        const int kc = (c % P::CPR) * P::CH;
        const int grow = ((n0 + row) < (N - 1)) ? (n0 + row) : (N - 1);
        boff[v] = static_cast<uint32_t>(grow * ldb + kc);
    }

    hix2_kir::u32x4 ra[P::A_PER_T];
    hix2_kir::u32x4 rb[P::B_PER_T];
    const auto rsa = hix2_kir::kir_uniform_srsrc(
        args.a_va, static_cast<uint32_t>(M) * static_cast<uint32_t>(lda));
    const auto rsb = hix2_kir::kir_uniform_srsrc(
        args.b_va, static_cast<uint32_t>(N) * static_cast<uint32_t>(ldb));

    hix2_kir::KirI8MmaTile<P, UseWmma> mma;
    mma.zero();

    hix2_kir::kir_run_k_loop<P::BM, P::NBUF>(
        0,
        nk,
        [&](int kt) {
            const uint32_t kb = static_cast<uint32_t>(kt * P::BK);
            #pragma unroll
            for (int v = 0; v < P::A_PER_T; ++v) {
                const int c = tid + v * P::T;
                if (P::A_PER_T * P::T == P::A_CHUNKS || c < P::A_CHUNKS) {
                    const int kc = (c % P::CPR) * P::CH;
                    const bool ok = !k_tail || (kt * P::BK + kc < K);
                    const hix2_kir::u32x4 q = hix2_kir::kir_raw_buffer_load_b128<hix2_kir::KirCoherency::CACHE_ALL>(rsa, aoff[v], kb);
                    ra[v] = ok ? q : hix2_kir::u32x4{0u, 0u, 0u, 0u};
                }
            }
            #pragma unroll
            for (int v = 0; v < P::B_PER_T; ++v) {
                const int c = tid + v * P::T;
                if (P::B_PER_T * P::T == P::B_CHUNKS || c < P::B_CHUNKS) {
                    const int kc = (c % P::CPR) * P::CH;
                    const bool ok = !k_tail || (kt * P::BK + kc < K);
                    const hix2_kir::u32x4 q = hix2_kir::kir_raw_buffer_load_b128<hix2_kir::KirCoherency::CACHE_ALL>(rsb, boff[v], kb);
                    rb[v] = ok ? q : hix2_kir::u32x4{0u, 0u, 0u, 0u};
                }
            }
        },
        [&](int buf) {
            char* as = lds + buf * P::STAGE;
            char* bs = as + P::A_LDS;
            #pragma unroll
            for (int v = 0; v < P::A_PER_T; ++v) {
                const int c = tid + v * P::T;
                if (P::A_PER_T * P::T == P::A_CHUNKS || c < P::A_CHUNKS) {
                    *reinterpret_cast<hix2_kir::u32x4*>(as + P::store_off(c / P::CPR, c % P::CPR)) = ra[v];
                }
            }
            #pragma unroll
            for (int v = 0; v < P::B_PER_T; ++v) {
                const int c = tid + v * P::T;
                if (P::B_PER_T * P::T == P::B_CHUNKS || c < P::B_CHUNKS) {
                    *reinterpret_cast<hix2_kir::u32x4*>(bs + P::store_off(c / P::CPR, c % P::CPR)) = rb[v];
                }
            }
        },
        [&](int buf) {
            const char* as = lds + buf * P::STAGE;
            const char* bs = as + P::A_LDS;
            mma.compute_stage(as, bs, wm, wn, l16, ty, tx, swa, swb);
        });

    const PortableI32StoreEpilogue ep{reinterpret_cast<G_PTR(int32_t)>(args.c_va), ldc};
    mma.emit_outputs(M, N, m0, n0, wm, wn, lane, tx, ty, ep);
}

using PortableProbeTile = hix2_kir::KirI8TileSchedule<32, 64, 64, 4, 4, 2, 0, true, 0>;

extern "C" __global__ __launch_bounds__(PortableProbeTile::T)
void hix2_kir_portable_i8_sdot4(Hix2PortableI8Args args) {
    kir_portable_i8_gemm_impl<PortableProbeTile, false>(args);
}

extern "C" __global__ __launch_bounds__(PortableProbeTile::T)
void hix2_kir_portable_i8_auto(Hix2PortableI8Args args) {
    kir_portable_i8_gemm_impl<PortableProbeTile, hix2_kir::kTargetArch.has_wmma_i8>(args);
}
