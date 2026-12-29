#pragma once
// HIX2-KIR Header-Only Unified MMA Tiles & Capability-Driven Dot Primitives
//   - FP16: KirMmaTile<P, LowRegA, UseWmma = kTargetArch.has_wmma_f16>
//   - INT8: KirI8MmaTile<P, UseWmma = false> (portable Wave32 sdot4 across RDNA1/2/3,
//           or opt-in v_wmma_i32_16x16x16_iu8 on RDNA3 with automatic sdot4 fallback)

#include "hix2_kir_sched.h"
#include "hix2_hi4_codec.h"
#include "hix2_wmma.h"

namespace hix2_kir {

// Broadcast a lane-indexed u32 operand into a uniform SGPR (zero-overhead Wave32 readlane).
__device__ __forceinline__ uint32_t kir_readlane_u32(uint32_t v, int src_lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    return hix2_readfirst_u32(
        static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), src_lane)));
#else
    (void)src_lane;
    return v;
#endif
}

// ---------------------------------------------------------------------------
// Capability-Driven Wave32 Dot-Product Primitives (zero arch-name #ifdefs)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int32_t kir_dot4_i8(uint32_t a, uint32_t b, int32_t c) {
    if constexpr (kTargetArch.has_dot4_i8) {
#if defined(__HIP_DEVICE_COMPILE__)
        return sdot4_i8(static_cast<int32_t>(a), static_cast<int32_t>(b), c);
#else
        return hi4_dot4_i8(a, b, c);
#endif
    } else {
        int32_t acc = c;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
            const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
            acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
        }
        return acc;
    }
}

__device__ __forceinline__ float kir_dot2_f16(uint32_t a, uint32_t b, float acc) {
    if constexpr (kTargetArch.has_dot2_f16) {
        return hix2_dot2_u32(a, b, acc);
    } else {
        float a0, a1, b0, b1;
        hix2_unpack_h2_word(a, a0, a1);
        hix2_unpack_h2_word(b, b0, b1);
        return fmaf(a1, b1, fmaf(a0, b0, acc));
    }
}

// Single-row f16x8 dot split across 2 accumulators (halves dependency depth; VOPD-friendly).
__device__ __forceinline__ float kir_dot_u4_split_f16(uint4 x, uint4 w, float acc) {
    float s0 = acc;
    float s1 = 0.0f;
    s0 = kir_dot2_f16(x.x, w.x, s0);
    s1 = kir_dot2_f16(x.y, w.y, s1);
    s0 = kir_dot2_f16(x.z, w.z, s0);
    s1 = kir_dot2_f16(x.w, w.w, s1);
    return s0 + s1;
}

// Checkerboard-paired f16x8 dot: .x/.y/.z/.w on s0 paired with .y/.x/.w/.z on s1.
// Distinct uint4 VGPR banks (% 4) between OPX and OPY unlock RDNA3 VOPD v_dual_dot2acc_f32_f16.
__device__ __forceinline__ void kir_dot_u4_pair_f16(
    uint4 x0, uint4 w0, float& s0,
    uint4 x1, uint4 w1, float& s1) {
    s0 = kir_dot2_f16(x0.x, w0.x, s0);
    s1 = kir_dot2_f16(x1.y, w1.y, s1);
    s0 = kir_dot2_f16(x0.y, w0.y, s0);
    s1 = kir_dot2_f16(x1.x, w1.x, s1);
    s0 = kir_dot2_f16(x0.z, w0.z, s0);
    s1 = kir_dot2_f16(x1.w, w1.w, s1);
    s0 = kir_dot2_f16(x0.w, w0.w, s0);
    s1 = kir_dot2_f16(x1.z, w1.z, s1);
}

// Shared-x 4-row checkerboard dot for RDNA3 VOPD v_dual_dot2acc_f32_f16.
__device__ __forceinline__ void kir_dot_u4_quad_f16(
    uint4 x,
    uint4 w0, uint4 w1, uint4 w2, uint4 w3,
    float& a0, float& a1, float& a2, float& a3) {
    a0 = kir_dot2_f16(x.x, w0.x, a0); a1 = kir_dot2_f16(x.y, w1.y, a1);
    a2 = kir_dot2_f16(x.x, w2.x, a2); a3 = kir_dot2_f16(x.y, w3.y, a3);
    a0 = kir_dot2_f16(x.y, w0.y, a0); a1 = kir_dot2_f16(x.x, w1.x, a1);
    a2 = kir_dot2_f16(x.y, w2.y, a2); a3 = kir_dot2_f16(x.x, w3.x, a3);
    a0 = kir_dot2_f16(x.z, w0.z, a0); a1 = kir_dot2_f16(x.w, w1.w, a1);
    a2 = kir_dot2_f16(x.z, w2.z, a2); a3 = kir_dot2_f16(x.w, w3.w, a3);
    a0 = kir_dot2_f16(x.w, w0.w, a0); a1 = kir_dot2_f16(x.z, w1.z, a1);
    a2 = kir_dot2_f16(x.w, w2.w, a2); a3 = kir_dot2_f16(x.z, w3.z, a3);
}

__device__ __forceinline__ int32_t kir_dot8_i4(uint32_t a, uint32_t b, int32_t c) {
    if constexpr (kTargetArch.has_dot8_i4) {
        return hi4_dot8(a, b, c);
    } else {
        int32_t acc = c;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += hi4_nibble(a, j) * hi4_nibble(b, j);
        }
        return acc;
    }
}

using kir_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using kir_f32x8 = float __attribute__((ext_vector_type(8)));
using kir_i32x4 = int32_t __attribute__((ext_vector_type(4)));
using kir_i32x8 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int kir_wmma_row(int lane, int i) {
    return (i << 1) | (lane >> 4);
}

template <bool HasWmma = kTargetArch.has_wmma_f16>
__device__ __forceinline__ kir_f32x8 kir_wmma_f32_f16_impl(kir_f16x16 a, kir_f16x16 b, kir_f32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (HasWmma) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
    (void)a;
    (void)b;
    return c;
}

__device__ __forceinline__ kir_f32x8 kir_wmma_f32_f16(kir_f16x16 a, kir_f16x16 b, kir_f32x8 c) {
    return kir_wmma_f32_f16_impl(a, b, c);
}

template <bool HasWmma = kTargetArch.has_wmma_i8>
__device__ __forceinline__ kir_i32x8 kir_wmma_i32_s8_impl(kir_i32x4 a, kir_i32x4 b, kir_i32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (HasWmma) return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#endif
    (void)a;
    (void)b;
    return c;
}

__device__ __forceinline__ kir_i32x8 kir_wmma_i32_s8(kir_i32x4 a, kir_i32x4 b, kir_i32x8 c) {
    return kir_wmma_i32_s8_impl(a, b, c);
}

// ---------------------------------------------------------------------------
// FP16 Unified MMA Tile
//   - UseWmma defaults to kTargetArch.has_wmma_f16 (preserves existing behavior).
//   - Pass UseWmma = false to run portable Wave32 v_dot2_f32_f16 even on RDNA3.
// ---------------------------------------------------------------------------
template <
    class P,
    bool LowRegA = false,
    bool UseWmma = kTargetArch.has_wmma_f16,
    bool EnableWmma = (UseWmma && kTargetArch.has_wmma_f16)>
struct KirMmaTile {
    using Frag = uint32_t __attribute__((ext_vector_type(P::ND)));
    // kir_store_b_chunk_lds skips B-lane rotation on RDNA3; match it when running dot2 on RDNA3.
    static constexpr bool kApplyBRot = (P::BROT != 0) && !kTargetArch.has_wmma_f16;
    float acc[P::TM][P::TN];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            #pragma unroll
            for (int j = 0; j < P::TN; ++j) acc[i][j] = 0.0f;
        }
    }

    __device__ __forceinline__ void compute_stage(
        const char* as,
        const char* bs,
        int,
        int,
        int,
        int ty,
        int tx,
        int swa,
        int swb) {
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += P::KSTEP) {
            if constexpr (LowRegA && P::BM <= 32) {
                Frag bf[P::TN];
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + P::TX * j) * P::LD * 2 + P::frag_off(kk, swb));
                }
                #pragma unroll
                for (int i = 0; i < P::TM; ++i) {
                    const Frag af = *reinterpret_cast<const Frag*>(as + (ty + P::TY * i) * P::LD * 2 + P::frag_off(kk, swa));
                    #pragma unroll
                    for (int j = 0; j < P::TN; ++j) {
                        #pragma unroll
                        for (int t = 0; t < P::ND; ++t) {
                            acc[i][j] = kir_dot2_f16(
                                af[t],
                                bf[j][kApplyBRot ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                                acc[i][j]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                Frag af[P::TM], bf[P::TN];
                #pragma unroll
                for (int i = 0; i < P::TM; ++i) {
                    af[i] = *reinterpret_cast<const Frag*>(as + (ty + P::TY * i) * P::LD * 2 + P::frag_off(kk, swa));
                }
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + P::TX * j) * P::LD * 2 + P::frag_off(kk, swb));
                }
                #pragma unroll
                for (int i = 0; i < P::TM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < P::TN; ++j) {
                        #pragma unroll
                        for (int t = 0; t < P::ND; ++t) {
                            acc[i][j] = kir_dot2_f16(
                                af[i][t],
                                bf[j][kApplyBRot ? ((P::ND == 2) ? (1 - t) : (t ^ 1)) : t],
                                acc[i][j]);
                        }
                    }
                }
            }
        }
    }

    template <class Epilogue>
    __device__ __forceinline__ void emit_outputs(
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        const Epilogue& ep) const {
        typename Epilogue::ColData cd[P::TN];
        #pragma unroll
        for (int j = 0; j < P::TN; ++j) cd[j] = ep.load_col(n0 + tx + P::TX * j, N);

        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) ep.store(row, col, acc[i][j], cd[j]);
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_elem(
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        Fn&& fn) {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) fn(row, col, acc[i][j]);
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_with(
        KirMmaTile& other,
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        Fn&& fn) {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) {
                        other.acc[i][j] = fn(row, col, acc[i][j], other.acc[i][j]);
                    }
                }
            }
        }
    }
};

#if defined(HIX2_RDNA3)
template <class P, bool LowRegA, bool UseWmma>
struct KirMmaTile<P, LowRegA, UseWmma, true> {
    hix2_f32x8 acc[P::WM][P::WN];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int mi = 0; mi < P::WM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < P::WN; ++ni) {
                acc[mi][ni] = hix2_f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }

    __device__ __forceinline__ void compute_stage(
        const char* as,
        const char* bs,
        int wm,
        int wn,
        int l16,
        int,
        int,
        int,
        int) {
        const int m_base = wm * (P::BM / P::MWAVES) + l16;
        const int n_base = wn * (P::BN / P::NWAVES) + l16;
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += 16) {
            const int kcc = kk >> 3;
            hix2_f16x16 af[P::WM];
            #pragma unroll
            for (int mi = 0; mi < P::WM; ++mi) {
                const int r = m_base + mi * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(as + P::store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(as + P::store_off(r, kcc + 1));
                af[mi] = hix2_wmma_pack_f16x16(lo, hi);
            }
            #pragma unroll
            for (int ni = 0; ni < P::WN; ++ni) {
                const int r = n_base + ni * 16;
                const v4u32 lo = *reinterpret_cast<const v4u32*>(bs + P::store_off(r, kcc));
                const v4u32 hi = *reinterpret_cast<const v4u32*>(bs + P::store_off(r, kcc + 1));
                const hix2_f16x16 bf = hix2_wmma_pack_f16x16(lo, hi);
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    acc[mi][ni] = hix2_wmma_f32_f16(af[mi], bf, acc[mi][ni]);
                }
            }
        }
    }

    template <class Epilogue>
    __device__ __forceinline__ void emit_outputs(
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        const Epilogue& ep) const {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        typename Epilogue::ColData cd[P::WN];
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            cd[ni] = ep.load_col(c_col_base + ni * 16, N);
        }
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) ep.store(row, col, acc[mi][ni][i], cd[ni]);
                    }
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_elem(
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        Fn&& fn) {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) fn(row, col, acc[mi][ni][i]);
                    }
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_with(
        KirMmaTile& other,
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        Fn&& fn) {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            other.acc[mi][ni][i] = fn(row, col, acc[mi][ni][i], other.acc[mi][ni][i]);
                        }
                    }
                }
            }
        }
    }
};
#endif

// ---------------------------------------------------------------------------
// INT8 Tile Schedule (1 byte/elem, 16-byte XOR-swizzled LDS chunks)
// ---------------------------------------------------------------------------
template <
    int BM_,
    int BN_,
    int BK_,
    int TM_,
    int TN_,
    int NBUF_ = 2,
    int PAD_ = 0,
    bool SWZ_ = true,
    int SRP_OVERRIDE_ = 0>
struct KirI8TileSchedule {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static constexpr int BK = BK_;
    static constexpr int TM = TM_;
    static constexpr int TN = TN_;
    static constexpr int NBUF = NBUF_;
    static constexpr int PAD = PAD_;
    static constexpr bool SWZ = SWZ_;

    static constexpr int TX = BN / TN;
    static constexpr int TY = BM / TM;
    static constexpr int T = TX * TY;
    static constexpr int WAVES = T / kTargetArch.wave_size;
    static constexpr int MWAVES = (WAVES == 8 && BM >= BN) ? 4 : 2;
    static constexpr int NWAVES = WAVES / MWAVES;
    static constexpr int WM = (BM / MWAVES) / 16;
    static constexpr int WN = (BN / NWAVES) / 16;

    static constexpr int LD = BK + PAD;
    static constexpr int CH = 16; // 16 int8 elements == 16 bytes
    static constexpr int CPR = BK / CH;
    static constexpr int A_CHUNKS = BM * CPR;
    static constexpr int B_CHUNKS = BN * CPR;
    static constexpr int A_PER_T = (A_CHUNKS + T - 1) / T;
    static constexpr int B_PER_T = (B_CHUNKS + T - 1) / T;
    static constexpr int A_LDS = BM * LD;
    static constexpr int B_LDS = BN * LD;
    static constexpr int STAGE = A_LDS + B_LDS;
    static constexpr int KSTEP = (SRP_OVERRIDE_ > 0) ? 16 : 8;
    static constexpr int ND = KSTEP / 4; // packed int8x4 words per KSTEP
    static constexpr int SRP = (SRP_OVERRIDE_ > 0) ? SRP_OVERRIDE_ : ((CPR <= 8) ? (8 / CPR) : 1);
    static constexpr int LDS_BYTES = NBUF * STAGE;

    static_assert(!SWZ || (PAD == 0 && (CPR == 2 || CPR == 4 || CPR == 8) && (TX % 8 == 0) && (TY % 8 == 0)), "INT8 SWZ constraints");
    static_assert((BK % KSTEP == 0) && (BK % CH == 0) && (LD % 16 == 0), "INT8 BK/LD alignment");
    static_assert((BM % TM == 0) && (BN % TN == 0), "INT8 tile divisibility");
    static_assert(T >= 32 && T <= 1024 && (T % kTargetArch.wave_size == 0), "Wave32 block size");
    static_assert(WAVES == 4 || WAVES == 8, "Wave32 count must be 4 or 8");
    static_assert(NBUF == 1 || NBUF == 2, "NBUF");
    static_assert(LDS_BYTES <= kTargetArch.lds_per_cu_bytes, "INT8 LDS exceeds arch budget");

    __device__ __forceinline__ static int store_off(int r, int kcc) {
        if constexpr (SWZ) {
            return r * LD + ((kcc ^ ((r / SRP) & (CPR - 1))) << 4);
        } else {
            return r * LD + (kcc << 4);
        }
    }

    __device__ __forceinline__ static int frag_off(int kk, int sw) {
        if constexpr (SWZ) {
            return (((kk >> 4) ^ sw) << 4) + (kk & 15);
        } else {
            return kk;
        }
    }
};

// ---------------------------------------------------------------------------
// Unified INT8 Wave32 MMA Tile
//   - UseWmma = false (default): portable Wave32 sdot4 / sudot4 across RDNA1/2/3.
//   - UseWmma = true  (opt-in):  v_wmma_i32_16x16x16_iu8 on RDNA3, clean sdot4 fallback on RDNA1/2.
// ---------------------------------------------------------------------------
template <
    class P,
    bool UseWmma = false,
    bool EnableWmma = (UseWmma && kTargetArch.has_wmma_i8)>
struct KirI8MmaTile {
    using Frag = uint32_t __attribute__((ext_vector_type(P::ND)));
    int32_t acc[P::TM][P::TN];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            #pragma unroll
            for (int j = 0; j < P::TN; ++j) acc[i][j] = 0;
        }
    }

    __device__ __forceinline__ void compute_stage(
        const char* as,
        const char* bs,
        int,
        int,
        int,
        int ty,
        int tx,
        int swa,
        int swb) {
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += P::KSTEP) {
            Frag af[P::TM], bf[P::TN];
            #pragma unroll
            for (int i = 0; i < P::TM; ++i) {
                af[i] = *reinterpret_cast<const Frag*>(as + (ty + P::TY * i) * P::LD + P::frag_off(kk, swa));
            }
            #pragma unroll
            for (int j = 0; j < P::TN; ++j) {
                bf[j] = *reinterpret_cast<const Frag*>(bs + (tx + P::TX * j) * P::LD + P::frag_off(kk, swb));
            }
            #pragma unroll
            for (int i = 0; i < P::TM; ++i) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    #pragma unroll
                    for (int t = 0; t < P::ND; ++t) {
                        acc[i][j] = kir_dot4_i8(af[i][t], bf[j][t], acc[i][j]);
                    }
                }
            }
        }
    }

    template <class Epilogue>
    __device__ __forceinline__ void emit_outputs(
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        const Epilogue& ep) const {
        typename Epilogue::ColData cd[P::TN];
        #pragma unroll
        for (int j = 0; j < P::TN; ++j) cd[j] = ep.load_col(n0 + tx + P::TX * j, N);

        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) ep.store(row, col, acc[i][j], cd[j]);
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_elem(
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        Fn&& fn) {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) fn(row, col, acc[i][j]);
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_with(
        KirI8MmaTile& other,
        int M,
        int N,
        int m0,
        int n0,
        int,
        int,
        int,
        int tx,
        int ty,
        Fn&& fn) {
        #pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row < M) {
                #pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    const int col = n0 + tx + P::TX * j;
                    if (col < N) {
                        other.acc[i][j] = fn(row, col, acc[i][j], other.acc[i][j]);
                    }
                }
            }
        }
    }
};

#if defined(HIX2_RDNA3)
template <class P, bool UseWmma>
struct KirI8MmaTile<P, UseWmma, true> {
    static_assert((P::BM % (P::MWAVES * 16)) == 0 && (P::BN % (P::NWAVES * 16)) == 0, "WMMA INT8 tile must divide 16x16");
    static_assert((P::BK % 16) == 0, "WMMA INT8 BK must divide 16");

    hix2_i32x8 acc[P::WM][P::WN];

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int mi = 0; mi < P::WM; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < P::WN; ++ni) {
                acc[mi][ni] = hix2_i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }

    __device__ __forceinline__ void compute_stage(
        const char* as,
        const char* bs,
        int wm,
        int wn,
        int l16,
        int,
        int,
        int,
        int) {
        const int m_base = wm * (P::BM / P::MWAVES) + l16;
        const int n_base = wn * (P::BN / P::NWAVES) + l16;
        #pragma unroll 1
        for (int kk = 0; kk < P::BK; kk += 16) {
            const int kcc = kk >> 4;
            hix2_i32x4 af[P::WM];
            #pragma unroll
            for (int mi = 0; mi < P::WM; ++mi) {
                const int r = m_base + mi * 16;
                af[mi] = *reinterpret_cast<const hix2_i32x4*>(as + P::store_off(r, kcc));
            }
            #pragma unroll
            for (int ni = 0; ni < P::WN; ++ni) {
                const int r = n_base + ni * 16;
                const hix2_i32x4 bf = *reinterpret_cast<const hix2_i32x4*>(bs + P::store_off(r, kcc));
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    acc[mi][ni] = hix2_wmma_i32_s8(af[mi], bf, acc[mi][ni]);
                }
            }
        }
    }

    template <class Epilogue>
    __device__ __forceinline__ void emit_outputs(
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        const Epilogue& ep) const {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        typename Epilogue::ColData cd[P::WN];
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            cd[ni] = ep.load_col(c_col_base + ni * 16, N);
        }
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) ep.store(row, col, acc[mi][ni][i], cd[ni]);
                    }
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_elem(
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        Fn&& fn) {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) fn(row, col, acc[mi][ni][i]);
                    }
                }
            }
        }
    }

    template <class Fn>
    __device__ __forceinline__ void for_each_with(
        KirI8MmaTile& other,
        int M,
        int N,
        int m0,
        int n0,
        int wm,
        int wn,
        int lane,
        int,
        int,
        Fn&& fn) {
        const int c_row_base = m0 + wm * (P::BM / P::MWAVES);
        const int c_col_base = n0 + wn * (P::BN / P::NWAVES) + hix2_wmma_col(lane);
        #pragma unroll
        for (int ni = 0; ni < P::WN; ++ni) {
            const int col = c_col_base + ni * 16;
            if (col < N) {
                #pragma unroll
                for (int mi = 0; mi < P::WM; ++mi) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = c_row_base + mi * 16 + hix2_wmma_row(lane, i);
                        if (row < M) {
                            other.acc[mi][ni][i] = fn(row, col, acc[mi][ni][i], other.acc[mi][ni][i]);
                        }
                    }
                }
            }
        }
    }
};
#endif

} // namespace hix2_kir
