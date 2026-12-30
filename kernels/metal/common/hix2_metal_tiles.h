#pragma once
// HIX2-KIR-METAL: Typed Global/Threadgroup/Register Tiles (simdgroup_matrix & optional NAX).
//
// Design baseline: HIX2-KIR Roadmap 10K Phase 1 (zero-conflict shared Metal header).
// Mirrors kernels/hip/common/hix2_kir_tiles.h for Apple Silicon (SIMD width = 32 lanes,
// 32-bank threadgroup memory, 32 KiB per-threadgroup default budget).

#include <metal_stdlib>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HIX2_METAL_HAS_NAX 1
#else
#define HIX2_METAL_HAS_NAX 0
#endif

namespace hix2_metal {

constant constexpr int kSimdWidth = 32;
constant constexpr int kTgBanks = 32;
constant constexpr int kMaxThreadgroupBytes = 32768;

template <typename A, typename B, bool Cond>
struct ConditionalType {
    using type = A;
};

template <typename A, typename B>
struct ConditionalType<A, B, false> {
    using type = B;
};

template <int N>
constexpr bool is_pow2() {
    return (N > 0) && ((N & (N - 1)) == 0);
}

// ---------------------------------------------------------------------------
// Global Layout: KirMetalGl<T, B, D, R, C, Mutable>
// ---------------------------------------------------------------------------
template <
    typename T,
    int B_ = 1,
    int D_ = 1,
    int R_ = -1,
    int C_ = -1,
    bool Mutable_ = false>
struct KirMetalGl {
    using dtype = T;
    using ptr_type = typename ConditionalType<device T*, device const T*, Mutable_>::type;
    static constant constexpr int kBatch = B_;
    static constant constexpr int kDepth = D_;
    static constant constexpr int kRows = R_;
    static constant constexpr int kCols = C_;
    static constant constexpr bool kMutable = Mutable_;

    static_assert(B_ != 0 && D_ != 0 && R_ != 0 && C_ != 0, "KirMetalGl dims must be >0 or runtime (-1)");

    ptr_type ptr;
    uint32_t b;
    uint32_t d;
    uint32_t r;
    uint32_t c;
    uint64_t row_stride;

    inline KirMetalGl(
        ptr_type p,
        uint32_t b_rt = uint32_t(B_ > 0 ? B_ : 1),
        uint32_t d_rt = uint32_t(D_ > 0 ? D_ : 1),
        uint32_t r_rt = uint32_t(R_ > 0 ? R_ : 1),
        uint32_t c_rt = uint32_t(C_ > 0 ? C_ : 1),
        uint64_t row_stride_elems = 0ull)
        : ptr(p),
          b(B_ > 0 ? uint32_t(B_) : b_rt),
          d(D_ > 0 ? uint32_t(D_) : d_rt),
          r(R_ > 0 ? uint32_t(R_) : r_rt),
          c(C_ > 0 ? uint32_t(C_) : c_rt),
          row_stride(row_stride_elems > 0ull ? row_stride_elems : uint64_t(C_ > 0 ? uint32_t(C_) : c_rt)) {}

    inline uint64_t offset(uint32_t bi, uint32_t di, uint32_t ri, uint32_t ci) const {
        const uint64_t linear_row = (uint64_t(bi) * uint64_t(d) + uint64_t(di)) * uint64_t(r) + uint64_t(ri);
        return linear_row * row_stride + uint64_t(ci);
    }

    inline ptr_type at(uint32_t bi, uint32_t di, uint32_t ri, uint32_t ci) const {
        return ptr + offset(bi, di, ri, ci);
    }
};

// ---------------------------------------------------------------------------
// Threadgroup Tile Shape (padding or bank-free XOR swizzle for 32 banks)
// ---------------------------------------------------------------------------
template <
    typename T,
    int Rows_,
    int Cols_,
    int PadElems_ = 0,
    bool Swizzle_ = false,
    int AccessBytes_ = 16,
    int MaxTgBytes_ = kMaxThreadgroupBytes>
struct KirMetalStShape {
    using dtype = T;
    static constant constexpr int kRows = Rows_;
    static constant constexpr int kCols = Cols_;
    static constant constexpr int kPadElems = PadElems_;
    static constant constexpr bool kSwizzle = Swizzle_;
    static constant constexpr int kAccessBytes = AccessBytes_;
    static constant constexpr int kStrideElems = Cols_ + PadElems_;
    static constant constexpr int kRowDataBytes = Cols_ * int(sizeof(T));
    static constant constexpr int kRowStrideBytes = kStrideElems * int(sizeof(T));
    static constant constexpr int kChunksPerRow = kRowDataBytes / AccessBytes_;
    static constant constexpr int kTotalElems = Rows_ * kStrideElems;
    static constant constexpr int kTotalBytes = kTotalElems * int(sizeof(T));
    static constant constexpr int kSwzBits =
        (kChunksPerRow == 2) ? 1 :
        (kChunksPerRow == 4) ? 2 :
        (kChunksPerRow == 8) ? 3 :
        (kChunksPerRow >= 16) ? 4 : 0;
    static constant constexpr int kSwzMask = (1 << kSwzBits) - 1;
    static constant constexpr int kRowsPerCycle =
        (kRowStrideBytes >= kTgBanks * 4) ? 1 : ((kTgBanks * 4) / kRowStrideBytes);

    static_assert(Rows_ > 0 && Cols_ > 0, "KirMetalStShape dims must be positive");
    static_assert(PadElems_ >= 0, "PadElems must be non-negative");
    static_assert(AccessBytes_ == 4 || AccessBytes_ == 8 || AccessBytes_ == 16, "AccessBytes must be 4/8/16");
    static_assert(
        !Swizzle_ || (PadElems_ == 0 && (kRowDataBytes % AccessBytes_) == 0 && is_pow2<kChunksPerRow>() && kChunksPerRow >= 2),
        "XOR swizzle requires PadElems==0 and pow2 ChunksPerRow >= 2");
    static_assert(kTotalBytes <= MaxTgBytes_, "KirMetalStShape exceeds threadgroup memory budget");

    static inline constexpr int swizzle_chunk(int row, int chunk) {
        return Swizzle_ ? (chunk ^ ((row / kRowsPerCycle) & kSwzMask)) : chunk;
    }

    static inline constexpr int elem_offset(int row, int col) {
        if (Swizzle_) {
            const int col_bytes = col * int(sizeof(T));
            const int chunk = col_bytes / AccessBytes_;
            const int intra = col_bytes % AccessBytes_;
            const int swz_bytes = row * kRowStrideBytes + swizzle_chunk(row, chunk) * AccessBytes_ + intra;
            return swz_bytes / int(sizeof(T));
        }
        return row * kStrideElems + col;
    }
};

// Lightweight threadgroup tile view (wraps a caller-declared `threadgroup T[]` buffer).
template <
    typename T,
    int Rows_,
    int Cols_,
    int PadElems_ = 0,
    bool Swizzle_ = false>
struct KirMetalStView {
    using dtype = T;
    using shape_type = KirMetalStShape<T, Rows_, Cols_, PadElems_, Swizzle_>;
    static constant constexpr int kRows = Rows_;
    static constant constexpr int kCols = Cols_;
    static constant constexpr int kStrideElems = shape_type::kStrideElems;
    static constant constexpr int kTotalElems = shape_type::kTotalElems;
    static constant constexpr int kTotalBytes = shape_type::kTotalBytes;

    threadgroup T* data;

    inline KirMetalStView(threadgroup T* base) : data(base) {}

    inline threadgroup T* ptr_at(int row, int col) const {
        return data + shape_type::elem_offset(row, col);
    }

    inline void store_elem(int row, int col, T val) const {
        data[shape_type::elem_offset(row, col)] = val;
    }

    inline T load_elem(int row, int col) const {
        return data[shape_type::elem_offset(row, col)];
    }
};

template <typename ParentView, int SubRows_, int SubCols_>
struct KirMetalStSubtile {
    using dtype = typename ParentView::dtype;
    using shape_type = typename ParentView::shape_type;
    static constant constexpr int kRows = SubRows_;
    static constant constexpr int kCols = SubCols_;

    static_assert(SubRows_ > 0 && SubRows_ <= ParentView::kRows, "subtile rows out of bounds");
    static_assert(SubCols_ > 0 && SubCols_ <= ParentView::kCols, "subtile cols out of bounds");
    static_assert((ParentView::kRows % SubRows_) == 0, "subtile rows must divide parent");
    static_assert((ParentView::kCols % SubCols_) == 0, "subtile cols must divide parent");

    threadgroup dtype* base;
    int row_origin;
    int col_origin;

    inline threadgroup dtype* ptr_at(int row, int col) const {
        return base + shape_type::elem_offset(row_origin + row, col_origin + col);
    }
};

template <int SubRows, int SubCols, typename ParentView>
static inline KirMetalStSubtile<ParentView, SubRows, SubCols> kir_metal_subtile_inplace(
    thread const ParentView& parent,
    int tile_row_idx,
    int tile_col_idx) {
    return KirMetalStSubtile<ParentView, SubRows, SubCols>{
        parent.data,
        tile_row_idx * SubRows,
        tile_col_idx * SubCols,
    };
}

// ---------------------------------------------------------------------------
// Register Tile: simdgroup_matrix<T, 8, 8> & SIMD32 Vector
// ---------------------------------------------------------------------------
struct KirMetalSimd8Layout {
    static constant constexpr int kAtomM = 8;
    static constant constexpr int kAtomN = 8;
    static constant constexpr int kAtomK = 8;
};

template <typename AccT, int TileM_, int TileN_, typename Layout_ = KirMetalSimd8Layout>
struct KirMetalRtSimd8 {
    using dtype = AccT;
    using layout_type = Layout_;
    static constant constexpr int kTileM = TileM_;
    static constant constexpr int kTileN = TileN_;
    static constant constexpr int kM8 = TileM_ / 8;
    static constant constexpr int kN8 = TileN_ / 8;

    static_assert(TileM_ > 0 && (TileM_ % 8 == 0), "TileM must be divisible by 8");
    static_assert(TileN_ > 0 && (TileN_ % 8 == 0), "TileN must be divisible by 8");

    metal::simdgroup_matrix<AccT, 8, 8> frag[kM8][kN8];

    inline void zero() {
        for (int mi = 0; mi < kM8; ++mi) {
            for (int ni = 0; ni < kN8; ++ni) {
                frag[mi][ni] = metal::make_filled_simdgroup_matrix<AccT, 8, 8>(AccT(0));
            }
        }
    }

    template <typename ElemT, int BK, int PadA, int PadB>
    inline void mma_step_tg(
        thread const KirMetalStView<ElemT, TileM_, BK, PadA, false>& a_tile,
        thread const KirMetalStView<ElemT, TileN_, BK, PadB, false>& b_tile,
        int k8_idx) {
        static_assert(BK > 0 && (BK % 8 == 0), "BK must be a positive multiple of 8 for simdgroup_matrix 8x8");
        metal::simdgroup_matrix<ElemT, 8, 8> b_frag[kN8];
        for (int ni = 0; ni < kN8; ++ni) {
            metal::simdgroup_load(
                b_frag[ni],
                b_tile.ptr_at(ni * 8, k8_idx * 8),
                metal::ulong(b_tile.kStrideElems),
                metal::ulong2(0, 0),
                true);
        }
        for (int mi = 0; mi < kM8; ++mi) {
            metal::simdgroup_matrix<ElemT, 8, 8> a_frag;
            metal::simdgroup_load(
                a_frag,
                a_tile.ptr_at(mi * 8, k8_idx * 8),
                metal::ulong(a_tile.kStrideElems),
                metal::ulong2(0, 0),
                false);
            for (int ni = 0; ni < kN8; ++ni) {
                metal::simdgroup_multiply_accumulate(frag[mi][ni], a_frag, b_frag[ni], frag[mi][ni]);
            }
        }
    }

    inline void store_tile_tg(threadgroup AccT* dst, uint32_t stride) const {
        for (int mi = 0; mi < kM8; ++mi) {
            for (int ni = 0; ni < kN8; ++ni) {
                metal::simdgroup_store(
                    frag[mi][ni],
                    dst + uint32_t(mi * 8) * stride + uint32_t(ni * 8),
                    metal::ulong(stride),
                    metal::ulong2(0, 0),
                    false);
            }
        }
    }

    inline void store_tile_global(device AccT* dst, uint32_t stride) const {
        for (int mi = 0; mi < kM8; ++mi) {
            for (int ni = 0; ni < kN8; ++ni) {
                metal::simdgroup_store(
                    frag[mi][ni],
                    dst + uint64_t(mi * 8) * uint64_t(stride) + uint64_t(ni * 8),
                    metal::ulong(stride),
                    metal::ulong2(0, 0),
                    false);
            }
        }
    }
};

template <typename T, int Len_>
struct KirMetalRv {
    using dtype = T;
    static constant constexpr int kLen = Len_;
    static constant constexpr int kElemsPerLane = Len_ / kSimdWidth;

    static_assert(Len_ > 0 && (Len_ % kSimdWidth == 0), "KirMetalRv len must be divisible by 32");

    T data[kElemsPerLane];

    inline void fill(T val) {
        for (int i = 0; i < kElemsPerLane; ++i) data[i] = val;
    }
};

// ---------------------------------------------------------------------------
// Optional Metal 4 / M5U NAX Wrappers (mpp::tensor_ops::matmul2d) & 3.2 fallback
// ---------------------------------------------------------------------------
} // namespace hix2_metal

#include "hix2_metal_nax.h"

namespace hix2_metal {

// Serpentine / column-group tile rasterization matching HIP KIR L2/SLC locality.
template <int SwizzleWidth = 8>
static inline void kir_metal_rasterize_tile(int lb, int ntm, int ntn, thread int& tm, thread int& tn) {
    const int block_sz = ntm * SwizzleWidth;
    if (ntn <= SwizzleWidth || block_sz <= 0) {
        tm = lb / ntn;
        tn = lb - tm * ntn;
        return;
    }
    const int grp = lb / block_sz;
    const int rem = lb - grp * block_sz;
    const int col_base = grp * SwizzleWidth;
    const int col_w = metal::min(SwizzleWidth, ntn - col_base);
    tm = rem / col_w;
    tn = col_base + (rem - tm * col_w);
}

// Cooperative 16-byte coalesced staging of gathered int8 MoE activation tile A[BM, BK]
// from global memory into threadgroup memory (zero padding, bank-aligned uint4 transfers).
template <uint32_t BM, uint32_t BK, uint32_t CTA_THREADS>
static inline void kir_metal_moe_stage_a_u4(
    device const int8_t* x_i8,
    threadgroup int8_t* tg_a,
    threadgroup const int32_t* s_pid,
    uint32_t count,
    uint32_t x_stride,
    uint32_t k0,
    uint32_t tid,
    uint32_t x_i8_div = 1u) {
    static_assert((BK % 16u) == 0u, "BK must be divisible by 16");
    constexpr uint32_t U4_PER_ROW = BK / 16u;
    constexpr uint32_t TOT_U4 = BM * U4_PER_ROW;
    for (uint32_t i = tid; i < TOT_U4; i += CTA_THREADS) {
        const uint32_t ar = i / U4_PER_ROW;
        const uint32_t ac16 = (i % U4_PER_ROW) << 4;
        metal::uint4 av = metal::uint4(0u);
        if (ar < count) {
            const int32_t p = s_pid[ar];
            if (p >= 0) {
                const uint32_t x_row = (x_i8_div > 1u) ? (uint32_t(p) / x_i8_div) : uint32_t(p);
                av = *reinterpret_cast<device const metal::uint4*>(x_i8 + uint64_t(x_row) * x_stride + k0 + ac16);
            }
        }
        *reinterpret_cast<threadgroup metal::uint4*>(tg_a + ar * BK + ac16) = av;
    }
}

// Reusable 4-byte TG LUT gather for HI2 v6/v7 codebook decoders (cid=17/18/38).
static inline uint32_t kir_metal_hi2_lut_u8x4_tg(threadgroup const uint8_t* lut, uint32_t idx) {
    const uint32_t b0 = uint32_t(lut[idx & 0x7Fu]);
    const uint32_t b1 = uint32_t(lut[(idx >> 8) & 0x7Fu]);
    const uint32_t b2 = uint32_t(lut[(idx >> 16) & 0x7Fu]);
    const uint32_t b3 = uint32_t(lut[(idx >> 24) & 0x7Fu]);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Shared Wave32 TG-LUT pair decoder for HI2 v6/v7 p3sum codebooks (cid=17/18/38).
// `wptr` is optional non-null AoS tile base; when provided, uses direct L1 broadcast
// reads + single 64-bit shift (1.106x on M5U p3sum_pair_tg, bit-exact).
template <
    uint32_t CID,
    typename LoadWordFn,
    typename ShflU32Fn,
    typename Umul24Fn,
    typename AlignBitFn,
    typename ExtractKsc9Fn,
    typename ExtractKsc7Fn>
static inline void kir_metal_hi2_decode_p3sum_pair_tg(
    uint32_t lane,
    uint32_t k0,
    uint32_t k1,
    threadgroup const uint8_t* tg_lut,
    LoadWordFn load_word_fn,
    ShflU32Fn shfl_u32_fn,
    Umul24Fn umul24_fn,
    AlignBitFn alignbit_fn,
    ExtractKsc9Fn extract_ksc9_fn,
    ExtractKsc7Fn extract_ksc7_fn,
    thread uint32_t& q03,
    thread uint32_t& q47,
    device const uint32_t* wptr = nullptr) {
    const uint32_t h = lane & 1u;
    if constexpr (CID == 17u) {
        uint32_t x0 = 0u, x1 = 0u, f_raw = 0u;
        if (wptr != nullptr) {
            int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
            if (s9 < 0) s9 += 576;
            const uint32_t wi0 = static_cast<uint32_t>(s9 >> 5);
            const uint32_t sb0 = static_cast<uint32_t>(s9 & 31);
            const uint32_t wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
            const uint64_t p64 = uint64_t(wptr[wi1]) | (uint64_t(wptr[wi0]) << 32);
            x1 = static_cast<uint32_t>(p64 >> (31u - sb0)) & 0xFFFFFFu;
            x0 = static_cast<uint32_t>(p64 >> (40u - sb0)) & 0xFFFFFFu;
            f_raw = wptr[18u + (lane >> 2)];
        } else {
            const uint32_t w_lo = load_word_fn();
            extract_ksc9_fn(w_lo, lane, x0, x1);
            f_raw = shfl_u32_fn(w_lo, 18u + (lane >> 2));
        }
        const uint32_t f_sh = f_raw >> ((lane & 3u) * 2u);
        const uint32_t a0 = umul24_fn(x0, k0);
        const uint32_t a1 = umul24_fn(x1, k1);
        const uint32_t v0 = kir_metal_hi2_lut_u8x4_tg(tg_lut, (a0 >> 1) & 0x77777777u);
        const uint32_t v1 = kir_metal_hi2_lut_u8x4_tg(tg_lut, (a1 >> 1) & 0x77777777u);
        q03 = (((v0 + (f_sh & 0x01010101u) * 32u) + 0x80808080u) - 0x90909090u) ^ 0x80808080u;
        q47 = (((v1 + ((f_sh >> 1) & 0x01010101u) * 32u) + 0x80808080u) - 0x90909090u) ^ 0x80808080u;
    } else if constexpr (CID == 18u) {
        uint32_t x0 = 0u, x1 = 0u, f_raw = 0u;
        if (wptr != nullptr) {
            int s7 = static_cast<int>(2u * lane + 1u) * 7 - 24;
            if (s7 < 0) s7 += 448;
            const uint32_t wi0 = static_cast<uint32_t>(s7 >> 5);
            const uint32_t sb0 = static_cast<uint32_t>(s7 & 31);
            const uint32_t wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
            const uint64_t p64 = uint64_t(wptr[wi1]) | (uint64_t(wptr[wi0]) << 32);
            const uint32_t w31 = static_cast<uint32_t>(p64 >> (33u - sb0));
            x0 = (w31 >> 7) & 0xFFFFFFu;
            x1 = w31 & 0xFFFFFFu;
            f_raw = wptr[14u + (lane >> 1)];
        } else {
            const uint32_t w_lo = load_word_fn();
            extract_ksc7_fn(w_lo, lane, x0, x1);
            f_raw = shfl_u32_fn(w_lo, 14u + (lane >> 1));
        }
        const uint32_t f_sh = f_raw >> (h * 4u);
        const uint32_t a0 = umul24_fn(x0, k0);
        const uint32_t a1 = umul24_fn(x1, k1);
        const uint32_t v0 = kir_metal_hi2_lut_u8x4_tg(tg_lut, (a0 >> 1) & 0x77777777u);
        const uint32_t v1 = kir_metal_hi2_lut_u8x4_tg(tg_lut, (a1 >> 1) & 0x77777777u);
        const uint32_t fw0 = (f_sh << 2) & 0x0C0C0C0Cu;
        const uint32_t fw1 = f_sh & 0x0C0C0C0Cu;
        q03 = (((fw0 << 2) + fw0) + v0) ^ 0x80808080u;
        q47 = (((fw1 << 2) + fw1) + v1) ^ 0x80808080u;
    } else {
        int s0 = static_cast<int>((2u * lane + 1u) * 10u) - 24;
        if (s0 < 0) s0 += 640;
        const uint32_t wi0 = static_cast<uint32_t>(s0 >> 5);
        const uint32_t sb0 = static_cast<uint32_t>(s0 & 31);
        const uint32_t wi1 = (wi0 + 1u < 20u) ? (wi0 + 1u) : 0u;
        const uint32_t sh0 = 40u - sb0, sh1 = sh0 - 10u;
        uint32_t x0 = 0u, x1 = 0u, f_raw = 0u;
        if (wptr != nullptr) {
            const uint64_t p64 = uint64_t(wptr[wi1]) | (uint64_t(wptr[wi0]) << 32);
            x0 = static_cast<uint32_t>(p64 >> sh0) & 0xFFFFFFu;
            x1 = static_cast<uint32_t>(p64 >> sh1) & 0xFFFFFFu;
            f_raw = wptr[20u + (lane >> 2)];
        } else {
            const uint32_t w_lo = load_word_fn();
            const uint32_t wa = shfl_u32_fn(w_lo, wi0);
            const uint32_t wb = shfl_u32_fn(w_lo, wi1);
            x0 = ((sh0 >= 32u) ? (wa >> (sh0 - 32u)) : alignbit_fn(wa, wb, sh0)) & 0xFFFFFFu;
            x1 = ((sh1 >= 32u) ? (wa >> (sh1 - 32u)) : alignbit_fn(wa, wb, sh1)) & 0xFFFFFFu;
            f_raw = shfl_u32_fn(w_lo, 20u + (lane >> 2));
        }
        const uint32_t fsb = (lane & 3u) * 2u;
        const uint32_t a0 = umul24_fn(x0, k0);
        const uint32_t a1 = umul24_fn(x1, k1);
        const uint32_t v0 = kir_metal_hi2_lut_u8x4_tg(tg_lut, (a0 >> 1) & 0x77777777u);
        const uint32_t v1 = kir_metal_hi2_lut_u8x4_tg(tg_lut, (a1 >> 1) & 0x77777777u);
        q03 = ((v0 + ((f_raw >> fsb) & 0x01010101u) * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
        q47 = ((v1 + ((f_raw >> (fsb + 1u)) & 0x01010101u) * 24u) - 0x0C0C0C0Cu) ^ 0x80808080u;
    }
}

/// Direct L1 broadcast pair-window extract for AoS HI2 v6/v7 tiles (replaces
/// 3x `simd_shuffle` + `alignbit` on Apple Silicon; 1.39x on M5U, bit-exact).
static inline void kir_metal_hi2_extract_l1_dual(
    device const uint32_t* wptr,
    uint32_t wi0,
    uint32_t wi1,
    uint32_t sh0,
    uint32_t sh1,
    uint32_t mask,
    thread uint32_t& x0,
    thread uint32_t& x1) {
    const uint64_t pair64 = uint64_t(wptr[wi1]) | (uint64_t(wptr[wi0]) << 32);
    x0 = static_cast<uint32_t>(pair64 >> sh0) & mask;
    x1 = static_cast<uint32_t>(pair64 >> sh1) & mask;
}

static inline void kir_metal_hi2_extract_l1_cid9_pair(
    device const uint32_t* wptr,
    uint32_t r8,
    uint32_t prev8,
    uint32_t h,
    thread uint32_t& x0,
    thread uint32_t& x1) {
    const uint32_t cur = wptr[r8];
    const uint32_t prev = wptr[prev8];
    const uint64_t pair64 = (uint64_t(prev) << 32) | cur;
    x0 = h ? (cur >> 8) : static_cast<uint32_t>(pair64 >> 24);
    x1 = h ? cur : static_cast<uint32_t>(pair64 >> 16);
}

static inline void kir_metal_hi2_extract_l1_ksc9_pair(
    device const uint32_t* wptr,
    uint32_t lane,
    thread uint32_t& x0,
    thread uint32_t& x1) {
    int s9 = static_cast<int>(2u * lane + 1u) * 9 - 24;
    if (s9 < 0) s9 += 576;
    const uint32_t wi0 = static_cast<uint32_t>(s9 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s9 & 31);
    const uint32_t wi1 = (wi0 + 1u < 18u) ? (wi0 + 1u) : 0u;
    kir_metal_hi2_extract_l1_dual(wptr, wi0, wi1, 40u - sb0, 31u - sb0, 0xFFFFFFu, x0, x1);
}

static inline void kir_metal_hi2_extract_l1_ksc7_pair(
    device const uint32_t* wptr,
    uint32_t lane,
    thread uint32_t& x0,
    thread uint32_t& x1) {
    int s7 = static_cast<int>(2u * lane + 1u) * 7 - 24;
    if (s7 < 0) s7 += 448;
    const uint32_t wi0 = static_cast<uint32_t>(s7 >> 5);
    const uint32_t sb0 = static_cast<uint32_t>(s7 & 31);
    const uint32_t wi1 = (wi0 + 1u < 14u) ? (wi0 + 1u) : 0u;
    const uint64_t pair64 = uint64_t(wptr[wi1]) | (uint64_t(wptr[wi0]) << 32);
    const uint32_t w31 = static_cast<uint32_t>(pair64 >> (33u - sb0));
    x0 = (w31 >> 7) & 0xFFFFFFu;
    x1 = w31 & 0xFFFFFFu;
}

static inline void kir_metal_hi2_extract_l1_ksc10_pair(
    device const uint32_t* wptr,
    uint32_t wi0,
    uint32_t wi1,
    uint32_t sh0,
    uint32_t sh1,
    thread uint32_t& x0,
    thread uint32_t& x1) {
    kir_metal_hi2_extract_l1_dual(wptr, wi0, wi1, sh0, sh1, 0xFFFFFFu, x0, x1);
}

} // namespace hix2_metal
