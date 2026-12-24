#pragma once
// HIX2-KIR-METAL: Reusable Metal 4 NAX (mpp::tensor_ops::matmul2d) & Metal 3.2 fallback tiles.
//
// Zero-conflict shared header for GEMM, MoE, Attention QK/PV, and Hessian workloads.
// Mirrors tools/kir-metal/nax_plan.zig tile rules (`BM in {8,16,32,64}`,
// `BN in {32,64,128}`, `BK in {32,64,128}`, 32 KiB default threadgroup budget).

#include <metal_stdlib>

#if !defined(HIX2_METAL_HAS_NAX)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HIX2_METAL_HAS_NAX 1
#else
#define HIX2_METAL_HAS_NAX 0
#endif
#endif

namespace hix2_metal {

constant constexpr int kNaxMaxThreadgroupBytes = 32768;

static inline constexpr bool nax_is_valid_bm(int bm) {
    return bm == 8 || bm == 16 || bm == 32 || bm == 64;
}

static inline constexpr bool nax_is_valid_bn(int bn) {
    return bn == 32 || bn == 64 || bn == 128;
}

static inline constexpr bool nax_is_valid_bk(int bk) {
    return bk == 32 || bk == 64 || bk == 128;
}

static inline constexpr bool nax_is_valid_exec_sg(int sg) {
    return sg == 1 || sg == 2 || sg == 4 || sg == 8;
}

static inline constexpr int nax_tg_operand_bytes(
    int rows,
    int cols,
    int elem_bytes,
    int pad_elems,
    int stages) {
    return rows * (cols + pad_elems) * elem_bytes * stages;
}

static inline constexpr int nax_tg_total_bytes(
    int bm,
    int bn,
    int bk,
    int elem_a_bytes,
    int elem_b_bytes,
    int elem_c_bytes,
    bool trans_a,
    bool trans_b,
    int pad_elems,
    int stages,
    bool stage_c) {
    const int a_rows = trans_a ? bk : bm;
    const int a_cols = trans_a ? bm : bk;
    const int b_rows = trans_b ? bn : bk;
    const int b_cols = trans_b ? bk : bn;
    return nax_tg_operand_bytes(a_rows, a_cols, elem_a_bytes, pad_elems, stages) +
           nax_tg_operand_bytes(b_rows, b_cols, elem_b_bytes, pad_elems, stages) +
           (stage_c ? (bm * (bn + pad_elems) * elem_c_bytes) : 0);
}

#if HIX2_METAL_HAS_NAX

// Minimal low-level wrapper retained for backward compatibility (incl. Hessian BK=16).
template <
    int TileM_,
    int TileN_,
    int TileK_,
    int ExecSimdgroups_ = 4,
    bool TransA_ = false,
    bool TransB_ = true,
    bool AccumMode_ = true,
    bool RelaxedPrecision_ = false>
struct KirMetalNaxMatmul2d {
    static constant constexpr int kTileM = TileM_;
    static constant constexpr int kTileN = TileN_;
    static constant constexpr int kTileK = TileK_;
    static constant constexpr int kExecSimdgroups = ExecSimdgroups_;
    static constant constexpr bool kTransA = TransA_;
    static constant constexpr bool kTransB = TransB_;
    static constant constexpr bool kAccumMode = AccumMode_;
    static constant constexpr bool kRelaxedPrecision = RelaxedPrecision_;

    static_assert(TileM_ > 0 && TileN_ > 0 && TileK_ > 0, "NAX tile dims must be positive");
    static_assert(nax_is_valid_exec_sg(ExecSimdgroups_), "ExecSimdgroups must be 1, 2, 4, or 8");

    static constexpr auto descriptor() {
        return mpp::tensor_ops::matmul2d_descriptor(
            TileM_,
            TileN_,
            TileK_,
            TransA_,
            TransB_,
            RelaxedPrecision_,
            AccumMode_
                ? mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
                : mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    }

    using op_type = mpp::tensor_ops::matmul2d<descriptor(), metal::execution_simdgroups<ExecSimdgroups_>>;
};

// Typed Metal 4 NAX inference tile contract (GEMM / MoE / Attention QK & PV).
// Enforces BM in {8,16,32,64}, BN in {32,64,128}, BK in {32,64,128}, and 32 KiB TG budget.
template <
    int BM_,
    int BN_,
    int BK_,
    int ExecSimdgroups_,
    typename ElemA_,
    typename ElemB_,
    typename AccC_,
    bool TransA_ = false,
    bool TransB_ = true,
    bool AccumMode_ = true,
    int Stages_ = 1,
    int PadElems_ = 0,
    bool StageC_ = false,
    bool RelaxedPrecision_ = false,
    int MaxTgBytes_ = kNaxMaxThreadgroupBytes>
struct KirMetalNaxTileSpec {
    using elem_a = ElemA_;
    using elem_b = ElemB_;
    using acc_c = AccC_;
    using mm_type = KirMetalNaxMatmul2d<
        BM_, BN_, BK_, ExecSimdgroups_, TransA_, TransB_, AccumMode_, RelaxedPrecision_>;
    using op_type = typename mm_type::op_type;

    static constant constexpr int kBM = BM_;
    static constant constexpr int kBN = BN_;
    static constant constexpr int kBK = BK_;
    static constant constexpr int kExecSimdgroups = ExecSimdgroups_;
    static constant constexpr int kThreads = ExecSimdgroups_ * 32;
    static constant constexpr int kStages = Stages_;
    static constant constexpr int kPadElems = PadElems_;
    static constant constexpr bool kTransA = TransA_;
    static constant constexpr bool kTransB = TransB_;
    static constant constexpr bool kAccumMode = AccumMode_;
    static constant constexpr int kAInner = TransA_ ? BM_ : BK_;
    static constant constexpr int kAOuter = TransA_ ? BK_ : BM_;
    static constant constexpr int kBInner = TransB_ ? BK_ : BN_;
    static constant constexpr int kBOuter = TransB_ ? BN_ : BK_;
    static constant constexpr int kAStride = kAInner + PadElems_;
    static constant constexpr int kBStride = kBInner + PadElems_;
    static constant constexpr int kCStride = BN_ + PadElems_;
    static constant constexpr int kThreadgroupBytes = nax_tg_total_bytes(
        BM_, BN_, BK_,
        int(sizeof(ElemA_)), int(sizeof(ElemB_)), int(sizeof(AccC_)),
        TransA_, TransB_, PadElems_, Stages_, StageC_);

    static_assert(nax_is_valid_bm(BM_), "NAX inference BM must be in {8, 16, 32, 64}");
    static_assert(nax_is_valid_bn(BN_), "NAX inference BN must be in {32, 64, 128}");
    static_assert(nax_is_valid_bk(BK_), "NAX inference BK must be in {32, 64, 128}");
    static_assert(nax_is_valid_exec_sg(ExecSimdgroups_), "ExecSimdgroups must be 1, 2, 4, or 8");
    static_assert(Stages_ == 1 || Stages_ == 2, "Stages must be 1 or 2");
    static_assert(PadElems_ >= 0, "PadElems must be non-negative");
    static_assert(kThreadgroupBytes <= MaxTgBytes_, "KirMetalNaxTileSpec exceeds threadgroup memory budget");

    using tg_tensor_a = metal::tensor<threadgroup ElemA_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using tg_tensor_b = metal::tensor<threadgroup ElemB_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using tg_tensor_c = metal::tensor<threadgroup AccC_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using dev_tensor_a = metal::tensor<device const ElemA_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using dev_tensor_b = metal::tensor<device const ElemB_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using dev_tensor_c = metal::tensor<device AccC_, metal::dextents<int32_t, 2>, metal::tensor_inline>;

    static inline tg_tensor_a make_tg_a(threadgroup ElemA_* ptr) {
        return tg_tensor_a(
            ptr,
            metal::dextents<int32_t, 2>(kAInner, kAOuter),
            metal::array<int32_t, 2>{1, kAStride});
    }

    static inline tg_tensor_b make_tg_b(threadgroup ElemB_* ptr) {
        return tg_tensor_b(
            ptr,
            metal::dextents<int32_t, 2>(kBInner, kBOuter),
            metal::array<int32_t, 2>{1, kBStride});
    }

    static inline tg_tensor_c make_tg_c(threadgroup AccC_* ptr) {
        return tg_tensor_c(
            ptr,
            metal::dextents<int32_t, 2>(BN_, BM_),
            metal::array<int32_t, 2>{1, kCStride});
    }

    static inline dev_tensor_a make_dev_a(device const ElemA_* ptr, int32_t inner_ext, int32_t outer_ext, int32_t row_stride) {
        return dev_tensor_a(ptr, metal::dextents<int32_t, 2>(inner_ext, outer_ext), metal::array<int32_t, 2>{1, row_stride});
    }

    static inline dev_tensor_b make_dev_b(device const ElemB_* ptr, int32_t inner_ext, int32_t outer_ext, int32_t row_stride) {
        return dev_tensor_b(ptr, metal::dextents<int32_t, 2>(inner_ext, outer_ext), metal::array<int32_t, 2>{1, row_stride});
    }

    static inline dev_tensor_c make_dev_c(device AccC_* ptr, int32_t inner_ext, int32_t outer_ext, int32_t row_stride) {
        return dev_tensor_c(ptr, metal::dextents<int32_t, 2>(inner_ext, outer_ext), metal::array<int32_t, 2>{1, row_stride});
    }

    template <typename Op>
    static inline void zero_coop_tensor(thread Op& cT) {
        for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = AccC_(0);
        }
    }

    template <typename CoopTensor>
    static inline void run_tg(
        thread op_type& op,
        threadgroup ElemA_* a_ptr,
        threadgroup ElemB_* b_ptr,
        thread CoopTensor& cT) {
        tg_tensor_a tA = make_tg_a(a_ptr);
        tg_tensor_b tB = make_tg_b(b_ptr);
        op.run(tA, tB, cT);
    }

    template <typename CoopTensor>
    static inline void store_tg(thread CoopTensor& cT, threadgroup AccC_* c_ptr) {
        tg_tensor_c tC = make_tg_c(c_ptr);
        cT.store(tC);
    }

    template <typename CoopTensor>
    static inline void store_dev(
        thread CoopTensor& cT,
        device AccC_* c_ptr,
        int32_t cols,
        int32_t rows,
        int32_t row_stride) {
        dev_tensor_c tC = make_dev_c(c_ptr, cols, rows, row_stride);
        cT.store(tC);
    }
};

// Convenience aliases for M5U Wave 4 inference workloads.
template <int BM_, int BN_, int BK_, int ExecSg_ = 4, int Stages_ = 1, int PadElems_ = 0>
using KirMetalNaxGemmI8 = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, int8_t, int8_t, int32_t, false, true, true, Stages_, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 4, int Stages_ = 1, int PadElems_ = 0>
using KirMetalNaxGemmF16 = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, half, half, float, false, true, true, Stages_, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 4, int Stages_ = 1, int PadElems_ = 0>
using KirMetalNaxGemmBf16 = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, bfloat, bfloat, float, false, true, true, Stages_, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 8, int PadElems_ = 0>
using KirMetalNaxAttnQk = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, half, half, float, false, true, false, 1, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 8, int PadElems_ = 0>
using KirMetalNaxAttnQkI8 = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, int8_t, int8_t, int32_t, false, true, false, 1, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 8, int PadElems_ = 0>
using KirMetalNaxAttnPv = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, half, half, float, false, false, true, 1, PadElems_>;

#endif // HIX2_METAL_HAS_NAX

// ---------------------------------------------------------------------------
// Metal 3.2 simdgroup_matrix 8x8 fallback contract (available on all Metal 3.2+ GPUs)
// ---------------------------------------------------------------------------
template <
    int BM_,
    int BN_,
    int BK_,
    typename ElemT_,
    typename AccT_,
    int PadElems_ = 0,
    int MaxTgBytes_ = kNaxMaxThreadgroupBytes>
struct KirMetalSimd8FallbackSpec {
    using elem_type = ElemT_;
    using acc_type = AccT_;
    static constant constexpr int kBM = BM_;
    static constant constexpr int kBN = BN_;
    static constant constexpr int kBK = BK_;
    static constant constexpr int kPadElems = PadElems_;
    static constant constexpr int kThreadgroupBytes = nax_tg_total_bytes(
        BM_, BN_, BK_,
        int(sizeof(ElemT_)), int(sizeof(ElemT_)), int(sizeof(AccT_)),
        false, true, PadElems_, 1, false);

    static_assert(nax_is_valid_bm(BM_) && (BM_ % 8 == 0), "simdgroup_matrix fallback BM must be in {8,16,32,64}");
    static_assert(nax_is_valid_bn(BN_) && (BN_ % 8 == 0), "simdgroup_matrix fallback BN must be in {32,64,128}");
    static_assert(nax_is_valid_bk(BK_) && (BK_ % 8 == 0), "simdgroup_matrix fallback BK must be in {32,64,128}");
    static_assert(kThreadgroupBytes <= MaxTgBytes_, "KirMetalSimd8FallbackSpec exceeds threadgroup memory budget");
};

} // namespace hix2_metal
