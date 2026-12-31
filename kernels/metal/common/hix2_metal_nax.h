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
    int MaxTgBytes_ = kNaxMaxThreadgroupBytes,
    bool ZeroTg_ = false>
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
    static constant constexpr bool kZeroTg = ZeroTg_;
    static constant constexpr int kAInner = TransA_ ? BM_ : BK_;
    static constant constexpr int kAOuter = TransA_ ? BK_ : BM_;
    static constant constexpr int kBInner = TransB_ ? BK_ : BN_;
    static constant constexpr int kBOuter = TransB_ ? BN_ : BK_;
    static constant constexpr int kAStride = kAInner + PadElems_;
    static constant constexpr int kBStride = kBInner + PadElems_;
    static constant constexpr int kCStride = BN_ + PadElems_;
    static constant constexpr int kThreadgroupBytes = ZeroTg_ ? 0 : nax_tg_total_bytes(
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
    using dev_tensor_a = metal::tensor<device ElemA_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    using dev_tensor_b = metal::tensor<device ElemB_, metal::dextents<int32_t, 2>, metal::tensor_inline>;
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

    static inline dev_tensor_a make_dev_a(device ElemA_* ptr, int32_t inner_ext, int32_t outer_ext, int32_t row_stride) {
        return dev_tensor_a(ptr, metal::dextents<int32_t, 2>(inner_ext, outer_ext), metal::array<int32_t, 2>{1, row_stride});
    }

    static inline dev_tensor_b make_dev_b(device ElemB_* ptr, int32_t inner_ext, int32_t outer_ext, int32_t row_stride) {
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

template <int BM_, int BN_, int BK_, int ExecSg_ = 4>
using KirMetalNaxDevGemmF16 = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, half, half, float, false, true, true, 1, 0, false, false, kNaxMaxThreadgroupBytes, true>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 8, int PadElems_ = 0>
using KirMetalNaxAttnQk = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, half, half, float, false, true, false, 1, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 8, int PadElems_ = 0>
using KirMetalNaxAttnQkI8 = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, int8_t, int8_t, int32_t, false, true, false, 1, PadElems_>;

template <int BM_, int BN_, int BK_, int ExecSg_ = 8, int PadElems_ = 0>
using KirMetalNaxAttnPv = KirMetalNaxTileSpec<
    BM_, BN_, BK_, ExecSg_, half, half, float, false, false, true, 1, PadElems_>;

/// Metal 4 NAX split-K FP16 router/small-M GEMM writing unreduced FP32 partials [SK, M, N].
/// Uses non-const device half tensors (required by MPP cooperative_tensor static_assert) and
/// guards cooperative_tensor accesses with `is_valid_element(i)` (required for BM=8 on Apple10).
/// Caller guarantees `M in [1, 8]`, `(K % BK) == 0`, and `partial_va` holds `SK * M * N` floats.
template <int BN_, int BK_, int ExecSg_, int SK_>
static inline void kir_metal_nax_router_logits_sk_f32(
    uint64_t x_va,
    uint64_t gate_w_va,
    uint64_t partial_va,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t num_experts,
    uint3 bg) {
    const uint n0 = bg.x * uint(BN_);
    const uint skp = bg.y;
    if (n0 >= num_experts || skp >= uint(SK_) || m_tokens == 0u || m_tokens > 8u) return;
    using ten_t = metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, BN_, BK_, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<ExecSg_>> op;
    auto cT = op.template get_destination_cooperative_tensor<ten_t, ten_t, float>();
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    device half* xp = reinterpret_cast<device half*>(x_va);
    device half* wp = reinterpret_cast<device half*>(gate_w_va) + uint64_t(n0) * hidden_size;
    const int32_t n_ext = int32_t(metal::min(uint(BN_), num_experts - n0));
    for (uint k0 = skp * uint(BK_); k0 < hidden_size; k0 += uint(SK_ * BK_)) {
        ten_t tA(xp + k0, metal::dextents<int32_t, 2>(BK_, int32_t(m_tokens)), metal::array<int32_t, 2>{1, int32_t(hidden_size)});
        ten_t tB(wp + k0, metal::dextents<int32_t, 2>(BK_, n_ext), metal::array<int32_t, 2>{1, int32_t(hidden_size)});
        op.run(tA, tB, cT);
    }
    device float* out = reinterpret_cast<device float*>(partial_va) + uint64_t(skp) * m_tokens * num_experts;
    #pragma unroll
    for (uint16_t i = 0u; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto coord = cT.get_multidimensional_index(i);
        const uint ln = uint(coord[0]);
        const uint lm = uint(coord[1]);
        if (lm < m_tokens && (n0 + ln) < num_experts) {
            out[uint64_t(lm) * num_experts + n0 + ln] = cT[i];
        }
    }
}

#endif // HIX2_METAL_HAS_NAX

/// Shared single-SIMD32 softmax + top-k router selector (tie-breaks lower expert index,
/// optional `norm_topk_prob` bit0 renormalization). Single source of truth for both
/// direct `device float*` logits and threadgroup-reduced split-K partials.
template <uint32_t MAX_ITERS, uint32_t NORM_BIT, typename LoadFn>
static inline void kir_metal_router_select_wave32(
    LoadFn load_logit,
    device uint32_t* oids,
    device float* owts,
    uint32_t ne,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t lane) {
    float vals[MAX_ITERS];
    float mx = -1.0e30f;
    #pragma unroll
    for (uint32_t j = 0u; j < MAX_ITERS; ++j) {
        const uint32_t e = j * 32u + lane;
        const float v = (e < ne) ? load_logit(e) : -1.0e30f;
        vals[j] = v;
        mx = metal::max(mx, v);
    }
    mx = metal::simd_max(mx);
    float sum_e = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < MAX_ITERS; ++j) {
        const uint32_t e = j * 32u + lane;
        const float p = (e < ne) ? metal::exp(vals[j] - mx) : 0.0f;
        vals[j] = p;
        sum_e += p;
    }
    const float inv_s = 1.0f / metal::max(metal::simd_sum(sum_e), 1.0e-30f);
    #pragma unroll
    for (uint32_t j = 0u; j < MAX_ITERS; ++j) {
        vals[j] *= inv_s;
    }

    float sel_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        float best_v = -1.0f;
        uint32_t best_i = 0xFFFFFFFFu;
        #pragma unroll
        for (uint32_t j = 0u; j < MAX_ITERS; ++j) {
            const uint32_t e = j * 32u + lane;
            if (e < ne && (vals[j] > best_v || (vals[j] == best_v && e < best_i))) {
                best_v = vals[j];
                best_i = e;
            }
        }
        const float g_max = metal::simd_max(best_v);
        const uint32_t win_i = metal::simd_min((best_v == g_max) ? best_i : 0xFFFFFFFFu);
        if (lane == 0u) {
            oids[k] = win_i;
            owts[k] = g_max;
        }
        sel_sum += g_max;
        #pragma unroll
        for (uint32_t j = 0u; j < MAX_ITERS; ++j) {
            if (j * 32u + lane == win_i) vals[j] = -2.0f;
        }
    }
    if ((norm_topk_prob & NORM_BIT) != 0u && sel_sum > 0.0f && lane == 0u) {
        const float inv_sel = 1.0f / sel_sum;
        for (uint32_t k = 0u; k < top_k; ++k) owts[k] *= inv_sel;
    }
}

/// Fused split-K partial-sum reduction + top-k router select (pairs with
/// `kir_metal_nax_router_logits_sk_f32`). All `BlockThreads_` threads reduce `[SK_, M, E]`
/// into `s_v`, then 1 TG barrier + wave 0 runs `kir_metal_router_select_wave32`.
template <uint32_t SK_, uint32_t BlockThreads_, uint32_t NORM_BIT>
static inline void kir_metal_router_select_sk_f32(
    uint64_t logits_va,
    uint64_t out_ids_va,
    uint64_t out_weights_va,
    uint32_t m_tokens,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t norm_topk_prob,
    uint32_t token_idx,
    uint32_t tid,
    threadgroup float* s_v) {
    if (token_idx >= m_tokens || num_experts == 0u || num_experts > 512u ||
        top_k == 0u || top_k > num_experts) return;
    const uint64_t stride_sk = uint64_t(m_tokens) * num_experts;
    const device float* partials = reinterpret_cast<const device float*>(logits_va) + uint64_t(token_idx) * num_experts;
    for (uint32_t e = tid; e < num_experts; e += BlockThreads_) {
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t sk = 0u; sk < SK_; ++sk) {
            acc += partials[uint64_t(sk) * stride_sk + e];
        }
        s_v[e] = acc;
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid >= 32u) return;
    device uint32_t* oids = reinterpret_cast<device uint32_t*>(out_ids_va) + uint64_t(token_idx) * top_k;
    device float* owts = reinterpret_cast<device float*>(out_weights_va) + uint64_t(token_idx) * top_k;
    auto load_sv = [&](uint32_t e) -> float { return s_v[e]; };
    if (num_experts <= 256u) {
        kir_metal_router_select_wave32<8u, NORM_BIT>(load_sv, oids, owts, num_experts, top_k, norm_topk_prob, tid);
    } else {
        kir_metal_router_select_wave32<16u, NORM_BIT>(load_sv, oids, owts, num_experts, top_k, norm_topk_prob, tid);
    }
}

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

#if HIX2_METAL_HAS_NAX

// ---------------------------------------------------------------------------
// Shared Metal 4 NAX 32x32 D=128 FlashAttention core (GQA, BM=32, BN=32, BK=128)
// - Full BK=128 QK matmul2d(32, 32, 128) in 1 op
// - Full BN=128 PV matmul2d(32, 128, 32) in 1 op with AccumMode=true (O stays in regs)
// - Unmasked interior online-softmax fast path (skips causal checks & interleaves exp2)
// - Shared by glimmer_ops.metal (FP16/INT8) & hix2_metal_rkv_gqa.h (HI2-KV/HI4-KV)
// ---------------------------------------------------------------------------
constant constexpr float kNaxFaLn2 = 0.6931471805599453f;

struct alignas(16) NaxFa32x32D128Smem {
    half tg_q[32u * 128u];     // 8,192 B
    half tg_kv[32u * 128u];    // 8,192 B
    float tg_s[32u * 32u];     // 4,096 B
    half tg_p[32u * 32u];      // 2,048 B
    float tg_alpha[32u];       //   128 B
    float tg_m[32u];           //   128 B
    float tg_l[32u];           //   128 B
}; // Total = 22,912 B (< 32 KiB)
static_assert(sizeof(NaxFa32x32D128Smem) <= kNaxMaxThreadgroupBytes, "NaxFa32x32D128Smem TG budget");

template <uint32_t SG, typename KvLoader, typename PvCT>
static inline void nax_fa_32x32_d128_loop(
    uint32_t c0,
    uint32_t c1,
    uint32_t t0,
    uint32_t m_tokens,
    uint32_t start_pos,
    uint32_t window,
    uint32_t gqa,
    uint32_t active_rows,
    float scale_log2,
    uint32_t tid,
    threadgroup half* tg_q,
    threadgroup half* tg_kv,
    threadgroup float* tg_s,
    threadgroup half* tg_p,
    threadgroup float* tg_alpha,
    thread KvLoader& kv_loader,
    thread float (&m_cur)[32u / SG],
    thread float (&l_cur)[32u / SG],
    thread PvCT& pv_cT,
    thread const uint8_t (&pv_lm)[(32u * 128u) / (SG * 32u)]) {
    constexpr uint32_t ROWS_PER_WAVE = 32u / SG;
    constexpr uint16_t PV_CAP = (32u * 128u) / (SG * 32u);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t chunk_br = 32u / gqa;
    const uint32_t first_pos = start_pos + t0;
    const bool all_win_ok = (window == 0u) && (active_rows == chunk_br * gqa) && ((32u % gqa) == 0u);

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 128, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroups<int(SG)>> qk_op;
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroups<int(SG)>> pv_op;
    using TgMat = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;
    TgMat tQ(tg_q, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    TgMat tK(tg_kv, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    TgMat tP(tg_p, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>{1, 32});
    TgMat tV(tg_kv, metal::dextents<int32_t, 2>(128, 32), metal::array<int32_t, 2>{1, 128});
    auto qk_cT = qk_op.template get_destination_cooperative_tensor<TgMat, TgMat, float>();

    #pragma unroll
    for (uint32_t g = 0u; g < ROWS_PER_WAVE; ++g) {
        m_cur[g] = -INFINITY;
        l_cur[g] = 0.0f;
    }
    if (c0 < c1) {
        kv_loader.resolve_meta(c0, c1, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint32_t k0 = c0; k0 < c1; k0 += 32u) {
        const uint32_t tile_len = min(32u, c1 - k0);
        kv_loader.load_k(k0, tile_len, tid, tg_kv);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        kv_loader.prefetch_v(tid);

        qk_op.run(tQ, tK, qk_cT);
        #pragma unroll
        for (uint16_t i = 0u; i < qk_cT.get_capacity(); ++i) {
            if (qk_cT.is_valid_element(i)) {
                auto cd = qk_cT.get_multidimensional_index(i);
                tg_s[uint32_t(cd[1]) * 32u + uint32_t(cd[0])] = qk_cT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (all_win_ok && (k0 + 32u <= c1) && (first_pos >= 31u) && (k0 <= first_pos - 31u) && (t0 + chunk_br <= m_tokens)) {
            float sv[ROWS_PER_WAVE], mnew[ROWS_PER_WAVE], al[ROWS_PER_WAVE];
            #pragma unroll
            for (uint32_t g = 0u; g < ROWS_PER_WAVE; ++g) {
                sv[g] = tg_s[(wave * ROWS_PER_WAVE + g) * 32u + lane] * scale_log2;
            }
            #pragma unroll
            for (uint32_t g = 0u; g < ROWS_PER_WAVE; ++g) {
                mnew[g] = fmax(m_cur[g], simd_max(sv[g]));
                al[g] = exp2(m_cur[g] - mnew[g]);
            }
            #pragma unroll
            for (uint32_t g = 0u; g < ROWS_PER_WAVE; ++g) {
                const uint32_t r = wave * ROWS_PER_WAVE + g;
                const float pw = exp2(sv[g] - mnew[g]);
                l_cur[g] = fma(l_cur[g], al[g], simd_sum(pw));
                m_cur[g] = mnew[g];
                tg_p[r * 32u + lane] = half(pw);
                if (lane == 0u) tg_alpha[r] = al[g];
            }
        } else {
            const uint32_t kp_l = k0 + lane;
            #pragma unroll
            for (uint32_t g = 0u; g < ROWS_PER_WAVE; ++g) {
                const uint32_t r = wave * ROWS_PER_WAVE + g;
                const uint32_t tok = t0 + r / gqa;
                const uint32_t pos = start_pos + tok;
                const uint32_t row_lo = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
                const bool vld = (r < active_rows) && (tok < m_tokens) && (lane < tile_len) && (kp_l <= pos) && (kp_l >= row_lo);
                const float sv = vld ? (tg_s[r * 32u + lane] * scale_log2) : -INFINITY;
                const float m_new = fmax(m_cur[g], simd_max(sv));
                const bool live = (m_new != -INFINITY);
                const float alpha = live ? exp2(m_cur[g] - m_new) : 1.0f;
                const float pw = live ? exp2(sv - m_new) : 0.0f;
                l_cur[g] = fma(l_cur[g], alpha, simd_sum(pw));
                m_cur[g] = m_new;
                tg_p[r * 32u + lane] = half(pw);
                if (lane == 0u) tg_alpha[r] = alpha;
            }
        }

        kv_loader.store_v(tid, tg_kv);
        if (k0 + 32u < c1) kv_loader.resolve_meta(k0 + 32u, c1, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint16_t i = 0u; i < PV_CAP; ++i) {
            if (pv_cT.is_valid_element(i)) pv_cT[i] *= tg_alpha[pv_lm[i]];
        }
        pv_op.run(tP, tV, pv_cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#endif // HIX2_METAL_HAS_NAX

} // namespace hix2_metal
