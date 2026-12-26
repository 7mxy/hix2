#pragma once
// HIX2-KIR Header-Only Composable Epilogue DAG Primitives

#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_kir_sched.h"
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

namespace hix2_kir {

__device__ __forceinline__ float kir_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float kir_silu_round_f16(float x, float inv_scale) {
    const float v = hix2_round_f16_f(x) * inv_scale;
    return v / (1.0f + hw_exp2_f32(-v * HIX2_LOG2E));
}

struct KirDenseStoreEpilogue {
    G_PTR(float) c_f32;
    G_PTR(uint16_t) c_f16;
    int ldo;
    bool out_f32;

    struct ColData {};

    __device__ __forceinline__ ColData load_col(int, int) const { return {}; }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData&) const {
        const size_t at = static_cast<size_t>(row) * ldo + col;
        if (out_f32) {
            c_f32[at] = v;
        } else {
            c_f16[at] = hix2_f2h_bits(v);
        }
    }
};

struct KirVitEpilogue {
    G_PTR(_Float16) cout16;
    G_PTR(float) cout32;
    G_CPTR(float) bias;
    G_CPTR(float) gamma;
    G_PTR(float) res;
    int ldc;
    uint32_t epi;
    bool has_bias;
    bool has_gamma;

    struct ColData {
        float b;
        float g;
    };

    __device__ __forceinline__ ColData load_col(int col, int N) const {
        return ColData{
            (has_bias && col < N) ? bias[col] : 0.0f,
            (has_gamma && col < N) ? gamma[col] : 0.0f,
        };
    }

    __device__ __forceinline__ void store(int row, int col, float v, const ColData& cd) const {
        const size_t at = static_cast<size_t>(row) * ldc + col;
        if (epi == HIX2_VIT_EPI_F16) {
            cout16[at] = static_cast<_Float16>(v);
        } else if (epi == HIX2_VIT_EPI_F16_BIAS) {
            cout16[at] = static_cast<_Float16>(v + cd.b);
        } else if (epi == HIX2_VIT_EPI_F16_BIAS_GELU) {
            cout16[at] = static_cast<_Float16>(kir_gelu_erf(v + cd.b));
        } else if (epi == HIX2_VIT_EPI_F16_GELU) {
            cout16[at] = static_cast<_Float16>(kir_gelu_erf(v));
        } else if (epi == HIX2_VIT_EPI_F32) {
            cout32[at] = v;
        } else {
            res[at] += cd.g * (v + cd.b);
        }
    }
};

// ---------------------------------------------------------------------------
// Zero-Branch Compile-Time Epilogue DAG (mirrors hix2_metal_epilogue.h)
// ---------------------------------------------------------------------------
struct KirEpiIdentity {
    __device__ __forceinline__ float apply(float v, int, int) const { return v; }
};

struct KirEpiScale {
    float scale;
    __device__ __forceinline__ float apply(float v, int, int) const { return v * scale; }
};

struct KirEpiRowColScale {
    G_CPTR(float) row_scale;
    G_CPTR(float) col_scale;
    __device__ __forceinline__ float apply(float v, int row, int col) const {
        const float rs = (row_scale != nullptr) ? row_scale[row] : 1.0f;
        const float cs = (col_scale != nullptr) ? col_scale[col] : 1.0f;
        return v * (rs * cs);
    }
};

struct KirEpiBias {
    G_CPTR(float) bias;
    __device__ __forceinline__ float apply(float v, int, int col) const { return v + bias[col]; }
};

struct KirEpiResidualAdd {
    G_CPTR(float) residual;
    uint32_t stride;
    __device__ __forceinline__ float apply(float v, int row, int col) const {
        return v + residual[static_cast<size_t>(row) * stride + col];
    }
};

struct KirEpiSilu {
    __device__ __forceinline__ float apply(float v, int, int) const { return silu_f32(v); }
};

struct KirEpiGeluErf {
    __device__ __forceinline__ float apply(float v, int, int) const { return gelu_erf_f32(v); }
};

struct KirEpiSigmoid {
    __device__ __forceinline__ float apply(float v, int, int) const { return sigmoid_f32(v); }
};

struct KirEpiSoftplus {
    __device__ __forceinline__ float apply(float v, int, int) const { return softplus_f32(v); }
};

struct KirEpiClamp {
    float lo;
    float hi;
    __device__ __forceinline__ float apply(float v, int, int) const {
        const float t = (v < lo) ? lo : v;
        return (t > hi) ? hi : t;
    }
};

template <typename... Ops>
struct kir_epilogue_chain;

template <>
struct kir_epilogue_chain<> {
    __device__ __forceinline__ float apply(float v, int, int) const { return v; }
};

template <typename Head, typename... Tail>
struct kir_epilogue_chain<Head, Tail...> {
    Head head;
    kir_epilogue_chain<Tail...> tail;

    __device__ __forceinline__ float apply(float v, int row, int col) const {
        return tail.apply(head.apply(v, row, col), row, col);
    }
};

template <typename Epilogue, bool NonTemporal = false>
__device__ __forceinline__ void kir_epilogue_store_f32(
    const Epilogue& epi,
    G_PTR(float) out,
    uint32_t stride,
    int row,
    int col,
    float v) {
    G_PTR(float) dst = out + static_cast<size_t>(row) * stride + col;
    const float val = epi.apply(v, row, col);
    if constexpr (NonTemporal) {
        store_nt_f32(dst, val);
    } else {
        *dst = val;
    }
}

template <typename Epilogue, bool UseRtz = false, bool NonTemporal = false>
__device__ __forceinline__ void kir_epilogue_store_f16(
    const Epilogue& epi,
    G_PTR(uint16_t) out,
    uint32_t stride,
    int row,
    int col,
    float v) {
    G_PTR(uint16_t) dst = out + static_cast<size_t>(row) * stride + col;
    const float val = epi.apply(v, row, col);
    const uint16_t h = UseRtz
        ? static_cast<uint16_t>(pack_h2_bits_rtz(val, 0.0f) & 0xFFFFu)
        : f32_to_f16_bits_rn(val);
    if constexpr (NonTemporal) {
        store_nt_u16(dst, h);
    } else {
        *dst = h;
    }
}

// ---------------------------------------------------------------------------
// Split-RMSNorm Producer/Consumer Epilogue (HipKittens pattern)
//   One pass per row emits:
//     y_row[c]       = x_row[c] (optional when WriteRawY=true)
//     n_row[c]       = (x_row[c] * inv_rms) * (GemmaMode ? 1 + gamma[c] : gamma[c])
//     inv_rms_out[0] = inv_rms = rsqrt(mean(x^2) + eps)
//   Uses unified Wave32 DPP/permlanex16 block_sum_f32<BlockThreads>.
// ---------------------------------------------------------------------------
template <int BlockThreads, bool GemmaMode = false, bool WriteRawY = true, bool UseDpp = true>
struct KirSplitRmsNorm {
    float eps;

    __device__ __forceinline__ static void run_row(
        G_CPTR(float) x_row,
        G_CPTR(float) gamma,
        G_PTR(float) y_row,
        G_PTR(float) n_row,
        G_PTR(float) inv_rms_out,
        uint32_t cols,
        float eps_val,
        uint32_t tid,
        float* s_red) {
        static_assert(
            BlockThreads >= kWaveSize && BlockThreads <= 1024 && (BlockThreads % kWaveSize == 0),
            "KirSplitRmsNorm BlockThreads must be a Wave32 multiple in [32, 1024]");
        float sq = 0.0f;
        for (uint32_t c = tid; c < cols; c += static_cast<uint32_t>(BlockThreads)) {
            const float v = x_row[c];
            if constexpr (WriteRawY) {
                y_row[c] = v;
            }
            sq = fmaf(v, v, sq);
        }
        const float sum_sq = block_sum_f32<BlockThreads, UseDpp>(sq, tid, s_red);
        const float inv_rms = rsqrtf(sum_sq / static_cast<float>(cols) + eps_val);
        if (tid == 0u && inv_rms_out != nullptr) {
            *inv_rms_out = inv_rms;
        }
        for (uint32_t c = tid; c < cols; c += static_cast<uint32_t>(BlockThreads)) {
            const float g = GemmaMode ? (1.0f + gamma[c]) : gamma[c];
            n_row[c] = (x_row[c] * inv_rms) * g;
        }
    }

    __device__ __forceinline__ void apply_row(
        G_CPTR(float) x_row,
        G_CPTR(float) gamma,
        G_PTR(float) y_row,
        G_PTR(float) n_row,
        G_PTR(float) inv_rms_out,
        uint32_t cols,
        uint32_t tid,
        float* s_red) const {
        run_row(x_row, gamma, y_row, n_row, inv_rms_out, cols, eps, tid, s_red);
    }
};

// ---------------------------------------------------------------------------
// Pillar 4: MALL / Cache-Hint Streaming Policy (matches src/gpu/hi2_cache_hint.zig)
//   - m <= 1 on L3/MALL arches: HI2V6_CACHE_HINT_DLC_BYPASS_MALL (8)
//   - m >  1 or no L3/MALL:     HI2V6_CACHE_HINT_SLC (1)
// Reuses kKirCacheHintSlc / kKirCacheHintDlc from hix2_kir_sched.h and delegates
// all target-specific instructions to hix2_kir_mall.h (zero #ifdef HIX2_RDNA*).
// ---------------------------------------------------------------------------
inline constexpr uint32_t kKirCacheHintNone = 0u;
inline constexpr uint32_t kKirCacheHintDlcBypassMall = kKirCacheHintDlc;

constexpr uint32_t kir_stream_cache_hint(uint32_t m_tokens, bool should_stream) {
    if (!should_stream) return kKirCacheHintNone;
    return (kTargetArch.l3_infinity_cache_mb > 0 && m_tokens <= 1u)
        ? kKirCacheHintDlcBypassMall
        : kKirCacheHintSlc;
}

template <uint32_t CacheHint = kKirCacheHintSlc>
struct KirStreamPolicy {
    static constexpr uint32_t kHint = CacheHint;
    static constexpr bool kUseDlc = (CacheHint & kKirCacheHintDlcBypassMall) != 0u;
    static constexpr bool kUseSlc = !kUseDlc && ((CacheHint & kKirCacheHintSlc) != 0u);

    __device__ __forceinline__ static uint32_t load_u32(G_CPTR(uint32_t) __restrict__ p) {
        if constexpr (kUseDlc) {
            return kir_load_u32_dlc(p);
        } else if constexpr (kUseSlc) {
            return kir_load_u32_slc(p);
        } else {
            return *p;
        }
    }

    __device__ __forceinline__ static kir_u32x2 load_u32x2(G_CPTR(kir_u32x2) __restrict__ p) {
        if constexpr (kUseDlc) {
            G_CPTR(uint32_t) q = reinterpret_cast<G_CPTR(uint32_t)>(p);
            return kir_u32x2{kir_load_u32_dlc(q), kir_load_u32_dlc(q + 1)};
        } else if constexpr (kUseSlc) {
            return kir_load_u32x2_slc(p);
        } else {
            return *p;
        }
    }

    __device__ __forceinline__ static kir_u32x4 load_u32x4(G_CPTR(kir_u32x4) __restrict__ p) {
        if constexpr (kUseDlc) {
            return kir_load_u4_dlc(p);
        } else if constexpr (kUseSlc) {
            return kir_load_u32x4_slc(p);
        } else {
            return *p;
        }
    }

    __device__ __forceinline__ static void store_u32(G_PTR(uint32_t) __restrict__ p, uint32_t v) {
        if constexpr (kUseDlc || kUseSlc) {
            kir_store_u32_nt(p, v);
        } else {
            *p = v;
        }
    }
};

template <uint32_t MTokens>
using KirStreamPolicyForM = KirStreamPolicy<kir_stream_cache_hint(MTokens, true)>;

// ---------------------------------------------------------------------------
// Pillar 4: Symmetric INT8 Quantize & Pack Epilogue (sdot4-ready u32 word)
// ---------------------------------------------------------------------------
struct KirEpiQuantPack {
    float inv_scale = 1.0f;

    __device__ __forceinline__ static int8_t quantize_sym_i8(float v, float inv_sc) {
        if (!isfinite(v) || !isfinite(inv_sc)) return static_cast<int8_t>(0);
        const float q = rintf(v * inv_sc);
        if (!isfinite(q)) return static_cast<int8_t>(0);
        const float clamped = (q < -127.0f) ? -127.0f : ((q > 127.0f) ? 127.0f : q);
        return static_cast<int8_t>(static_cast<int32_t>(clamped));
    }

    __device__ __forceinline__ static int8_t quantize_nonneg_i8(float v, float inv_sc) {
        if (!isfinite(v) || !isfinite(inv_sc)) return static_cast<int8_t>(0);
        const float q = rintf(v * inv_sc);
        if (!isfinite(q)) return static_cast<int8_t>(0);
        const float clamped = (q < 0.0f) ? 0.0f : ((q > 127.0f) ? 127.0f : q);
        return static_cast<int8_t>(static_cast<int32_t>(clamped));
    }

    __device__ __forceinline__ static uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
        return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
    }

    __device__ __forceinline__ static uint32_t pack_f32x4(
        float v0,
        float v1,
        float v2,
        float v3,
        float inv_sc) {
        return pack_i8x4(
            quantize_sym_i8(v0, inv_sc),
            quantize_sym_i8(v1, inv_sc),
            quantize_sym_i8(v2, inv_sc),
            quantize_sym_i8(v3, inv_sc));
    }

    __device__ __forceinline__ float apply(float v, int, int) const {
        return static_cast<float>(quantize_sym_i8(v, inv_scale));
    }
};

// ---------------------------------------------------------------------------
// Pillar 4: Block Landmark Accumulator Epilogue (KirKvO1 Tier-1)
//   Quantizes a block's mean key (and optional Quest min/max half-range)
//   into symmetric INT8[d_lm] + f16 scale bits with Wave32 block_max_f32.
// ---------------------------------------------------------------------------
template <int BlockThreads, bool UseDpp = true>
struct KirEpiBlockLandmarkAccum {
    float eps = 1e-6f;

    __device__ __forceinline__ static float compute_sym_inv_scale(float amax, float eps_val) {
        const float safe_max = fmaxf(amax, fmaxf(eps_val, 1e-12f));
        return (amax > 0.0f) ? (127.0f / safe_max) : 0.0f;
    }

    __device__ __forceinline__ static uint16_t compute_sym_scale_f16_bits(float amax, float eps_val) {
        constexpr float kMinPosF16 = 5.9604644775390625e-8f; // 2^-24 (0x0001)
        constexpr float kMaxPosF16 = 65504.0f;                // 0x7BFF
        if (isnan(amax) || !(amax > 0.0f)) return 0u;
        if (!isfinite(amax)) return f32_to_f16_bits_rn(kMaxPosF16);
        const float floor_sc = fmaxf(eps_val * (1.0f / 127.0f), kMinPosF16);
        const float sc = fminf(fmaxf(amax / 127.0f, floor_sc), kMaxPosF16);
        return f32_to_f16_bits_rn(sc);
    }

    __device__ __forceinline__ static void emit_pair(
        float m0,
        float m1,
        float r0,
        float r1,
        bool has_c0,
        bool has_c1,
        bool write_range,
        uint32_t c0,
        uint32_t c1,
        G_PTR(int8_t) out_mean,
        G_PTR(uint16_t) out_mean_sc,
        G_PTR(int8_t) out_range,
        G_PTR(uint16_t) out_range_sc,
        float eps_val,
        uint32_t tid,
        float* s_red) {
        static_assert(
            BlockThreads >= kWaveSize && BlockThreads <= 1024 && (BlockThreads % kWaveSize == 0),
            "KirEpiBlockLandmarkAccum BlockThreads must be a Wave32 multiple in [32, 1024]");
        float am = 0.0f;
        if (has_c0) am = fmaxf(am, fabsf(m0));
        if (has_c1) am = fmaxf(am, fabsf(m1));
        const float amax_m = block_max_f32<BlockThreads, UseDpp>(am, tid, s_red);
        const uint16_t sc_m_bits = compute_sym_scale_f16_bits(amax_m, eps_val);
        const float sc_m = f16_bits_to_f32(sc_m_bits);
        const float inv_m = (sc_m > 0.0f) ? (1.0f / sc_m) : 0.0f;
        if (tid == 0u && out_mean_sc != nullptr) {
            *out_mean_sc = sc_m_bits;
        }
        if (has_c0) out_mean[c0] = KirEpiQuantPack::quantize_sym_i8(m0, inv_m);
        if (has_c1) out_mean[c1] = KirEpiQuantPack::quantize_sym_i8(m1, inv_m);

        if (write_range && out_range != nullptr && out_range_sc != nullptr) {
            float ar = 0.0f;
            if (has_c0) ar = fmaxf(ar, fabsf(r0));
            if (has_c1) ar = fmaxf(ar, fabsf(r1));
            const float amax_r = block_max_f32<BlockThreads, UseDpp>(ar, tid, s_red);
            const uint16_t sc_r_bits = compute_sym_scale_f16_bits(amax_r, eps_val);
            const float sc_r = f16_bits_to_f32(sc_r_bits);
            const float inv_r = (sc_r > 0.0f) ? (1.0f / sc_r) : 0.0f;
            if (tid == 0u) {
                *out_range_sc = sc_r_bits;
            }
            if (has_c0) out_range[c0] = KirEpiQuantPack::quantize_nonneg_i8(r0, inv_r);
            if (has_c1) out_range[c1] = KirEpiQuantPack::quantize_nonneg_i8(r1, inv_r);
        }
    }
};

} // namespace hix2_kir
