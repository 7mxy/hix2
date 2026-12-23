#pragma once
// HIX2-KIR Header-Only Composable Epilogue DAG Primitives

#include "hix2_abi.h"
#include "hix2_common.h"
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

} // namespace hix2_kir
