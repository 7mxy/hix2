#pragma once
// HIX2-KIR-METAL: Compile-Time Epilogue DAG & Split-RMSNorm Producer/Consumer.
//
// Design baseline: HIX2-KIR Roadmap 10K Phase 1 (zero-conflict shared Metal header).
// Eliminates runtime epilogue branching inside tile stores via composable functor chains
// and provides a HipKittens-style single-pass Split-RMSNorm epilogue (y, y*gamma, inv_rms).

#include <metal_stdlib>
#include "hix2_metal_reduce.h"

namespace hix2_metal {

constant constexpr float kMetalLog2e = 1.44269504088896340736f;
constant constexpr float kMetalInvSqrt2 = 0.70710678118654752440f;

// ---------------------------------------------------------------------------
// Scalar Activation Functors
// ---------------------------------------------------------------------------
static inline float kir_metal_sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::exp2(-x * kMetalLog2e));
}

static inline float kir_metal_silu_f32(float x) {
    return x * kir_metal_sigmoid_f32(x);
}

static inline float kir_metal_silu_exact_f32(float x) {
    return x / (1.0f + metal::exp(-x));
}

static inline float kir_metal_softplus_f32(float x) {
    if (x > 20.0f) return x;
    const float u = metal::exp(x);
    if (x < -3.0f) {
        // Cancellation-safe log1p(u) for fast-math MSL GPUs (truncation error <= u^4/5 ~ 1.2e-6 at x=-3).
        return u * (1.0f - u * (0.5f - u * (0.33333334f - 0.25f * u)));
    }
    return metal::log(1.0f + u);
}

static inline float kir_metal_erf_f32(float x) {
    const float sign = (x < 0.0f) ? -1.0f : 1.0f;
    const float ax = metal::fabs(x);
    if (ax > 4.2f) return sign;
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * metal::exp(-ax * ax));
}

static inline float kir_metal_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + kir_metal_erf_f32(x * kMetalInvSqrt2));
}

// ---------------------------------------------------------------------------
// Zero-Branch Composable Epilogue Functors
// ---------------------------------------------------------------------------
struct KirMetalIdentity {
    inline float apply(float v, int, int) const { return v; }
};

struct KirMetalScale {
    float scale;
    inline float apply(float v, int, int) const { return v * scale; }
};

struct KirMetalBias {
    device const float* bias;
    inline float apply(float v, int, int col) const { return v + bias[col]; }
};

struct KirMetalResidualAdd {
    device const float* residual;
    uint32_t stride;
    inline float apply(float v, int row, int col) const {
        return v + residual[uint64_t(row) * uint64_t(stride) + uint64_t(col)];
    }
};

struct KirMetalSilu {
    inline float apply(float v, int, int) const { return kir_metal_silu_f32(v); }
};

struct KirMetalSiluExact {
    inline float apply(float v, int, int) const { return kir_metal_silu_exact_f32(v); }
};

struct KirMetalGeluErf {
    inline float apply(float v, int, int) const { return kir_metal_gelu_erf_f32(v); }
};

struct KirMetalSigmoid {
    inline float apply(float v, int, int) const { return kir_metal_sigmoid_f32(v); }
};

struct KirMetalSoftplus {
    inline float apply(float v, int, int) const { return kir_metal_softplus_f32(v); }
};

struct KirMetalClamp {
    float lo;
    float hi;
    inline float apply(float v, int, int) const { return metal::clamp(v, lo, hi); }
};

// Variadic compile-time functor pipeline (zero runtime dispatch / branch).
template <typename... Ops>
struct KirMetalEpilogueChain;

template <>
struct KirMetalEpilogueChain<> {
    inline float apply(float v, int, int) const { return v; }
};

template <typename Head, typename... Tail>
struct KirMetalEpilogueChain<Head, Tail...> {
    Head head;
    KirMetalEpilogueChain<Tail...> tail;

    inline float apply(float v, int row, int col) const {
        return tail.apply(head.apply(v, row, col), row, col);
    }
};

// Helper store adapters for F32 / F16 epilogue outputs.
template <typename Epilogue>
static inline void kir_metal_apply_store_f32(
    thread const Epilogue& epi,
    device float* out,
    uint32_t stride,
    int row,
    int col,
    float v) {
    out[uint64_t(row) * uint64_t(stride) + uint64_t(col)] = epi.apply(v, row, col);
}

template <typename Epilogue>
static inline void kir_metal_apply_store_f16(
    thread const Epilogue& epi,
    device half* out,
    uint32_t stride,
    int row,
    int col,
    float v) {
    out[uint64_t(row) * uint64_t(stride) + uint64_t(col)] = half(epi.apply(v, row, col));
}

// ---------------------------------------------------------------------------
// Split-RMSNorm Epilogue (HipKittens producer/consumer pattern)
//   Computes in one threadgroup pass per row:
//     y_out[c] = x[c] (optional, e.g. fused post-residual)
//     n_out[c] = (x[c] * r) * gamma[c]   (or (1 + gamma[c]) when GemmaMode=true)
//     inv_rms_out[0] = r = rsqrt(mean(x^2) + eps)
//   Zero extra global memory round-trip between producer and norm consumer.
// ---------------------------------------------------------------------------
template <int BlockThreads, bool GemmaMode = false, bool WriteRawY = true>
struct KirMetalSplitRmsNorm {
    float eps;

    static inline void run_row(
        device const float* x_row,
        device const float* gamma,
        device float* y_row,
        device float* n_row,
        device float* inv_rms_out,
        uint32_t cols,
        float eps_val,
        uint32_t tid,
        threadgroup float* s_red) {
        float sq = 0.0f;
        for (uint32_t c = tid; c < cols; c += uint32_t(BlockThreads)) {
            const float v = x_row[c];
            if (WriteRawY) {
                y_row[c] = v;
            }
            sq = metal::fma(v, v, sq);
        }
        const float sum_sq = kir_metal_block_sum_f32<BlockThreads>(sq, tid, s_red);
        const float inv_rms = metal::rsqrt(sum_sq / float(cols) + eps_val);
        if (tid == 0u && inv_rms_out != nullptr) {
            *inv_rms_out = inv_rms;
        }
        for (uint32_t c = tid; c < cols; c += uint32_t(BlockThreads)) {
            const float g = GemmaMode ? (1.0f + gamma[c]) : gamma[c];
            n_row[c] = (x_row[c] * inv_rms) * g;
        }
    }

    inline void apply_row(
        device const float* x_row,
        device const float* gamma,
        device float* y_row,
        device float* n_row,
        device float* inv_rms_out,
        uint32_t cols,
        uint32_t tid,
        threadgroup float* s_red) const {
        run_row(x_row, gamma, y_row, n_row, inv_rms_out, cols, eps, tid, s_red);
    }
};

} // namespace hix2_metal
