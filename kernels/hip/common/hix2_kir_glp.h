#ifndef HIX2_KIR_GLP_H
#define HIX2_KIR_GLP_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hix2_rdna.h"
#include "hix2_common.h"
#include "../../../abi/common/hix2_glp_abi.h"

/*
 * HIX2-KIR GLP v1-v5 & Activation-Space Programming (ASP) HIP Primitives (RDNA1/2/3 Wave32)
 * Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
 * — https://github.com/msuiche/weightless
 *
 * Invariants:
 *   - Wave32 block size 256:
 *     * glp_add / glp_project: 288 B LDS (s_red[8] + s_coeff[64]), <= 32 VGPRs, 0 spills.
 *     * glp_basis / act_prog:  <= 296 B LDS (s_red[8] + s_regs[64] + s_meta[2]), <= 48 VGPRs, 0 spills.
 *   - Scalar-uniform early exits via __builtin_amdgcn_readfirstlane so all
 *     __syncthreads() execute with FULL_UNIFORM exec mask (kir verify-isa clean).
 *   - FP32 end-to-end accumulation across F16 / F32 / BF16.
 *   - Bounds + null-VA guards: layer_idx < 128, optional tok_alphas_va /
 *     tok_layer_masks_va / biases_va / taus_va / read_probes_va / probe_out_va.
 */

__device__ __forceinline__ uint32_t hix2_glp_uniform_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}

__device__ __forceinline__ uint64_t hix2_glp_uniform_u64(uint64_t v) {
    const uint32_t lo = hix2_glp_uniform_u32(static_cast<uint32_t>(v));
    const uint32_t hi = hix2_glp_uniform_u32(static_cast<uint32_t>(v >> 32u));
    return (static_cast<uint64_t>(hi) << 32u) | lo;
}

__device__ __forceinline__ float hix2_glp_sigmoid_f32(float z) {
    return 1.0f / (1.0f + hw_exp2_f32(-z * HIX2_LOG2E));
}

__device__ __forceinline__ float hix2_glp_clamp01_f32(float g) {
    return fminf(fmaxf(g, 0.0f), 1.0f);
}

__device__ __forceinline__ float hix2_glp_eval_gate_f32(
    float x,
    float tau,
    float margin,
    uint32_t flags
) {
    const uint32_t fn = flags & HIX2_ACT_FLAG_GATE_MASK;
    float g = 0.0f;
    if (fn == HIX2_ACT_GATE_STEP) {
        g = (x > tau) ? 1.0f : 0.0f;
    } else if (fn == HIX2_ACT_GATE_RELU) {
        g = fmaxf(0.0f, x - tau);
    } else if (fn == HIX2_ACT_GATE_SIGMOID) {
        const float scale = (margin == 0.0f) ? 1.0f : margin;
        g = hix2_glp_sigmoid_f32((x - tau) * scale);
    } else if (fn == HIX2_ACT_GATE_CLAMP) {
        g = fminf(fmaxf(x, tau), margin);
    } else if (fn == HIX2_ACT_GATE_BAND) {
        g = (x >= tau && x <= margin) ? 1.0f : 0.0f;
    }
    if ((flags & HIX2_ACT_FLAG_UNIT_CLAMP) != 0u) {
        g = hix2_glp_clamp01_f32(g);
    }
    return g;
}

template <uint32_t DTYPE>
__device__ __forceinline__ float hix2_glp_load_elem_f32(uint64_t base_va, uint32_t idx) {
    if constexpr (DTYPE == HIX2_GLP_DTYPE_F32) {
        return reinterpret_cast<G_CPTR(float)>(base_va)[idx];
    } else if constexpr (DTYPE == HIX2_GLP_DTYPE_F16) {
        return __half2float(__ushort_as_half(reinterpret_cast<G_CPTR(uint16_t)>(base_va)[idx]));
    } else {
        return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<G_CPTR(uint16_t)>(base_va)[idx]) << 16u);
    }
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_glp_store_elem_f32(uint64_t base_va, uint32_t idx, float val) {
    if constexpr (DTYPE == HIX2_GLP_DTYPE_F32) {
        reinterpret_cast<G_PTR(float)>(base_va)[idx] = val;
    } else if constexpr (DTYPE == HIX2_GLP_DTYPE_F16) {
        reinterpret_cast<G_PTR(uint16_t)>(base_va)[idx] = __half_as_ushort(__float2half_rn(val));
    } else {
        const uint32_t bits = __float_as_uint(val);
        const uint32_t rounded = (bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u;
        const uint32_t nan_val = (bits >> 16u) | 0x0040u;
        const uint16_t bf = static_cast<uint16_t>(((bits & 0x7FFFFFFFu) > 0x7F800000u) ? nan_val : rounded);
        reinterpret_cast<G_PTR(uint16_t)>(base_va)[idx] = bf;
    }
}

template <uint32_t DTYPE>
__device__ __forceinline__ float hix2_glp_stream_read_f32(
    uint64_t x_row_base,
    uint32_t d,
    uint32_t D,
    uint32_t n_mean_rows,
    float inv_hc
) {
    float x_val = 0.0f;
    for (uint32_t c = 0u; c < n_mean_rows; ++c) {
        x_val += hix2_glp_load_elem_f32<DTYPE>(x_row_base, c * D + d);
    }
    return x_val * inv_hc;
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_glp_stream_add_f32(
    uint64_t x_row_base,
    uint32_t d,
    uint32_t D,
    uint32_t n_mean_rows,
    float delta
) {
    for (uint32_t c = 0u; c < n_mean_rows; ++c) {
        const uint32_t idx = c * D + d;
        hix2_glp_store_elem_f32<DTYPE>(x_row_base, idx, hix2_glp_load_elem_f32<DTYPE>(x_row_base, idx) + delta);
    }
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_glp_stream_scale_f32(
    uint64_t x_row_base,
    uint32_t d,
    uint32_t D,
    uint32_t n_mean_rows,
    float scale
) {
    for (uint32_t c = 0u; c < n_mean_rows; ++c) {
        const uint32_t idx = c * D + d;
        hix2_glp_store_elem_f32<DTYPE>(x_row_base, idx, hix2_glp_load_elem_f32<DTYPE>(x_row_base, idx) * scale);
    }
}

__device__ __forceinline__ void hix2_glp_block_sum_256_f32_to_s0(float val, float* s_red) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    val = hix2_dpp_add_step<16>(val);
    val = hix2_dpp_add_step<8>(val);
    val = hix2_dpp_add_step<4>(val);
    val = hix2_dpp_add_step<2>(val);
    val = hix2_dpp_add_step<1>(val);

    if (lane == 0u) s_red[wave] = val;
    __syncthreads();

    if (wave == 0u) {
        float sum = (tid < 8u) ? s_red[tid] : 0.0f;
        sum = hix2_dpp_add_step<4>(sum);
        sum = hix2_dpp_add_step<2>(sum);
        sum = hix2_dpp_add_step<1>(sum);
        if (tid == 0u) s_red[0] = sum;
    }
    __syncthreads();
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_glp_dot_vec_to_s0(
    uint64_t x_row_base,
    G_CPTR(float) vec_ptr,
    uint32_t D,
    uint32_t n_mean_rows,
    float inv_hc,
    uint32_t tid,
    float* s_red
) {
    float acc = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        acc += hix2_glp_stream_read_f32<DTYPE>(x_row_base, d, D, n_mean_rows, inv_hc) * vec_ptr[d];
    }
    hix2_glp_block_sum_256_f32_to_s0(acc, s_red);
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_glp_norm_sq_to_s0(
    uint64_t x_row_base,
    uint32_t D,
    uint32_t n_mean_rows,
    float inv_hc,
    uint32_t tid,
    float* s_red
) {
    float acc = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float xv = hix2_glp_stream_read_f32<DTYPE>(x_row_base, d, D, n_mean_rows, inv_hc);
        acc += xv * xv;
    }
    hix2_glp_block_sum_256_f32_to_s0(acc, s_red);
}

__device__ __forceinline__ bool hix2_glp_token_prepare_common(
    uint32_t tok,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t layer_idx,
    uint64_t x_io_va,
    uint64_t tok_alphas_va,
    uint64_t tok_layer_masks_va,
    float alpha_default,
    bool allow_zero_alpha,
    float& out_alpha
) {
    if (tok >= m_tokens ||
        hidden_size == 0u ||
        layer_idx >= HIX2_GLP_MAX_LAYERS ||
        x_io_va == 0ull) {
        return false;
    }

    if (tok_layer_masks_va != 0ull) {
        G_CPTR(uint64_t) mask_ptr = reinterpret_cast<G_CPTR(uint64_t)>(tok_layer_masks_va) +
                                    static_cast<uint64_t>(tok) * HIX2_GLP_LAYER_MASK_WORDS +
                                    static_cast<uint64_t>(layer_idx >> 6u);
        const uint64_t mask_word = *mask_ptr;
        const uint32_t enabled = hix2_glp_uniform_u32(
            static_cast<uint32_t>((mask_word >> (layer_idx & 63u)) & 1ull)
        );
        if (enabled == 0u) return false;
    }

    uint32_t alpha_bits;
    if (tok_alphas_va != 0ull) {
        G_CPTR(uint32_t) alpha_ptr = reinterpret_cast<G_CPTR(uint32_t)>(tok_alphas_va) + tok;
        alpha_bits = hix2_glp_uniform_u32(*alpha_ptr);
    } else {
        alpha_bits = __float_as_uint(alpha_default);
    }
    const float alpha_t = __uint_as_float(alpha_bits);
    if (!allow_zero_alpha && alpha_t == 0.0f) return false;

    out_alpha = alpha_t;
    return true;
}

__device__ __forceinline__ bool hix2_glp_token_prepare(
    const Hix2GlpArgs& args,
    uint32_t tok,
    float& out_alpha
) {
    if (args.rank == 0u ||
        args.rank > HIX2_GLP_MAX_RANK ||
        args.write_dirs_va == 0ull ||
        args.scales_va == 0ull) {
        return false;
    }
    return hix2_glp_token_prepare_common(
        tok,
        args.m_tokens,
        args.hidden_size,
        args.layer_idx,
        args.x_io_va,
        args.tok_alphas_va,
        args.tok_layer_masks_va,
        args.alpha,
        false,
        out_alpha
    );
}

__device__ __forceinline__ bool hix2_glp_v5_token_prepare(
    const Hix2GlpV5Args& args,
    uint32_t tok,
    float& out_alpha
) {
    if (args.enabled == 0u ||
        args.rank == 0u ||
        args.rank > HIX2_GLP_MAX_RANK ||
        args.dirs_va == 0ull ||
        args.target_pos_va == 0ull ||
        args.target_neg_va == 0ull) {
        return false;
    }
    return hix2_glp_token_prepare_common(
        tok,
        args.m_tokens,
        args.hidden_size,
        args.layer_idx,
        args.x_io_va,
        args.tok_alphas_va,
        args.tok_layer_masks_va,
        args.alpha,
        true,
        out_alpha
    );
}

__device__ __forceinline__ bool hix2_act_prog_token_prepare(
    const Hix2ActProgArgs& args,
    uint32_t tok,
    float& out_alpha
) {
    if (args.insts_va == 0ull ||
        args.n_insts == 0u ||
        args.n_insts > HIX2_ACT_PROG_MAX_INSTS ||
        args.n_vecs > HIX2_ACT_PROG_MAX_VECS ||
        (args.n_vecs > 0u && args.vecs_va == 0ull)) {
        return false;
    }
    const bool allow_zero = (args.flags & HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA) != 0u;
    return hix2_glp_token_prepare_common(
        tok,
        args.m_tokens,
        args.hidden_size,
        args.layer_idx,
        args.x_io_va,
        args.tok_alphas_va,
        args.tok_layer_masks_va,
        args.alpha,
        allow_zero,
        out_alpha
    );
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_kir_glp_add_impl(const Hix2GlpArgs& args) {
    const uint32_t tok = hix2_glp_uniform_u32(blockIdx.x);
    float alpha_t = 0.0f;
    if (!hix2_glp_token_prepare(args, tok, alpha_t)) return;

    const uint32_t d = blockIdx.y * 256u + threadIdx.x;
    const uint32_t D = args.hidden_size;
    if (d >= D) return;

    const uint32_t eff_hc = (args.hc_count > 0u) ? args.hc_count : 1u;
    const uint32_t stream_c = blockIdx.z;
    const bool multi_stream = (args.stream_conv == HIX2_GLP_STREAM_MEAN ||
                               args.stream_conv == HIX2_GLP_STREAM_PER_STREAM);
    if (!multi_stream && stream_c != 0u) return;
    if (multi_stream && stream_c >= eff_hc) return;

    G_CPTR(float) write_dirs = reinterpret_cast<G_CPTR(float)>(args.write_dirs_va);
    G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.scales_va);
    const uint32_t k = hix2_glp_uniform_u32(args.rank);

    float delta = 0.0f;
    for (uint32_t j = 0u; j < k; ++j) {
        const float eff = alpha_t * scales[j];
        if (eff != 0.0f) {
            delta += eff * write_dirs[static_cast<uint64_t>(j) * D + d];
        }
    }
    if (delta == 0.0f) return;

    const uint32_t tok_rows = (args.stream_conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const uint64_t row_idx = static_cast<uint64_t>(tok) * tok_rows + stream_c;
    const uint32_t elem_idx = static_cast<uint32_t>(row_idx * D + d);
    const float xv = hix2_glp_load_elem_f32<DTYPE>(args.x_io_va, elem_idx);
    hix2_glp_store_elem_f32<DTYPE>(args.x_io_va, elem_idx, xv + delta);
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_kir_glp_project_impl(const Hix2GlpArgs& args) {
    const uint32_t tok = hix2_glp_uniform_u32(blockIdx.x);
    float alpha_t = 0.0f;
    if (!hix2_glp_token_prepare(args, tok, alpha_t)) return;

    __shared__ float s_red[8];
    __shared__ float s_coeff[HIX2_GLP_MAX_RANK];

    const uint32_t tid = threadIdx.x;
    const uint32_t D = hix2_glp_uniform_u32(args.hidden_size);
    const uint32_t k = hix2_glp_uniform_u32(args.rank);
    const uint32_t conv = hix2_glp_uniform_u32(args.stream_conv);
    const uint32_t eff_hc = (args.hc_count > 0u) ? hix2_glp_uniform_u32(args.hc_count) : 1u;
    const uint32_t n_passes = (conv == HIX2_GLP_STREAM_PER_STREAM) ? eff_hc : 1u;
    const float inv_hc = (conv == HIX2_GLP_STREAM_MEAN) ? (1.0f / static_cast<float>(eff_hc)) : 1.0f;
    const uint32_t elem_bytes = (DTYPE == HIX2_GLP_DTYPE_F32) ? 4u : 2u;
    const uint32_t tok_rows = (conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const uint32_t n_mean_rows = (conv == HIX2_GLP_STREAM_MEAN) ? eff_hc : 1u;
    const uint64_t probes_va = (args.read_probes_va != 0ull) ? args.read_probes_va : args.write_dirs_va;

    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        const uint64_t tok_elem_off = (static_cast<uint64_t>(tok) * tok_rows +
            ((conv == HIX2_GLP_STREAM_PER_STREAM) ? pass : 0u)) * D;
        const uint64_t x_row_base = hix2_glp_uniform_u64(args.x_io_va + tok_elem_off * elem_bytes);
        G_CPTR(float) read_probes = reinterpret_cast<G_CPTR(float)>(probes_va);
        for (uint32_t j = 0u; j < k; ++j) {
            hix2_glp_dot_vec_to_s0<DTYPE>(x_row_base, read_probes + static_cast<uint64_t>(j) * D, D, n_mean_rows, inv_hc, tid, s_red);
            if (tid == 0u) {
                const float dot = s_red[0];
                G_CPTR(float) scales = reinterpret_cast<G_CPTR(float)>(args.scales_va);
                G_CPTR(float) biases = (args.biases_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.biases_va) : nullptr;
                G_CPTR(float) taus = (args.taus_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(args.taus_va) : nullptr;
                const float b_j = (biases != nullptr) ? biases[j] : 0.0f;
                const float z = dot - b_j;
                float phi = z;
                if (args.clamp_mode == HIX2_GLP_CLAMP_RELU) {
                    const float tau_j = (taus != nullptr) ? taus[j] : args.clamp_tau;
                    const float u = z - tau_j;
                    phi = (u > 0.0f) ? u : 0.0f;
                }
                s_coeff[j] = (alpha_t * scales[j]) * phi;
            }
        }
        __syncthreads();

        G_CPTR(float) write_dirs = reinterpret_cast<G_CPTR(float)>(args.write_dirs_va);
        for (uint32_t d = tid; d < D; d += 256u) {
            float delta = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float c = s_coeff[j];
                if (c != 0.0f) {
                    delta += c * write_dirs[j * D + d];
                }
            }
            if (delta != 0.0f) {
                hix2_glp_stream_add_f32<DTYPE>(x_row_base, d, D, n_mean_rows, -delta);
            }
        }
        if (pass + 1u < n_passes) {
            __syncthreads();
        }
    }
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_kir_glp_basis_impl(const Hix2GlpV5Args& args) {
    const uint32_t tok = hix2_glp_uniform_u32(blockIdx.x);
    float alpha_t = 0.0f;
    if (!hix2_glp_v5_token_prepare(args, tok, alpha_t)) return;

    __shared__ float s_red[8];
    __shared__ float s_coeff[HIX2_GLP_MAX_RANK];

    const uint32_t tid = threadIdx.x;
    const uint32_t D = hix2_glp_uniform_u32(args.hidden_size);
    const uint32_t k = hix2_glp_uniform_u32(args.rank);
    const uint32_t conv = hix2_glp_uniform_u32(args.stream_conv);
    const uint32_t eff_hc = (args.hc_count > 0u) ? hix2_glp_uniform_u32(args.hc_count) : 1u;
    const uint32_t n_passes = (conv == HIX2_GLP_STREAM_PER_STREAM) ? eff_hc : 1u;
    const uint32_t tok_rows = (conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const uint32_t n_mean_rows = (conv == HIX2_GLP_STREAM_MEAN) ? eff_hc : 1u;
    const float inv_hc = (conv == HIX2_GLP_STREAM_MEAN) ? (1.0f / static_cast<float>(eff_hc)) : 1.0f;
    const uint32_t elem_bytes = (DTYPE == HIX2_GLP_DTYPE_F32) ? 4u : 2u;
    G_CPTR(float) dirs = reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.dirs_va));
    G_CPTR(float) target_pos = reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.target_pos_va));
    G_CPTR(float) target_neg = reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.target_neg_va));
    G_CPTR(float) mix = (args.mix_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.mix_va)) : nullptr;
    G_CPTR(float) gate_w = (args.gate_w_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.gate_w_va)) : nullptr;
    G_CPTR(float) gate_b = (args.gate_b_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.gate_b_va)) : nullptr;
    const bool use_linear_gate = (hix2_glp_uniform_u32(args.gate_mode) == HIX2_GLP_GATE_LINEAR);

    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        const uint64_t tok_elem_off = (static_cast<uint64_t>(tok) * tok_rows +
            ((conv == HIX2_GLP_STREAM_PER_STREAM) ? pass : 0u)) * D;
        const uint64_t x_row_base = hix2_glp_uniform_u64(args.x_io_va + tok_elem_off * elem_bytes);

        for (uint32_t j = 0u; j < k; ++j) {
            float q_acc = 0.0f;
            float g_acc = 0.0f;
            const uint64_t j_row = static_cast<uint64_t>(j) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float xv = hix2_glp_stream_read_f32<DTYPE>(x_row_base, d, D, n_mean_rows, inv_hc);
                q_acc += xv * dirs[j_row + d];
                if (use_linear_gate && gate_w != nullptr) {
                    g_acc += xv * gate_w[j_row + d];
                }
            }
            hix2_glp_block_sum_256_f32_to_s0(q_acc, s_red);
            const float q = (tid == 0u) ? s_red[0] : 0.0f;
            float g_raw = 0.0f;
            if (use_linear_gate) {
                hix2_glp_block_sum_256_f32_to_s0(g_acc, s_red);
                g_raw = (tid == 0u) ? s_red[0] : 0.0f;
            }
            if (tid == 0u) {
                const float m = (mix != nullptr) ? mix[j] : 1.0f;
                const float pos = target_pos[j];
                const float neg = target_neg[j];
                const float target = ((1.0f + alpha_t) * 0.5f) * pos + ((1.0f - alpha_t) * 0.5f) * neg;
                float g = 1.0f;
                if (use_linear_gate && gate_b != nullptr) {
                    const float z = g_raw + gate_b[j];
                    if (args.gate_activation == HIX2_GLP_GATE_SIGMOID) {
                        g = hix2_glp_sigmoid_f32(z);
                    } else if (args.gate_activation == HIX2_GLP_GATE_RELU) {
                        g = fmaxf(z, 0.0f);
                    } else {
                        g = z;
                    }
                    g = hix2_glp_clamp01_f32(g);
                }
                const float wanted = (1.0f - m) * q + m * target;
                s_coeff[j] = g * (wanted - q);
            }
        }
        __syncthreads();

        for (uint32_t d = tid; d < D; d += 256u) {
            float delta = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float c = s_coeff[j];
                if (c != 0.0f) delta += c * dirs[static_cast<uint64_t>(j) * D + d];
            }
            if (delta != 0.0f) {
                hix2_glp_stream_add_f32<DTYPE>(x_row_base, d, D, n_mean_rows, delta);
            }
        }
        if (pass + 1u < n_passes) {
            __syncthreads();
        }
    }
}

template <uint32_t DTYPE>
__device__ __forceinline__ void hix2_kir_act_prog_impl(const Hix2ActProgArgs& args) {
    const uint32_t tok = hix2_glp_uniform_u32(blockIdx.x);
    float alpha_t = 0.0f;
    if (!hix2_act_prog_token_prepare(args, tok, alpha_t)) return;

    __shared__ float s_red[8];
    __shared__ float s_regs[HIX2_ACT_PROG_MAX_REGS];
    __shared__ float s_meta[2]; /* [0] = coeff/scale broadcast, [1] = init_norm_sq */

    const uint32_t tid = threadIdx.x;
    const uint32_t D = hix2_glp_uniform_u32(args.hidden_size);
    const uint32_t n_insts = hix2_glp_uniform_u32(args.n_insts);
    const uint32_t n_vecs = hix2_glp_uniform_u32(args.n_vecs);
    const uint32_t conv = hix2_glp_uniform_u32(args.stream_conv);
    const uint32_t eff_hc = (args.hc_count > 0u) ? hix2_glp_uniform_u32(args.hc_count) : 1u;
    const uint32_t n_passes = (conv == HIX2_GLP_STREAM_PER_STREAM) ? eff_hc : 1u;
    const uint32_t tok_rows = (conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const uint32_t n_mean_rows = (conv == HIX2_GLP_STREAM_MEAN) ? eff_hc : 1u;
    const float inv_hc = (conv == HIX2_GLP_STREAM_MEAN) ? (1.0f / static_cast<float>(eff_hc)) : 1.0f;
    const uint32_t elem_bytes = (DTYPE == HIX2_GLP_DTYPE_F32) ? 4u : 2u;

    G_CPTR(Hix2ActProgInst) insts = reinterpret_cast<G_CPTR(Hix2ActProgInst)>(hix2_glp_uniform_u64(args.insts_va));
    G_CPTR(float) vecs = (args.vecs_va != 0ull) ? reinterpret_cast<G_CPTR(float)>(hix2_glp_uniform_u64(args.vecs_va)) : nullptr;
    const uint64_t probe_out_va = hix2_glp_uniform_u64(args.probe_out_va);

    uint32_t need_norm_u32 = 0u;
    for (uint32_t i = 0u; i < n_insts; ++i) {
        if (hix2_glp_uniform_u32(insts[i].opcode) == HIX2_ACT_OP_NORM_PRESERVE) {
            need_norm_u32 = 1u;
            break;
        }
    }

    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        if (tid < HIX2_ACT_PROG_MAX_REGS) s_regs[tid] = 0.0f;
        __syncthreads();

        const uint64_t tok_elem_off = (static_cast<uint64_t>(tok) * tok_rows +
            ((conv == HIX2_GLP_STREAM_PER_STREAM) ? pass : 0u)) * D;
        const uint64_t x_row_base = hix2_glp_uniform_u64(args.x_io_va + tok_elem_off * elem_bytes);

        if (need_norm_u32 != 0u) {
            hix2_glp_norm_sq_to_s0<DTYPE>(x_row_base, D, n_mean_rows, inv_hc, tid, s_red);
            if (tid == 0u) s_meta[1] = s_red[0];
        }

        for (uint32_t pc = 0u; pc < n_insts; ++pc) {
            const uint32_t opcode = hix2_glp_uniform_u32(insts[pc].opcode);
            const uint32_t dst_reg = hix2_glp_uniform_u32(insts[pc].dst_reg);
            const uint32_t src_a = hix2_glp_uniform_u32(insts[pc].src_reg_a);
            const uint32_t src_b = hix2_glp_uniform_u32(insts[pc].src_reg_b);
            const uint32_t vec_idx = hix2_glp_uniform_u32(insts[pc].vec_idx);
            const uint32_t aux_idx = hix2_glp_uniform_u32(insts[pc].aux_idx);
            const uint32_t flags = hix2_glp_uniform_u32(insts[pc].flags);
            const float param0 = insts[pc].param0;
            const float param1 = insts[pc].param1;

            if (opcode == HIX2_ACT_OP_NOP) continue;

            if (opcode == HIX2_ACT_OP_READ_PROBE) {
                if (dst_reg >= HIX2_ACT_PROG_MAX_REGS || vec_idx >= n_vecs || vecs == nullptr) continue;
                hix2_glp_dot_vec_to_s0<DTYPE>(x_row_base, vecs + static_cast<uint64_t>(vec_idx) * D, D, n_mean_rows, inv_hc, tid, s_red);
                if (tid == 0u) {
                    const float val = s_red[0] + param0;
                    s_regs[dst_reg] = val;
                    if ((flags & HIX2_ACT_FLAG_EXPORT_PROBE) != 0u && probe_out_va != 0ull) {
                        const uint64_t out_idx = (static_cast<uint64_t>(tok) * n_passes + pass) * n_insts + pc;
                        reinterpret_cast<G_PTR(float)>(probe_out_va)[out_idx] = val;
                    }
                }
            } else if (opcode == HIX2_ACT_OP_GATE) {
                if (dst_reg >= HIX2_ACT_PROG_MAX_REGS || src_a >= HIX2_ACT_PROG_MAX_REGS) continue;
                if (tid == 0u) {
                    s_regs[dst_reg] = hix2_glp_eval_gate_f32(s_regs[src_a], param0, param1, flags);
                }
            } else if (opcode == HIX2_ACT_OP_CONST) {
                if (dst_reg >= HIX2_ACT_PROG_MAX_REGS) continue;
                if (tid == 0u) s_regs[dst_reg] = param0;
            } else if (opcode >= HIX2_ACT_OP_ADD_REG && opcode <= HIX2_ACT_OP_MAX_REG) {
                if (dst_reg >= HIX2_ACT_PROG_MAX_REGS ||
                    src_a >= HIX2_ACT_PROG_MAX_REGS ||
                    src_b >= HIX2_ACT_PROG_MAX_REGS) continue;
                if (tid == 0u) {
                    const float a = s_regs[src_a];
                    const float b = s_regs[src_b];
                    if (opcode == HIX2_ACT_OP_ADD_REG) s_regs[dst_reg] = a + b;
                    else if (opcode == HIX2_ACT_OP_SUB_REG) s_regs[dst_reg] = a - b;
                    else if (opcode == HIX2_ACT_OP_MUL_REG) s_regs[dst_reg] = a * b;
                    else if (opcode == HIX2_ACT_OP_MIN_REG) s_regs[dst_reg] = fminf(a, b);
                    else s_regs[dst_reg] = fmaxf(a, b);
                }
            } else if (opcode == HIX2_ACT_OP_ADD) {
                if (src_a >= HIX2_ACT_PROG_MAX_REGS || vec_idx >= n_vecs || vecs == nullptr) continue;
                __syncthreads();
                if (tid == 0u) {
                    const float am = ((flags & HIX2_ACT_FLAG_IGNORE_ALPHA) != 0u) ? 1.0f : alpha_t;
                    s_meta[0] = (am * s_regs[src_a]) * param0;
                }
                __syncthreads();
                const float coeff = s_meta[0];
                if (coeff != 0.0f) {
                    G_CPTR(float) v_ptr = vecs + static_cast<uint64_t>(vec_idx) * D;
                    for (uint32_t d = tid; d < D; d += 256u) {
                        hix2_glp_stream_add_f32<DTYPE>(x_row_base, d, D, n_mean_rows, coeff * v_ptr[d]);
                    }
                }
                __syncthreads();
            } else if (opcode == HIX2_ACT_OP_PROJECT || opcode == HIX2_ACT_OP_SET_BASIS) {
                if (src_a >= HIX2_ACT_PROG_MAX_REGS ||
                    vec_idx >= n_vecs ||
                    aux_idx >= n_vecs ||
                    vecs == nullptr) continue;
                __syncthreads();
                hix2_glp_dot_vec_to_s0<DTYPE>(x_row_base, vecs + static_cast<uint64_t>(aux_idx) * D, D, n_mean_rows, inv_hc, tid, s_red);
                if (tid == 0u) {
                    const float am = ((flags & HIX2_ACT_FLAG_IGNORE_ALPHA) != 0u) ? 1.0f : alpha_t;
                    const float dot = s_red[0];
                    const float term = (opcode == HIX2_ACT_OP_PROJECT) ? -(dot + param1) : (param1 - dot);
                    s_meta[0] = ((am * s_regs[src_a]) * term) * param0;
                }
                __syncthreads();
                const float coeff = s_meta[0];
                if (coeff != 0.0f) {
                    G_CPTR(float) v_ptr = vecs + static_cast<uint64_t>(vec_idx) * D;
                    for (uint32_t d = tid; d < D; d += 256u) {
                        hix2_glp_stream_add_f32<DTYPE>(x_row_base, d, D, n_mean_rows, coeff * v_ptr[d]);
                    }
                }
                __syncthreads();
            } else if (opcode == HIX2_ACT_OP_NORM_PRESERVE || opcode == HIX2_ACT_OP_CLAMP_NORM) {
                __syncthreads();
                hix2_glp_norm_sq_to_s0<DTYPE>(x_row_base, D, n_mean_rows, inv_hc, tid, s_red);
                if (tid == 0u) {
                    const float cur_sq = s_red[0];
                    float scale = 1.0f;
                    if (opcode == HIX2_ACT_OP_NORM_PRESERVE) {
                        const float init_sq = s_meta[1];
                        if (init_sq == 0.0f) {
                            scale = (cur_sq > 0.0f) ? 0.0f : 1.0f;
                        } else if (cur_sq > 0.0f) {
                            scale = sqrtf(init_sq / cur_sq);
                        }
                    } else if (param0 >= 0.0f) {
                        if (param0 == 0.0f) {
                            scale = (cur_sq > 0.0f) ? 0.0f : 1.0f;
                        } else {
                            const float max_sq = param0 * param0;
                            if (cur_sq > max_sq) scale = param0 / sqrtf(cur_sq);
                        }
                    }
                    s_meta[0] = scale;
                }
                __syncthreads();
                const float scale = s_meta[0];
                if (scale != 1.0f) {
                    for (uint32_t d = tid; d < D; d += 256u) {
                        hix2_glp_stream_scale_f32<DTYPE>(x_row_base, d, D, n_mean_rows, scale);
                    }
                }
                __syncthreads();
            }
        }
        if (pass + 1u < n_passes) {
            __syncthreads();
        }
    }
}

#endif /* HIX2_KIR_GLP_H */
