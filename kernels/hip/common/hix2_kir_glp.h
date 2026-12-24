#ifndef HIX2_KIR_GLP_H
#define HIX2_KIR_GLP_H

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hix2_rdna.h"
#include "hix2_common.h"
#include "../../../abi/common/hix2_glp_abi.h"

/*
 * HIX2-KIR GLP v1-v4 HIP Steering Primitives (gfx1030 / gfx1100 Wave32)
 * Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
 * — https://github.com/msuiche/weightless
 *
 * Invariants:
 *   - Wave32 block size 256, 288 B LDS (s_red[8] + s_coeff[64]), <= 32 VGPRs, 0 spills.
 *   - Scalar-uniform early exits via __builtin_amdgcn_readfirstlane so all
 *     __syncthreads() execute with FULL_UNIFORM exec mask (kir verify-isa clean).
 *   - FP32 end-to-end accumulation across F16 / F32 / BF16.
 *   - Bounds + null-VA guards: layer_idx < 128, optional tok_alphas_va /
 *     tok_layer_masks_va / biases_va / taus_va / read_probes_va.
 */

__device__ __forceinline__ uint32_t hix2_glp_uniform_u32(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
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

__device__ __forceinline__ bool hix2_glp_token_prepare(
    const Hix2GlpArgs& args,
    uint32_t tok,
    float& out_alpha
) {
    if (tok >= args.m_tokens ||
        args.hidden_size == 0u ||
        args.rank == 0u ||
        args.rank > HIX2_GLP_MAX_RANK ||
        args.layer_idx >= HIX2_GLP_MAX_LAYERS ||
        args.x_io_va == 0ull ||
        args.write_dirs_va == 0ull ||
        args.scales_va == 0ull) {
        return false;
    }

    if (args.tok_layer_masks_va != 0ull) {
        G_CPTR(uint64_t) mask_ptr = reinterpret_cast<G_CPTR(uint64_t)>(args.tok_layer_masks_va) +
                                    static_cast<uint64_t>(tok) * HIX2_GLP_LAYER_MASK_WORDS +
                                    static_cast<uint64_t>(args.layer_idx >> 6u);
        const uint64_t mask_word = *mask_ptr;
        const uint32_t enabled = hix2_glp_uniform_u32(
            static_cast<uint32_t>((mask_word >> (args.layer_idx & 63u)) & 1ull)
        );
        if (enabled == 0u) return false;
    }

    uint32_t alpha_bits;
    if (args.tok_alphas_va != 0ull) {
        G_CPTR(uint32_t) alpha_ptr = reinterpret_cast<G_CPTR(uint32_t)>(args.tok_alphas_va) + tok;
        alpha_bits = hix2_glp_uniform_u32(*alpha_ptr);
    } else {
        alpha_bits = __float_as_uint(args.alpha);
    }
    const float alpha_t = __uint_as_float(alpha_bits);
    if (alpha_t == 0.0f) return false;

    out_alpha = alpha_t;
    return true;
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
        const uint64_t x_row_raw = args.x_io_va + tok_elem_off * elem_bytes;
        const uint64_t x_row_base = (static_cast<uint64_t>(hix2_glp_uniform_u32(static_cast<uint32_t>(x_row_raw >> 32u))) << 32u) |
                                    hix2_glp_uniform_u32(static_cast<uint32_t>(x_row_raw));
        G_CPTR(float) read_probes = reinterpret_cast<G_CPTR(float)>(probes_va);
        for (uint32_t j = 0u; j < k; ++j) {
            float acc = 0.0f;
            const uint32_t j_row = j * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                float x_val = 0.0f;
                for (uint32_t c = 0u; c < n_mean_rows; ++c) {
                    x_val += hix2_glp_load_elem_f32<DTYPE>(x_row_base, c * D + d);
                }
                acc += (x_val * inv_hc) * read_probes[j_row + d];
            }

            hix2_glp_block_sum_256_f32_to_s0(acc, s_red);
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
                for (uint32_t c = 0u; c < n_mean_rows; ++c) {
                    const uint32_t idx = c * D + d;
                    hix2_glp_store_elem_f32<DTYPE>(x_row_base, idx, hix2_glp_load_elem_f32<DTYPE>(x_row_base, idx) - delta);
                }
            }
        }
        if (pass + 1u < n_passes) {
            __syncthreads();
        }
    }
}

#endif /* HIX2_KIR_GLP_H */
