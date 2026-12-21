#include <metal_stdlib>
#include "../../../abi/common/hix2_glp_abi.h"

using namespace metal;

/*
 * HIX2-KIR-Metal GLP v1-v4 Steering Kernels (Unified Memory VA lowering)
 * Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
 * — https://github.com/msuiche/weightless
 *
 * Invariants (§5.3):
 *   - TG size 256 (8 x 32-wide simdgroups), 288 B TG memory (s_red[8] + s_coeff[64]).
 *   - FP32 accumulation end-to-end across F16 / F32 / BF16.
 *   - Uniform barrier participation after token prepare (all threads take the same branch).
 *   - Parity target vs CPU f64: <= 1e-5 FP32, <= 2 ULP FP16, <= 1 ULP BF16.
 */

static inline float hix2_glp_load_elem_f32(uint64_t base_va, uint64_t idx, uint32_t dtype) {
    if (dtype == HIX2_GLP_DTYPE_F32) {
        return reinterpret_cast<device const float*>(base_va)[idx];
    } else if (dtype == HIX2_GLP_DTYPE_F16) {
        return float(reinterpret_cast<device const half*>(base_va)[idx]);
    } else {
        const uint16_t raw = reinterpret_cast<device const uint16_t*>(base_va)[idx];
        const uint32_t bits = static_cast<uint32_t>(raw) << 16u;
        return as_type<float>(bits);
    }
}

static inline void hix2_glp_store_elem_f32(uint64_t base_va, uint64_t idx, float val, uint32_t dtype) {
    if (dtype == HIX2_GLP_DTYPE_F32) {
        reinterpret_cast<device float*>(base_va)[idx] = val;
    } else if (dtype == HIX2_GLP_DTYPE_F16) {
        reinterpret_cast<device half*>(base_va)[idx] = half(val);
    } else {
        const uint32_t bits = as_type<uint32_t>(val);
        const uint32_t exp_nan = bits & 0x7FFFFFFFu;
        uint16_t bf16_bits;
        if (exp_nan > 0x7F800000u) {
            bf16_bits = static_cast<uint16_t>((bits >> 16u) | 0x0040u);
        } else {
            const uint32_t rounded = bits + 0x7FFFu + ((bits >> 16u) & 1u);
            bf16_bits = static_cast<uint16_t>(rounded >> 16u);
        }
        reinterpret_cast<device uint16_t*>(base_va)[idx] = bf16_bits;
    }
}

static inline float hix2_glp_block_sum_256_f32(
    float val,
    threadgroup float* s_red,
    uint tid,
    uint lane,
    uint sg
) {
    const float sg_sum = simd_sum(val);
    if (lane == 0u) s_red[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float wv = (tid < 8u) ? s_red[tid] : 0.0f;
        const float total = simd_sum(wv);
        if (tid == 0u) s_red[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_red[0];
}

static inline bool hix2_glp_token_prepare(
    constant Hix2GlpArgs& args,
    uint32_t tok,
    thread float& out_alpha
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
        device const uint64_t* mask_ptr =
            reinterpret_cast<device const uint64_t*>(args.tok_layer_masks_va) +
            static_cast<uint64_t>(tok) * HIX2_GLP_LAYER_MASK_WORDS +
            static_cast<uint64_t>(args.layer_idx >> 6u);
        const uint64_t mask_word = *mask_ptr;
        if (((mask_word >> (args.layer_idx & 63u)) & 1ull) == 0ull) return false;
    }

    const float alpha_t = (args.tok_alphas_va != 0ull)
        ? reinterpret_cast<device const float*>(args.tok_alphas_va)[tok]
        : args.alpha;
    if (alpha_t == 0.0f) return false;

    out_alpha = alpha_t;
    return true;
}

template <uint32_t DTYPE>
static inline void hix2_kir_glp_add_impl(
    constant Hix2GlpArgs& args,
    uint3 gid,
    uint tid
) {
    const uint32_t tok = gid.x;
    float alpha_t = 0.0f;
    if (!hix2_glp_token_prepare(args, tok, alpha_t)) return;

    const uint32_t d = gid.y * 256u + tid;
    const uint32_t D = args.hidden_size;
    if (d >= D) return;

    const uint32_t eff_hc = (args.hc_count > 0u) ? args.hc_count : 1u;
    const uint32_t stream_c = gid.z;
    const bool multi_stream = (args.stream_conv == HIX2_GLP_STREAM_MEAN ||
                               args.stream_conv == HIX2_GLP_STREAM_PER_STREAM);
    if (!multi_stream && stream_c != 0u) return;
    if (multi_stream && stream_c >= eff_hc) return;

    device const float* write_dirs = reinterpret_cast<device const float*>(args.write_dirs_va);
    device const float* scales = reinterpret_cast<device const float*>(args.scales_va);
    const uint32_t k = args.rank;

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
    const uint64_t elem_idx = row_idx * D + d;
    const float xv = hix2_glp_load_elem_f32(args.x_io_va, elem_idx, DTYPE);
    hix2_glp_store_elem_f32(args.x_io_va, elem_idx, xv + delta, DTYPE);
}

template <uint32_t DTYPE>
static inline void hix2_kir_glp_project_impl(
    constant Hix2GlpArgs& args,
    uint3 gid,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float* s_red,
    threadgroup float* s_coeff
) {
    const uint32_t tok = gid.x;
    float alpha_t = 0.0f;
    if (!hix2_glp_token_prepare(args, tok, alpha_t)) return;

    const uint32_t D = args.hidden_size;
    const uint32_t k = args.rank;
    const uint32_t conv = args.stream_conv;
    const uint32_t eff_hc = (args.hc_count > 0u) ? args.hc_count : 1u;
    const uint32_t n_passes = (conv == HIX2_GLP_STREAM_PER_STREAM) ? eff_hc : 1u;
    const uint32_t tok_rows = (conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const float inv_hc = (conv == HIX2_GLP_STREAM_MEAN) ? (1.0f / static_cast<float>(eff_hc)) : 1.0f;

    const uint64_t probes_va = (args.read_probes_va != 0ull) ? args.read_probes_va : args.write_dirs_va;
    device const float* write_dirs = reinterpret_cast<device const float*>(args.write_dirs_va);
    device const float* read_probes = reinterpret_cast<device const float*>(probes_va);
    device const float* scales = reinterpret_cast<device const float*>(args.scales_va);
    device const float* biases = (args.biases_va != 0ull)
        ? reinterpret_cast<device const float*>(args.biases_va)
        : nullptr;
    device const float* taus = (args.taus_va != 0ull)
        ? reinterpret_cast<device const float*>(args.taus_va)
        : nullptr;

    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        for (uint32_t j = 0u; j < k; ++j) {
            float acc = 0.0f;
            const uint64_t w_base = static_cast<uint64_t>(j) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                float x_val;
                if (conv == HIX2_GLP_STREAM_MEAN) {
                    float sum_c = 0.0f;
                    const uint64_t tok_base = static_cast<uint64_t>(tok) * eff_hc;
                    for (uint32_t c = 0u; c < eff_hc; ++c) {
                        sum_c += hix2_glp_load_elem_f32(args.x_io_va, (tok_base + c) * D + d, DTYPE);
                    }
                    x_val = sum_c * inv_hc;
                } else if (conv == HIX2_GLP_STREAM_PER_STREAM) {
                    const uint64_t row_idx = static_cast<uint64_t>(tok) * eff_hc + pass;
                    x_val = hix2_glp_load_elem_f32(args.x_io_va, row_idx * D + d, DTYPE);
                } else {
                    const uint64_t row_idx = static_cast<uint64_t>(tok) * tok_rows;
                    x_val = hix2_glp_load_elem_f32(args.x_io_va, row_idx * D + d, DTYPE);
                }
                acc += x_val * read_probes[w_base + d];
            }

            const float dot = hix2_glp_block_sum_256_f32(acc, s_red, tid, lane, sg);
            if (tid == 0u) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t d = tid; d < D; d += 256u) {
            float delta = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float c = s_coeff[j];
                if (c != 0.0f) {
                    delta += c * write_dirs[static_cast<uint64_t>(j) * D + d];
                }
            }
            if (delta != 0.0f) {
                if (conv == HIX2_GLP_STREAM_MEAN) {
                    const uint64_t tok_base = static_cast<uint64_t>(tok) * eff_hc;
                    for (uint32_t c = 0u; c < eff_hc; ++c) {
                        const uint64_t idx = (tok_base + c) * D + d;
                        const float xv = hix2_glp_load_elem_f32(args.x_io_va, idx, DTYPE);
                        hix2_glp_store_elem_f32(args.x_io_va, idx, xv - delta, DTYPE);
                    }
                } else if (conv == HIX2_GLP_STREAM_PER_STREAM) {
                    const uint64_t row_idx = static_cast<uint64_t>(tok) * eff_hc + pass;
                    const uint64_t idx = row_idx * D + d;
                    const float xv = hix2_glp_load_elem_f32(args.x_io_va, idx, DTYPE);
                    hix2_glp_store_elem_f32(args.x_io_va, idx, xv - delta, DTYPE);
                } else {
                    const uint64_t row_idx = static_cast<uint64_t>(tok) * tok_rows;
                    const uint64_t idx = row_idx * D + d;
                    const float xv = hix2_glp_load_elem_f32(args.x_io_va, idx, DTYPE);
                    hix2_glp_store_elem_f32(args.x_io_va, idx, xv - delta, DTYPE);
                }
            }
        }
        if (pass + 1u < n_passes) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void hix2_kir_glp_add_f16(
    constant Hix2GlpArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    hix2_kir_glp_add_impl<HIX2_GLP_DTYPE_F16>(args, gid, tid);
}

kernel void hix2_kir_glp_add_f32(
    constant Hix2GlpArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    hix2_kir_glp_add_impl<HIX2_GLP_DTYPE_F32>(args, gid, tid);
}

kernel void hix2_kir_glp_add_bf16(
    constant Hix2GlpArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    hix2_kir_glp_add_impl<HIX2_GLP_DTYPE_BF16>(args, gid, tid);
}

kernel void hix2_kir_glp_project_f16(
    constant Hix2GlpArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_coeff[HIX2_GLP_MAX_RANK];
    hix2_kir_glp_project_impl<HIX2_GLP_DTYPE_F16>(args, gid, tid, lane, sg, s_red, s_coeff);
}

kernel void hix2_kir_glp_project_f32(
    constant Hix2GlpArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_coeff[HIX2_GLP_MAX_RANK];
    hix2_kir_glp_project_impl<HIX2_GLP_DTYPE_F32>(args, gid, tid, lane, sg, s_red, s_coeff);
}

kernel void hix2_kir_glp_project_bf16(
    constant Hix2GlpArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_coeff[HIX2_GLP_MAX_RANK];
    hix2_kir_glp_project_impl<HIX2_GLP_DTYPE_BF16>(args, gid, tid, lane, sg, s_red, s_coeff);
}
