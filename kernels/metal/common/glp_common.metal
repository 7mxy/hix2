#include <metal_stdlib>
#include "../../../abi/common/hix2_glp_abi.h"

using namespace metal;

/*
 * HIX2-KIR-Metal GLP v1-v5 & Activation-Space Programming (ASP) Kernels (SIMD32 Unified Memory VA)
 * Attribution: GLP specification & weightle.ss reference design by Matt Suiche (@msuiche)
 * — https://github.com/msuiche/weightless
 *
 * Invariants (§5.3):
 *   - TG size 256 (8 x 32-wide simdgroups), <= 296 B TG memory (s_red[8] + s_regs[64] + s_meta[2]).
 *   - FP32 accumulation end-to-end across F16 / F32 / BF16.
 *   - Uniform barrier participation after token prepare (all threads take the same branch).
 *   - Parity target vs CPU f64: <= 1e-5 FP32, <= 2 ULP FP16, <= 1 ULP BF16.
 */

static constexpr constant float HIX2_GLP_LOG2E = 1.44269504088896340736f;

static inline float hix2_glp_sigmoid_f32(float z) {
    return 1.0f / (1.0f + exp2(-z * HIX2_GLP_LOG2E));
}

static inline float hix2_glp_eval_gate_f32(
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
        g = max(0.0f, x - tau);
    } else if (fn == HIX2_ACT_GATE_SIGMOID) {
        const float scale = (margin == 0.0f) ? 1.0f : margin;
        g = hix2_glp_sigmoid_f32((x - tau) * scale);
    } else if (fn == HIX2_ACT_GATE_CLAMP) {
        g = clamp(x, tau, margin);
    } else if (fn == HIX2_ACT_GATE_BAND) {
        g = (x >= tau && x <= margin) ? 1.0f : 0.0f;
    }
    if ((flags & HIX2_ACT_FLAG_UNIT_CLAMP) != 0u) {
        g = clamp(g, 0.0f, 1.0f);
    }
    return g;
}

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

template <uint32_t DTYPE>
static inline float hix2_glp_stream_read_f32(
    uint64_t x_io_va,
    uint64_t row_base,
    uint32_t d,
    uint32_t D,
    uint32_t n_mean_rows,
    float inv_hc
) {
    float sum_c = 0.0f;
    for (uint32_t c = 0u; c < n_mean_rows; ++c) {
        sum_c += hix2_glp_load_elem_f32(x_io_va, (row_base + c) * D + d, DTYPE);
    }
    return sum_c * inv_hc;
}

template <uint32_t DTYPE>
static inline void hix2_glp_stream_add_f32(
    uint64_t x_io_va,
    uint64_t row_base,
    uint32_t d,
    uint32_t D,
    uint32_t n_mean_rows,
    float delta
) {
    for (uint32_t c = 0u; c < n_mean_rows; ++c) {
        const uint64_t idx = (row_base + c) * D + d;
        const float xv = hix2_glp_load_elem_f32(x_io_va, idx, DTYPE);
        hix2_glp_store_elem_f32(x_io_va, idx, xv + delta, DTYPE);
    }
}

template <uint32_t DTYPE>
static inline void hix2_glp_stream_scale_f32(
    uint64_t x_io_va,
    uint64_t row_base,
    uint32_t d,
    uint32_t D,
    uint32_t n_mean_rows,
    float scale
) {
    for (uint32_t c = 0u; c < n_mean_rows; ++c) {
        const uint64_t idx = (row_base + c) * D + d;
        const float xv = hix2_glp_load_elem_f32(x_io_va, idx, DTYPE);
        hix2_glp_store_elem_f32(x_io_va, idx, xv * scale, DTYPE);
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

template <uint32_t DTYPE>
static inline float hix2_glp_dot_vec_f32(
    uint64_t x_io_va,
    uint64_t row_base,
    device const float* vec_ptr,
    uint32_t D,
    uint32_t n_mean_rows,
    float inv_hc,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float* s_red
) {
    float acc = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        acc += hix2_glp_stream_read_f32<DTYPE>(x_io_va, row_base, d, D, n_mean_rows, inv_hc) * vec_ptr[d];
    }
    return hix2_glp_block_sum_256_f32(acc, s_red, tid, lane, sg);
}

template <uint32_t DTYPE>
static inline float hix2_glp_norm_sq_f32(
    uint64_t x_io_va,
    uint64_t row_base,
    uint32_t D,
    uint32_t n_mean_rows,
    float inv_hc,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float* s_red
) {
    float acc = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float xv = hix2_glp_stream_read_f32<DTYPE>(x_io_va, row_base, d, D, n_mean_rows, inv_hc);
        acc += xv * xv;
    }
    return hix2_glp_block_sum_256_f32(acc, s_red, tid, lane, sg);
}

static inline bool hix2_glp_token_prepare_common(
    uint32_t tok,
    uint32_t m_tokens,
    uint32_t hidden_size,
    uint32_t layer_idx,
    uint64_t x_io_va,
    uint64_t tok_alphas_va,
    uint64_t tok_layer_masks_va,
    float alpha_default,
    bool allow_zero_alpha,
    thread float& out_alpha
) {
    if (tok >= m_tokens ||
        hidden_size == 0u ||
        layer_idx >= HIX2_GLP_MAX_LAYERS ||
        x_io_va == 0ull) {
        return false;
    }

    if (tok_layer_masks_va != 0ull) {
        device const uint64_t* mask_ptr =
            reinterpret_cast<device const uint64_t*>(tok_layer_masks_va) +
            static_cast<uint64_t>(tok) * HIX2_GLP_LAYER_MASK_WORDS +
            static_cast<uint64_t>(layer_idx >> 6u);
        const uint64_t mask_word = *mask_ptr;
        if (((mask_word >> (layer_idx & 63u)) & 1ull) == 0ull) return false;
    }

    const float alpha_t = (tok_alphas_va != 0ull)
        ? reinterpret_cast<device const float*>(tok_alphas_va)[tok]
        : alpha_default;
    if (!allow_zero_alpha && alpha_t == 0.0f) return false;

    out_alpha = alpha_t;
    return true;
}

static inline bool hix2_glp_token_prepare(
    constant Hix2GlpArgs& args,
    uint32_t tok,
    thread float& out_alpha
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

static inline bool hix2_glp_v5_token_prepare(
    constant Hix2GlpV5Args& args,
    uint32_t tok,
    thread float& out_alpha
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

static inline bool hix2_act_prog_token_prepare(
    constant Hix2ActProgArgs& args,
    uint32_t tok,
    thread float& out_alpha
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
    const uint32_t n_mean_rows = (conv == HIX2_GLP_STREAM_MEAN) ? eff_hc : 1u;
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
        const uint64_t row_base = static_cast<uint64_t>(tok) * tok_rows +
            ((conv == HIX2_GLP_STREAM_PER_STREAM) ? pass : 0u);
        for (uint32_t j = 0u; j < k; ++j) {
            const float dot = hix2_glp_dot_vec_f32<DTYPE>(
                args.x_io_va,
                row_base,
                read_probes + static_cast<uint64_t>(j) * D,
                D,
                n_mean_rows,
                inv_hc,
                tid,
                lane,
                sg,
                s_red
            );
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
                hix2_glp_stream_add_f32<DTYPE>(args.x_io_va, row_base, d, D, n_mean_rows, -delta);
            }
        }
        if (pass + 1u < n_passes) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint32_t DTYPE>
static inline void hix2_kir_glp_basis_impl(
    constant Hix2GlpV5Args& args,
    uint3 gid,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float* s_red,
    threadgroup float* s_coeff
) {
    const uint32_t tok = gid.x;
    float alpha_t = 0.0f;
    if (!hix2_glp_v5_token_prepare(args, tok, alpha_t)) return;

    const uint32_t D = args.hidden_size;
    const uint32_t k = args.rank;
    const uint32_t conv = args.stream_conv;
    const uint32_t eff_hc = (args.hc_count > 0u) ? args.hc_count : 1u;
    const uint32_t n_passes = (conv == HIX2_GLP_STREAM_PER_STREAM) ? eff_hc : 1u;
    const uint32_t tok_rows = (conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const uint32_t n_mean_rows = (conv == HIX2_GLP_STREAM_MEAN) ? eff_hc : 1u;
    const float inv_hc = (conv == HIX2_GLP_STREAM_MEAN) ? (1.0f / static_cast<float>(eff_hc)) : 1.0f;
    device const float* dirs = reinterpret_cast<device const float*>(args.dirs_va);
    device const float* target_pos = reinterpret_cast<device const float*>(args.target_pos_va);
    device const float* target_neg = reinterpret_cast<device const float*>(args.target_neg_va);
    device const float* mix = (args.mix_va != 0ull)
        ? reinterpret_cast<device const float*>(args.mix_va)
        : nullptr;
    device const float* gate_w = (args.gate_w_va != 0ull)
        ? reinterpret_cast<device const float*>(args.gate_w_va)
        : nullptr;
    device const float* gate_b = (args.gate_b_va != 0ull)
        ? reinterpret_cast<device const float*>(args.gate_b_va)
        : nullptr;
    const bool use_linear_gate = (args.gate_mode == HIX2_GLP_GATE_LINEAR);

    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        const uint64_t row_base = static_cast<uint64_t>(tok) * tok_rows +
            ((conv == HIX2_GLP_STREAM_PER_STREAM) ? pass : 0u);

        for (uint32_t j = 0u; j < k; ++j) {
            float q_acc = 0.0f;
            float g_acc = 0.0f;
            const uint64_t j_base = static_cast<uint64_t>(j) * D;
            for (uint32_t d = tid; d < D; d += 256u) {
                const float xv = hix2_glp_stream_read_f32<DTYPE>(args.x_io_va, row_base, d, D, n_mean_rows, inv_hc);
                q_acc += xv * dirs[j_base + d];
                if (use_linear_gate && gate_w != nullptr) {
                    g_acc += xv * gate_w[j_base + d];
                }
            }
            const float q = hix2_glp_block_sum_256_f32(q_acc, s_red, tid, lane, sg);
            const float g_raw = use_linear_gate
                ? hix2_glp_block_sum_256_f32(g_acc, s_red, tid, lane, sg)
                : 0.0f;
            if (tid == 0u) {
                const float m = (mix != nullptr) ? mix[j] : 1.0f;
                const float pos = target_pos[j];
                const float neg = target_neg[j];
                const float t = ((1.0f + alpha_t) * 0.5f) * pos + ((1.0f - alpha_t) * 0.5f) * neg;
                float g = 1.0f;
                if (use_linear_gate && gate_b != nullptr) {
                    const float z = g_raw + gate_b[j];
                    if (args.gate_activation == HIX2_GLP_GATE_SIGMOID) {
                        g = hix2_glp_sigmoid_f32(z);
                    } else if (args.gate_activation == HIX2_GLP_GATE_RELU) {
                        g = max(z, 0.0f);
                    } else {
                        g = z;
                    }
                    g = clamp(g, 0.0f, 1.0f);
                }
                const float q_target = (1.0f - m) * q + m * t;
                s_coeff[j] = g * (q_target - q);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t d = tid; d < D; d += 256u) {
            float delta = 0.0f;
            for (uint32_t j = 0u; j < k; ++j) {
                const float c = s_coeff[j];
                if (c != 0.0f) delta += c * dirs[static_cast<uint64_t>(j) * D + d];
            }
            if (delta != 0.0f) {
                hix2_glp_stream_add_f32<DTYPE>(args.x_io_va, row_base, d, D, n_mean_rows, delta);
            }
        }
        if (pass + 1u < n_passes) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint32_t DTYPE>
static inline void hix2_kir_act_prog_impl(
    constant Hix2ActProgArgs& args,
    uint3 gid,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float* s_red,
    threadgroup float* s_regs,
    threadgroup float* s_meta
) {
    const uint32_t tok = gid.x;
    float alpha_t = 0.0f;
    if (!hix2_act_prog_token_prepare(args, tok, alpha_t)) return;

    const uint32_t D = args.hidden_size;
    const uint32_t n_insts = args.n_insts;
    const uint32_t n_vecs = args.n_vecs;
    const uint32_t conv = args.stream_conv;
    const uint32_t eff_hc = (args.hc_count > 0u) ? args.hc_count : 1u;
    const uint32_t n_passes = (conv == HIX2_GLP_STREAM_PER_STREAM) ? eff_hc : 1u;
    const uint32_t tok_rows = (conv == HIX2_GLP_STREAM_CONCAT) ? 1u : eff_hc;
    const uint32_t n_mean_rows = (conv == HIX2_GLP_STREAM_MEAN) ? eff_hc : 1u;
    const float inv_hc = (conv == HIX2_GLP_STREAM_MEAN) ? (1.0f / static_cast<float>(eff_hc)) : 1.0f;

    device const Hix2ActProgInst* insts = reinterpret_cast<device const Hix2ActProgInst*>(args.insts_va);
    device const float* vecs = (args.vecs_va != 0ull)
        ? reinterpret_cast<device const float*>(args.vecs_va)
        : nullptr;
    device float* probe_out = (args.probe_out_va != 0ull)
        ? reinterpret_cast<device float*>(args.probe_out_va)
        : nullptr;

    bool need_init_norm = false;
    for (uint32_t i = 0u; i < n_insts; ++i) {
        if (insts[i].opcode == HIX2_ACT_OP_NORM_PRESERVE) {
            need_init_norm = true;
            break;
        }
    }

    for (uint32_t pass = 0u; pass < n_passes; ++pass) {
        if (tid < HIX2_ACT_PROG_MAX_REGS) s_regs[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint64_t row_base = static_cast<uint64_t>(tok) * tok_rows +
            ((conv == HIX2_GLP_STREAM_PER_STREAM) ? pass : 0u);

        if (need_init_norm) {
            const float init_sq = hix2_glp_norm_sq_f32<DTYPE>(
                args.x_io_va, row_base, D, n_mean_rows, inv_hc, tid, lane, sg, s_red
            );
            if (tid == 0u) s_meta[1] = init_sq;
        }

        for (uint32_t pc = 0u; pc < n_insts; ++pc) {
            const uint32_t opcode = insts[pc].opcode;
            const uint32_t dst_reg = insts[pc].dst_reg;
            const uint32_t src_a = insts[pc].src_reg_a;
            const uint32_t src_b = insts[pc].src_reg_b;
            const uint32_t vec_idx = insts[pc].vec_idx;
            const uint32_t aux_idx = insts[pc].aux_idx;
            const uint32_t flags = insts[pc].flags;
            const float param0 = insts[pc].param0;
            const float param1 = insts[pc].param1;

            if (opcode == HIX2_ACT_OP_NOP) continue;

            if (opcode == HIX2_ACT_OP_READ_PROBE) {
                if (dst_reg >= HIX2_ACT_PROG_MAX_REGS || vec_idx >= n_vecs || vecs == nullptr) continue;
                const float dot = hix2_glp_dot_vec_f32<DTYPE>(
                    args.x_io_va, row_base, vecs + static_cast<uint64_t>(vec_idx) * D,
                    D, n_mean_rows, inv_hc, tid, lane, sg, s_red
                );
                if (tid == 0u) {
                    const float val = dot + param0;
                    s_regs[dst_reg] = val;
                    if ((flags & HIX2_ACT_FLAG_EXPORT_PROBE) != 0u && probe_out != nullptr) {
                        const uint64_t out_idx = (static_cast<uint64_t>(tok) * n_passes + pass) * n_insts + pc;
                        probe_out[out_idx] = val;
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
                    else if (opcode == HIX2_ACT_OP_MIN_REG) s_regs[dst_reg] = min(a, b);
                    else s_regs[dst_reg] = max(a, b);
                }
            } else if (opcode == HIX2_ACT_OP_ADD) {
                if (src_a >= HIX2_ACT_PROG_MAX_REGS || vec_idx >= n_vecs || vecs == nullptr) continue;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const float am = ((flags & HIX2_ACT_FLAG_IGNORE_ALPHA) != 0u) ? 1.0f : alpha_t;
                    s_meta[0] = (am * s_regs[src_a]) * param0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float coeff = s_meta[0];
                if (coeff != 0.0f) {
                    device const float* v_ptr = vecs + static_cast<uint64_t>(vec_idx) * D;
                    for (uint32_t d = tid; d < D; d += 256u) {
                        hix2_glp_stream_add_f32<DTYPE>(args.x_io_va, row_base, d, D, n_mean_rows, coeff * v_ptr[d]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (opcode == HIX2_ACT_OP_PROJECT || opcode == HIX2_ACT_OP_SET_BASIS) {
                if (src_a >= HIX2_ACT_PROG_MAX_REGS ||
                    vec_idx >= n_vecs ||
                    aux_idx >= n_vecs ||
                    vecs == nullptr) continue;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float dot = hix2_glp_dot_vec_f32<DTYPE>(
                    args.x_io_va, row_base, vecs + static_cast<uint64_t>(aux_idx) * D,
                    D, n_mean_rows, inv_hc, tid, lane, sg, s_red
                );
                if (tid == 0u) {
                    const float am = ((flags & HIX2_ACT_FLAG_IGNORE_ALPHA) != 0u) ? 1.0f : alpha_t;
                    const float term = (opcode == HIX2_ACT_OP_PROJECT) ? -(dot + param1) : (param1 - dot);
                    s_meta[0] = ((am * s_regs[src_a]) * term) * param0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float coeff = s_meta[0];
                if (coeff != 0.0f) {
                    device const float* v_ptr = vecs + static_cast<uint64_t>(vec_idx) * D;
                    for (uint32_t d = tid; d < D; d += 256u) {
                        hix2_glp_stream_add_f32<DTYPE>(args.x_io_va, row_base, d, D, n_mean_rows, coeff * v_ptr[d]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else if (opcode == HIX2_ACT_OP_NORM_PRESERVE || opcode == HIX2_ACT_OP_CLAMP_NORM) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float cur_sq = hix2_glp_norm_sq_f32<DTYPE>(
                    args.x_io_va, row_base, D, n_mean_rows, inv_hc, tid, lane, sg, s_red
                );
                if (tid == 0u) {
                    float scale = 1.0f;
                    if (opcode == HIX2_ACT_OP_NORM_PRESERVE) {
                        const float init_sq = s_meta[1];
                        if (init_sq == 0.0f) {
                            scale = (cur_sq > 0.0f) ? 0.0f : 1.0f;
                        } else if (cur_sq > 0.0f) {
                            scale = sqrt(init_sq / cur_sq);
                        }
                    } else if (param0 >= 0.0f) {
                        if (param0 == 0.0f) {
                            scale = (cur_sq > 0.0f) ? 0.0f : 1.0f;
                        } else {
                            const float max_sq = param0 * param0;
                            if (cur_sq > max_sq) scale = param0 / sqrt(cur_sq);
                        }
                    }
                    s_meta[0] = scale;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float scale = s_meta[0];
                if (scale != 1.0f) {
                    for (uint32_t d = tid; d < D; d += 256u) {
                        hix2_glp_stream_scale_f32<DTYPE>(args.x_io_va, row_base, d, D, n_mean_rows, scale);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (pass + 1u < n_passes) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void hix2_kir_glp_basis_f16(
    constant Hix2GlpV5Args& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_coeff[HIX2_GLP_MAX_RANK];
    hix2_kir_glp_basis_impl<HIX2_GLP_DTYPE_F16>(args, gid, tid, lane, sg, s_red, s_coeff);
}

kernel void hix2_kir_glp_basis_f32(
    constant Hix2GlpV5Args& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_coeff[HIX2_GLP_MAX_RANK];
    hix2_kir_glp_basis_impl<HIX2_GLP_DTYPE_F32>(args, gid, tid, lane, sg, s_red, s_coeff);
}

kernel void hix2_kir_glp_basis_bf16(
    constant Hix2GlpV5Args& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_coeff[HIX2_GLP_MAX_RANK];
    hix2_kir_glp_basis_impl<HIX2_GLP_DTYPE_BF16>(args, gid, tid, lane, sg, s_red, s_coeff);
}

kernel void hix2_kir_act_prog_f16(
    constant Hix2ActProgArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_regs[HIX2_ACT_PROG_MAX_REGS];
    threadgroup float s_meta[2];
    hix2_kir_act_prog_impl<HIX2_GLP_DTYPE_F16>(args, gid, tid, lane, sg, s_red, s_regs, s_meta);
}

kernel void hix2_kir_act_prog_f32(
    constant Hix2ActProgArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_regs[HIX2_ACT_PROG_MAX_REGS];
    threadgroup float s_meta[2];
    hix2_kir_act_prog_impl<HIX2_GLP_DTYPE_F32>(args, gid, tid, lane, sg, s_red, s_regs, s_meta);
}

kernel void hix2_kir_act_prog_bf16(
    constant Hix2ActProgArgs& args [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_red[8];
    threadgroup float s_regs[HIX2_ACT_PROG_MAX_REGS];
    threadgroup float s_meta[2];
    hix2_kir_act_prog_impl<HIX2_GLP_DTYPE_BF16>(args, gid, tid, lane, sg, s_red, s_regs, s_meta);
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
