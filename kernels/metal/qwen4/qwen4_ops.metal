// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-METAL: Apple Silicon Metal 4 / SIMD32 kernels for Qwen4-35B-A3B.
// Exact ABI & formula parity with kernels/hip/qwen4/*.hip and abi/qwen4/hix2_qwen4_abi.h:
// - Embedding lookup (`embed_int8_f16`) & SwiGLU (`mtp_swiglu_f16`)
// - Hyper-Connection mixers (`hc_expand`, `hc_norm`, `hc_silu_div`, `hc_gate_mix`, `hc_combine`, `hc_combine_norm`)
// - Per-Layer Embeddings (`ple_gate`, `ple_conv_add`, `ple_conv_update_state`, `ple_kv_proj`)
// - Gated DeltaNet (`gdn_conv_silu`, `gdn_conv_state_commit`, `gdn_step`, `gdn_recurrence`, `gdn_norm_gate`)
// - Qwen Sparse Attention (`qsa_prep`, `qsa_idx_prep`, `qsa_idx_ring_commit`, `qsa_idx_topk`, `qsa_attn`, `qsa_attn_split`, `qsa_attn_reduce`)
// - MoE routing & combine (`router_topk8`, `router_logits`, `router_select`, `moe_combine`)

#include "hix2_metal_common.h"
#include "hix2_metal_epilogue.h"
#include "hix2_metal_moe_sort.h"
#include "hix2_metal_reduce.h"
#include "qwen4_qsa_idx_abi_metal.h"

#ifndef HIX2_KV_MODE_FP16
#define HIX2_KV_MODE_FP16 0u
#endif
#ifndef HIX2_QWEN4_OUTPUT_GATE_SILU
#define HIX2_QWEN4_OUTPUT_GATE_SILU 1u
#endif
#ifndef HIX2_QWEN4_ROUTER_NORM_BIT
#define HIX2_QWEN4_ROUTER_NORM_BIT (1u << 0)
#endif
#ifndef HIX2_QWEN4_ROUTER_ALPHA_K_SHIFT
#define HIX2_QWEN4_ROUTER_ALPHA_K_SHIFT 8u
#endif
#ifndef HIX2_QWEN4_ROUTER_ALPHA_K_MASK
#define HIX2_QWEN4_ROUTER_ALPHA_K_MASK 0x00FFFF00u
#endif
#ifndef HIX2_QSA_IDX_TOPK_BIDIR_BIT
#define HIX2_QSA_IDX_TOPK_BIDIR_BIT (1u << 31)
#endif
#ifndef HIX2_QSA_ATTN_SPARSE_BIT
#define HIX2_QSA_ATTN_SPARSE_BIT (1u << 0)
#endif
#ifndef HIX2_QSA_ATTN_BIDIR_BIT
#define HIX2_QSA_ATTN_BIDIR_BIT (1u << 1)
#endif

// Exact ABI mirrors of abi/qwen4/hix2_qwen4_abi.h (guarded against unguarded <stdint.h> in Metal).
struct Hix2Qwen4EmbedInt8Args {
    uint64_t tok_ids_va;
    uint64_t row_i8_va;
    uint64_t row_scale_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t pad;
};

struct Hix2Qwen4MtpSwigluArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_va;
    uint32_t n_elems;
    uint32_t pad;
};

struct Hix2Qwen4HcExpandArgs {
    uint64_t x_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t pad;
};

struct Hix2Qwen4HcNormArgs {
    uint64_t x_va;
    uint64_t weight_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float eps;
};

struct Hix2Qwen4HcSiluDivArgs {
    uint64_t x_io_va;
    uint32_t m_tokens;
    uint32_t dim;
    float inv_scale;
    uint32_t pad;
};

struct Hix2Qwen4HcGateMixArgs {
    uint64_t s_hat_va;
    uint64_t g_logits_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

struct Hix2Qwen4HcCombineArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

struct Hix2Qwen4HcCombineNormArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t s_hat_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4PleGateArgs {
    uint64_t h_in_va;
    uint64_t key_va;
    uint64_t value_va;
    uint64_t norm_key_w_va;
    uint64_t norm_query_w_va;
    uint64_t norm_conv_w_va;
    uint64_t gated_out_va;
    uint64_t conv_in_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float eps;
};

struct Hix2Qwen4PleConvAddArgs {
    uint64_t h_io_va;
    uint64_t gated_va;
    uint64_t conv_in_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t total_dim;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t update_state;
    uint32_t pad;
};

struct Hix2Qwen4PleKvProjArgs {
    uint64_t x_va;
    uint64_t key_w_va;
    uint64_t val_w_va;
    uint64_t key_out_va;
    uint64_t val_out_va;
    uint32_t m_tokens;
    uint32_t key_rows;
    uint32_t val_rows;
    uint32_t k_cols;
};

struct Hix2Qwen4GdnConvSiluArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t update_state;
};

struct Hix2Qwen4GdnConvStateCommitArgs {
    uint64_t src_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t dilation;
};

struct Hix2Qwen4GdnStepArgs {
    uint64_t qkv_va;
    uint64_t z_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t norm_w_va;
    uint64_t state_io_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    uint32_t output_gate_type;
    float eps;
    float q_scale;
};

struct Hix2Qwen4GdnRecurrenceArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t state_io_va;
    uint64_t y_raw_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    float eps;
    float q_scale;
    uint32_t pad;
};

struct Hix2Qwen4GdnNormGateArgs {
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t output_gate_type;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4QsaPrepArgs {
    uint64_t q_gate_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t gate_out_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t block_size;
    float rope_theta;
    float eps;
    uint32_t kv_mode;
    uint64_t mrope_pos_va;
    uint32_t mrope_len;
    int32_t rope_delta;
    uint64_t kv_host_pool_va;
    uint64_t kv_res_va;
    uint32_t kv_stream_blocks;
    uint32_t kv_stream_slots;
};

struct Hix2Qwen4QsaAttnArgs {
    uint64_t q_va;
    uint64_t gate_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    float attn_scale;
    uint32_t kv_mode;
    uint64_t kv_res_va;
};

struct Hix2Qwen4QsaAttnSplitArgs {
    uint64_t q_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    uint32_t num_splits;
    float attn_scale;
    uint32_t kv_mode;
    uint32_t pad;
    uint64_t kv_res_va;
};

struct Hix2Qwen4QsaAttnReduceArgs {
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_q_heads;
    uint32_t head_dim;
    uint32_t num_splits;
};

struct Hix2Qwen4RouterTopk8Args {
    uint64_t x_va;
    uint64_t gate_w_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    uint32_t pad;
};

struct Hix2Qwen4RouterLogitsArgs {
    uint64_t x_va;
    uint64_t gate_w_va;
    uint64_t out_logits_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t pad;
};

struct Hix2Qwen4RouterSelectArgs {
    uint64_t logits_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    uint32_t pad;
    uint32_t pad2;
};

struct Hix2Qwen4MoeCombineArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

static inline float q4_silu(float v) {
    return hix2_metal::kir_metal_silu_exact_f32(v);
}

static inline void q4_neox_rope_128(
    uint tid,
    uint pos,
    uint rotary_dim,
    float rope_theta,
    thread float& r0,
    thread float& r1) {
    const uint half_r = rotary_dim >> 1;
    if (tid >= half_r) return;
    const float inv_freq = pow(rope_theta, -float(tid * 2u) / float(rotary_dim));
    const float ang = float(pos) * inv_freq;
    const float c = cos(ang);
    const float s = sin(ang);
    const float o0 = r0 * c - r1 * s;
    const float o1 = r1 * c + r0 * s;
    r0 = o0;
    r1 = o1;
}

static inline uint32_t q4_mrope_pos(
    uint32_t tid,
    uint32_t abs_pos,
    uint64_t mrope_pos_va,
    uint32_t mrope_len,
    int32_t rope_delta) {
    if (mrope_pos_va != 0ull && abs_pos < mrope_len) {
        const uint32_t mod3 = tid % 3u;
        const uint32_t axis = (mod3 == 1u && tid < 33u) ? 1u : ((mod3 == 2u && tid < 30u) ? 2u : 0u);
        return reinterpret_cast<const device uint32_t*>(mrope_pos_va)[uint64_t(abs_pos) * 3ull + axis];
    }
    return uint32_t(int32_t(abs_pos) + rope_delta);
}

static inline void q4_apply_mrope_128(
    uint32_t tid,
    uint32_t abs_pos,
    uint64_t mrope_pos_va,
    uint32_t mrope_len,
    int32_t rope_delta,
    uint32_t rotary_dim,
    float rope_theta,
    thread float& r0,
    thread float& r1) {
    const uint32_t half_r = rotary_dim >> 1;
    if (tid < half_r) {
        const uint32_t rope_pos = q4_mrope_pos(tid, abs_pos, mrope_pos_va, mrope_len, rope_delta);
        q4_neox_rope_128(tid, rope_pos, rotary_dim, rope_theta, r0, r1);
    }
}

static inline uint32_t q4_nonneg_f32_to_u32(float v) {
    return (v <= 0.0f) ? 0u : as_type<uint32_t>(v);
}

// -----------------------------------------------------------------------------
// 1. Embedding & SwiGLU
// -----------------------------------------------------------------------------

kernel void hix2_qwen4_embed_int8_f16(
    constant Hix2Qwen4EmbedInt8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint i = bg.y * 256u + tid;
    if (t >= args.m_tokens || i >= args.hidden_size) return;
    const uint32_t tok = reinterpret_cast<const device uint32_t*>(args.tok_ids_va)[t];
    if (tok >= args.vocab_size) return;
    const int8_t q = reinterpret_cast<const device int8_t*>(args.row_i8_va)[uint64_t(tok) * args.hidden_size + i];
    const float sc = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.row_scale_va)[tok]);
    reinterpret_cast<device uint16_t*>(args.out_f16_va)[uint64_t(t) * args.hidden_size + i] =
        hix2_f2h_bits(float(q) * sc);
}

kernel void hix2_qwen4_mtp_swiglu_f16(
    constant Hix2Qwen4MtpSwigluArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint idx = bg.x * 256u + tid;
    const device uint16_t* g_ptr = reinterpret_cast<const device uint16_t*>(args.gate_va);
    const device uint16_t* u_ptr = reinterpret_cast<const device uint16_t*>(args.up_va);
    device uint16_t* out_ptr = reinterpret_cast<device uint16_t*>(args.out_va);
    const bool vec_ok = ((args.n_elems & 3u) == 0u) && (((args.gate_va | args.up_va | args.out_va) & 7ull) == 0ull);
    if (vec_ok) {
        const uint n_v2 = args.n_elems >> 2;
        if (idx >= n_v2) return;
        const uint2 gv = reinterpret_cast<const device uint2*>(g_ptr)[idx];
        const uint2 uv = reinterpret_cast<const device uint2*>(u_ptr)[idx];
        float g0, g1, g2, g3, u0, u1, u2, u3;
        hix2_unpack_h2_word(gv.x, g0, g1);
        hix2_unpack_h2_word(gv.y, g2, g3);
        hix2_unpack_h2_word(uv.x, u0, u1);
        hix2_unpack_h2_word(uv.y, u2, u3);
        reinterpret_cast<device uint2*>(out_ptr)[idx] = uint2(
            hix2_pack_h2_bits(q4_silu(g0) * u0, q4_silu(g1) * u1),
            hix2_pack_h2_bits(q4_silu(g2) * u2, q4_silu(g3) * u3));
    } else if (idx < args.n_elems) {
        const float g = hix2_h_bits2f(g_ptr[idx]);
        const float u = hix2_h_bits2f(u_ptr[idx]);
        out_ptr[idx] = hix2_f2h_bits(q4_silu(g) * u);
    }
}

// -----------------------------------------------------------------------------
// 2. Hyper-Connection (HC) Mixers
// -----------------------------------------------------------------------------

kernel void hix2_qwen4_hc_expand_f16(
    constant Hix2Qwen4HcExpandArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint c = bg.y;
    if (t >= args.m_tokens || c >= args.hc_count) return;
    const uint H = args.hidden_size;
    const device uint16_t* src = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(t) * H;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(args.out_va) + (uint64_t(t) * args.hc_count + c) * H;
    for (uint i = tid; i < H; i += 256u) dst[i] = src[i];
}

kernel void hix2_qwen4_hc_norm_f16(
    constant Hix2Qwen4HcNormArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    const uint c = bg.y;
    if (t >= args.m_tokens || c >= args.hc_count) return;
    const uint H = args.hidden_size;
    const uint64_t stream_off = (uint64_t(t) * args.hc_count + c) * H;
    const uint64_t w_off = uint64_t(c) * H;
    const device uint16_t* x = reinterpret_cast<const device uint16_t*>(args.x_va) + stream_off;
    const device uint16_t* w = reinterpret_cast<const device uint16_t*>(args.weight_va) + w_off;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_va) + stream_off;
    float sq = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float v = hix2_h_bits2f(x[i]);
        sq += v * v;
    }
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, s_red) / float(H) + args.eps);
    for (uint i = tid; i < H; i += 256u) {
        out[i] = hix2_f2h_bits((hix2_h_bits2f(x[i]) * inv_rms) * (1.0f + hix2_h_bits2f(w[i])));
    }
}

kernel void hix2_qwen4_hc_silu_div_f16(
    constant Hix2Qwen4HcSiluDivArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    if (t >= args.m_tokens) return;
    const uint D = args.dim;
    device uint16_t* x_io = reinterpret_cast<device uint16_t*>(args.x_io_va) + uint64_t(t) * D;
    for (uint i = tid; i < D; i += 256u) {
        x_io[i] = hix2_f2h_bits(q4_silu(hix2_h_bits2f(x_io[i]) * args.inv_scale));
    }
}

kernel void hix2_qwen4_hc_gate_mix_f16(
    constant Hix2Qwen4HcGateMixArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint i = bg.y * 256u + tid;
    if (t >= args.m_tokens || i >= args.hidden_size) return;
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    const device uint16_t* sh = reinterpret_cast<const device uint16_t*>(args.s_hat_va) + uint64_t(t) * HC * H + i;
    const device uint16_t* gl = reinterpret_cast<const device uint16_t*>(args.g_logits_va) + uint64_t(t) * HC * H + i;
    float acc = 0.0f;
    for (uint c = 0u; c < HC; ++c) {
        const uint64_t off = uint64_t(c) * H;
        const float sig = 1.0f / (1.0f + exp(-hix2_h_bits2f(gl[off])));
        acc += sig * hix2_h_bits2f(sh[off]);
    }
    reinterpret_cast<device uint16_t*>(args.out_va)[uint64_t(t) * H + i] = hix2_f2h_bits(acc * args.inv_hc);
}

kernel void hix2_qwen4_hc_combine_f16(
    constant Hix2Qwen4HcCombineArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint t = bg.x;
    const uint c = bg.y;
    if (t >= args.m_tokens || c >= args.hc_count) return;
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    const float inj_v = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.inj_logits_va)[uint64_t(t) * HC + c]) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + exp(-inj_v));
    device uint16_t* s_io = reinterpret_cast<device uint16_t*>(args.s_io_va) + (uint64_t(t) * HC + c) * H;
    const device uint16_t* sub = reinterpret_cast<const device uint16_t*>(args.sublayer_out_va) + uint64_t(t) * H;
    for (uint i = tid; i < H; i += 256u) {
        s_io[i] = hix2_f2h_bits(hix2_h_bits2f(s_io[i]) + alpha * hix2_h_bits2f(sub[i]));
    }
}

kernel void hix2_qwen4_hc_combine_norm_f16(
    constant Hix2Qwen4HcCombineNormArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    const uint c = bg.y;
    if (t >= args.m_tokens || c >= args.hc_count) return;
    const uint H = args.hidden_size;
    const uint HC = args.hc_count;
    const float inj_v = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.inj_logits_va)[uint64_t(t) * HC + c]) * args.inv_hc;
    const float alpha = 2.0f / (1.0f + exp(-inj_v));
    device uint16_t* s_io = reinterpret_cast<device uint16_t*>(args.s_io_va) + (uint64_t(t) * HC + c) * H;
    const device uint16_t* sub = reinterpret_cast<const device uint16_t*>(args.sublayer_out_va) + uint64_t(t) * H;
    const device uint16_t* nw = reinterpret_cast<const device uint16_t*>(args.norm_w_va) + uint64_t(c) * H;
    device uint16_t* s_hat = reinterpret_cast<device uint16_t*>(args.s_hat_out_va) + (uint64_t(t) * HC + c) * H;
    float sq = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float nv = hix2_round_f16_f(hix2_h_bits2f(s_io[i]) + alpha * hix2_h_bits2f(sub[i]));
        s_io[i] = hix2_f2h_bits(nv);
        sq += nv * nv;
    }
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq, tid, s_red) / float(H) + args.eps);
    for (uint i = tid; i < H; i += 256u) {
        s_hat[i] = hix2_f2h_bits((hix2_h_bits2f(s_io[i]) * inv_rms) * (1.0f + hix2_h_bits2f(nw[i])));
    }
}

// -----------------------------------------------------------------------------
// 3. Per-Layer Embeddings (PLE)
// -----------------------------------------------------------------------------

kernel void hix2_qwen4_ple_gate_f16(
    constant Hix2Qwen4PleGateArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    const uint s = bg.y;
    if (t >= args.m_tokens || s >= args.hc_count) return;
    const uint H = args.hidden_size;
    const uint64_t stream_off = (uint64_t(t) * args.hc_count + s) * H;
    const uint64_t w_off = uint64_t(s) * H;
    const device uint16_t* h_in = reinterpret_cast<const device uint16_t*>(args.h_in_va) + stream_off;
    const device uint16_t* key = reinterpret_cast<const device uint16_t*>(args.key_va) + stream_off;
    const device uint16_t* val = reinterpret_cast<const device uint16_t*>(args.value_va) + uint64_t(t) * H;
    const device uint16_t* wk = reinterpret_cast<const device uint16_t*>(args.norm_key_w_va) + w_off;
    const device uint16_t* wq = reinterpret_cast<const device uint16_t*>(args.norm_query_w_va) + w_off;
    const device uint16_t* wc = reinterpret_cast<const device uint16_t*>(args.norm_conv_w_va) + w_off;
    device uint16_t* gated_out = reinterpret_cast<device uint16_t*>(args.gated_out_va) + stream_off;
    device uint16_t* conv_in_out = reinterpret_cast<device uint16_t*>(args.conv_in_out_va) + stream_off;

    float sq_k = 0.0f, sq_q = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float kv = hix2_h_bits2f(key[i]);
        const float qv = hix2_h_bits2f(h_in[i]);
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    const float inv_H = 1.0f / float(H);
    const float inv_k = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_k, tid, s_red) * inv_H + args.eps);
    const float inv_q = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_q, tid, s_red) * inv_H + args.eps);

    float dot_kq = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float kn = hix2_round_f16_f((hix2_h_bits2f(key[i]) * inv_k) * (1.0f + hix2_h_bits2f(wk[i])));
        const float qn = hix2_round_f16_f((hix2_h_bits2f(h_in[i]) * inv_q) * (1.0f + hix2_h_bits2f(wq[i])));
        dot_kq += kn * qn;
    }
    const float d = hix2_metal::kir_metal_block_sum_f32<256>(dot_kq, tid, s_red) * rsqrt(float(H));
    const float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + exp(-(sgn * sqrt(max(fabs(d), 1.0e-6f)))));

    float sq_c = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        const float gv = hix2_round_f16_f(g * hix2_h_bits2f(val[i]));
        gated_out[i] = hix2_f2h_bits(gv);
        sq_c += gv * gv;
    }
    const float inv_c = rsqrt(hix2_metal::kir_metal_block_sum_f32<256>(sq_c, tid, s_red) * inv_H + args.eps);
    for (uint i = tid; i < H; i += 256u) {
        conv_in_out[i] = hix2_f2h_bits((hix2_h_bits2f(gated_out[i]) * inv_c) * (1.0f + hix2_h_bits2f(wc[i])));
    }
}

kernel void hix2_qwen4_ple_conv_add_f16(
    constant Hix2Qwen4PleConvAddArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c = bg.x * 256u + tid;
    if (c >= args.total_dim) return;
    const uint M = args.m_tokens;
    const uint D = args.total_dim;
    const uint K = args.kernel_size;
    const uint dil = args.dilation;
    const uint state_len = (K - 1u) * dil;
    device uint16_t* h_io = reinterpret_cast<device uint16_t*>(args.h_io_va);
    const device uint16_t* gated = reinterpret_cast<const device uint16_t*>(args.gated_va);
    const device uint16_t* conv_in = reinterpret_cast<const device uint16_t*>(args.conv_in_va);
    const device uint16_t* conv_w = reinterpret_cast<const device uint16_t*>(args.conv_w_va) + uint64_t(c) * K;
    device uint16_t* conv_st = reinterpret_cast<device uint16_t*>(args.conv_state_io_va) + uint64_t(c) * state_len;
    for (uint t = 0u; t < M; ++t) {
        float y = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const int32_t src_t = int32_t(t) - int32_t((K - 1u - k) * dil);
            float xv = 0.0f;
            if (src_t < 0) {
                const int32_t st_idx = int32_t(state_len) + src_t;
                if (st_idx >= 0) xv = hix2_h_bits2f(conv_st[st_idx]);
            } else {
                xv = hix2_h_bits2f(conv_in[uint64_t(src_t) * D + c]);
            }
            y += hix2_h_bits2f(conv_w[k]) * xv;
        }
        const float yr = hix2_round_f16_f(y);
        const uint64_t idx = uint64_t(t) * D + c;
        h_io[idx] = hix2_f2h_bits(hix2_h_bits2f(h_io[idx]) + hix2_h_bits2f(gated[idx]) + q4_silu(yr));
    }
    if (args.update_state != 0u && state_len > 0u) {
        for (uint j = 0u; j < state_len; ++j) {
            const int32_t src_t = int32_t(M) - int32_t(state_len) + int32_t(j);
            uint16_t next_b = 0u;
            if (src_t < 0) {
                const int32_t old_idx = int32_t(state_len) + src_t;
                if (old_idx >= 0) next_b = conv_st[old_idx];
            } else {
                next_b = conv_in[uint64_t(src_t) * D + c];
            }
            conv_st[j] = next_b;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Gated DeltaNet (GDN)
// -----------------------------------------------------------------------------

kernel void hix2_qwen4_gdn_conv_silu_f16(
    constant Hix2Qwen4GdnConvSiluArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c = bg.x * 256u + tid;
    if (c >= args.channels || args.kernel_size != 4u) return;
    const uint C = args.channels;
    device uint16_t* qkv = reinterpret_cast<device uint16_t*>(args.qkv_io_va);
    const device uint16_t* cw = reinterpret_cast<const device uint16_t*>(args.conv_w_va) + uint64_t(c) * 4u;
    device uint16_t* st = reinterpret_cast<device uint16_t*>(args.conv_state_io_va) + uint64_t(c) * 3u;
    const float w0 = hix2_h_bits2f(cw[0]);
    const float w1 = hix2_h_bits2f(cw[1]);
    const float w2 = hix2_h_bits2f(cw[2]);
    const float w3 = hix2_h_bits2f(cw[3]);
    uint16_t h0 = st[0], h1 = st[1], h2 = st[2];
    for (uint t = 0u; t < args.m_tokens; ++t) {
        const uint64_t idx = uint64_t(t) * C + c;
        const uint16_t xb = qkv[idx];
        const float y = w0 * hix2_h_bits2f(h0) + w1 * hix2_h_bits2f(h1) + w2 * hix2_h_bits2f(h2) + w3 * hix2_h_bits2f(xb);
        h0 = h1;
        h1 = h2;
        h2 = xb;
        qkv[idx] = hix2_f2h_bits(q4_silu(y));
    }
    if (args.update_state != 0u) {
        st[0] = h0;
        st[1] = h1;
        st[2] = h2;
    }
}

kernel void hix2_qwen4_gdn_step_f32(
    constant Hix2Qwen4GdnStepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_y[128];
    threadgroup float s_red[8];
    threadgroup float s_yred[4];

    const uint hv = bg.x;
    if (hv >= args.num_v_heads || args.head_dim != 128u) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint hk = hv / (args.num_v_heads / args.num_k_heads);
    const uint k_off = args.num_k_heads * 128u;
    const uint v_off = 2u * k_off;
    const uint qkv_stride = v_off + args.num_v_heads * 128u;
    const uint z_stride = args.num_v_heads * 128u;

    const device uint16_t* qkv_base = reinterpret_cast<const device uint16_t*>(args.qkv_va);
    const device uint16_t* z_base = reinterpret_cast<const device uint16_t*>(args.z_va);
    const device uint16_t* a_base = reinterpret_cast<const device uint16_t*>(args.a_va);
    const device uint16_t* b_base = reinterpret_cast<const device uint16_t*>(args.b_va);
    const device float* a_log_p = reinterpret_cast<const device float*>(args.a_log_va);
    const device uint16_t* dt_bias_p = reinterpret_cast<const device uint16_t*>(args.dt_bias_va);
    const device uint16_t* norm_w_p = reinterpret_cast<const device uint16_t*>(args.norm_w_va);
    device float* state_base = reinterpret_cast<device float*>(args.state_io_va) + uint64_t(hv) * 128u * 128u;
    device uint16_t* out_base = reinterpret_cast<device uint16_t*>(args.out_va);

    const float neg_exp_a_log = -exp(a_log_p[hv]);
    const float dt_b = hix2_h_bits2f(dt_bias_p[hv]);
    const float nw = hix2_h_bits2f(norm_w_p[tid]);

    for (uint t = 0u; t < args.m_tokens; ++t) {
        const device uint16_t* qkv_row = qkv_base + uint64_t(t) * qkv_stride;
        const float qf = hix2_h_bits2f(qkv_row[hk * 128u + tid]);
        const float kf = hix2_h_bits2f(qkv_row[k_off + hk * 128u + tid]);
        const float qw = simd_sum(qf * qf);
        const float kw = simd_sum(kf * kf);
        if (lane == 0u) {
            s_red[wave] = qw;
            s_red[4u + wave] = kw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_q = rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + args.eps) * args.q_scale;
        const float inv_k = rsqrt((s_red[4] + s_red[5] + s_red[6] + s_red[7]) + args.eps);
        s_q[tid] = qf * inv_q;
        s_k[tid] = kf * inv_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float av = hix2_h_bits2f(a_base[uint64_t(t) * args.num_v_heads + hv]);
        const float bv = hix2_h_bits2f(b_base[uint64_t(t) * args.num_v_heads + hv]);
        const float x_dt = av + dt_b;
        const float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
        const float decay = exp(neg_exp_a_log * sp);
        const float beta = 1.0f / (1.0f + exp(-bv));

        const float4 k4 = *reinterpret_cast<const threadgroup float4*>(&s_k[lane * 4u]);
        const float4 q4 = *reinterpret_cast<const threadgroup float4*>(&s_q[lane * 4u]);
        const device uint16_t* v_row = qkv_row + v_off + hv * 128u;
        for (uint j = wave; j < 128u; j += 4u) {
            device float4* s_ptr = reinterpret_cast<device float4*>(state_base + uint64_t(j) * 128u) + lane;
            float4 s4 = (*s_ptr) * decay;
            const float v_pred = simd_sum(dot(s4, k4));
            const float delta = beta * (hix2_h_bits2f(v_row[j]) - v_pred);
            s4 += delta * k4;
            if (args.update_state != 0u) *s_ptr = s4;
            const float yj = simd_sum(dot(s4, q4));
            if (lane == 0u) s_y[j] = yj;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float yv = s_y[tid];
        const float inv_rms_y = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(yv * yv, tid, s_yred) / 128.0f + args.eps);
        const float zv = hix2_h_bits2f(z_base[uint64_t(t) * z_stride + hv * 128u + tid]);
        const float sig_z = 1.0f / (1.0f + exp(-zv));
        const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
        out_base[uint64_t(t) * z_stride + hv * 128u + tid] = hix2_f2h_bits((yv * inv_rms_y) * nw * gate);
    }
}

kernel void hix2_qwen4_gdn_norm_gate_f16(
    constant Hix2Qwen4GdnNormGateArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[4];
    const uint t = bg.x;
    const uint hv = bg.y;
    if (t >= args.m_tokens || hv >= args.num_v_heads || args.head_dim != 128u) return;
    const uint64_t off = (uint64_t(t) * args.num_v_heads + hv) * 128u + tid;
    const float yv = reinterpret_cast<const device float*>(args.y_raw_va)[off];
    const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(yv * yv, tid, s_red) / 128.0f + args.eps);
    const float nw = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.norm_w_va)[tid]);
    const float zv = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.z_va)[off]);
    const float sig_z = 1.0f / (1.0f + exp(-zv));
    const float gate = (args.output_gate_type == HIX2_QWEN4_OUTPUT_GATE_SILU) ? (zv * sig_z) : sig_z;
    reinterpret_cast<device uint16_t*>(args.out_va)[off] = hix2_f2h_bits((yv * inv_rms) * nw * gate);
}

// -----------------------------------------------------------------------------
// 5. Qwen Sparse Attention (QSA)
// -----------------------------------------------------------------------------

kernel void hix2_qwen4_qsa_prep_f16(
    constant Hix2Qwen4QsaPrepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[4];
    const uint t = bg.x;
    const uint by = bg.y;
    if (t >= args.m_tokens || by >= (args.num_q_heads + args.num_kv_heads) || args.head_dim != 256u) return;
    const uint pos = args.pos_start + t;
    const uint half_r = args.rotary_dim >> 1;
    const uint idx0 = (tid < half_r) ? tid : (half_r + tid);
    const uint idx1 = (tid < half_r) ? (tid + half_r) : (128u + tid);

    if (by < args.num_q_heads) {
        const uint h = by;
        const uint64_t qg_off = (uint64_t(t) * args.num_q_heads * 2u + h * 2u) * 256u;
        const uint64_t q_out_off = (uint64_t(t) * args.num_q_heads + h) * 256u;
        const device uint16_t* qp = reinterpret_cast<const device uint16_t*>(args.q_gate_va) + qg_off;
        const device uint16_t* gp = qp + 256u;
        const device uint16_t* nw = reinterpret_cast<const device uint16_t*>(args.q_norm_w_va);
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(args.q_out_va) + q_out_off;
        device uint16_t* g_out = reinterpret_cast<device uint16_t*>(args.gate_out_va) + q_out_off;
        g_out[tid] = gp[tid];
        g_out[tid + 128u] = gp[tid + 128u];
        const float x0 = hix2_h_bits2f(qp[idx0]);
        const float x1 = hix2_h_bits2f(qp[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(x0 * x0 + x1 * x1, tid, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        q4_neox_rope_128(tid, pos, args.rotary_dim, args.rope_theta, r0, r1);
        q_out[idx0] = hix2_f2h_bits(r0);
        q_out[idx1] = hix2_f2h_bits(r1);
    } else if (args.kv_mode == HIX2_KV_MODE_FP16) {
        const uint kh = by - args.num_q_heads;
        const uint64_t kv_in_off = (uint64_t(t) * args.num_kv_heads + kh) * 256u;
        const device uint16_t* kp = reinterpret_cast<const device uint16_t*>(args.k_va) + kv_in_off;
        const device uint16_t* vp = reinterpret_cast<const device uint16_t*>(args.v_va) + kv_in_off;
        const device uint16_t* nw = reinterpret_cast<const device uint16_t*>(args.k_norm_w_va);
        const device uint32_t* bt = reinterpret_cast<const device uint32_t*>(args.block_table_va);
        const float x0 = hix2_h_bits2f(kp[idx0]);
        const float x1 = hix2_h_bits2f(kp[idx1]);
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(x0 * x0 + x1 * x1, tid, s_red) / 256.0f + args.eps);
        float r0 = hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0])));
        float r1 = hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1])));
        q4_neox_rope_128(tid, pos, args.rotary_dim, args.rope_theta, r0, r1);
        const uint32_t blk = bt[pos / args.block_size];
        const uint32_t slot = pos % args.block_size;
        const uint64_t pool_stride = uint64_t(args.num_kv_heads) * args.block_size * 256u;
        const uint64_t dst_off = uint64_t(blk) * 2u * pool_stride + (uint64_t(kh) * args.block_size + slot) * 256u;
        device uint16_t* k_dst = reinterpret_cast<device uint16_t*>(args.kv_pool_va) + dst_off;
        device uint16_t* v_dst = k_dst + pool_stride;
        k_dst[idx0] = hix2_f2h_bits(r0);
        k_dst[idx1] = hix2_f2h_bits(r1);
        v_dst[tid] = vp[tid];
        v_dst[tid + 128u] = vp[tid + 128u];
    }
}

kernel void hix2_qwen4_qsa_attn_f16(
    constant Hix2Qwen4QsaAttnArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    const uint kh = bg.y;
    if (t >= args.m_tokens || kh >= args.num_kv_heads || args.head_dim != 256u ||
        args.num_kv_heads == 0u || args.block_size == 0u || args.kv_mode != HIX2_KV_MODE_FP16) return;

    const bool is_bidir = (args.use_sparse & HIX2_QSA_ATTN_BIDIR_BIT) != 0u;
    const uint p = (is_bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
    const uint causal_end = min(p + 1u, args.seq_len_total);
    const bool is_sp = (args.use_sparse & HIX2_QSA_ATTN_SPARSE_BIT) != 0u;
    const uint R = args.compress_ratio;
    if (is_sp && (R == 0u || args.sel_blocks_va == 0ull || args.sel_counts_va == 0ull)) return;

    const uint n_sel = is_sp ? reinterpret_cast<const device uint32_t*>(args.sel_counts_va)[t] : 0u;
    const device uint32_t* sb = is_sp
        ? (reinterpret_cast<const device uint32_t*>(args.sel_blocks_va) + uint64_t(t) * args.max_sel_blocks)
        : nullptr;
    const uint sel_items = is_sp ? (n_sel * R) : 0u;
    const uint tail_start = is_sp ? (((p + 1u) / R) * R) : 0u;
    const uint tail_len = (is_sp && causal_end > tail_start) ? (causal_end - tail_start) : 0u;
    const uint total_items = is_sp ? (sel_items + tail_len) : causal_end;

    const uint gqa = args.num_q_heads / args.num_kv_heads;
    const device uint32_t* bt = reinterpret_cast<const device uint32_t*>(args.block_table_va);
    const device int32_t* kv_res = (args.kv_res_va != 0ull)
        ? reinterpret_cast<const device int32_t*>(args.kv_res_va)
        : nullptr;
    const uint64_t pool_stride = uint64_t(args.num_kv_heads) * args.block_size * 256u;

    for (uint qg = 0u; qg < gqa; ++qg) {
        const uint qh = kh * gqa + qg;
        const uint64_t q_off = (uint64_t(t) * args.num_q_heads + qh) * 256u;
        const float qv = hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.q_va)[q_off + tid]);
        float m_cur = -1.0e30f;
        float l_cur = 0.0f;
        float o_cur = 0.0f;
        for (uint idx = 0u; idx < total_items; ++idx) {
            uint kp = idx;
            if (is_sp) {
                if (idx < sel_items) {
                    const uint s_i = idx / R;
                    const uint u = idx - s_i * R;
                    kp = sb[s_i] * R + u;
                    if (kp > p || kp >= args.seq_len_total) continue;
                } else {
                    kp = tail_start + (idx - sel_items);
                }
            }
            uint32_t blk = bt[kp / args.block_size];
            if (kv_res != nullptr) {
                const int32_t mapped = kv_res[blk];
                blk = (mapped >= 0) ? uint32_t(mapped) : 0u;
            }
            const uint32_t slot = kp % args.block_size;
            const uint64_t kv_off = uint64_t(blk) * 2u * pool_stride + (uint64_t(kh) * args.block_size + slot) * 256u;
            const device uint16_t* k_row = reinterpret_cast<const device uint16_t*>(args.kv_pool_va) + kv_off;
            const device uint16_t* v_row = k_row + pool_stride;
            const float dot_qk = hix2_metal::kir_metal_block_sum_f32<256>(qv * hix2_h_bits2f(k_row[tid]), tid, s_red) * args.attn_scale;
            const float m_new = max(m_cur, dot_qk);
            const float alpha = (m_cur > -1.0e29f) ? exp(m_cur - m_new) : 0.0f;
            const float p_w = exp(dot_qk - m_new);
            l_cur = l_cur * alpha + p_w;
            o_cur = o_cur * alpha + p_w * hix2_h_bits2f(v_row[tid]);
            m_cur = m_new;
        }
        const float gate_v = 1.0f / (1.0f + exp(-hix2_h_bits2f(reinterpret_cast<const device uint16_t*>(args.gate_va)[q_off + tid])));
        reinterpret_cast<device uint16_t*>(args.out_va)[q_off + tid] = hix2_f2h_bits((o_cur / max(l_cur, 1.0e-12f)) * gate_v);
    }
}

kernel void hix2_qwen4_qsa_idx_prep_f16(
    constant Hix2Qwen4QsaIdxPrepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[4];
    const uint t = bg.x;
    const uint by = bg.y;
    if (t >= args.m_tokens || by > args.idx_n_heads || args.idx_head_dim != 128u ||
        args.compress_ratio == 0u || args.rotary_dim > 128u || (args.rotary_dim & 1u) != 0u) return;

    const uint32_t pos = args.pos_start + t;
    const uint32_t R = args.compress_ratio;
    const uint64_t in_row_stride = uint64_t(args.idx_n_heads + 1u) * 128u;
    const uint32_t half_r = args.rotary_dim >> 1;
    const bool a0 = (tid < half_r) || (tid >= args.rotary_dim);
    const bool a1 = (tid < half_r);
    const uint32_t idx0 = tid;
    const uint32_t idx1 = tid + half_r;

    if (by < args.idx_n_heads) {
        const device uint16_t* q_ptr = reinterpret_cast<const device uint16_t*>(args.qk_idx_va) +
            uint64_t(t) * in_row_stride + uint64_t(by) * 128u;
        const device uint16_t* nw = reinterpret_cast<const device uint16_t*>(args.q_ln_w_va);
        device uint16_t* q_out = reinterpret_cast<device uint16_t*>(args.q_out_va) +
            (uint64_t(t) * args.idx_n_heads + by) * 128u;

        const float x0 = a0 ? hix2_h_bits2f(q_ptr[idx0]) : 0.0f;
        const float x1 = a1 ? hix2_h_bits2f(q_ptr[idx1]) : 0.0f;
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(x0 * x0 + x1 * x1, tid, s_red) / 128.0f + args.eps);
        float r0 = a0 ? hix2_round_f16_f((x0 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((x1 * inv_rms) * (1.0f + hix2_h_bits2f(nw[idx1]))) : 0.0f;
        q4_apply_mrope_128(tid, pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        if (a0) q_out[idx0] = hix2_f2h_bits(r0);
        if (a1) q_out[idx1] = hix2_f2h_bits(r1);
    } else {
        if ((pos % R) != (R - 1u)) return;
        const uint32_t blk = pos / R;
        const uint32_t blk_start_pos = blk * R;
        const device uint16_t* qk_base = reinterpret_cast<const device uint16_t*>(args.qk_idx_va) +
            uint64_t(args.idx_n_heads) * 128u;
        const device uint16_t* ring_base = reinterpret_cast<const device uint16_t*>(args.k_raw_ring_va);
        const device uint16_t* kw = reinterpret_cast<const device uint16_t*>(args.k_ln_w_va);
        device uint16_t* k_comp = reinterpret_cast<device uint16_t*>(args.k_comp_va) + uint64_t(blk) * 128u;

        float mean0 = 0.0f;
        float mean1 = 0.0f;
        for (uint32_t u = 0u; u < R; ++u) {
            const uint32_t pu = blk_start_pos + u;
            if (pu >= args.pos_start) {
                const device uint16_t* row = qk_base + uint64_t(pu - args.pos_start) * in_row_stride;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            } else {
                const device uint16_t* row = ring_base + uint64_t(u) * 128u;
                if (a0) mean0 += hix2_h_bits2f(row[idx0]);
                if (a1) mean1 += hix2_h_bits2f(row[idx1]);
            }
        }
        const float k0 = a0 ? hix2_round_f16_f(mean0 / float(R)) : 0.0f;
        const float k1 = a1 ? hix2_round_f16_f(mean1 / float(R)) : 0.0f;
        const float inv_rms = rsqrt(hix2_metal::kir_metal_block_sum_f32<128>(k0 * k0 + k1 * k1, tid, s_red) / 128.0f + args.eps);
        float r0 = a0 ? hix2_round_f16_f((k0 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx0]))) : 0.0f;
        float r1 = a1 ? hix2_round_f16_f((k1 * inv_rms) * (1.0f + hix2_h_bits2f(kw[idx1]))) : 0.0f;
        // CRITICAL: RoPE uses the FIRST token position (R * blk) of the compressed block.
        q4_apply_mrope_128(tid, blk_start_pos, args.mrope_pos_va, args.mrope_len, args.rope_delta, args.rotary_dim, args.rope_theta, r0, r1);
        if (a0) k_comp[idx0] = hix2_f2h_bits(r0);
        if (a1) k_comp[idx1] = hix2_f2h_bits(r1);
    }
}

kernel void hix2_qwen4_qsa_idx_ring_commit_f16(
    constant Hix2Qwen4QsaIdxPrepArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (bg.x != 0u || args.idx_head_dim != 128u || args.compress_ratio == 0u) return;
    const uint32_t R = args.compress_ratio;
    const uint32_t pos_end = args.pos_start + args.m_tokens;
    const uint32_t tail_start = (pos_end / R) * R;
    const uint64_t in_row_stride = uint64_t(args.idx_n_heads + 1u) * 128u;
    const device uint16_t* qk_base = reinterpret_cast<const device uint16_t*>(args.qk_idx_va) +
        uint64_t(args.idx_n_heads) * 128u;
    device uint16_t* ring_base = reinterpret_cast<device uint16_t*>(args.k_raw_ring_va);

    for (uint32_t pu = tail_start; pu < pos_end; ++pu) {
        if (pu >= args.pos_start) {
            ring_base[uint64_t(pu % R) * 128u + tid] =
                qk_base[uint64_t(pu - args.pos_start) * in_row_stride + tid];
        }
    }
}

kernel void hix2_qwen4_qsa_idx_topk_f16(
    constant Hix2Qwen4QsaIdxTopkArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint32_t t = bg.x;
    if (t >= args.m_tokens || args.idx_head_dim != 128u || args.compress_ratio == 0u) return;

    const bool bidir = (args.max_sel_blocks & HIX2_QSA_IDX_TOPK_BIDIR_BIT) != 0u;
    const uint32_t max_sel = args.max_sel_blocks & ~HIX2_QSA_IDX_TOPK_BIDIR_BIT;
    const uint32_t p = (bidir && args.seq_len_total > 0u) ? (args.seq_len_total - 1u) : (args.pos_start + t);
    const uint32_t n_vis_q = (p + 1u) / args.compress_ratio;
    const uint32_t n_vis_tot = args.seq_len_total / args.compress_ratio;
    const uint32_t n_vis = min(n_vis_q, n_vis_tot);

    device uint32_t* sel_blocks = reinterpret_cast<device uint32_t*>(args.sel_blocks_va) + uint64_t(t) * max_sel;
    device uint32_t* sel_counts = reinterpret_cast<device uint32_t*>(args.sel_counts_va);

    if (n_vis <= max_sel) {
        for (uint32_t b = tid; b < n_vis; b += 256u) {
            sel_blocks[b] = b;
        }
        if (tid == 0u) sel_counts[t] = n_vis;
        return;
    }

    threadgroup atomic_uint s_hist_at[256];
    threadgroup uint32_t s_scan[256];
    threadgroup uint32_t s_prefix_ok;
    threadgroup uint32_t s_thresh;

    const uint32_t scratch_stride = args.seq_len_total / args.compress_ratio + 1u;
    const device uint16_t* q_idx = reinterpret_cast<const device uint16_t*>(args.q_idx_va) +
        uint64_t(t) * args.idx_n_heads * 128u;
    const device uint16_t* k_comp = reinterpret_cast<const device uint16_t*>(args.k_comp_va);
    device uint32_t* scores_u32 = reinterpret_cast<device uint32_t*>(args.scores_scratch_va) +
        uint64_t(t) * scratch_stride;

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    for (uint32_t b = wave; b < n_vis; b += 8u) {
        const device uint16_t* k_row = k_comp + uint64_t(b) * 128u;
        float sum_relu = 0.0f;
        for (uint32_t h = 0u; h < args.idx_n_heads; ++h) {
            const device uint16_t* q_row = q_idx + uint64_t(h) * 128u;
            float dot = 0.0f;
            for (uint32_t i = lane; i < 128u; i += 32u) {
                dot += hix2_h_bits2f(q_row[i]) * hix2_h_bits2f(k_row[i]);
            }
            dot = hix2_metal::kir_metal_wave_sum_f32(dot);
            if (dot > 0.0f) sum_relu += dot;
        }
        if (lane == 0u) scores_u32[b] = q4_nonneg_f32_to_u32(sum_relu * args.idx_scale);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tid == 0u) {
        s_prefix_ok = 0u;
        s_thresh = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t rem_k = max_sel;
    uint32_t prefix = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = uint32_t((3 - pass) * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        atomic_store_explicit(&s_hist_at[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t i = tid; i < n_vis; i += 256u) {
            const uint32_t key = scores_u32[i];
            if ((key & mask) == prefix) {
                const uint32_t bkt = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&s_hist_at[bkt], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t rev_bkt = 255u - tid;
        const uint32_t c = atomic_load_explicit(&s_hist_at[rev_bkt], memory_order_relaxed);
        uint32_t total = 0u;
        const uint32_t exc = hix2_metal::kir_metal_block_exc_scan_u32<256>(c, tid, s_scan, &total);
        const uint32_t inc = exc + c;
        if (exc < rem_k && inc >= rem_k) {
            s_thresh = prefix | (rev_bkt << shift);
            s_prefix_ok = rem_k - exc;
        } else if (tid == 255u && inc < rem_k) {
            s_thresh = prefix;
            s_prefix_ok = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = s_thresh;
        rem_k = s_prefix_ok;
    }

    const uint32_t thresh = s_thresh;
    uint32_t local_gt = 0u;
    uint32_t local_eq = 0u;
    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = scores_u32[i];
        if (k > thresh) {
            ++local_gt;
        } else if (k == thresh) {
            ++local_eq;
        }
    }
    uint32_t total_gt = 0u;
    uint32_t total_eq = 0u;
    uint32_t gt_pos = hix2_metal::kir_metal_block_exc_scan_u32<256>(local_gt, tid, s_scan, &total_gt);
    uint32_t eq_pos = total_gt + hix2_metal::kir_metal_block_exc_scan_u32<256>(local_eq, tid, s_scan, &total_eq);
    if (tid == 0u) sel_counts[t] = min(total_gt + total_eq, max_sel);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t i = tid; i < n_vis; i += 256u) {
        const uint32_t k = scores_u32[i];
        if (k > thresh) {
            if (gt_pos < max_sel) sel_blocks[gt_pos++] = i;
        } else if (k == thresh) {
            if (eq_pos < max_sel) sel_blocks[eq_pos++] = i;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. MoE Router & Combine
// -----------------------------------------------------------------------------

kernel void hix2_qwen4_router_topk8_f32(
    constant Hix2Qwen4RouterTopk8Args& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_logits[512];
    const uint t = bg.x;
    if (t >= args.m_tokens || args.num_experts == 0u || args.num_experts > 512u || args.top_k == 0u || args.top_k > args.num_experts) return;
    const uint wave = tid >> 5;
    const uint lane = tid & 31u;
    const uint H = args.hidden_size;
    const uint ne = args.num_experts;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(t) * H;
    const device uint16_t* gw_base = reinterpret_cast<const device uint16_t*>(args.gate_w_va);
    for (uint e = wave; e < ne; e += 8u) {
        const device uint16_t* gw = gw_base + uint64_t(e) * H;
        float acc = 0.0f;
        for (uint i = lane; i < H; i += 32u) {
            acc += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(gw[i]);
        }
        acc = simd_sum(acc);
        if (lane == 0u) s_logits[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = -1.0e30f;
        for (uint e = 0u; e < ne; ++e) mx = max(mx, s_logits[e]);
        float sum_e = 0.0f;
        for (uint e = 0u; e < ne; ++e) {
            s_logits[e] = exp(s_logits[e] - mx);
            sum_e += s_logits[e];
        }
        const float inv_s = 1.0f / max(sum_e, 1.0e-30f);
        for (uint e = 0u; e < ne; ++e) s_logits[e] *= inv_s;

        device uint32_t* oids = reinterpret_cast<device uint32_t*>(args.out_ids_va) + uint64_t(t) * args.top_k;
        device float* owts = reinterpret_cast<device float*>(args.out_weights_va) + uint64_t(t) * args.top_k;
        float sel_sum = 0.0f;
        for (uint k = 0u; k < args.top_k; ++k) {
            uint best_i = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < ne; ++e) {
                if (s_logits[e] > best_v) {
                    best_v = s_logits[e];
                    best_i = e;
                }
            }
            oids[k] = best_i;
            owts[k] = best_v;
            sel_sum += best_v;
            s_logits[best_i] = -2.0f;
        }
        if ((args.norm_topk_prob & HIX2_QWEN4_ROUTER_NORM_BIT) != 0u && sel_sum > 0.0f) {
            const float inv_sel = 1.0f / sel_sum;
            for (uint k = 0u; k < args.top_k; ++k) owts[k] *= inv_sel;
        }
    }
}

kernel void hix2_qwen4_moe_combine_f16(
    constant Hix2Qwen4MoeCombineArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_red[8];
    const uint t = bg.x;
    if (t >= args.m_tokens) return;
    const uint H = args.hidden_size;
    const uint K = args.top_k;
    const device uint16_t* x_row = reinterpret_cast<const device uint16_t*>(args.x_va) + uint64_t(t) * H;
    const device uint16_t* sg_w = reinterpret_cast<const device uint16_t*>(args.shared_gate_w_va);
    float dot_sg = 0.0f;
    for (uint i = tid; i < H; i += 256u) {
        dot_sg += hix2_h_bits2f(x_row[i]) * hix2_h_bits2f(sg_w[i]);
    }
    const float sg = 1.0f / (1.0f + exp(-hix2_metal::kir_metal_block_sum_f32<256>(dot_sg, tid, s_red)));
    const device uint16_t* routed = reinterpret_cast<const device uint16_t*>(args.routed_outs_va) + uint64_t(t) * K * H;
    const device uint16_t* shared = reinterpret_cast<const device uint16_t*>(args.shared_out_va) + uint64_t(t) * H;
    const bool has_rw = (args.router_wts_va != 0ull);
    const device float* rw = has_rw ? (reinterpret_cast<const device float*>(args.router_wts_va) + uint64_t(t) * K) : nullptr;
    device uint16_t* out = reinterpret_cast<device uint16_t*>(args.out_va) + uint64_t(t) * H;
    for (uint i = tid; i < H; i += 256u) {
        float acc = sg * hix2_h_bits2f(shared[i]);
        for (uint k = 0u; k < K; ++k) {
            const float w = has_rw ? rw[k] : 1.0f;
            acc += w * hix2_h_bits2f(routed[uint64_t(k) * H + i]);
        }
        out[i] = hix2_f2h_bits(acc);
    }
}

// ---------------------------------------------------------------------------
// MoE small-M unique grouping & 1-CTA tile sorting (via hix2_metal_moe_sort.h)
// ---------------------------------------------------------------------------

struct Hix2Qwen4MoeGroupSmallMArgs {
    uint64_t router_ids_va;
    uint64_t groups_va;
    uint64_t num_uniq_va;
    uint32_t pairs;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t pad;
};

static_assert(sizeof(Hix2Qwen4MoeGroupSmallMArgs) == 40, "Hix2Qwen4MoeGroupSmallMArgs size");

kernel void hix2_qwen4_moe_sort_tiles_1cta(
    constant Hix2MoeSortTilesArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint32_t w_buf[8 * 512];
    threadgroup uint32_t s_wave_e[8];
    threadgroup uint32_t s_wave_t[8];
    hix2_metal_moe_sort_tiles_1cta_impl(args, bg.x, tid, w_buf, s_wave_e, s_wave_t);
}

kernel void hix2_qwen4_moe_group_small_m(
    constant Hix2Qwen4MoeGroupSmallMArgs& args [[buffer(0)]],
    uint3 bg [[threadgroup_position_in_grid]],
    uint3 tg_size [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Hix2MoeUniqueGroup s_groups[128];
    threadgroup uint32_t s_keys[128];
    hix2_metal_moe_group_small_m_impl(
        args.router_ids_va,
        args.groups_va,
        args.num_uniq_va,
        args.pairs,
        args.top_k,
        args.expert_mod,
        args.pad,
        bg.x,
        tg_size.x,
        tid,
        s_groups,
        s_keys);
}
